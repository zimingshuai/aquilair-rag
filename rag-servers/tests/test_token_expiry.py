"""验证平台令牌有效期解析、临近/过期告警日志、指标与拉取前快速失败。

主要 Input：构造的 JWT 令牌（仅测试假签名）、可控当前时间与临时配置。
主要 Output：状态字典、日志事件、Prometheus 指标与 MetadataClient 鉴权失败断言。
"""

import asyncio
import base64
import json
import logging

import pytest

import ingestion.ontology.metadata_client as metadata_client
from base.metrics import render_metrics
from base.token_expiry import (
    check_token_expiry,
    decode_jwt_expiry,
    token_expiry_status,
)
from ingestion.ontology.metadata_client import MetadataAuthError, MetadataClient
from base.config import OntologyConfig


def _make_jwt(exp: float) -> str:
    """构造仅用于测试的 JWT 形态字符串（不做签名校验）。"""

    def _b64(value: dict) -> str:
        raw = json.dumps(value).encode("utf-8")
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

    return f"{_b64({'alg': 'HS256', 'typ': 'JWT'})}.{_b64({'exp': exp})}.sig"


# ===========一、解析与状态==========
def test_decode_jwt_expiry_handles_invalid_and_valid_tokens() -> None:
    """合法 JWT 解析 exp；非 JWT、畸形 payload 与缺失 exp 返回 None。"""
    assert decode_jwt_expiry(_make_jwt(1_800_000_000)) == 1_800_000_000.0
    assert decode_jwt_expiry("not-a-jwt") is None
    assert decode_jwt_expiry("a.!!!.c") is None
    assert decode_jwt_expiry("a.b.c") is None


def test_token_expiry_status_flags_expiring_and_expired() -> None:
    """状态字典正确区分未配置、有效、临近过期与已过期。"""
    now = 1_000_000.0
    empty = token_expiry_status("", 3600, now=now)
    assert empty == {
        "configured": False,
        "expires_at": None,
        "seconds_remaining": None,
        "expiring_soon": False,
        "expired": False,
    }
    far = token_expiry_status(_make_jwt(now + 10_000), 3600, now=now)
    assert far["configured"] is True
    assert far["expiring_soon"] is False and far["expired"] is False
    soon = token_expiry_status(_make_jwt(now + 60), 3600, now=now)
    assert soon["expiring_soon"] is True and soon["expired"] is False
    assert soon["seconds_remaining"] == 60
    expired = token_expiry_status(_make_jwt(now - 1), 3600, now=now)
    assert expired["expired"] is True


# ===========二、告警日志与指标==========
def test_check_token_expiry_logs_warning_and_error(caplog) -> None:
    """临近过期记 warning，已过期记 error，并更新令牌有效期指标。"""
    caplog.set_level(logging.WARNING, logger="rag-servers")
    now = 1_000_000.0
    soon = check_token_expiry(_make_jwt(now + 600), 3600, now=now)
    assert soon["expiring_soon"] is True
    assert "====本体平台令牌即将过期==" in caplog.text
    expired = check_token_expiry(_make_jwt(now - 5), 3600, now=now)
    assert expired["expired"] is True
    assert "====本体平台令牌已过期==" in caplog.text
    metrics_text = render_metrics()[0].decode("utf-8")
    assert "rag_metadata_token_seconds_remaining" in metrics_text
    assert "rag_metadata_token_expiry_timestamp_seconds" in metrics_text


# ===========三、拉取前快速失败==========
def test_metadata_client_rejects_expired_jwt_without_http_request(
    tmp_path, monkeypatch
) -> None:
    """JWT 已过期时抛 MetadataAuthError 且不发起 HTTP 请求。"""
    monkeypatch.delenv("RAG_METADATA_API_TOKEN", raising=False)
    expired_token = _make_jwt(1.0)
    path = tmp_path / "ontology.ini"
    path.write_text(
        "[ontology]\n"
        "platform_base_url = https://ontology-mock.example.com/metadata\n"
        "project_ids = proj-test\n"
        "indexed_element_types = rule\n"
        "database_name = ontology_db_test\n"
        f"api_token = {expired_token}\n",
        encoding="utf-8",
    )
    config = OntologyConfig(str(path))

    class _ForbiddenSession:
        def get(self, *args, **kwargs):
            raise AssertionError("过期令牌不应发起 HTTP 请求")

    monkeypatch.setattr(
        metadata_client, "_get_http_session", lambda: _ForbiddenSession()
    )
    with pytest.raises(MetadataAuthError, match="已过期"):
        MetadataClient(config).fetch_workspace_model()


# ===========四、周期令牌巡检任务==========
def test_lifespan_periodic_token_check_runs_and_cancels(monkeypatch) -> None:
    """lifespan 启动周期巡检任务、按间隔调用并在退出时取消清理。"""
    import api.admin as admin_mod

    token = _make_jwt(1_800_000_000)
    calls: list[tuple[str, int, object]] = []

    def fake_check(token_value, warn_seconds, logger=None, now=None):
        calls.append((token_value, warn_seconds, logger))
        return {"expired": False}

    async def _run() -> tuple[list, list]:
        async with admin_mod._lifespan(object()):
            await asyncio.sleep(0.05)
            before = [
                task for task in asyncio.all_tasks()
                if task is not asyncio.current_task() and not task.done()
            ]
        after = [
            task for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and not task.done()
        ]
        return before, after

    monkeypatch.setattr(admin_mod, "_prepare_runtime", lambda: None)
    monkeypatch.setattr(admin_mod, "check_token_expiry", fake_check)
    monkeypatch.setattr(admin_mod.ontology_config, "API_TOKEN", token)
    monkeypatch.setattr(admin_mod.ontology_config, "TOKEN_EXPIRY_WARN_SECONDS", 3600)
    monkeypatch.setattr(admin_mod.config, "TOKEN_CHECK_INTERVAL_SECONDS", 0.01)
    before, after = asyncio.run(_run())
    assert len(calls) >= 1
    assert calls[0][0] == token
    assert calls[0][1] == 3600
    assert calls[0][2] is admin_mod.logger
    assert len(before) == 1
    assert after == []


def test_lifespan_periodic_token_check_continues_after_error(
    monkeypatch, caplog
) -> None:
    """单次巡检异常只记日志，不终止周期任务，也不阻断服务生命周期。"""
    import api.admin as admin_mod

    calls: list[int] = []

    def flaky_check(token_value, warn_seconds, logger=None, now=None):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("temporary check failure")
        return {"expired": False}

    async def _run() -> None:
        async with admin_mod._lifespan(object()):
            for _ in range(100):
                if len(calls) >= 2:
                    break
                await asyncio.sleep(0.01)

    monkeypatch.setattr(admin_mod, "_prepare_runtime", lambda: None)
    monkeypatch.setattr(admin_mod, "check_token_expiry", flaky_check)
    monkeypatch.setattr(admin_mod.config, "TOKEN_CHECK_INTERVAL_SECONDS", 0.01)
    caplog.set_level(logging.ERROR, logger="rag-servers")
    asyncio.run(_run())
    assert len(calls) >= 2
    assert "====令牌周期巡检失败==" in caplog.text
