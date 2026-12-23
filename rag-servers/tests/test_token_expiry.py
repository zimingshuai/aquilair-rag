"""验证平台令牌有效期解析、临近/过期告警日志、指标与拉取前快速失败。

主要 Input：构造的 JWT 令牌（仅测试假签名）、可控当前时间与临时配置。
主要 Output：状态字典、日志事件、Prometheus 指标与 MetadataClient 鉴权失败断言。
"""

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
