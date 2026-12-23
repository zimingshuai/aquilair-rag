"""验证管理应用的鉴权、信封结构、健康检查与启动接线。

主要 Input：经 TestClient 构造的 ``/api/*`` 与 ``/healthz`` 请求。
主要 Output：401/422 统一信封与启动钩子调用情况的断言结果。

隔离策略：管理密钥经 monkeypatch 固定；TestClient 不进入上下文管理器时
lifespan（含本体集合就绪）不会执行，启动接线单独用一个用例验证。
"""

import asyncio
import logging

import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient

import api.admin as admin_mod
from api.admin import create_admin_app


# ===========一、测试辅助==========
@pytest.fixture()
def client(monkeypatch) -> TestClient:
    """构造不触发启动生命周期的管理接口测试客户端。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        已就绪的 FastAPI 测试客户端。
    """
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", "unit-admin-key")
    return TestClient(create_admin_app())


def _auth_header(token: str = "unit-admin-key") -> dict:
    """构造合法 Authorization 头。

    Args:
        token: Bearer 凭据。
    Returns:
        头字典。
    """
    return {"Authorization": f"Bearer {token}"}


# ===========二、鉴权与信封==========
def test_missing_or_wrong_authorization_rejected(client) -> None:
    """验证缺失头与非 Bearer/错误密钥一律 401 信封。

    Args:
        client: 管理接口测试客户端夹具。
    Returns:
        None；状态码或信封结构不符即失败。
    """
    for headers in (None, {"Authorization": "Basic abc"}, _auth_header("wrong")):
        response = client.get("/api/ontology/model", headers=headers)
        assert response.status_code == 401
        body = response.json()
        assert body["code"] == 401
        assert body["data"] is None


def test_fail_closed_when_admin_key_missing(client, monkeypatch) -> None:
    """验证服务端未配置密钥时 fail-closed 拒绝全部请求。

    Args:
        client: 管理接口测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；空密钥未被拒绝或未提示补配即失败。
    """
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", "")
    response = client.get("/api/ontology/model", headers=_auth_header("any"))
    assert response.status_code == 401
    assert "RAG_ADMIN_API_KEY" in response.json()["message"]


def test_admin_dependency_sets_request_state_caller(monkeypatch) -> None:
    """管理鉴权依赖成功后把 request.state.caller 置为 admin。"""
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", "unit-admin-key")
    probe_app = FastAPI()

    @probe_app.get("/__probe", dependencies=[Depends(admin_mod._require_admin_with_caller)])
    def _probe(request: Request) -> dict:
        return {"caller": request.state.caller}

    probe_client = TestClient(probe_app)
    response = probe_client.get("/__probe", headers=_auth_header())
    assert response.status_code == 200
    assert response.json() == {"caller": "admin"}


def test_validation_errors_use_envelope(client) -> None:
    """验证请求体校验错误返回统一信封而不是默认的 detail 结构。

    Args:
        client: 管理接口测试客户端夹具。
    Returns:
        None；信封结构不符即失败。
    """
    response = client.post(
        "/api/ontology/sync", json={"force": "not-a-bool"}, headers=_auth_header()
    )
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == 422
    assert body["data"]["errors"]


# ===========三、健康检查与启动接线==========
def test_healthz_returns_envelope(client) -> None:
    """验证健康检查返回信封形态。

    Args:
        client: 管理接口测试客户端夹具。
    Returns:
        None；健康端点不可用即失败。
    """
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {
        "code": 0,
        "message": "ok",
        "data": {"status": "ok"},
    }


def test_lifespan_prepares_runtime(monkeypatch) -> None:
    """验证应用上下文启动会执行运行时准备（接线冒烟）。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；启动钩子未调用准备函数即失败。
    """
    # calls：启动准备函数被调用的记录。
    calls: list[bool] = []
    monkeypatch.setattr(admin_mod, "_prepare_runtime", lambda: calls.append(True))
    monkeypatch.setattr(admin_mod, "close_embedding_runtime", lambda: None)
    with TestClient(create_admin_app()) as entered_client:
        response = entered_client.get("/healthz")
    assert response.status_code == 200
    assert calls == [True]


def test_lifespan_closes_embedding_runtime_on_exit(monkeypatch) -> None:
    """lifespan 退出时显式关闭 Embedding 客户端/待清理资源。"""
    calls: list[bool] = []
    monkeypatch.setattr(admin_mod, "_prepare_runtime", lambda: None)
    monkeypatch.setattr(
        admin_mod, "close_embedding_runtime", lambda: calls.append(True)
    )
    with TestClient(create_admin_app()) as entered_client:
        assert entered_client.get("/healthz").status_code == 200
    assert calls == [True]


def test_lifespan_logs_embedding_close_failure_and_continues(
    monkeypatch, caplog
) -> None:
    """Embedding 关闭失败只记录错误日志，不阻断 lifespan 退出清理。"""

    def fail_close() -> None:
        raise RuntimeError("关闭失败")

    monkeypatch.setattr(admin_mod, "_prepare_runtime", lambda: None)
    monkeypatch.setattr(admin_mod, "close_embedding_runtime", fail_close)
    caplog.set_level(logging.ERROR, logger="rag-servers")
    with TestClient(create_admin_app()) as entered_client:
        assert entered_client.get("/healthz").status_code == 200
    assert "向量客户端关闭失败" in caplog.text


def test_token_check_loop_config_read_error_does_not_terminate_task(
    monkeypatch, caplog
) -> None:
    """令牌巡检循环读取配置抛异常时只记日志并继续后续巡检。"""
    calls: list[int] = []

    class _FlakyConfig:
        reads = 0

        @property
        def TOKEN_CHECK_INTERVAL_SECONDS(self) -> float:
            self.reads += 1
            if self.reads == 1:
                raise RuntimeError("配置读取失败")
            return 0.01

    async def _run() -> None:
        task = asyncio.create_task(admin_mod._token_check_loop())
        for _ in range(100):
            if calls:
                break
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    monkeypatch.setattr(admin_mod, "config", _FlakyConfig())
    monkeypatch.setattr(
        admin_mod, "_check_token_expiry_now", lambda: calls.append(1)
    )
    caplog.set_level(logging.ERROR, logger="rag-servers")
    asyncio.run(_run())
    assert len(calls) >= 1
    assert "令牌周期巡检失败" in caplog.text
