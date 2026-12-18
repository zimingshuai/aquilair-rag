"""验证可观测性：请求标识、访问/审计日志、指标端点与就绪检查。

主要 Input：经 TestClient 构造的健康、指标与管理请求。
主要 Output：X-Request-ID 响应头、日志记录字段、Prometheus 指标文本与
就绪/未就绪信封。

隔离策略：就绪检查通过替身函数替换，不建立真实 TCP 连接；其余请求使用
管理应用的内存态，不触碰 Milvus/MinIO。
"""

import pytest
from fastapi.testclient import TestClient

import api.admin as admin_mod
import api.health as health_mod
from api.admin import create_admin_app


@pytest.fixture()
def client(monkeypatch) -> TestClient:
    """构造管理应用客户端并固定两把密钥。"""
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", "unit-admin-key")
    monkeypatch.setattr(admin_mod, "SEARCH_API_KEY", "")
    return TestClient(create_admin_app())


def _auth(token: str = "unit-admin-key") -> dict:
    """构造 Bearer 鉴权头。"""
    return {"Authorization": f"Bearer {token}"}


# ===========一、请求标识与日志==========
def test_request_id_is_echoed_or_regenerated(client) -> None:
    """合法 X-Request-ID 原样回显；非法值被替换为 32 位新标识。"""
    accepted = client.get("/healthz", headers={"X-Request-ID": "req-123"})
    rejected = client.get("/healthz", headers={"X-Request-ID": "bad id!"})
    assert accepted.headers["x-request-id"] == "req-123"
    assert rejected.headers["x-request-id"] != "bad id!"
    assert len(rejected.headers["x-request-id"]) == 32


def test_request_id_correlates_access_and_audit_logs(client, caplog) -> None:
    """访问日志与写操作审计日志都携带同一 request_id。"""
    caplog.set_level("INFO", logger="rag-servers")
    client.post(
        "/api/kb",
        json={"bad": 1},
        headers={**_auth(), "X-Request-ID": "audit-req"},
    )
    messages = [
        record.getMessage()
        for record in caplog.records
        if getattr(record, "request_id", None) == "audit-req"
    ]
    assert any(message.startswith("access ") for message in messages)
    assert any(message.startswith("audit ") for message in messages)


# ===========二、指标端点==========
def test_metrics_requires_admin_and_exposes_prometheus_text(client) -> None:
    """未鉴权访问 /metrics 返回 401；鉴权后返回 Prometheus 文本。"""
    assert client.get("/metrics").status_code == 401
    client.get("/healthz")
    response = client.get("/metrics", headers=_auth())
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    assert "rag_http_requests_total" in response.text
    assert 'route="/healthz"' in response.text
    assert "rag_http_request_duration_seconds" in response.text


# ===========三、就绪检查==========
def test_readyz_returns_ready_when_all_checks_ok(client, monkeypatch) -> None:
    """全部依赖就绪时返回 200 与 ready 状态。"""
    monkeypatch.setattr(
        health_mod,
        "run_readiness_checks",
        lambda: {"milvus": "ok", "minio": "ok", "embedding": "ok"},
    )
    response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json()["data"]["status"] == "ready"


def test_readyz_returns_503_when_dependency_down(client, monkeypatch) -> None:
    """任一依赖未就绪时返回 503 与逐项状态。"""
    monkeypatch.setattr(
        health_mod,
        "run_readiness_checks",
        lambda: {"milvus": "error", "minio": "ok", "embedding": "ok"},
    )
    response = client.get("/readyz")
    assert response.status_code == 503
    body = response.json()
    assert body["code"] == 503
    assert body["data"]["checks"]["milvus"] == "error"


def test_readiness_checks_report_unreachable_and_missing(monkeypatch) -> None:
    """TCP 不可达与密钥缺失分别报告 error / missing。"""
    monkeypatch.setattr(health_mod, "_tcp_reachable", lambda host, port: False)
    monkeypatch.setattr(health_mod.config, "EMBEDDING_API_KEY", "")
    assert health_mod._check_milvus() == "error"
    assert health_mod._check_minio() == "error"
    assert health_mod._check_embedding() == "missing"
