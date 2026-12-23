"""验证可观测性：请求标识、访问/审计日志、指标端点与就绪检查。

主要 Input：经 TestClient 构造的健康、指标与管理请求。
主要 Output：X-Request-ID 响应头、日志记录字段、Prometheus 指标文本与
就绪/未就绪信封。

隔离策略：就绪检查通过替身函数替换，不建立真实 TCP 连接；其余请求使用
管理应用的内存态，不触碰 Milvus。
"""

import pytest
from fastapi.testclient import TestClient

import api.admin as admin_mod
import api.health as health_mod
from api.admin import create_admin_app
from vector_store.schemas import project_collection_name


@pytest.fixture()
def client(monkeypatch) -> TestClient:
    """构造管理应用客户端并固定管理密钥。"""
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", "unit-admin-key")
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
    assert any("caller=admin" in message for message in messages)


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
        lambda: {"milvus": "ok", "embedding": "ok"},
    )
    response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json()["data"]["status"] == "ready"


def test_readyz_returns_503_when_dependency_down(client, monkeypatch) -> None:
    """任一依赖未就绪时返回 503 与逐项状态。"""
    monkeypatch.setattr(
        health_mod,
        "run_readiness_checks",
        lambda: {"milvus": "error", "embedding": "ok"},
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
    assert health_mod._check_embedding() == "missing"


class _FakeHealthConfig:
    """就绪检查配置替身（连接地址与超时为假值）。"""

    MILVUS_HOST = "milvus.example.test"
    MILVUS_PORT = "29531"
    READINESS_TIMEOUT_SECONDS = 1.5
    EMBEDDING_API_KEY = ""


class _FakeOntologyConfig:
    """本体配置替身（目标 database、集合前缀与账本集合名为假值）。"""

    DATABASE_NAME = "db-health-test"
    LEDGER_COLLECTION_NAME = "ledger-health-test"
    COLLECTION_PREFIX = "elements_health_test"
    PROJECT_IDS = ()


class _FakeMilvusClient:
    """MilvusClient 替身：记录集合探测/加载调用，可模拟缺失、加载失败或 RPC 异常。"""

    def __init__(self, missing=None, error=None, load_errors=None):
        """保存缺失集合、全局异常与按集合注入的加载异常。"""
        self.missing = set(missing or ())
        self.error = error
        self.load_errors = dict(load_errors or {})
        self.has_calls = []
        self.load_calls = []
        self.closed = False

    def has_collection(self, collection_name):
        """记录集合存在性查询，异常时抛出预设故障。"""
        self.has_calls.append(collection_name)
        if self.error is not None:
            raise self.error
        return collection_name not in self.missing

    def load_collection(self, collection_name):
        """记录集合加载调用，命中注入故障时抛出。"""
        self.load_calls.append(collection_name)
        if collection_name in self.load_errors:
            raise self.load_errors[collection_name]

    def close(self):
        """标记客户端已关闭。"""
        self.closed = True


def _install_milvus_client(monkeypatch, stub):
    """替换 MilvusClient 工厂并返回构造参数记录列表。"""
    calls = []

    def factory(**kwargs):
        """记录构造参数并返回替身客户端。"""
        calls.append(kwargs)
        return stub

    monkeypatch.setattr(health_mod, "MilvusClient", factory)
    return calls


def _install_health_configs(monkeypatch):
    """安装假配置并跳过真实 TCP 探测。"""
    monkeypatch.setattr(health_mod, "config", _FakeHealthConfig())
    monkeypatch.setattr(health_mod, "ontology_config", _FakeOntologyConfig())
    monkeypatch.setattr(health_mod, "_tcp_reachable", lambda host, port: True)


def test_milvus_probe_uses_target_database_and_loads_ledger(monkeypatch) -> None:
    """探测连接目标本体 database，确认账本集合存在并加载后关闭客户端。"""
    _install_health_configs(monkeypatch)
    stub = _FakeMilvusClient()
    calls = _install_milvus_client(monkeypatch, stub)
    assert health_mod._check_milvus() == "ok"
    assert calls == [
        {
            "uri": f"http://{_FakeHealthConfig.MILVUS_HOST}:{_FakeHealthConfig.MILVUS_PORT}",
            "db_name": _FakeOntologyConfig.DATABASE_NAME,
            "timeout": _FakeHealthConfig.READINESS_TIMEOUT_SECONDS,
        }
    ]
    assert stub.has_calls == [_FakeOntologyConfig.LEDGER_COLLECTION_NAME]
    assert stub.load_calls == [_FakeOntologyConfig.LEDGER_COLLECTION_NAME]
    assert stub.closed is True


def test_milvus_probe_uses_module_readiness_timeout(monkeypatch) -> None:
    """RPC 探测客户端超时统一取自模块 READINESS_TIMEOUT_SECONDS 快照。"""
    _install_health_configs(monkeypatch)
    monkeypatch.setattr(health_mod, "READINESS_TIMEOUT_SECONDS", 2.75)
    stub = _FakeMilvusClient()
    calls = _install_milvus_client(monkeypatch, stub)
    assert health_mod._milvus_rpc_reachable() is True
    assert calls[0]["timeout"] == 2.75


def test_readyz_reports_error_when_target_ledger_missing(monkeypatch) -> None:
    """目标 database 缺少账本集合时未就绪，不触发加载并关闭客户端。"""
    _install_health_configs(monkeypatch)
    stub = _FakeMilvusClient(missing={_FakeOntologyConfig.LEDGER_COLLECTION_NAME})
    _install_milvus_client(monkeypatch, stub)
    assert health_mod._check_milvus() == "error"
    assert stub.load_calls == []
    assert stub.closed is True


def test_readyz_reports_error_and_logs_when_rpc_raises(monkeypatch, caplog) -> None:
    """账本探测抛异常时返回 False，记录中文警告（类型与消息）并关闭客户端。"""
    _install_health_configs(monkeypatch)
    caplog.set_level("WARNING")
    stub = _FakeMilvusClient(error=RuntimeError("rpc timeout"))
    _install_milvus_client(monkeypatch, stub)
    assert health_mod._milvus_rpc_reachable() is False
    assert "====就绪检查失败==" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "rpc timeout" in caplog.text
    assert stub.closed is True


def test_milvus_probe_checks_all_project_element_collections(monkeypatch) -> None:
    """探测按项目 ID 经 project_collection_name 派生并加载每个元素集合。"""
    _install_health_configs(monkeypatch)
    health_mod.ontology_config.PROJECT_IDS = ("proj-a", "proj-b")
    stub = _FakeMilvusClient()
    _install_milvus_client(monkeypatch, stub)
    expected = [_FakeOntologyConfig.LEDGER_COLLECTION_NAME] + [
        project_collection_name(_FakeOntologyConfig.COLLECTION_PREFIX, pid)
        for pid in ("proj-a", "proj-b")
    ]
    assert health_mod._check_milvus() == "ok"
    assert stub.has_calls == expected
    assert stub.load_calls == expected
    assert stub.closed is True


def test_readyz_reports_error_when_project_collection_missing(monkeypatch, caplog) -> None:
    """任一项目元素集合缺失时未就绪，记录中文 warning 并关闭客户端。"""
    _install_health_configs(monkeypatch)
    health_mod.ontology_config.PROJECT_IDS = ("proj-a",)
    missing = project_collection_name(_FakeOntologyConfig.COLLECTION_PREFIX, "proj-a")
    stub = _FakeMilvusClient(missing={missing})
    _install_milvus_client(monkeypatch, stub)
    caplog.set_level("WARNING")
    assert health_mod._check_milvus() == "error"
    assert "====就绪检查失败==" in caplog.text
    assert missing in caplog.text
    assert stub.load_calls == [_FakeOntologyConfig.LEDGER_COLLECTION_NAME]
    assert stub.closed is True


def test_readyz_reports_error_when_project_collection_load_fails(monkeypatch, caplog) -> None:
    """任一项目元素集合加载失败时未就绪，记录中文 warning 并关闭客户端。"""
    _install_health_configs(monkeypatch)
    health_mod.ontology_config.PROJECT_IDS = ("proj-a",)
    target = project_collection_name(_FakeOntologyConfig.COLLECTION_PREFIX, "proj-a")
    stub = _FakeMilvusClient(load_errors={target: RuntimeError("load timeout")})
    _install_milvus_client(monkeypatch, stub)
    caplog.set_level("WARNING")
    assert health_mod._check_milvus() == "error"
    assert "====就绪检查失败==" in caplog.text
    assert target in caplog.text
    assert "RuntimeError" in caplog.text
    assert stub.closed is True


# ===========四、访问日志调用方与安全/压缩==========
def test_metrics_access_log_records_admin_caller(client, caplog) -> None:
    """管理鉴权依赖成功后 /metrics 访问日志 caller 记录为 admin。"""
    caplog.set_level("INFO", logger="rag-servers")
    response = client.get("/metrics", headers=_auth())
    assert response.status_code == 200
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("access ")
    ]
    assert any("path=/metrics" in message and "caller=admin" in message
               for message in messages)


def test_v1_access_log_records_caller_name(monkeypatch, caplog) -> None:
    """v1 请求的访问日志记录鉴权得到的调用方名称。"""
    from tests.v1_test_support import build_v1_env, install_api_key

    env = build_v1_env(monkeypatch)
    headers = install_api_key(monkeypatch, "caller-key", name="caller-app")
    caplog.set_level("INFO", logger="rag-servers")
    response = env.client.get("/v1/knowledge-bases", headers=headers)
    assert response.status_code == 200
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("access ")
    ]
    assert any("caller=caller-app" in message for message in messages)


def test_gzip_compresses_large_response(client) -> None:
    """大响应在客户端声明接受 GZip 时返回压缩内容。"""
    response = client.get(
        "/openapi.json", headers={"Accept-Encoding": "gzip"}
    )
    assert response.status_code == 200
    assert response.headers.get("content-encoding") == "gzip"


def test_docs_can_be_disabled(monkeypatch) -> None:
    """docs_enabled=false 时 /docs、/redoc 与 /openapi.json 均不公开。"""
    monkeypatch.setattr(admin_mod.config, "DOCS_ENABLED", False)
    disabled_client = TestClient(create_admin_app())
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert disabled_client.get(path).status_code == 404


def test_unhandled_exception_returns_unified_envelope() -> None:
    """未预期异常统一返回 500 JSON 信封而非纯文本。"""
    application = create_admin_app()

    @application.get("/__boom")
    def _boom():
        raise RuntimeError("boom")

    failing_client = TestClient(application, raise_server_exceptions=False)
    response = failing_client.get("/__boom")
    assert response.status_code == 500
    assert response.json() == {
        "code": 500,
        "message": "服务内部错误",
        "data": None,
    }
