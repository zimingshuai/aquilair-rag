"""验证系统总览接口：返回结构、鉴权、配置驱动与 Milvus 故障信封。

主要 Input：经 TestClient 构造的 ``GET /api/system/overview`` 请求。
主要 Output：统一信封与替身 Milvus 客户端 / 本体账本的调用断言。

隔离策略：``api.system._get_milvus_client`` 与 ``_get_ledger`` 替换为替身
——不连接真实 Milvus；配置对象替换为假值以验证 database 名与连接参数来自
配置而非硬编码。
"""

import threading
import time

import pytest
from fastapi.testclient import TestClient
from pymilvus import DataType

import api.admin as admin_mod
import api.system as system_mod
from api.admin import create_admin_app


# ===========一、测试替身==========
class _FakeConfig:
    """系统总览测试配置替身（连接参数为假值）。"""

    MILVUS_HOST = "milvus.example.test"
    MILVUS_PORT = "29531"


class _FakeOntologyConfig:
    """本体配置替身（提供总览需要的 database 名与客户端超时）。"""

    DATABASE_NAME = "db-ontology-test"
    TIMEOUT_SECONDS = 17


class _FakeCollectionClient:
    """MilvusClient 集合总览方法替身（按集合名预置集合摘要）。"""

    def __init__(self, collections, query_exc=None, load_exc=None):
        """保存集合摘要表、已加载集合与调用记录。

        Args:
            collections: 集合名 → 字段/索引/行数摘要字典。
            query_exc: 非空时 ``query`` 抛出该异常（模拟 count 查询失败）。
            load_exc: 非空时 ``load_collection`` 抛出该异常（模拟未加载集合加载失败）。
        """
        self._collections = collections
        self._query_exc = query_exc
        self._load_exc = load_exc
        self.loaded = set()
        self.load_calls = []
        self.query_calls = []

    def list_collections(self):
        """返回集合名列表。"""
        return list(self._collections)

    def describe_collection(self, collection_name):
        """返回集合字段描述。"""
        return {"fields": self._collections[collection_name]["fields"]}

    def list_indexes(self, collection_name):
        """返回集合索引名列表。"""
        return list(self._collections[collection_name]["indexes"])

    def describe_index(self, collection_name, index_name):
        """返回单个索引摘要字典。"""
        return dict(self._collections[collection_name]["indexes"][index_name])

    def load_collection(self, collection_name):
        """记录集合加载调用，模拟加载失败或标记已加载。"""
        self.load_calls.append(collection_name)
        if self._load_exc is not None:
            raise self._load_exc
        self.loaded.add(collection_name)

    def query(self, collection_name, filter, output_fields, consistency_level):
        """仅对已加载集合执行 count(*) 查询并返回预置行数（字符串验证转 int）。"""
        self.query_calls.append(
            {
                "collection_name": collection_name,
                "filter": filter,
                "output_fields": output_fields,
                "consistency_level": consistency_level,
            }
        )
        if self._query_exc is not None:
            raise self._query_exc
        if collection_name not in self.loaded:
            raise RuntimeError(f"collection {collection_name} not loaded")
        return [{"count(*)": self._collections[collection_name]["row_count"]}]


class _StubLedger:
    """本体账本替身：返回预置项目行，可注入统一故障异常。"""

    def __init__(self, models=None, exc=None):
        """保存预置数据与故障异常。

        Args:
            models: ``list_models`` 的返回列表。
            exc: 非空时 ``list_models`` 抛出该异常。
        """
        self.models = models or []
        self.exc = exc

    def list_models(self):
        """返回项目账本行列表或抛故障异常。"""
        if self.exc is not None:
            raise self.exc
        return list(self.models)


def _collection_summary():
    """构造单个集合摘要样例（两个字段、一个索引、字符串行数）。"""
    return {
        "fields": [
            {"name": "id", "type": DataType.VARCHAR, "params": {"max_length": 64}},
            {
                "name": "dense_vector",
                "type": DataType.FLOAT_VECTOR,
                "params": {"dim": 4},
            },
        ],
        "indexes": {
            "idx_dense": {
                "field_name": "dense_vector",
                "index_type": "AUTOINDEX",
                "metric_type": "IP",
            }
        },
        "row_count": "5",
    }


@pytest.fixture()
def client(monkeypatch):
    """构造管理应用测试客户端并固定密钥与总览配置替身。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        已就绪的 FastAPI 测试客户端。
    """
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", "unit-admin-key")
    monkeypatch.setattr(system_mod, "config", _FakeConfig())
    monkeypatch.setattr(system_mod, "ontology_config", _FakeOntologyConfig())
    return TestClient(create_admin_app())


def _auth_header(token="unit-admin-key"):
    """构造合法 Authorization 头。"""
    return {"Authorization": f"Bearer {token}"}


def _install_client(monkeypatch, client_stub):
    """注入返回替身客户端的工厂并记录连接参数。

    Args:
        monkeypatch: pytest 属性替换工具。
        client_stub: 替身客户端。
    Returns:
        捕获到的 ``(host, port, db_name, timeout)`` 调用列表。
    """
    calls: list[tuple] = []

    def fake_get_client(host, port, db_name, timeout=None):
        """记录连接参数并返回替身客户端。"""
        calls.append((host, port, db_name, timeout))
        return client_stub

    monkeypatch.setattr(system_mod, "_get_milvus_client", fake_get_client)
    return calls


# ===========二、鉴权与成功结构==========
def test_overview_rejects_missing_and_wrong_key(client, monkeypatch) -> None:
    """验证缺失 Authorization 头与错误密钥一律 401 信封。

    Args:
        client: 测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；鉴权失败状态码或信封不符即失败。
    """
    monkeypatch.setattr(system_mod, "_get_ledger", lambda: _StubLedger())
    for headers in (None, _auth_header("wrong")):
        response = client.get("/api/system/overview", headers=headers)
        assert response.status_code == 401
        assert response.json()["code"] == 401
        assert response.json()["data"] is None


def test_overview_returns_database_and_project_stats(client, monkeypatch) -> None:
    """验证本体库集合摘要、配置驱动连接参数与项目同步统计。

    Args:
        client: 测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；结构、类型或统计不符即失败。
    """
    client_stub = _FakeCollectionClient(
        {"elements_demo": _collection_summary(), "ledger": _collection_summary()}
    )
    calls = _install_client(monkeypatch, client_stub)
    monkeypatch.setattr(
        system_mod,
        "_get_ledger",
        lambda: _StubLedger(
            models=[
                {"id": "proj-a", "status": "ingested", "element_count": 10, "revision": 3},
                {
                    "id": "proj-b",
                    "status": "failed",
                    "element_count": 0,
                    "error_msg": "平台返回 500",
                    "error": "旧字段不应被读取",
                },
            ]
        ),
    )
    response = client.get("/api/system/overview", headers=_auth_header())
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 0
    data = body["data"]

    milvus = data["milvus"]
    assert milvus["host"] == _FakeConfig.MILVUS_HOST
    assert milvus["port"] == int(_FakeConfig.MILVUS_PORT)
    assert [db["name"] for db in milvus["databases"]] == [_FakeOntologyConfig.DATABASE_NAME]
    assert calls == [
        (
            _FakeConfig.MILVUS_HOST,
            int(_FakeConfig.MILVUS_PORT),
            _FakeOntologyConfig.DATABASE_NAME,
            _FakeOntologyConfig.TIMEOUT_SECONDS,
        )
    ]
    assert client_stub.load_calls == ["elements_demo", "ledger"]
    assert client_stub.loaded == {"elements_demo", "ledger"}
    assert client_stub.query_calls == [
        {
            "collection_name": "elements_demo",
            "filter": "",
            "output_fields": ["count(*)"],
            "consistency_level": "Strong",
        },
        {
            "collection_name": "ledger",
            "filter": "",
            "output_fields": ["count(*)"],
            "consistency_level": "Strong",
        },
    ]
    elements = milvus["databases"][0]["collections"][0]
    assert elements["name"] == "elements_demo"
    assert elements["row_count"] == 5
    assert elements["fields"] == [
        {"name": "id", "type": "VARCHAR", "max_length": 64, "dim": None},
        {"name": "dense_vector", "type": "FLOAT_VECTOR", "max_length": None, "dim": 4},
    ]
    assert elements["indexes"] == [
        {"field_name": "dense_vector", "index_type": "AUTOINDEX", "metric_type": "IP"}
    ]
    assert data["ontology"]["projects"] == [
        {
            "project_id": "proj-a",
            "status": "ingested",
            "element_count": 10,
            "revision": 3,
            "error": "",
            "synced_at": None,
        },
        {
            "project_id": "proj-b",
            "status": "failed",
            "element_count": 0,
            "revision": 0,
            "error": "平台返回 500",
            "synced_at": None,
        },
    ]


# ===========三、故障信封==========
def test_overview_milvus_failure_returns_500_envelope(
    client, monkeypatch, caplog
) -> None:
    """验证 Milvus 连接失败返回 500 信封并记录定界日志。

    Args:
        client: 测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
        caplog: pytest 日志捕获夹具。
    Returns:
        None；故障被吞或信封不符即失败。
    """
    monkeypatch.setattr(system_mod, "_get_ledger", lambda: _StubLedger())

    def failing_client(host, port, db_name, timeout=None):
        """模拟 Milvus 连接失败。"""
        raise RuntimeError("connection refused")

    monkeypatch.setattr(system_mod, "_get_milvus_client", failing_client)
    response = client.get("/api/system/overview", headers=_auth_header())
    assert response.status_code == 500
    body = response.json()
    assert body["code"] == 500
    assert body["data"] is None
    assert "Milvus" in body["message"]
    assert "====系统总览查询失败==" in caplog.text


def test_overview_count_query_failure_returns_500_envelope(
    client, monkeypatch, caplog
) -> None:
    """验证 count(*) 查询失败返回 500 信封（不回退到不准确的统计值）。

    Args:
        client: 测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
        caplog: pytest 日志捕获夹具。
    Returns:
        None；count 故障被吞或回退即失败。
    """
    monkeypatch.setattr(system_mod, "_get_ledger", lambda: _StubLedger())
    client_stub = _FakeCollectionClient(
        {"elements_demo": _collection_summary()},
        query_exc=RuntimeError("count query failed"),
    )
    _install_client(monkeypatch, client_stub)
    response = client.get("/api/system/overview", headers=_auth_header())
    assert response.status_code == 500
    body = response.json()
    assert body["code"] == 500
    assert body["data"] is None
    assert "====系统总览查询失败==" in caplog.text


def test_overview_load_collection_failure_returns_500_envelope(
    client, monkeypatch, caplog
) -> None:
    """验证未加载集合 load_collection 失败返回 500 信封且不执行 count(*)。

    Args:
        client: 测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
        caplog: pytest 日志捕获夹具。
    Returns:
        None；加载故障被吞、回退 stats 或日志缺失即失败。
    """
    monkeypatch.setattr(system_mod, "_get_ledger", lambda: _StubLedger())
    client_stub = _FakeCollectionClient(
        {"elements_demo": _collection_summary()},
        load_exc=RuntimeError("load collection failed"),
    )
    _install_client(monkeypatch, client_stub)
    response = client.get("/api/system/overview", headers=_auth_header())
    assert response.status_code == 500
    body = response.json()
    assert body["code"] == 500
    assert body["data"] is None
    assert "Milvus" in body["message"]
    assert client_stub.load_calls == ["elements_demo"]
    assert client_stub.query_calls == []
    assert "====系统总览集合加载失败==" in caplog.text
    assert "elements_demo" in caplog.text
    assert "====系统总览查询失败==" in caplog.text


def test_projects_overview_maps_error_msg_and_ignores_legacy_error() -> None:
    """项目失败原因读取账本 error_msg 字段，不读取旧 error 字段。"""
    overview = system_mod._projects_overview(
        _StubLedger(
            models=[
                {
                    "id": "proj-1",
                    "status": "failed",
                    "error_msg": "平台返回 401",
                    "error": "旧字段不应被读取",
                },
                {"id": "proj-2", "status": "failed", "error": "仅旧字段"},
            ]
        )
    )
    assert [project["error"] for project in overview["projects"]] == [
        "平台返回 401",
        "",
    ]


def test_overview_ledger_failure_returns_500_envelope(client, monkeypatch) -> None:
    """验证账本查询失败同样返回 500 信封（不返回半截数据）。

    Args:
        client: 测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；账本故障被吞即失败。
    """
    _install_client(monkeypatch, _FakeCollectionClient({}))
    failing_ledger = _StubLedger(exc=RuntimeError("ledger unavailable"))
    monkeypatch.setattr(system_mod, "_get_ledger", lambda: failing_ledger)
    response = client.get("/api/system/overview", headers=_auth_header())
    assert response.status_code == 500
    assert response.json()["code"] == 500
    assert response.json()["data"] is None


# ===========四、懒加载单例线程安全==========
def test_get_ledger_constructs_once_under_concurrency(monkeypatch) -> None:
    """并发首次调用只构造一个账本单例（双重检查锁）。"""
    monkeypatch.setattr(system_mod, "_ledger", None)
    created = []

    class _SlowLedger:
        """构造耗时替身：放大并发竞态窗口。"""

        def __init__(self):
            """模拟构造耗时并记录实例。"""
            time.sleep(0.05)
            created.append(self)

    monkeypatch.setattr(system_mod, "OntologyLedger", _SlowLedger)
    barrier = threading.Barrier(8)
    results = []

    def worker():
        """等待全部线程就绪后同时请求单例。"""
        barrier.wait()
        results.append(system_mod._get_ledger())

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(created) == 1
    assert all(result is created[0] for result in results)
