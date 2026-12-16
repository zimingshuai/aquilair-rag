"""验证系统总览接口：返回结构、鉴权、配置驱动与 Milvus 故障信封。

主要 Input：经 TestClient 构造的 ``GET /api/system/overview`` 请求。
主要 Output：§8.3 统一信封与替身 Milvus 客户端 / 文档账本的调用断言。

隔离策略：``api.system._get_milvus_client`` 与 ``_get_document_ledger`` 替换
为替身——不连接真实 Milvus；配置对象替换为假值以验证 database 名与连接参数
来自配置而非硬编码。
"""

import pytest
from fastapi.testclient import TestClient
from pymilvus import DataType

import api.admin as admin_mod
import api.system as system_mod
from api.admin import create_admin_app


# ===========一、测试替身==========
class _FakeConfig:
    """系统总览测试配置替身（连接参数与 database 名均为假值）。"""

    MILVUS_HOST = "milvus.example.test"
    MILVUS_PORT = "29531"
    MILVUS_DATABASE_NAME = "db-documents-test"


class _FakeOntologyConfig:
    """本体配置替身（只提供总览需要的 database 名）。"""

    DATABASE_NAME = "db-ontology-test"


class _FakeCollectionClient:
    """MilvusClient 集合总览方法替身（按 database 预置集合摘要）。"""

    def __init__(self, collections):
        """保存集合摘要表。

        Args:
            collections: 集合名 → 字段/索引/行数摘要字典。
        """
        self._collections = collections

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

    def get_collection_stats(self, collection_name):
        """返回集合统计（row_count 故意用字符串验证转 int）。"""
        return {"row_count": self._collections[collection_name]["row_count"]}


class _StubLedger:
    """文档账本替身：返回预置知识库与文档行，可注入统一故障异常。"""

    def __init__(self, knowledge_bases=None, documents=None, exc=None):
        """保存预置数据与故障异常。

        Args:
            knowledge_bases: list_knowledge_bases 的返回列表。
            documents: 知识库 ID → 文档行列表映射。
            exc: 非空时各方法一律抛出该异常。
        """
        self.knowledge_bases = knowledge_bases or []
        self.documents = documents or {}
        self.exc = exc
        self.kb_calls: list[str] = []

    def list_knowledge_bases(self):
        """返回知识库行列表或抛故障异常。"""
        if self.exc is not None:
            raise self.exc
        return list(self.knowledge_bases)

    def get_documents_by_kb(self, knowledge_id):
        """返回指定知识库的文档行或抛故障异常。"""
        self.kb_calls.append(knowledge_id)
        if self.exc is not None:
            raise self.exc
        return list(self.documents.get(knowledge_id, []))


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


def _install_clients(monkeypatch, clients):
    """注入按 database 返回替身客户端的工厂并记录连接参数。

    Args:
        monkeypatch: pytest 属性替换工具。
        clients: database 名 → 替身客户端映射。
    Returns:
        捕获到的 ``(host, port, db_name)`` 调用列表。
    """
    calls: list[tuple] = []

    def fake_get_client(host, port, db_name):
        """记录连接参数并返回对应 database 的替身客户端。"""
        calls.append((host, port, db_name))
        return clients[db_name]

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
    monkeypatch.setattr(system_mod, "_get_document_ledger", lambda: _StubLedger())
    for headers in (None, _auth_header("wrong")):
        response = client.get("/api/system/overview", headers=headers)
        assert response.status_code == 401
        assert response.json()["code"] == 401
        assert response.json()["data"] is None


def test_overview_returns_databases_and_document_stats(client, monkeypatch) -> None:
    """验证两库集合摘要、配置驱动连接参数与知识库状态统计。

    Args:
        client: 测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；结构、类型、排序或统计不符即失败。
    """
    clients = {
        _FakeConfig.MILVUS_DATABASE_NAME: _FakeCollectionClient(
            {"chunks": _collection_summary()}
        ),
        _FakeOntologyConfig.DATABASE_NAME: _FakeCollectionClient(
            {"elements_demo": _collection_summary(), "ledger": _collection_summary()}
        ),
    }
    calls = _install_clients(monkeypatch, clients)
    ledger = _StubLedger(
        knowledge_bases=[
            {"id": "kb-a", "knowledge_id": "kb-a", "description": "示例库"},
            {"id": "kb-b", "knowledge_id": "kb-b", "description": ""},
        ],
        documents={
            "kb-a": [
                {"id": "d1", "status": "ingested"},
                {"id": "d2", "status": "ingested"},
                {"id": "d3", "status": "failed"},
                {"id": "d4", "status": "pending"},
                {"id": "d5", "status": "deleted"},
            ],
            "kb-b": [],
        },
    )
    monkeypatch.setattr(system_mod, "_get_document_ledger", lambda: ledger)
    response = client.get("/api/system/overview", headers=_auth_header())
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 0
    data = body["data"]

    milvus = data["milvus"]
    assert milvus["host"] == _FakeConfig.MILVUS_HOST
    assert milvus["port"] == int(_FakeConfig.MILVUS_PORT)
    assert [db["name"] for db in milvus["databases"]] == [
        _FakeConfig.MILVUS_DATABASE_NAME,
        _FakeOntologyConfig.DATABASE_NAME,
    ]
    assert calls == [
        (
            _FakeConfig.MILVUS_HOST,
            int(_FakeConfig.MILVUS_PORT),
            _FakeConfig.MILVUS_DATABASE_NAME,
        ),
        (
            _FakeConfig.MILVUS_HOST,
            int(_FakeConfig.MILVUS_PORT),
            _FakeOntologyConfig.DATABASE_NAME,
        ),
    ]
    chunks = milvus["databases"][0]["collections"][0]
    assert chunks["name"] == "chunks"
    assert chunks["row_count"] == 5
    assert chunks["fields"] == [
        {"name": "id", "type": "VARCHAR", "max_length": 64, "dim": None},
        {"name": "dense_vector", "type": "FLOAT_VECTOR", "max_length": None, "dim": 4},
    ]
    assert chunks["indexes"] == [
        {
            "field_name": "dense_vector",
            "index_type": "AUTOINDEX",
            "metric_type": "IP",
        }
    ]

    knowledge_bases = data["documents"]["knowledge_bases"]
    assert knowledge_bases == [
        {
            "knowledge_id": "kb-a",
            "description": "示例库",
            "document_count": 5,
            "by_status": {
                "pending": 1,
                "ingested": 2,
                "failed": 1,
                "deleted": 1,
            },
        },
        {
            "knowledge_id": "kb-b",
            "description": "",
            "document_count": 0,
            "by_status": {
                "pending": 0,
                "ingested": 0,
                "failed": 0,
                "deleted": 0,
            },
        },
    ]
    assert ledger.kb_calls == ["kb-a", "kb-b"]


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

    def failing_client(host, port, db_name):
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


def test_overview_ledger_failure_returns_500_envelope(client, monkeypatch) -> None:
    """验证文档账本查询失败同样返回 500 信封（不返回半截数据）。

    Args:
        client: 测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；账本故障被吞即失败。
    """
    clients = {
        _FakeConfig.MILVUS_DATABASE_NAME: _FakeCollectionClient({}),
        _FakeOntologyConfig.DATABASE_NAME: _FakeCollectionClient({}),
    }
    _install_clients(monkeypatch, clients)
    failing_ledger = _StubLedger(exc=RuntimeError("ledger unavailable"))
    monkeypatch.setattr(system_mod, "_get_document_ledger", lambda: failing_ledger)
    response = client.get("/api/system/overview", headers=_auth_header())
    assert response.status_code == 500
    assert response.json()["code"] == 500
    assert response.json()["data"] is None
