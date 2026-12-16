"""验证 HTTP 检索端点：鉴权、请求校验、共享服务调用、信封与错误转换。

主要 Input：经 TestClient 构造的 ``POST /api/search/knowledge`` 与
``POST /api/search/ontology`` 请求。
主要 Output：§8.3 统一信封与对共享检索服务的调用参数断言。

隔离策略：Milvus 就绪、文档库检索编排与本体检索器均替换为替身——不连接
真实服务；默认知识库、元素类型与项目 ID 从被测配置读取，不硬编码业务值。
"""

import pytest
from fastapi.testclient import TestClient

import api.admin as admin_mod
from api.admin import create_admin_app
from sources.documents import query_service as query_service_mod
from sources.ontology import query_service as ontology_query_service


# ===========一、替身与装配==========
class _StubRetriever:
    """本体检索器替身：记录 search 参数并按预设返回或抛异常。"""

    def __init__(self, records=None, error=None):
        """保存预设返回与异常。"""
        self.search_calls: list[dict] = []
        self._records = records
        self._error = error

    def search(
        self,
        query,
        top_k=None,
        element_types=None,
        include_disabled=False,
        score_threshold=None,
        project_id=None,
    ):
        """记录调用参数并按预设返回或抛异常。"""
        self.search_calls.append(
            {
                "query": query,
                "top_k": top_k,
                "element_types": element_types,
                "include_disabled": include_disabled,
                "score_threshold": score_threshold,
                "project_id": project_id,
            }
        )
        if self._error is not None:
            raise self._error
        return list(self._records) if self._records is not None else []


@pytest.fixture()
def client(monkeypatch):
    """构造管理应用测试客户端并固定管理密钥。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        已就绪的 FastAPI 测试客户端。
    """
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", "unit-admin-key")
    return TestClient(create_admin_app())


@pytest.fixture()
def document_calls(monkeypatch):
    """替换文档库 Milvus 就绪与检索编排，返回捕获调用参数的列表。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        捕获到的 retrieve 调用参数字典列表。
    """
    calls: list[dict] = []
    monkeypatch.setattr(query_service_mod, "_ensure_milvus", lambda: None)

    def fake_retrieve(
        query, knowledge_id, top_k=None, score_threshold=None, metadata_condition=None
    ):
        """记录检索调用参数并返回固定记录。"""
        calls.append(
            {
                "query": query,
                "knowledge_id": knowledge_id,
                "top_k": top_k,
                "score_threshold": score_threshold,
                "metadata_condition": metadata_condition,
            }
        )
        return [
            {
                "content": "冷链物流定义原文",
                "score": 0.91,
                "title": "示例标准.pdf",
                "metadata": {"doc_id": "doc-x"},
            }
        ]

    monkeypatch.setattr(query_service_mod.rag_system, "retrieve", fake_retrieve)
    return calls


@pytest.fixture()
def ontology_stub(monkeypatch):
    """注入替身本体检索器并返回它。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        替身检索器实例。
    """
    stub = _StubRetriever()
    monkeypatch.setattr(
        ontology_query_service, "_get_ontology_retriever", lambda: stub
    )
    return stub


def _auth_header(token="unit-admin-key"):
    """构造合法 Authorization 头。"""
    return {"Authorization": f"Bearer {token}"}


def _record():
    """构造一条文档检索记录样例。"""
    return {
        "content": "冷链物流定义原文",
        "score": 0.91,
        "title": "示例标准.pdf",
        "metadata": {"doc_id": "doc-x"},
    }


# ===========二、鉴权与请求校验==========
def test_search_endpoints_reject_missing_and_wrong_key(client) -> None:
    """验证两个检索端点缺头与错误密钥一律 401 信封。

    Args:
        client: 测试客户端夹具。
    Returns:
        None；鉴权失败状态码或信封不符即失败。
    """
    payloads = (
        ("/api/search/knowledge", {"query": "查询"}),
        ("/api/search/ontology", {"query": "查询"}),
    )
    for url, payload in payloads:
        for headers in (None, _auth_header("wrong")):
            response = client.post(url, json=payload, headers=headers)
            assert response.status_code == 401
            assert response.json()["code"] == 401
            assert response.json()["data"] is None


def test_search_request_validation_errors_use_envelope(client, ontology_stub) -> None:
    """验证缺少 query 与字段类型错误返回 422 信封（不进入业务层）。

    Args:
        client: 测试客户端夹具。
        ontology_stub: 本体检索替身夹具。
    Returns:
        None；422 信封结构不符即失败。
    """
    payloads = (
        ("/api/search/knowledge", {}),
        ("/api/search/knowledge", {"query": "查询", "top_k": "not-int"}),
        ("/api/search/ontology", {}),
        ("/api/search/ontology", {"query": "查询", "top_k": "not-int"}),
    )
    for url, payload in payloads:
        response = client.post(url, json=payload, headers=_auth_header())
        assert response.status_code == 422
        body = response.json()
        assert body["code"] == 422
        assert body["data"]["errors"]
    assert not ontology_stub.search_calls


# ===========三、文档库检索端点==========
def test_knowledge_search_success_envelope_and_defaults(
    client, document_calls
) -> None:
    """验证默认知识库/默认参数与显式过滤参数透传、成功信封结构。

    Args:
        client: 测试客户端夹具。
        document_calls: 文档库检索替身夹具。
    Returns:
        None；参数透传或信封结构不符即失败。
    """
    response = client.post(
        "/api/search/knowledge", json={"query": "冷链要求"}, headers=_auth_header()
    )
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 0
    data = body["data"]
    assert data == {
        "knowledge_id": query_service_mod.DEFAULT_KNOWLEDGE_ID,
        "query": "冷链要求",
        "count": 1,
        "records": [_record()],
    }
    captured = document_calls[0]
    assert captured["knowledge_id"] == query_service_mod.DEFAULT_KNOWLEDGE_ID
    assert captured["top_k"] == 3
    assert captured["score_threshold"] is None
    assert captured["metadata_condition"] is None

    response = client.post(
        "/api/search/knowledge",
        json={
            "query": "追溯要求",
            "knowledge_id": "kb-custom",
            "top_k": 5,
            "score_threshold": 0.6,
            "doc_id": "doc-x",
        },
        headers=_auth_header(),
    )
    assert response.status_code == 200
    assert response.json()["data"]["knowledge_id"] == "kb-custom"
    captured = document_calls[1]
    assert captured["knowledge_id"] == "kb-custom"
    assert captured["top_k"] == 5
    assert captured["score_threshold"] == 0.6
    assert captured["metadata_condition"] == {"doc_id": "doc-x"}


def test_knowledge_search_empty_query_returns_400(client, document_calls) -> None:
    """验证空白 query 返回 400 信封且不触发检索。

    Args:
        client: 测试客户端夹具。
        document_calls: 文档库检索替身夹具。
    Returns:
        None；空查询未按 400 拒绝或穿透检索即失败。
    """
    response = client.post(
        "/api/search/knowledge",
        json={"query": "   "},
        headers=_auth_header(),
    )
    assert response.status_code == 400
    body = response.json()
    assert body["code"] == 400
    assert body["message"] == "query 不能为空"
    assert body["data"] is None
    assert not document_calls


def test_knowledge_search_internal_error_returns_500(
    client, monkeypatch, caplog
) -> None:
    """验证检索内部异常返回 500 信封并记录日志（不吞异常）。

    Args:
        client: 测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
        caplog: pytest 日志捕获夹具。
    Returns:
        None；异常被吞或信封不符即失败。
    """
    monkeypatch.setattr(query_service_mod, "_ensure_milvus", lambda: None)

    def failing_retrieve(query, **kwargs):
        """模拟检索编排内部异常。"""
        raise RuntimeError("Milvus down")

    monkeypatch.setattr(query_service_mod.rag_system, "retrieve", failing_retrieve)
    response = client.post(
        "/api/search/knowledge", json={"query": "任意查询"}, headers=_auth_header()
    )
    assert response.status_code == 500
    body = response.json()
    assert body["code"] == 500
    assert body["data"] is None
    assert "====HTTP 文档库检索失败==" in caplog.text


# ===========四、本体检索端点==========
def test_ontology_search_success_envelope_and_params(client, ontology_stub) -> None:
    """验证默认与显式参数透传、指定项目 model_id 与成功信封结构。

    Args:
        client: 测试客户端夹具。
        ontology_stub: 本体检索替身夹具。
    Returns:
        None；参数透传、默认值或信封结构不符即失败。
    """
    config = ontology_query_service.ontology_config
    record = {
        "element_id": "model-x:action:fake-1",
        "model_id": config.DEFAULT_PROJECT_ID,
        "element_type": config.INDEXED_ELEMENT_TYPES[0],
        "ref_code": "action.fake",
        "name": "示例动作",
        "enabled": True,
        "parent_id": "model-x:action:fake-1",
        "score": 0.9,
        "score_source": "fusion_normalized",
        "payload": {"params": []},
    }
    ontology_stub._records = [record]
    response = client.post(
        "/api/search/ontology", json={"query": "出库动作"}, headers=_auth_header()
    )
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 0
    assert body["data"] == {
        "model_id": config.DEFAULT_PROJECT_ID,
        "query": "出库动作",
        "count": 1,
        "elements": [record],
    }
    captured = ontology_stub.search_calls[0]
    assert captured["top_k"] == config.RETRIEVAL_K
    assert captured["element_types"] is None
    assert captured["project_id"] is None
    assert captured["include_disabled"] is False
    assert captured["score_threshold"] is None

    indexed_type = config.INDEXED_ELEMENT_TYPES[0]
    response = client.post(
        "/api/search/ontology",
        json={
            "query": "出库动作",
            "top_k": 4,
            "element_type": indexed_type,
            "score_threshold": 0.5,
            "include_disabled": True,
            "project_id": config.PROJECT_ID,
        },
        headers=_auth_header(),
    )
    assert response.status_code == 200
    assert response.json()["data"]["model_id"] == config.PROJECT_ID
    captured = ontology_stub.search_calls[1]
    assert captured["top_k"] == 4
    assert captured["element_types"] == [indexed_type]
    assert captured["score_threshold"] == 0.5
    assert captured["include_disabled"] is True
    assert captured["project_id"] == config.PROJECT_ID


def test_ontology_search_invalid_params_return_400(client, ontology_stub) -> None:
    """验证空 query、未入库元素类型与非法项目均返回 400 信封。

    Args:
        client: 测试客户端夹具。
        ontology_stub: 本体检索替身夹具。
    Returns:
        None；错误文案或状态码不符即失败。
    """
    config = ontology_query_service.ontology_config
    response = client.post(
        "/api/search/ontology",
        json={"query": "   "},
        headers=_auth_header(),
    )
    assert response.status_code == 400
    assert response.json()["message"] == "query 不能为空"

    response = client.post(
        "/api/search/ontology",
        json={"query": "查询", "element_type": "not-indexed"},
        headers=_auth_header(),
    )
    assert response.status_code == 400
    message = response.json()["message"]
    assert "not-indexed" in message
    for legal_type in config.INDEXED_ELEMENT_TYPES:
        assert legal_type in message

    response = client.post(
        "/api/search/ontology",
        json={"query": "查询", "project_id": "missing-project"},
        headers=_auth_header(),
    )
    assert response.status_code == 400
    message = response.json()["message"]
    assert "missing-project" in message
    for configured in config.PROJECT_IDS:
        assert configured in message
    assert not ontology_stub.search_calls


def test_ontology_search_internal_error_returns_500(client, ontology_stub) -> None:
    """验证本体检索内部异常返回 500 信封（不吞异常）。

    Args:
        client: 测试客户端夹具。
        ontology_stub: 本体检索替身夹具。
    Returns:
        None；异常被吞或信封不符即失败。
    """
    ontology_stub._error = RuntimeError("Milvus down")
    response = client.post(
        "/api/search/ontology", json={"query": "任意查询"}, headers=_auth_header()
    )
    assert response.status_code == 500
    body = response.json()
    assert body["code"] == 500
    assert body["data"] is None
