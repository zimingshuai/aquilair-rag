"""验证共享检索服务：参数校验、钳制、默认值、过滤条件与返回组装。

主要 Input：直接调用 ``retrieval.knowledge.search_knowledge`` 与
``ontology.query_service.search_ontology``（Milvus 连接、检索编排与本体
检索器全部替换为可断言的替身）。
主要 Output：检索调用参数、返回结构与 ``ValueError`` 断言的测试结果。

隔离策略：不连接真实 Milvus/MinIO/编码服务；替身数据均为假值，默认知识库、
元素类型与项目 ID 一律从被测配置读取，不硬编码业务值。
"""

import pytest

from retrieval import knowledge as query_service_mod
from retrieval import ontology as ontology_query_service


# ===========一、替身与夹具==========
class _StubRetriever:
    """本体检索器替身：记录 search 调用参数并按预设返回或抛异常。"""

    def __init__(self, records=None, error=None):
        """保存预设返回与异常。

        Args:
            records: search 预设返回列表。
            error: 非空时 search 抛出该异常。
        """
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
def document_stub(monkeypatch):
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
        """记录检索编排调用参数并返回固定记录。"""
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


# ===========二、文档库共享检索==========
def test_search_knowledge_defaults_and_structure(document_stub) -> None:
    """验证默认知识库、默认 top_k、阈值语义与返回结构。

    Args:
        document_stub: 文档库检索替身夹具。
    Returns:
        None；默认值或结构不符即失败。
    """
    result = query_service_mod.search_knowledge("冷链温度要求")
    captured = document_stub[0]
    assert captured["knowledge_id"] == query_service_mod.DEFAULT_KNOWLEDGE_ID
    assert captured["top_k"] == 3
    assert captured["score_threshold"] is None
    assert captured["metadata_condition"] is None
    assert result["knowledge_id"] == query_service_mod.DEFAULT_KNOWLEDGE_ID
    assert result["query"] == "冷链温度要求"
    assert result["count"] == 1
    assert result["records"][0]["metadata"] == {"doc_id": "doc-x"}


def test_search_knowledge_filters_override_and_clamp(document_stub) -> None:
    """验证 knowledge_id / doc_id 透传与 top_k / 阈值钳制。

    Args:
        document_stub: 文档库检索替身夹具。
    Returns:
        None；参数未按契约透传或钳制即失败。
    """
    result = query_service_mod.search_knowledge(
        "追溯要求",
        top_k=99,
        score_threshold=1.5,
        doc_id="doc-x",
        knowledge_id="kb-custom",
    )
    captured = document_stub[0]
    assert captured["knowledge_id"] == "kb-custom"
    assert captured["top_k"] == query_service_mod.MAX_TOP_K
    assert captured["score_threshold"] == 1.0
    assert captured["metadata_condition"] == {"doc_id": "doc-x"}
    assert result["knowledge_id"] == "kb-custom"

    query_service_mod.search_knowledge("追溯要求", top_k=0, score_threshold=-0.5)
    captured = document_stub[1]
    assert captured["top_k"] == 1
    # 负阈值钳到 0 后视为不过滤，传 None。
    assert captured["score_threshold"] is None


def test_search_knowledge_empty_query_raises_without_retrieval(document_stub) -> None:
    """验证空 query 抛 ValueError 且不触发检索。

    Args:
        document_stub: 文档库检索替身夹具。
    Returns:
        None；空查询穿透到检索层即失败。
    """
    with pytest.raises(ValueError, match="query 不能为空"):
        query_service_mod.search_knowledge("   ")
    assert not document_stub


def test_ensure_milvus_connects_once(monkeypatch) -> None:
    """验证 Milvus 懒就绪只连接并建集合一次（幂等标记）。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；重复连接或未建集合即失败。
    """
    calls: list[str] = []
    monkeypatch.setattr(query_service_mod, "_milvus_ready", False)
    monkeypatch.setattr(
        query_service_mod.vector_store, "connect", lambda: calls.append("connect")
    )
    monkeypatch.setattr(
        query_service_mod.vector_store,
        "create_collection_if_not_exists",
        lambda: calls.append("create"),
    )
    query_service_mod._ensure_milvus()
    query_service_mod._ensure_milvus()
    assert calls == ["connect", "create"]
    assert query_service_mod._milvus_ready is True


# ===========三、本体共享检索==========
def test_search_ontology_defaults_and_structure(ontology_stub) -> None:
    """验证项目必传、查询去空白、默认条数、返回结构与类型过滤透传。

    Args:
        ontology_stub: 本体检索替身夹具。
    Returns:
        None；参数或返回结构不符即失败。
    """
    config = ontology_query_service.ontology_config
    record = {
        "element_id": "model-x:action:fake-1",
        "model_id": config.PROJECT_ID,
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
    result = ontology_query_service.search_ontology(
        "  出库动作做什么  ", project_id=config.PROJECT_ID
    )
    captured = ontology_stub.search_calls[0]
    assert captured["query"] == "出库动作做什么"
    assert captured["top_k"] == config.RETRIEVAL_K
    assert captured["element_types"] is None
    assert captured["include_disabled"] is False
    assert captured["score_threshold"] is None
    assert captured["project_id"] == config.PROJECT_ID
    assert result["model_id"] == config.PROJECT_ID
    assert result["query"] == "  出库动作做什么  "
    assert result["count"] == 1
    assert result["elements"] == [record]


def test_search_ontology_clamps_and_passes_filters(ontology_stub) -> None:
    """验证过滤参数透传、top_k / 阈值钳制与指定项目 model_id。

    Args:
        ontology_stub: 本体检索替身夹具。
    Returns:
        None；钳制或透传不符即失败。
    """
    config = ontology_query_service.ontology_config
    indexed_type = config.INDEXED_ELEMENT_TYPES[0]
    project_id = config.PROJECT_ID
    result = ontology_query_service.search_ontology(
        "查询",
        top_k=999,
        element_type=indexed_type,
        score_threshold=2.0,
        include_disabled=True,
        project_id=project_id,
    )
    captured = ontology_stub.search_calls[0]
    assert captured["top_k"] == ontology_query_service.MAX_TOP_K
    assert captured["element_types"] == [indexed_type]
    assert captured["include_disabled"] is True
    assert captured["score_threshold"] == 1.0
    assert captured["project_id"] == project_id
    assert result["model_id"] == project_id

    ontology_query_service.search_ontology(
        "查询", top_k=0, score_threshold=-1.0, project_id=project_id
    )
    captured = ontology_stub.search_calls[1]
    assert captured["top_k"] == 1
    assert captured["score_threshold"] is None


def test_search_ontology_validation_errors(ontology_stub) -> None:
    """验证空 query、非法元素类型与非法项目均抛 ValueError 且不检索。

    Args:
        ontology_stub: 本体检索替身夹具。
    Returns:
        None；错误消息缺可选值或穿透检索即失败。
    """
    config = ontology_query_service.ontology_config
    with pytest.raises(TypeError, match="project_id"):
        ontology_query_service.search_ontology("查询")
    with pytest.raises(ValueError, match="project_id"):
        ontology_query_service.search_ontology("查询", project_id=None)
    with pytest.raises(ValueError, match="query 不能为空"):
        ontology_query_service.search_ontology("   ", project_id=config.PROJECT_ID)
    with pytest.raises(ValueError) as element_exc:
        ontology_query_service.search_ontology(
            "查询", element_type="not-indexed", project_id=config.PROJECT_ID
        )
    for legal_type in config.INDEXED_ELEMENT_TYPES:
        assert legal_type in str(element_exc.value)
    with pytest.raises(ValueError) as project_exc:
        ontology_query_service.search_ontology("查询", project_id="missing-project")
    for configured in config.PROJECT_IDS:
        assert configured in str(project_exc.value)
    assert not ontology_stub.search_calls


def test_search_ontology_retriever_error_propagates(ontology_stub) -> None:
    """验证检索器内部异常原样透传（不静默降级）。

    Args:
        ontology_stub: 本体检索替身夹具。
    Returns:
        None；异常被吞即失败。
    """
    ontology_stub._error = RuntimeError("编码服务不可用")
    with pytest.raises(RuntimeError, match="编码服务不可用"):
        ontology_query_service.search_ontology(
            "任意查询",
            project_id=ontology_query_service.ontology_config.PROJECT_ID,
        )
