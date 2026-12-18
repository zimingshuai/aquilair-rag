"""验证本体共享检索服务：参数校验、钳制、默认值与返回组装。

主要 Input：直接调用 ``retrieval.ontology.search_ontology``（本体检索器
替换为可断言的替身）。
主要 Output：检索调用参数、返回结构与 ``ValueError`` 断言的测试结果。

隔离策略：不连接真实 Milvus/编码服务；替身数据均为假值，元素类型与
项目 ID 一律从被测配置读取，不硬编码业务值。
"""


import pytest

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
# ===========二、本体共享检索==========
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
