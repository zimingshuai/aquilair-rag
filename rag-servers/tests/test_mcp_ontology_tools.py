"""验证 MCP 门面本体工具：参数透传与钳制、结构化错误与懒构造。

主要 Input：直接调用已注册的本体工具函数（``@mcp.tool`` 装饰器原样
返回函数，注册只影响协议层）。
主要 Output：工具返回字典或结构化 error 的断言结果。

隔离策略：共享本体检索服务的 ``_get_ontology_retriever`` 替换为注入替身
检索器（记录调用参数），懒构造路径替换 ``OntologyRetriever`` 为计数桩——
单元测试不触碰真实 Milvus/PostgreSQL/本体平台；替身数据全部为假值，不含
真实平台地址、项目 ID 或密钥。
"""

import json

import pytest

import mcp_server
from sources.ontology import query_service as ontology_query_service


# ===========一、替身与样例==========
class _StubRetriever:
    """替身检索器：记录 search 调用参数，按预设返回或抛异常。

    Input:
        records: search 的预设返回列表（None 表示返回空列表）。
        error: 非空时 search 抛出的异常（模拟检索器内部失败）。
    Return:
        与 ``OntologyRetriever.search`` 签名一致的替身行为。
    """

    def __init__(self, records=None, error=None):
        # search_calls：search 的调用参数快照（按序追加），用于断言工具
        # 实现向检索器透传的参数。
        self.search_calls: list[dict] = []
        self._records = records  # search 的预设返回
        self._error = error  # search 非空时抛出的异常

    def search(
        self,
        query,
        top_k=None,
        element_types=None,
        include_disabled=False,
        score_threshold=None,
        project_id=None,
    ):
        """记录调用参数并按预设返回或抛异常。

        Args:
            query: 检索查询文本。
            top_k: 返回条数。
            element_types: 元素类型过滤列表。
            include_disabled: 是否包含停用元素。
            score_threshold: 分数阈值。
            project_id: 项目过滤（None = 默认项目）。
        Returns:
            预设 records 列表（浅拷贝）。
        """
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
def stub_retriever(monkeypatch) -> _StubRetriever:
    """注入替身检索器（替换共享服务 ``_get_ontology_retriever``，不连真实服务）。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        替身检索器实例（可按用例预设返回值与异常）。
    """
    stub = _StubRetriever()
    monkeypatch.setattr(
        ontology_query_service, "_get_ontology_retriever", lambda: stub
    )
    return stub


def _ontology_record() -> dict:
    """构造一条本体元素检索记录样例（假值）。

    Returns:
        与 ``OntologyRetriever.search`` 契约字段一致的 records 元素。
    """
    return {
        "element_id": "model-x:action:fake-1",
        "element_type": "action",
        "ref_code": "action.fake_outbound",
        "name": "示例出库动作",
        "enabled": True,
        "parent_id": "model-x:action:fake-1",
        "score": 0.9312,
        "score_source": "fusion_normalized",
        "payload": {"params": ["container_code"]},
    }


# ===========二、search_ontology 契约==========
def test_search_ontology_passes_params_and_structure(stub_retriever) -> None:
    """验证查询去空白、类型转单元素列表与返回结构。

    Args:
        stub_retriever: 替身检索器夹具。
    Returns:
        None；参数未按契约透传或结构缺失即失败。
    """
    stub_retriever._records = [_ontology_record()]
    result = mcp_server.search_ontology(
        "  出库动作做什么  ",
        top_k=3,
        element_type="action",
        score_threshold=0.5,
        include_disabled=True,
    )
    captured = stub_retriever.search_calls[0]
    assert captured["query"] == "出库动作做什么"
    assert captured["top_k"] == 3
    assert captured["element_types"] == ["action"]
    assert captured["include_disabled"] is True
    assert captured["score_threshold"] == 0.5
    assert result["model_id"] == mcp_server.ontology_config.DEFAULT_PROJECT_ID
    assert result["query"] == "  出库动作做什么  "
    assert result["count"] == 1
    assert result["elements"] == [_ontology_record()]
    json.dumps(result, ensure_ascii=False)


def test_search_ontology_without_element_type_passes_none(stub_retriever) -> None:
    """验证未传 element_type 时向检索器传 None（不做类型过滤）。

    Args:
        stub_retriever: 替身检索器夹具。
    Returns:
        None；默认过滤被误传为列表即失败。
    """
    mcp_server.search_ontology("出库动作做什么")
    captured = stub_retriever.search_calls[0]
    assert captured["element_types"] is None
    # 阈值默认 0 视为不过滤（对齐 search_knowledge 的传 None 约定）。
    assert captured["score_threshold"] is None
    # 默认条数取自 [ontology] retrieval_k 配置，而非硬编码。
    assert captured["top_k"] == mcp_server.ontology_config.RETRIEVAL_K


def test_search_ontology_clamps_top_k_and_threshold(stub_retriever) -> None:
    """验证 top_k 与阈值越界时钳制到合法区间。

    Args:
        stub_retriever: 替身检索器夹具。
    Returns:
        None；越界值透传到检索器即失败。
    """
    mcp_server.search_ontology("查询", top_k=99, score_threshold=1.5)
    captured = stub_retriever.search_calls[0]
    assert captured["top_k"] == ontology_query_service.MAX_TOP_K
    assert captured["score_threshold"] == 1.0

    mcp_server.search_ontology("查询", top_k=0, score_threshold=-0.5)
    captured = stub_retriever.search_calls[1]
    assert captured["top_k"] == 1
    # 负阈值钳到 0 后视为不过滤，传 None。
    assert captured["score_threshold"] is None


def test_search_ontology_empty_query_returns_error(stub_retriever) -> None:
    """验证空 query 返回结构化 error 且不触发检索。

    Args:
        stub_retriever: 替身检索器夹具。
    Returns:
        None；空查询穿透到检索器即失败。
    """
    result = mcp_server.search_ontology("   ")
    assert result == {"error": "query 不能为空"}
    assert not stub_retriever.search_calls


def test_search_ontology_unindexed_element_type_returns_error(stub_retriever) -> None:
    """验证未入库 element_type 返回 error 且列出已入库可选类型、不调用检索器。

    Args:
        stub_retriever: 替身检索器夹具。
    Returns:
        None；错误消息缺可选类型或穿透检索即失败。
    """
    indexed = mcp_server.ontology_config.INDEXED_ELEMENT_TYPES
    for unindexed in ("entity", "property", "relation", "algorithm", "nonsense"):
        result = mcp_server.search_ontology("查询", element_type=unindexed)
        assert "error" in result
        for legal_type in indexed:
            assert legal_type in result["error"]
        assert unindexed in result["error"]
    assert not stub_retriever.search_calls


def test_search_ontology_retriever_exception_becomes_error(stub_retriever) -> None:
    """验证检索器异常被 _safe_call 兜为结构化 error。

    Args:
        stub_retriever: 替身检索器夹具。
    Returns:
        None；异常穿透为协议错误或消息缺类型名即失败。
    """
    stub_retriever._error = RuntimeError("编码服务不可用")
    result = mcp_server.search_ontology("任意查询")
    assert "RuntimeError" in result["error"]
    assert "编码服务不可用" in result["error"]
    # 工具结果必须可 JSON 序列化（协议层直接编码）。
    json.dumps(result, ensure_ascii=False)


# ===========三、懒构造与门面信息==========
def test_tool_calls_build_retriever_once(monkeypatch) -> None:
    """验证多次调用只构造一次检索器且配置单例被透传（真实缓存路径）。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；重复构造或配置实例不一致即失败。
    """
    built: list = []

    class _CountingRetriever:
        """计数替身：记录构造入参，search 返回空列表。

        Input:
            config: 构造时收到的本体配置实例。
        Return:
            search 返回空列表（工具侧 count=0）。
        """

        def __init__(self, config):
            # built：按序记录构造时收到的配置实例。
            built.append(config)

        def search(self, query, **kwargs):
            return []

    #   1. 重置缓存保证隔离，并拦截真实构造（不装配 Milvus/PG 依赖）。
    monkeypatch.setattr(ontology_query_service, "_ontology_retriever", None)
    monkeypatch.setattr(
        ontology_query_service, "OntologyRetriever", _CountingRetriever
    )
    #   2. 首次调用走真实 _get_ontology_retriever 缓存路径。
    first = ontology_query_service._get_ontology_retriever()
    second = ontology_query_service._get_ontology_retriever()
    mcp_server.search_ontology("任意查询")
    assert len(built) == 1
    assert built[0] is ontology_query_service.ontology_config
    assert first is second


def test_import_does_not_construct_retriever() -> None:
    """验证 import mcp_server 不触发检索器构造（懒就绪契约）。

    Returns:
        None；导入期缓存已被填充即失败。
    """
    # _ontology_retriever 是共享服务模块级懒缓存，唯一写入方是
    # _get_ontology_retriever；MCP 模块不再持有缓存/构造器即证明委托共享服务，
    # 导入完成后缓存仍为 None 证明导入期未构造、未连接任何服务。
    assert not hasattr(mcp_server, "_ontology_retriever")
    assert ontology_query_service._ontology_retriever is None


def test_health_and_instructions_cover_search_ontology() -> None:
    """验证 health 回显 5 个工具名、instructions 提及单项目检索与默认项目。

    Args:
        无。
    Returns:
        None；工具清单缺失、全局说明未更新或缺默认项目/可选项目即失败。
    """
    result = mcp_server.health()
    assert result["tools"] == [
        "search_knowledge",
        "list_documents",
        "get_document_status",
        "health",
        "search_ontology",
    ]
    assert len(result["tools"]) == 5
    instructions = mcp_server.mcp.instructions
    assert "search_ontology" in instructions
    # 单项目检索语义：默认项目 ID 与可选项目列表动态拼入全局说明。
    config = mcp_server.ontology_config
    assert config.DEFAULT_PROJECT_ID in instructions
    for project_id in config.PROJECT_IDS:
        assert project_id in instructions
    # 已撤工具不再出现在工具清单与全局说明中（防复活回归）。
    for removed in ("list_ontology_elements", "get_ontology_element"):
        assert removed not in result["tools"]
        assert removed not in instructions


# ===========四、project_id 维度（多项目支持）==========
def test_search_ontology_project_id_passthrough_and_validation(stub_retriever) -> None:
    """验证 search_ontology 的 project_id 透传、非法校验与顶层字段。

    Args:
        stub_retriever: 替身检索器夹具。
    Returns:
        None；透传缺失、非法值穿透或顶层字段不符即失败。
    """
    config = mcp_server.ontology_config
    stub_retriever._records = [_ontology_record()]
    result = mcp_server.search_ontology("查询", project_id=config.PROJECT_ID)
    assert stub_retriever.search_calls[0]["project_id"] == config.PROJECT_ID
    assert result["model_id"] == config.PROJECT_ID
    # 非法项目：返回结构化 error 且不触发检索器。
    result = mcp_server.search_ontology("查询", project_id="not-configured")
    assert "error" in result
    assert "not-configured" in result["error"]
    assert config.PROJECT_ID in result["error"]  # 错误消息列出可选项目
    assert len(stub_retriever.search_calls) == 1  # 非法调用未透传
