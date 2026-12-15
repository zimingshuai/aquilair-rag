"""验证 MCP 门面本体工具：参数透传与钳制、结构化错误与懒构造。

主要 Input：直接调用已注册的本体工具函数（``@mcp.tool`` 装饰器原样
返回函数，注册只影响协议层）。
主要 Output：工具返回字典或结构化 error 的断言结果。

隔离策略：``_get_ontology_retriever`` 替换为注入替身检索器（记录调用
参数），懒构造路径替换 ``OntologyRetriever`` 为计数桩——单元测试不
触碰真实 Milvus/PostgreSQL/本体平台；替身数据全部为假值，不含真实
平台地址、项目 ID 或密钥。
"""

import json

import pytest

import mcp_server


# ===========一、替身与样例==========
class _StubRetriever:
    """替身检索器：记录三方法的调用参数，按预设返回或抛异常。

    Input:
        records: search 的预设返回列表（None 表示返回空列表）。
        elements: list_elements 的预设返回列表（None 表示空列表）。
        element: get_element 的预设返回（None 表示未命中）。
        error: 非空时 search 抛出的异常（模拟检索器内部失败）。
    Return:
        与 ``OntologyRetriever`` 公开方法签名一致的替身行为。
    """

    def __init__(self, records=None, elements=None, element=None, error=None):
        # search_calls/list_calls/get_calls：各方法的调用参数快照（按序追加），
        # 用于断言工具实现向检索器透传的参数。
        self.search_calls: list[dict] = []
        self.list_calls: list[dict] = []
        self.get_calls: list[tuple] = []
        self._records = records  # search 的预设返回
        self._elements = elements  # list_elements 的预设返回
        self._element = element  # get_element 的预设返回（None = 未命中）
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
            project_id: 项目过滤（None = 全部配置项目）。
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

    def list_elements(
        self,
        element_type=None,
        include_disabled=False,
        keyword=None,
        limit=None,
        project_id=None,
    ):
        """记录调用参数并返回预设列举结果。

        Args:
            element_type: 元素类型过滤。
            include_disabled: 是否包含停用元素。
            keyword: 名称/引用码关键字。
            limit: 返回条数上限。
            project_id: 项目过滤（None = 全部配置项目）。
        Returns:
            预设 elements 列表（浅拷贝）。
        """
        self.list_calls.append(
            {
                "element_type": element_type,
                "include_disabled": include_disabled,
                "keyword": keyword,
                "limit": limit,
                "project_id": project_id,
            }
        )
        return list(self._elements) if self._elements is not None else []

    def get_element(self, ref_code, project_id=None):
        """记录引用码与项目过滤并返回预设元素行。

        Args:
            ref_code: 平台稳定引用标识。
            project_id: 项目过滤（None = 跨项目查询）。
        Returns:
            预设元素行字典或 None。
        """
        self.get_calls.append((ref_code, project_id))
        return self._element


@pytest.fixture()
def stub_retriever(monkeypatch) -> _StubRetriever:
    """注入替身检索器（替换 ``_get_ontology_retriever``，不连真实服务）。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        替身检索器实例（可按用例预设返回值与异常）。
    """
    stub = _StubRetriever()
    monkeypatch.setattr(mcp_server, "_get_ontology_retriever", lambda: stub)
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
        "content": "示例出库动作：扫描容器条码后生成出库单",
        "payload": {"params": ["container_code"]},
    }


def _ontology_element() -> dict:
    """构造一条账本元素行样例（假值，模拟 get_element 命中）。

    Returns:
        账本行字典（含可读全文与结构化载荷）。
    """
    return {
        "id": "model-x:function:fake-1",
        "element_type": "function",
        "ref_code": "fn.fake_price",
        "name": "示例价格函数",
        "enabled": True,
        "parent_id": "model-x:function:fake-1",
        "content": "示例价格函数：按重量与温区计算运费",
        "search_text": "价格函数 运费 重量 温区",
        "payload": {"signature": "price(weight, zone)"},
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
    assert result["model_id"] == mcp_server.ontology_config.PROJECT_ID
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
    mcp_server.search_ontology("实体属性结构")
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
    assert captured["top_k"] == mcp_server.MAX_TOP_K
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


def test_search_ontology_invalid_element_type_returns_error(stub_retriever) -> None:
    """验证非法 element_type 返回 error 且列出合法取值、不调用检索器。

    Args:
        stub_retriever: 替身检索器夹具。
    Returns:
        None；错误消息缺合法取值或穿透检索即失败。
    """
    result = mcp_server.search_ontology("查询", element_type="nonsense")
    assert "error" in result
    for legal_type in mcp_server.ELEMENT_TYPES:
        assert legal_type in result["error"]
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


# ===========三、list_ontology_elements 契约==========
def test_list_ontology_elements_passes_params_and_structure(stub_retriever) -> None:
    """验证列举参数透传与返回结构。

    Args:
        stub_retriever: 替身检索器夹具。
    Returns:
        None；参数未透传或结构缺失即失败。
    """
    rows = [{"id": "r1", "element_type": "function", "ref_code": "fn.a", "name": "函数A"}]
    stub_retriever._elements = rows
    result = mcp_server.list_ontology_elements(
        element_type="function", keyword="函数", include_disabled=True, limit=10
    )
    captured = stub_retriever.list_calls[0]
    assert captured["element_type"] == "function"
    assert captured["keyword"] == "函数"
    assert captured["include_disabled"] is True
    assert captured["limit"] == 10
    assert result["model_id"] == mcp_server.ontology_config.PROJECT_ID
    assert result["count"] == 1
    assert result["elements"] == rows
    json.dumps(result, ensure_ascii=False)


def test_list_ontology_elements_clamps_limit(stub_retriever) -> None:
    """验证 limit 越界时钳制到 1~MAX_ONTOLOGY_LIST_LIMIT。

    Args:
        stub_retriever: 替身检索器夹具。
    Returns:
        None；越界值透传到检索器即失败。
    """
    mcp_server.list_ontology_elements(limit=500)
    assert stub_retriever.list_calls[0]["limit"] == mcp_server.MAX_ONTOLOGY_LIST_LIMIT
    mcp_server.list_ontology_elements(limit=0)
    assert stub_retriever.list_calls[1]["limit"] == 1


def test_list_ontology_elements_empty_result_hint(stub_retriever) -> None:
    """验证空结果带同步提示、非空结果不带 hint 字段。

    Args:
        stub_retriever: 替身检索器夹具。
    Returns:
        None；hint 逻辑缺失或误加即失败。
    """
    empty = mcp_server.list_ontology_elements()
    assert empty["count"] == 0
    assert empty["elements"] == []
    assert empty["hint"] == "未找到匹配元素；若本体元数据尚未同步，请先通过管理接口触发同步"

    stub_retriever._elements = [{"id": "r1"}]
    non_empty = mcp_server.list_ontology_elements()
    assert non_empty["count"] == 1
    assert "hint" not in non_empty


def test_list_ontology_elements_invalid_type_returns_error(stub_retriever) -> None:
    """验证非法 element_type 返回 error 且不触发列举。

    Args:
        stub_retriever: 替身检索器夹具。
    Returns:
        None；非法类型穿透到账本查询即失败。
    """
    result = mcp_server.list_ontology_elements(element_type="nonsense")
    assert "error" in result
    for legal_type in mcp_server.ELEMENT_TYPES:
        assert legal_type in result["error"]
    assert not stub_retriever.list_calls


# ===========四、get_ontology_element 契约==========
def test_get_ontology_element_found_and_missing(stub_retriever) -> None:
    """验证命中原样透传账本行、未命中返回结构化 error。

    Args:
        stub_retriever: 替身检索器夹具。
    Returns:
        None；字段被裁剪或未命中语义丢失即失败。
    """
    row = _ontology_element()
    stub_retriever._element = row
    found = mcp_server.get_ontology_element("  fn.fake_price  ")
    assert found == row
    # 去空白后的引用码透传给检索器（未指定项目 = None 跨项目查询）。
    assert stub_retriever.get_calls == [("fn.fake_price", None)]

    stub_retriever._element = None
    missing = mcp_server.get_ontology_element("fn.nope")
    assert missing == {"error": "元素不存在: fn.nope"}


def test_get_ontology_element_empty_ref_code_returns_error(stub_retriever) -> None:
    """验证空引用码返回 error 且不调用检索器。

    Args:
        stub_retriever: 替身检索器夹具。
    Returns:
        None；空引用码穿透到账本查询即失败。
    """
    result = mcp_server.get_ontology_element("   ")
    assert result == {"error": "ref_code 不能为空"}
    assert not stub_retriever.get_calls


# ===========五、懒构造与门面信息==========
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
    monkeypatch.setattr(mcp_server, "_ontology_retriever", None)
    monkeypatch.setattr(mcp_server, "OntologyRetriever", _CountingRetriever)
    #   2. 首次调用走真实 _get_ontology_retriever 缓存路径。
    first = mcp_server._get_ontology_retriever()
    second = mcp_server._get_ontology_retriever()
    mcp_server.search_ontology("任意查询")
    assert len(built) == 1
    assert built[0] is mcp_server.ontology_config
    assert first is second


def test_import_does_not_construct_retriever() -> None:
    """验证 import mcp_server 不触发检索器构造（懒就绪契约）。

    Returns:
        None；导入期缓存已被填充即失败。
    """
    # _ontology_retriever 是模块级懒缓存，唯一写入方是 _get_ontology_retriever；
    # 导入完成后仍为 None 即证明导入期未构造、未连接任何服务。
    assert mcp_server._ontology_retriever is None


def test_health_and_instructions_cover_ontology_tools() -> None:
    """验证 health 回显 7 个工具名、instructions 提及三个本体工具。

    Returns:
        None；工具清单缺失或全局说明未更新即失败。
    """
    result = mcp_server.health()
    assert result["tools"] == [
        "search_knowledge",
        "list_documents",
        "get_document_status",
        "health",
        "search_ontology",
        "list_ontology_elements",
        "get_ontology_element",
    ]
    assert len(result["tools"]) == 7
    for tool_name in ("search_ontology", "list_ontology_elements", "get_ontology_element"):
        assert tool_name in mcp_server.mcp.instructions


# ===========六、project_id 维度（多项目支持）==========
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


def test_list_ontology_elements_project_id_passthrough_and_validation(stub_retriever) -> None:
    """验证 list_ontology_elements 的 project_id 透传、非法校验与顶层字段。

    Args:
        stub_retriever: 替身检索器夹具。
    Returns:
        None；透传缺失、非法值穿透或顶层字段不符即失败。
    """
    config = mcp_server.ontology_config
    stub_retriever._elements = [{"id": "r1", "model_id": config.PROJECT_ID}]
    result = mcp_server.list_ontology_elements(project_id=config.PROJECT_ID, limit=5)
    assert stub_retriever.list_calls[0]["project_id"] == config.PROJECT_ID
    assert result["model_id"] == config.PROJECT_ID
    result = mcp_server.list_ontology_elements(project_id="not-configured")
    assert "error" in result
    assert not stub_retriever.list_calls[1:]  # 非法调用未透传


def test_get_ontology_element_project_id_passthrough_and_validation(stub_retriever) -> None:
    """验证 get_ontology_element 的 project_id 透传、非法校验与歧义转 error。

    Args:
        stub_retriever: 替身检索器夹具。
    Returns:
        None；透传缺失、非法值穿透或歧义未转 error 即失败。
    """
    config = mcp_server.ontology_config
    stub_retriever._element = _ontology_element()
    found = mcp_server.get_ontology_element("fn.fake_price", project_id=config.PROJECT_ID)
    assert stub_retriever.get_calls == [("fn.fake_price", config.PROJECT_ID)]
    assert found == _ontology_element()
    # 非法项目：返回结构化 error 且不触发检索器。
    result = mcp_server.get_ontology_element("fn.fake_price", project_id="not-configured")
    assert "error" in result
    assert len(stub_retriever.get_calls) == 1
    # 检索器对跨项目歧义抛 ValueError：工具层转为结构化 error。
    stub_retriever._error = ValueError(
        "引用码 'fn.fake_price' 在多个项目存在，请指定 project_id 后查询"
    )

    def _raise(ref_code, project_id=None):
        """替身 get_element：抛出歧义 ValueError 模拟账本行为。"""
        stub_retriever.get_calls.append((ref_code, project_id))
        raise stub_retriever._error

    stub_retriever.get_element = _raise
    result = mcp_server.get_ontology_element("fn.fake_price")
    assert "error" in result
    assert "多个项目" in result["error"]
