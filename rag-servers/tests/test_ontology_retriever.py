"""验证本体检索编排：表达式拼接、类型收窄校验、分数口径与账本委托（不连真实服务）。

主要 Input：注入替身的 ``OntologyRetriever``（store/embedder/ledger
全替身）与 tmp_path 写出的最小 INI 配置（假值地址与项目 ID）。
主要 Output：过滤表达式拼接与转义、参数校验、未入库类型拒绝且不传
服务端分组字段、融合分数契约、阈值与 top_k 裁剪、集合初始化幂等、
list_elements 过滤与 get_element 透传的断言结果。

全部依赖为进程内替身：不连接真实 Milvus / 向量服务 / 本体平台；
配置与项目 ID 均为假值常量（真实值只进 config.ini，不出现在代码中）。
"""

import pytest

from ontology.config import OntologyConfig
from ontology.retriever import OntologyRetriever


# ===========一、测试常量==========
# MOCK_BASE_URL / MOCK_PROJECT_ID：测试用假值（非真实服务与真实项目）。
MOCK_BASE_URL = "https://ontology-mock.example.com/metadata"
MOCK_PROJECT_ID = "00000000-0000-0000-0000-000000000000"
# MOCK_PROJECT_ID_2：多项目用例的第二个项目 ID（假值）。
MOCK_PROJECT_ID_2 = "11111111-1111-1111-1111-111111111111"
# ALL_PROJECTS_IN：未指定 project_id 时期望的 model_id in 表达式（全部配置项目）。
ALL_PROJECTS_IN = f'["{MOCK_PROJECT_ID}", "{MOCK_PROJECT_ID_2}"]'
# SINGLE_PROJECT_IN：单项目配置未指定 project_id 时的 in 表达式。
SINGLE_PROJECT_IN = f'["{MOCK_PROJECT_ID}"]' 
# MOCK_DENSE / MOCK_SPARSE：编码替身返回的固定稠密与稀疏向量。
MOCK_DENSE = [0.1, 0.2]
MOCK_SPARSE = {7: 0.3}
# RECORD_FIELDS：search 返回记录的字段契约。
RECORD_FIELDS = {"element_id", "model_id", "element_type", "ref_code", "name", "enabled",
                 "parent_id", "score", "score_source", "content", "payload"}


# ===========二、替身与辅助==========
class FakeStore:
    """Milvus 存储替身：记录集合初始化与检索参数，返回预设命中。"""

    def __init__(self, hits=None) -> None:
        self.hits = hits or []  # 预设命中列表
        self.ensure_calls = 0  # ensure_collection 调用次数
        self.search_args = None  # 最近一次 search 的参数快照

    def ensure_collection(self):
        self.ensure_calls += 1
        return object()

    def search(self, dense_vec, sparse_vec, limit, expr=None, group_by_field=None):
        self.search_args = {
            "dense": dense_vec,
            "sparse": sparse_vec,
            "limit": limit,
            "expr": expr,
            "group_by_field": group_by_field,
        }
        return list(self.hits)


class FakeEmbedder:
    """编码替身：记录送编码文本并返回固定双向量。"""

    def __init__(self) -> None:
        self.texts = None  # 最近一次 encode 的输入文本列表

    def encode(self, texts):
        self.texts = list(texts)
        return [list(MOCK_DENSE)], [dict(MOCK_SPARSE)]


class FakeLedger:
    """账本替身：记录查询参数并返回预设行与预设单元素。"""

    def __init__(self, rows=None, element=None) -> None:
        self.rows = rows or []  # list_elements 预设行
        self.element = element  # get_element 预设返回（None 表示未命中）
        self.list_args = None  # (model_id, element_type, include_disabled)
        self.get_args = None  # (model_id, ref_code)

    def list_elements(self, project_id=None, element_type=None, include_disabled=False):
        self.list_args = (project_id, element_type, include_disabled)
        return list(self.rows)

    def get_element(self, project_id, ref_code):
        self.get_args = (project_id, ref_code)
        return self.element


def _write_ini(tmp_path, project_id=MOCK_PROJECT_ID, project_ids=None) -> str:
    """写出临时 INI 配置（假值必填项；入库元素类型写当前部署取值）。

    Args:
        tmp_path: pytest 提供的临时目录。
        project_id: ``project_id``（旧键，单项目）行取值（可含双引号测转义）。
        project_ids: ``project_ids``（新键，逗号分隔）行取值；非 None 时
            优先写新键并省略旧键。
    Returns:
        临时配置文件的绝对路径字符串。
    """
    text = "[logger]\nlog_file = logs/app.log\n"
    text += "[ontology]\n"
    # database_name：本体 Milvus database 名（必填项假值，符合 Milvus 命名约束）。
    text += "database_name = ontology_db_test\n"
    text += f"platform_base_url = {MOCK_BASE_URL}\n"
    if project_ids is not None:
        text += f"project_ids = {project_ids}\n"
    else:
        text += f"project_id = {project_id}\n"
    text += "indexed_element_types = rule,action,function\n"
    path = tmp_path / "config.ini"
    path.write_text(text, encoding="utf-8")
    return str(path)


def _hit(element_id, score, element_type="action", enabled=True) -> dict:
    """构造与 ``store.search`` 输出同构的命中（id/score/entity）。

    Args:
        element_id: 元素主键（同时是各字段取值的取样来源）。
        score: 混合检索融合分。
        element_type: 元素类型。
        enabled: 是否启用。
    Returns:
        ``{"id", "score", "entity"}`` 命中字典（parent_id 取自身 id）。
    """
    return {
        "id": element_id,
        "score": score,
        "entity": {
            "element_type": element_type,
            "ref_code": f"ref_{element_id}", "name": f"元素_{element_id}",
            "enabled": enabled, "model_id": MOCK_PROJECT_ID,
            "parent_id": element_id, "content": f"内容_{element_id}",
            "payload": {"ref": element_id}, "content_hash": f"hash_{element_id}",
        },
    }


def _retriever(tmp_path, store=None, embedder=None, ledger=None,
               project_id=MOCK_PROJECT_ID, project_ids=None) -> OntologyRetriever:
    """构造全替身注入的被测编排器。

    Args:
        tmp_path: pytest 临时目录（写配置用）。
        store/embedder/ledger: 各依赖替身；None 时用默认替身。
        project_id: 配置里的项目 ID（假值，可含双引号）。
        project_ids: 配置里的项目 ID 列表（多项目用例）；None 时单项目。
    Returns:
        ``OntologyRetriever`` 实例。
    """
    config = OntologyConfig(_write_ini(tmp_path, project_id=project_id, project_ids=project_ids))
    return OntologyRetriever(
        config,
        store=store or FakeStore(),
        embedder=embedder or FakeEmbedder(),
        ledger=ledger or FakeLedger(),
    )


# ===========三、过滤表达式==========
def test_expr_full_three_clauses(tmp_path) -> None:
    """验证项目隔离 + 类型 in 数组 + 启用状态三段以 and 拼接。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；表达式与期望字符串不一致即失败。
    """
    store = FakeStore()
    _retriever(tmp_path, store=store).search("查询", element_types=("action", "function"))
    # 单项目配置未指定 project_id：范围 = 全部配置项目（model_id in [...]）。
    assert store.search_args["expr"] == (
        f"model_id in {SINGLE_PROJECT_IN}"
        ' and element_type in ["action", "function"]'
        " and enabled == true"
    )


def test_expr_escapes_project_id_quotes(tmp_path) -> None:
    """验证项目 ID 含双引号时经 escape_expr 转义后嵌入表达式。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；引号未转义导致表达式畸形即失败。
    """
    store = FakeStore()
    _retriever(tmp_path, store=store, project_id='proj"ject').search("查询")
    # in 列表经 json_list 序列化：JSON 转义（反斜杠 + 双引号）与 Milvus 字面量一致。
    assert store.search_args["expr"] == 'model_id in ["proj\\"ject"] and enabled == true'


def test_expr_no_type_and_no_enabled_clause(tmp_path) -> None:
    """验证无类型过滤且 include_disabled=True 时只剩项目隔离子句。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；出现多余子句即失败。
    """
    store = FakeStore()
    _retriever(tmp_path, store=store).search("查询", include_disabled=True)
    assert store.search_args["expr"] == f"model_id in {SINGLE_PROJECT_IN}"


# ===========四、参数校验==========
def test_invalid_element_type_raises_named_value(tmp_path) -> None:
    """验证未入库元素类型抛 ValueError 且点名非法值，编码与检索不发生。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；漏报非法值或继续走检索即失败。
    """
    embedder = FakeEmbedder()
    store = FakeStore()
    with pytest.raises(ValueError, match="bad_type"):
        _retriever(tmp_path, store=store, embedder=embedder).search(
            "查询", element_types=["action", "bad_type"]
        )
    assert embedder.texts is None
    assert store.search_args is None


def test_unindexed_element_type_raises_listing_options(tmp_path) -> None:
    """验证七类全集内但未入库的类型（如实体）同样被拒绝且列出可选类型。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；未入库类型被放行或错误消息缺可选值即失败。
    """
    retriever = _retriever(tmp_path)
    for unindexed in ("entity", "property", "relation", "algorithm"):
        with pytest.raises(ValueError, match=unindexed):
            retriever.search("查询", element_types=[unindexed])
        with pytest.raises(ValueError, match=unindexed):
            retriever.list_elements(element_type=unindexed)
    # 错误消息列出已入库可选类型（rule/action/function）。
    with pytest.raises(ValueError) as excinfo:
        retriever.search("查询", element_types=["entity"])
    for legal_type in ("rule", "action", "function"):
        assert legal_type in str(excinfo.value)


def test_empty_query_raises(tmp_path) -> None:
    """验证空串与纯空白查询都抛 ValueError。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；空白查询未被拦截即失败。
    """
    retriever = _retriever(tmp_path)
    for blank in ("", "   "):
        with pytest.raises(ValueError, match="查询不可为空"):
            retriever.search(blank)


def test_invalid_top_k_raises(tmp_path) -> None:
    """验证 top_k 为 0、负数、非整数或布尔值时抛 ValueError。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；非法 top_k 被接受即失败。
    """
    retriever = _retriever(tmp_path)
    for bad_k in (0, -2, "3", True):
        with pytest.raises(ValueError, match="top_k"):
            retriever.search("查询", top_k=bad_k)


def test_threshold_out_of_range_raises(tmp_path) -> None:
    """验证 score_threshold 越出 0~1 时抛 ValueError。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；越界阈值被接受即失败。
    """
    retriever = _retriever(tmp_path)
    for bad_value in (1.5, -0.1):
        with pytest.raises(ValueError, match="score_threshold"):
            retriever.search("查询", score_threshold=bad_value)


# ===========五、召回与无分组检索==========
def test_recall_limit_is_top_k_times_ratio(tmp_path) -> None:
    """验证召回条数等于 top_k × RECALL_RATIO（默认放大倍数 3）。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；limit 未按放大倍数传入即失败。
    """
    store = FakeStore()
    _retriever(tmp_path, store=store).search("查询", top_k=2)
    assert store.search_args["limit"] == 6


def test_search_does_not_pass_group_by_field(tmp_path) -> None:
    """验证检索不再携带服务端分组字段（入库类型 parent_id 都是自身）。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；store.search 收到 group_by_field 即失败。
    """
    store = FakeStore()
    _retriever(tmp_path, store=store).search("查询")
    assert store.search_args["group_by_field"] is None


def test_hits_are_scored_without_client_side_dedupe(tmp_path) -> None:
    """验证命中不做客户端去重：重复命中原样进入打分构建。

    入库类型的 parent_id 都是自身、无分组语义；替身给出重复命中时
    客户端应原样保留（同一条命中重复出现也可能来自召回放大），任何
    一条都不应被丢弃。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；出现客户端去重（重复命中被丢弃）即失败。
    """
    hits = [
        _hit("fn_low", 0.5, element_type="function"),
        _hit("fn_high", 0.9, element_type="function"),
        _hit("act_c", 0.3),
    ]
    records = _retriever(tmp_path, store=FakeStore(hits)).search("查询", top_k=3)
    assert [record["element_id"] for record in records] == ["fn_high", "fn_low", "act_c"]


def test_encode_and_search_receive_query_and_vectors(tmp_path) -> None:
    """验证查询去空白后送编码，双向量原样传入存储层检索。

    Args:
        tmp_path: pytest 提供的临时目录。
    Returns:
        None；带空白查询未被清洗或向量变形即失败。
    """
    embedder = FakeEmbedder()
    store = FakeStore()
    _retriever(tmp_path, store=store, embedder=embedder).search("  库存风险评估  ")
    assert embedder.texts == ["库存风险评估"]
    assert store.search_args["dense"] == MOCK_DENSE
    assert store.search_args["sparse"] == MOCK_SPARSE


def test_ensure_collection_called_once_across_searches(tmp_path) -> None:
    """验证多次检索集合初始化只在进程内执行一次。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；重复初始化即失败。
    """
    store = FakeStore()
    retriever = _retriever(tmp_path, store=store)
    retriever.search("第一问")
    retriever.search("第二问")
    assert store.ensure_calls == 1


# ===========六、分数口径==========
def test_fusion_scores_normalized_and_ordered(tmp_path) -> None:
    """验证融合分归一化到 0~1、按融合分降序且标注 fusion_normalized。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；分数未归一化、顺序错误或来源标记异常即失败。
    """
    hits = [_hit("act_a", 0.4), _hit("act_b", 1.6), _hit("act_c", 0.8)]
    records = _retriever(tmp_path, store=FakeStore(hits)).search("查询", top_k=3)
    assert [record["element_id"] for record in records] == ["act_b", "act_c", "act_a"]
    assert [record["score"] for record in records] == [1.0, 0.5, 0.25]
    assert all(record["score_source"] == "fusion_normalized" for record in records)


def test_score_threshold_filters_each_record(tmp_path) -> None:
    """验证阈值过滤按归一化融合分进行，低分被丢弃且边界值保留。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；阈值过滤失效或边界取值错误即失败。
    """
    hits = [_hit("act_a", 0.4), _hit("act_b", 0.8), _hit("act_c", 0.2)]
    records = _retriever(tmp_path, store=FakeStore(hits)).search(
        "查询", top_k=3, score_threshold=0.5
    )
    assert [record["element_id"] for record in records] == ["act_b", "act_a"]
    assert [record["score"] for record in records] == [1.0, 0.5]


def test_top_k_truncates_records(tmp_path) -> None:
    """验证返回条数被 top_k 截断。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；超出 top_k 仍返回即失败。
    """
    hits = [_hit("act_a", 0.3), _hit("act_b", 0.2), _hit("act_c", 0.1)]
    records = _retriever(tmp_path, store=FakeStore(hits)).search("查询", top_k=2)
    assert len(records) == 2
    assert [record["element_id"] for record in records] == ["act_a", "act_b"]


def test_record_field_contract(tmp_path) -> None:
    """验证 records 字段契约与 payload 等字段取值透传。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；字段缺失、多余或取值不符即失败。
    """
    records = _retriever(
        tmp_path, store=FakeStore([_hit("act_a", 0.8)])
    ).search("查询")
    assert set(records[0].keys()) == RECORD_FIELDS
    assert records[0]["element_id"] == "act_a"
    assert records[0]["element_type"] == "action"
    assert records[0]["ref_code"] == "ref_act_a"
    assert records[0]["name"] == "元素_act_a"
    assert records[0]["enabled"] is True
    assert records[0]["parent_id"] == "act_a"
    assert records[0]["content"] == "内容_act_a"
    assert records[0]["payload"] == {"ref": "act_a"}


# ===========七、精确列举==========
def test_list_elements_validates_type(tmp_path) -> None:
    """验证 list_elements 对非法元素类型抛 ValueError。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；非法类型未被拦截即失败。
    """
    with pytest.raises(ValueError, match="bad_type"):
        _retriever(tmp_path).list_elements(element_type="bad_type")


def test_list_elements_passes_args_and_trims_fields(tmp_path) -> None:
    """验证账本入参携带项目 ID 与过滤开关，返回裁剪为精简字段。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；入参不符或字段未裁剪即失败。
    """
    # expected：精简字段期望值（model_id 标注来源项目）；账本行额外带冗余字段。
    expected = {"id": "a1", "model_id": MOCK_PROJECT_ID, "element_type": "action",
                "ref_code": "ACT_A", "name": "动作A", "enabled": True, "parent_id": "a1"}
    store = FakeStore()
    ledger = FakeLedger(rows=[dict(expected, content="多余字段", payload={"x": 1})])
    items = _retriever(tmp_path, store=store, ledger=ledger).list_elements(
        element_type="action", include_disabled=True
    )
    assert ledger.list_args == (None, "action", True)  # 未指定项目 = 全部配置项目
    assert store.ensure_calls == 1
    assert items == [expected]


def test_list_elements_keyword_case_insensitive(tmp_path) -> None:
    """验证关键字按「名称或引用码包含」匹配且不区分大小写、忽略首尾空白。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；大小写敏感或匹配范围错误即失败。
    """
    rows = [
        {"id": "1", "element_type": "action", "ref_code": "ACT_NOTIFY", "name": "Stock 风险通知"},
        {"id": "2", "element_type": "algorithm", "ref_code": "ALGO_REPLENISH", "name": "补货算法"},
        {"id": "3", "element_type": "function", "ref_code": "FUNC_STOCK_RISK", "name": "评估函数"},
    ]
    retriever = _retriever(tmp_path, ledger=FakeLedger(rows=rows))
    assert [item["id"] for item in retriever.list_elements(keyword="stock")] == ["1", "3"]
    assert [item["id"] for item in retriever.list_elements(keyword="  STOCK  ")] == ["1", "3"]
    assert [item["id"] for item in retriever.list_elements(keyword="replenish")] == ["2"]
    # 空白关键字视为不过滤。
    assert len(retriever.list_elements(keyword="   ")) == 3


def test_list_elements_limit(tmp_path) -> None:
    """验证 limit 正数截断、非正整数抛错。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；截断失效或非法 limit 被接受即失败。
    """
    rows = [{"id": str(i), "element_type": "action", "ref_code": f"A{i}", "name": f"动作{i}"}
            for i in range(3)]
    retriever = _retriever(tmp_path, ledger=FakeLedger(rows=rows))
    assert [item["id"] for item in retriever.list_elements(limit=2)] == ["0", "1"]
    for bad_limit in (0, -1, "2", True):
        with pytest.raises(ValueError, match="limit"):
            retriever.list_elements(limit=bad_limit)


# ===========八、单元素查询==========
def test_get_element_passthrough(tmp_path) -> None:
    """验证命中时账本行原样透传且入参携带项目 ID 与去空白引用码。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；字段被裁剪或入参不符即失败。
    """
    element = {"id": "proj:function:FUNC_X", "element_type": "function",
               "ref_code": "FUNC_X", "name": "函数X", "enabled": True,
               "parent_id": "proj:function:FUNC_X", "payload": {"inputs": []}}
    store = FakeStore()
    ledger = FakeLedger(element=element)
    result = _retriever(tmp_path, store=store, ledger=ledger).get_element("  FUNC_X  ")
    assert ledger.get_args == (None, "FUNC_X")  # 未指定项目 = 跨项目查询
    assert store.ensure_calls == 1
    assert result == element  # 原样透传，不裁剪字段


def test_get_element_missing_returns_none(tmp_path) -> None:
    """验证未命中时返回 None。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；未命中返回非 None 即失败。
    """
    assert _retriever(tmp_path, ledger=FakeLedger()).get_element("NO_SUCH") is None


def test_get_element_blank_ref_code_raises(tmp_path) -> None:
    """验证空串与纯空白引用码抛 ValueError。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；空白引用码未被拦截即失败。
    """
    retriever = _retriever(tmp_path)
    for blank in ("", "   "):
        with pytest.raises(ValueError, match="ref_code"):
            retriever.get_element(blank)


# ===========九、多项目检索==========
def test_search_multi_project_default_expr_covers_all(tmp_path) -> None:
    """验证多项目配置未指定 project_id 时检索范围为全部配置项目。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；in 列表缺项目或顺序不符即失败。
    """
    store = FakeStore()
    ledger = FakeLedger()
    _retriever(
        tmp_path,
        store=store,
        ledger=ledger,
        project_ids=f"{MOCK_PROJECT_ID},{MOCK_PROJECT_ID_2}",
    ).search("查询")
    assert store.search_args["expr"] == f"model_id in {ALL_PROJECTS_IN} and enabled == true"


def test_search_with_project_id_limits_expr(tmp_path) -> None:
    """验证指定合法 project_id 时过滤表达式限定单项目。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；表达式仍为 in 列表或缺转义即失败。
    """
    store = FakeStore()
    _retriever(
        tmp_path,
        store=store,
        project_ids=f"{MOCK_PROJECT_ID},{MOCK_PROJECT_ID_2}",
    ).search("查询", project_id=MOCK_PROJECT_ID_2)
    assert store.search_args["expr"] == (
        f'model_id == "{MOCK_PROJECT_ID_2}" and enabled == true'
    )


def test_search_with_invalid_project_id_raises(tmp_path) -> None:
    """验证 project_id 不在配置列表时抛 ValueError 并列出可选项目。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；非法值穿透到编码或检索即失败。
    """
    embedder = FakeEmbedder()
    store = FakeStore()
    with pytest.raises(ValueError, match="project_id"):
        _retriever(
            tmp_path,
            store=store,
            embedder=embedder,
            project_ids=f"{MOCK_PROJECT_ID},{MOCK_PROJECT_ID_2}",
        ).search("查询", project_id="not-configured")
    assert embedder.texts is None  # 校验先于编码
    assert store.search_args is None  # 校验先于检索


def test_list_and_get_with_project_id_passthrough(tmp_path) -> None:
    """验证 list_elements 与 get_element 的 project_id 校验与透传。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；非法值未拦截或合法值透传不符即失败。
    """
    ledger = FakeLedger(rows=[], element={"id": "x"})
    retriever = _retriever(
        tmp_path, ledger=ledger, project_ids=f"{MOCK_PROJECT_ID},{MOCK_PROJECT_ID_2}"
    )
    retriever.list_elements(project_id=MOCK_PROJECT_ID_2)
    assert ledger.list_args == (MOCK_PROJECT_ID_2, None, False)
    retriever.get_element("REF_A", project_id=MOCK_PROJECT_ID)
    assert ledger.get_args == (MOCK_PROJECT_ID, "REF_A")
    # 非法项目：list 与 get 都在触达账本前报错。
    with pytest.raises(ValueError, match="project_id"):
        retriever.list_elements(project_id="not-configured")
    with pytest.raises(ValueError, match="project_id"):
        retriever.get_element("REF_A", project_id="not-configured")


def test_search_records_carry_model_id_from_hits(tmp_path) -> None:
    """验证多项目命中的 records 携带来源项目 model_id。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；model_id 缺失或取值错误即失败。
    """
    # hits：两条命中（第一条来源主项目，第二条改写来源为第二项目）。
    hits = [_hit("act_a", 0.8), _hit("act_b", 0.6)]
    hits[1]["entity"]["model_id"] = MOCK_PROJECT_ID_2
    records = _retriever(
        tmp_path,
        store=FakeStore(hits),
        project_ids=f"{MOCK_PROJECT_ID},{MOCK_PROJECT_ID_2}",
    ).search("查询", top_k=2)
    assert [record["model_id"] for record in records] == [MOCK_PROJECT_ID, MOCK_PROJECT_ID_2]
    assert records[0]["element_id"] == "act_a"
    assert records[1]["ref_code"] == "ref_act_b"
