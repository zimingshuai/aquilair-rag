"""验证本体同步编排的正常路径：调用序列、分批编码、按类型过滤、变更跳过与快照哈希（不连真实服务）。

主要 Input：一体化替身栈注入的 OntologyIndexer（见 ontology_indexer_fakes）
与 tmp_path 写出的最小 INI 配置（假值地址与项目 ID），模型数据来自
``ontology_fixtures.sample_model``。
主要 Output：正常同步调用序列与参数、分批编码拼接、只入库
rule/action/function 的类型过滤、变更检测跳过分支、快照哈希剔除
position 的断言结果。

全部依赖为进程内替身：不连接真实 Milvus / 向量服务 / 本体平台；
配置与项目 ID 均为假值常量（真实值只进 config.ini，不出现在代码中）。
"""

import copy
from datetime import datetime

import pytest

from ingestion.ontology.elements import build_elements
from ingestion.ontology.indexer import compute_snapshot_hash
from vector_store.ontology_ledger import ONTOLOGY_STATUS_INGESTED
from ingestion.ontology.model import INDEXABLE_ELEMENT_TYPES, ModelIndex
from ingestion.ontology.validate import validate_model
from ontology_fixtures import make_entity, make_model, make_relation, sample_model
from ontology_indexer_fakes import (
    EXPECTED_INGEST_SEQUENCE,
    MOCK_BASE_URL,
    MOCK_PROJECT_ID,
    FakeStack,
    _assert_marked_failed,
    _element,
    _make,
    _warned_model,
)


# ===========一、正常同步==========
def test_sync_full_sequence_and_contracts(tmp_path) -> None:
    """验证正常同步的调用序列、Milvus 行契约、账本模型行与统计字典。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；序列、参数或字段取值与规格不符即失败。
    """
    data = sample_model()  # 修订号 1 的正向样例
    call_log: list = []
    elements = [
        _element("act_a"),
        _element("act_b"),
        _element("fn", element_type="function"),
    ]
    stack = FakeStack(call_log=call_log, data=data, elements=elements)
    _, indexer = _make(tmp_path, stack)
    result = indexer.sync()
    #   1. 调用序列：fetch → get_model → builder → ensure → 编码两批 → 写入 → 清旧 → 记账。
    assert call_log == EXPECTED_INGEST_SEQUENCE
    #   2. 单元化入参：模型索引携带拉取的原始数据与项目 ID，类型集合为配置值。
    assert stack.received_model.data is data
    assert stack.received_model.model_id == MOCK_PROJECT_ID
    assert stack.received_indexed_types == INDEXABLE_ELEMENT_TYPES
    #   3. 分批编码：批大小 2，第二批 1 条。
    assert stack.batches == [
        [elements[0]["search_text"], elements[1]["search_text"]],
        [elements[2]["search_text"]],
    ]
    #   4. Milvus 行：元素字段 + 双向量 + 整数时间戳，行序与元素一致。
    assert stack.ensured_project_ids == [MOCK_PROJECT_ID]  # 集合按项目独立准备
    assert stack.deleted_ids == [MOCK_PROJECT_ID]
    assert stack.upserted_project_ids == [MOCK_PROJECT_ID]
    assert len(stack.upserted_rows) == 3
    for index, (row, element) in enumerate(zip(stack.upserted_rows, elements)):
        for key, value in element.items():
            assert row[key] == value
        assert row["dense_vector"] == [float(index % 2), 0.1]  # 替身向量按批内序号
        assert row["sparse_vector"] == {5: 0.5}
        assert isinstance(row["timestamp"], int)
    #   5. 账本模型行：封闭键集逐字段比较（name 为空串、不携带 snapshot）。
    assert len(stack.replaced) == 1
    model_row = stack.replaced[0]
    assert model_row == {
        "id": MOCK_PROJECT_ID,
        "name": "",
        "platform_url": MOCK_BASE_URL,
        "revision": 1,
        "element_count": 3,
        "content_hash": compute_snapshot_hash(data),
    }
    #   6. 汇总结构：封闭键集比较；项目统计在 projects/results 中，synced_at 单独验证。
    assert result["model_id"] == MOCK_PROJECT_ID
    assert result["skipped"] is False
    assert result["failures"] == {}
    assert list(result["projects"]) == [MOCK_PROJECT_ID]
    assert result["results"] == [result["projects"][MOCK_PROJECT_ID]]
    per_project = result["results"][0]
    synced_at = per_project.pop("synced_at")
    assert per_project == {
        "model_id": MOCK_PROJECT_ID,
        "revision": 1,
        "skipped": False,
        "element_count": 3,
        "counts_by_type": {"action": 2, "function": 1},
        "warnings": [],
    }
    assert datetime.fromisoformat(synced_at)


def test_sync_batches_cover_all_search_texts(tmp_path) -> None:
    """验证元素数不是批大小整数倍时各批文本拼接等于全部检索文本。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；批切分或拼接缺失即失败。
    """
    elements = [_element(f"e{i}") for i in range(5)]  # 5 个元素、批大小 2 → 2+2+1
    stack, indexer = _make(tmp_path, FakeStack(elements=elements))
    indexer.sync()
    assert [len(batch) for batch in stack.batches] == [2, 2, 1]
    all_texts = [element["search_text"] for element in elements]
    assert [text for batch in stack.batches for text in batch] == all_texts


def test_sync_returns_validation_warnings(tmp_path) -> None:
    """验证校验警告透传到统计且不影响入库。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；警告丢失或入库被阻断即失败。
    """
    data = _warned_model()
    stack, indexer = _make(tmp_path, FakeStack(data=data))
    result = indexer.sync()
    expected = validate_model(ModelIndex(data, MOCK_PROJECT_ID)).warnings
    assert expected  # 前置：夹具确实带警告
    assert result["projects"][MOCK_PROJECT_ID]["warnings"] == expected
    assert result["skipped"] is False
    assert len(stack.replaced) == 1


# ===========二、入库类型驱动单元化==========
def test_sync_keeps_only_indexed_types(tmp_path) -> None:
    """验证同步只单元化并入库 rule/action/function：写入行、账本计数与编码一致。

    单元化器按传入的入库类型只构建三类元素：Milvus 行、编码批次与统计
    字典都只反映选中类型（实体 / 属性 / 关系 / 算法不生成单元）。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；未入库类型混进写入行、编码或统计口径不符即失败。
    """
    data = sample_model()  # 七类元素齐备的正向样例
    # all_elements：按入库类型构建的真实单元化产物（2 规则 + 2 动作 + 1 函数 = 5 个单元）。
    all_elements = build_elements(ModelIndex(data, MOCK_PROJECT_ID), INDEXABLE_ELEMENT_TYPES)
    assert len(all_elements) == 5  # 前置：只含入库三类
    stack, indexer = _make(tmp_path, FakeStack(data=data, elements=all_elements))
    result = indexer.sync()
    assert stack.received_indexed_types == INDEXABLE_ELEMENT_TYPES
    #   1. Milvus 行：只含入库类型（id 形如 <项目>:<类型>:<引用码>）。
    inserted_types = {row["element_type"] for row in stack.upserted_rows}
    assert inserted_types == {"rule", "action", "function"}
    assert len(stack.upserted_rows) == 5
    #   2. 编码批次：全部元素的检索文本（5 条、批大小 2 → 2+2+1）。
    encoded = [text for batch in stack.batches for text in batch]
    expected = [e["search_text"] for e in all_elements]
    assert encoded == expected
    #   3. 账本行：element_count 计入库元素。
    assert stack.replaced[0]["element_count"] == 5
    #   4. 统计字典：分类型计数与实际入库集合一致。
    per_project = result["projects"][MOCK_PROJECT_ID]
    assert per_project["element_count"] == 5
    assert per_project["counts_by_type"] == {"rule": 2, "action": 2, "function": 1}


def test_sync_injected_indexed_types_override_config(tmp_path) -> None:
    """验证注入的 indexed_element_types 覆盖配置值并传入单元化器（定向同步用）。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；覆盖未生效、未传入单元化器或统计不符即失败。
    """
    data = sample_model()
    rule_elements = build_elements(ModelIndex(data, MOCK_PROJECT_ID), ("rule",))
    stack, indexer = _make(
        tmp_path,
        FakeStack(data=data, elements=rule_elements),
        indexed_element_types=("rule",),
    )
    result = indexer.sync()
    assert stack.received_indexed_types == ("rule",)
    assert {row["element_type"] for row in stack.upserted_rows} == {"rule"}
    assert stack.replaced[0]["element_count"] == 2
    assert result["projects"][MOCK_PROJECT_ID]["counts_by_type"] == {"rule": 2}


def test_sync_unknown_element_type_rejected(tmp_path) -> None:
    """验证元素契约校验拒绝七类全集之外的异常类型：mark_failed 后原样抛出。

    单元化产物出现未知类型属单元化缺陷，不允许静默吞掉。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；异常类型被吞、误标或下游继续写库即失败。
    """
    stack = FakeStack(elements=[_element("a", element_type="widget")])
    _, indexer = _make(tmp_path, stack)
    with pytest.raises(ValueError, match="widget"):
        indexer.sync()
    # 失败先标记再抛出；下游（编码/写库/记账）停摆。
    _assert_marked_failed(stack)
    assert stack.batches == []
    assert stack.upserted_rows is None
    assert stack.replaced == []


# ===========三、变更跳过==========
def test_sync_skips_when_unchanged_and_ingested(tmp_path) -> None:
    """验证哈希一致且账本已入库时跳过：不单元化、不编码、不写库。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；跳过统计或调用序列不符即失败。
    """
    data = sample_model()
    call_log: list = []
    unchanged_row = {
        "id": MOCK_PROJECT_ID,
        "status": ONTOLOGY_STATUS_INGESTED,
        "content_hash": compute_snapshot_hash(data),
        "revision": 7,
        "element_count": 0,
    }
    stack = FakeStack(call_log=call_log, model_row=unchanged_row)
    _, indexer = _make(tmp_path, stack)
    result = indexer.sync()
    assert call_log == ["fetch", "get_model", "count"]  # 封闭序列：下游全部未触碰
    assert result["skipped"] is True  # 全部项目跳过时汇总 skipped 为 True
    assert result["failures"] == {}
    assert result["projects"][MOCK_PROJECT_ID] == {
        "model_id": MOCK_PROJECT_ID,
        "revision": 7,
        "skipped": True,
        "element_count": 0,
        "counts_by_type": {},
        "warnings": [],
        "synced_at": None,
    }
    assert stack.received_model is None
    assert stack.batches == []
    assert stack.get_model_args == (MOCK_PROJECT_ID,)


def test_sync_force_bypasses_unchanged_skip(tmp_path) -> None:
    """验证 force=True 时哈希一致也不跳过，走完整重建链路。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；强制重建未执行即失败。
    """
    data = sample_model()
    unchanged_row = {
        "id": MOCK_PROJECT_ID,
        "status": ONTOLOGY_STATUS_INGESTED,
        "content_hash": compute_snapshot_hash(data),
        "revision": 7,
    }
    stack, indexer = _make(tmp_path, FakeStack(model_row=unchanged_row))
    result = indexer.sync(force=True)
    assert result["skipped"] is False
    assert result["projects"][MOCK_PROJECT_ID]["revision"] == 1  # 强制重建取本次模型修订号
    assert stack.received_model is not None
    assert len(stack.batches) == 1
    assert len(stack.replaced) == 1


def test_sync_skip_requires_ingested_status_and_known_row(tmp_path) -> None:
    """验证哈希一致但状态非入库、或账本无记录时都不跳过。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；失败态或无记录被误跳过即失败。
    """
    data = sample_model()
    same_hash = compute_snapshot_hash(data)
    failed_row = {
        "id": MOCK_PROJECT_ID,
        "status": "failed",
        "content_hash": same_hash,
        "revision": 7,
    }
    stack, indexer = _make(tmp_path, FakeStack(model_row=failed_row))
    result = indexer.sync()
    assert result["skipped"] is False
    assert len(stack.replaced) == 1
    stack, indexer = _make(tmp_path, FakeStack(model_row=None))
    result = indexer.sync()
    assert result["skipped"] is False
    assert stack.get_model_args == (MOCK_PROJECT_ID,)


# ===========四、快照哈希==========
def test_snapshot_hash_rules() -> None:
    """验证 position 剔除（顶层与嵌套）、内容差异与入参不可变。

    Args:
        无。
    Returns:
        None；画布坐标影响哈希、内容变化未反映或入参被改动即失败。
    """
    plain = sample_model()
    top_moved = copy.deepcopy(plain)
    top_moved["entities"][0]["position"] = {"x": 100, "y": 200}
    nested_moved = copy.deepcopy(plain)
    nested_moved["entities"][0]["attrs"][0]["position"] = {"x": 1}
    renamed = copy.deepcopy(plain)
    renamed["entities"][0]["name"] = "改名商品"
    assert compute_snapshot_hash(plain) == compute_snapshot_hash(top_moved)
    assert compute_snapshot_hash(plain) == compute_snapshot_hash(nested_moved)
    assert compute_snapshot_hash(plain) != compute_snapshot_hash(renamed)
    before = copy.deepcopy(plain)
    compute_snapshot_hash(plain)
    assert plain == before


# ===========五、多项目同步==========
# PROJECT_B：多项目用例的第二个本体项目 ID（全一 UUID 假值）。
PROJECT_B = "11111111-1111-1111-1111-111111111111"
# MULTI_PROJECT_IDS：多项目 INI 配置行（逗号分隔，主项目在前）。
MULTI_PROJECT_IDS = f"{MOCK_PROJECT_ID},{PROJECT_B}"


def _expected_one_cycle() -> list:
    """单项目完整入库链路的调用序列（单批编码；多项目 = 每项目各一轮）。"""
    # EXPECTED_INGEST_SEQUENCE 为两批编码（默认样例 3 元素、批大小 2）；
    # 单批场景去掉一个 encode。
    sequence = list(EXPECTED_INGEST_SEQUENCE)
    sequence.remove("encode")
    return sequence


def test_sync_multi_project_full_cycle(tmp_path) -> None:
    """验证两个项目各自走完整链路：拉取按项目、元素与账本行归属正确。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；任一项目的写入键、账本行或汇总结构不符即失败。
    """
    data = sample_model()
    elements_a = [_element("act_a", model_id=MOCK_PROJECT_ID)]
    elements_b = [_element("act_b", model_id=PROJECT_B), _element("fn_b", element_type="function", model_id=PROJECT_B)]
    stack = FakeStack(
        data=data,
        elements_by_project={MOCK_PROJECT_ID: elements_a, PROJECT_B: elements_b},
    )
    _, indexer = _make(tmp_path, stack, project_ids=MULTI_PROJECT_IDS)
    result = indexer.sync()
    #   1. 调用序列：两个项目各执行一轮完整链路（按配置顺序）。
    assert stack.call_log == _expected_one_cycle() * 2
    #   2. 拉取与删旧：按项目 ID 依次执行，不得使用全局首项；集合按项目独立准备。
    assert stack.fetched_project_ids == [MOCK_PROJECT_ID, PROJECT_B]
    assert stack.get_model_ids == [MOCK_PROJECT_ID, PROJECT_B]
    assert stack.ensured_project_ids == [MOCK_PROJECT_ID, PROJECT_B]
    assert stack.deleted_ids == [MOCK_PROJECT_ID, PROJECT_B]
    assert stack.upserted_project_ids == [MOCK_PROJECT_ID, PROJECT_B]
    #   3. 写入行：每项目元素行的 model_id/id 归属该项目（按序两批）。
    assert [batch[0]["model_id"] for batch in stack.upserted_batches] == [MOCK_PROJECT_ID, PROJECT_B]
    assert stack.upserted_batches[0][0]["id"] == f"{MOCK_PROJECT_ID}:action:act_a"
    assert [row["id"] for row in stack.upserted_batches[1]] == [
        f"{PROJECT_B}:action:act_b",
        f"{PROJECT_B}:function:fn_b",
    ]
    #   4. 账本行：每项目一行，id/platform_url/元素数正确。
    assert [row["id"] for row in stack.replaced] == [MOCK_PROJECT_ID, PROJECT_B]
    assert stack.replaced[0]["element_count"] == 1
    assert stack.replaced[1]["element_count"] == 2
    assert all(row["platform_url"] == MOCK_BASE_URL for row in stack.replaced)
    #   5. 汇总结构：results 按配置顺序，failures 为空，skipped 为 False。
    assert result["model_id"] == MOCK_PROJECT_ID
    assert result["skipped"] is False
    assert result["failures"] == {}
    assert [item["model_id"] for item in result["results"]] == [MOCK_PROJECT_ID, PROJECT_B]
    assert set(result["projects"]) == {MOCK_PROJECT_ID, PROJECT_B}
    assert result["projects"][PROJECT_B]["counts_by_type"] == {"action": 1, "function": 1}


def test_sync_multi_project_one_failure_does_not_block_others(tmp_path) -> None:
    """验证多项目下单项目失败：记账并继续其余项目，汇总含失败原因。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；失败项目未记账、成功项目被阻断或异常外抛即失败。
    """
    elements_a = [_element("act_a", model_id=MOCK_PROJECT_ID)]
    elements_b = [_element("act_b", model_id=PROJECT_B)]
    stack = FakeStack(
        elements_by_project={MOCK_PROJECT_ID: elements_a, PROJECT_B: elements_b},
        encode_error=RuntimeError("编码服务不可用"),  # 所有项目编码都失败
    )
    _, indexer = _make(tmp_path, stack, project_ids=MULTI_PROJECT_IDS)
    result = indexer.sync()  # 多项目失败不抛出：记录进汇总
    #   1. 汇总：无成功项目，failures 记录两项目的失败原因（含类型名）。
    assert result["results"] == []
    assert result["projects"] == {}
    assert result["skipped"] is False
    assert set(result["failures"]) == {MOCK_PROJECT_ID, PROJECT_B}
    for message in result["failures"].values():
        assert "RuntimeError" in message and "编码服务不可用" in message
    #   2. 失败记账：每项目各自 mark_failed（键为各自项目 ID）。
    assert [args[0] for args in stack.failed_args] == [MOCK_PROJECT_ID, PROJECT_B]
    #   3. 失败后下游停摆：两个项目都没有写入 Milvus 与账本。
    assert stack.upserted_batches == []
    assert stack.replaced == []


def test_sync_multi_project_partial_failure_isolates(tmp_path) -> None:
    """验证两项目中首个项目校验失败、第二个项目照常完成入库。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；失败传染到后续项目或成功项目缺账本行即失败。
    """
    broken = make_model(
        entities=[make_entity("OBJ_X", "实体X")],
        relations=[make_relation("REL_A", "关系A", "OBJ_X", "OBJ_MISSING")],
        revision=2,
    )
    good = sample_model()
    elements_b = [_element("act_b", model_id=PROJECT_B)]
    stack = FakeStack(
        data={MOCK_PROJECT_ID: broken, PROJECT_B: good},
        data_by_project={MOCK_PROJECT_ID: broken, PROJECT_B: good},
        elements_by_project={PROJECT_B: elements_b},
    )
    _, indexer = _make(tmp_path, stack, project_ids=MULTI_PROJECT_IDS)
    result = indexer.sync()
    #   1. 首项目失败进 failures（校验失败消息），第二项目成功入库。
    assert set(result["failures"]) == {MOCK_PROJECT_ID}
    assert "模型校验失败" in result["failures"][MOCK_PROJECT_ID]
    assert [item["model_id"] for item in result["results"]] == [PROJECT_B]
    assert [row["id"] for row in stack.replaced] == [PROJECT_B]
    #   2. 失败项目的账本行被标记（校验失败消息写入失败标记）。
    assert [args[0] for args in stack.failed_args] == [MOCK_PROJECT_ID]
    assert "模型校验失败" in stack.failed_args[0][2]


def test_sync_multi_project_skip_per_project(tmp_path) -> None:
    """验证多项目下部分项目内容未变跳过、其余项目正常重建。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；跳过项目误重建或汇总 skipped 语义不符即失败。
    """
    unchanged_row = {
        "id": MOCK_PROJECT_ID,
        "status": ONTOLOGY_STATUS_INGESTED,
        "content_hash": compute_snapshot_hash(sample_model()),
        "revision": 7,
    }
    elements_b = [_element("act_b", model_id=PROJECT_B)]
    stack = FakeStack(
        model_rows_by_project={MOCK_PROJECT_ID: unchanged_row, PROJECT_B: None},
        elements_by_project={PROJECT_B: elements_b},
    )
    _, indexer = _make(tmp_path, stack, project_ids=MULTI_PROJECT_IDS)
    result = indexer.sync()
    #   1. 首项目跳过（不单元化/不编码/不写库），第二项目完整重建。
    assert result["projects"][MOCK_PROJECT_ID]["skipped"] is True
    assert result["projects"][PROJECT_B]["skipped"] is False
    assert result["skipped"] is False  # 全部跳过才为 True
    assert [row["id"] for row in stack.replaced] == [PROJECT_B]
    assert stack.get_model_ids == [MOCK_PROJECT_ID, PROJECT_B]
