"""验证本体同步编排的正常路径：调用序列、分批编码、变更跳过与快照哈希（不连真实服务）。

主要 Input：一体化替身栈注入的 OntologyIndexer（见 ontology_indexer_fakes）
与 tmp_path 写出的最小 INI 配置（假值地址与项目 ID），模型数据来自
``ontology_fixtures.sample_model``。
主要 Output：正常同步调用序列与参数、分批编码拼接、变更检测跳过分支、
快照哈希剔除 position 与构造期延迟导入行为的断言结果。

全部依赖为进程内替身：不连接真实 Milvus / 向量服务 / PostgreSQL /
本体平台；配置与项目 ID 均为假值常量（真实值只进 config.ini，不出现在代码中）。
"""

import copy
import sys
from datetime import datetime

from ontology.indexer import compute_snapshot_hash
from ontology.model import ModelIndex
from ontology.validate import validate_model
from ontology_fixtures import sample_model
from ontology_indexer_fakes import (
    EXPECTED_INGEST_SEQUENCE,
    MOCK_BASE_URL,
    MOCK_PROJECT_ID,
    FakeStack,
    _element,
    _make,
    _warned_model,
)
from storage.postgres_ontology import ONTOLOGY_STATUS_INGESTED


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
    #   1. 调用序列：fetch → get_model → builder → ensure → 编码两批 → 删旧 → 写入 → 记账。
    assert call_log == EXPECTED_INGEST_SEQUENCE
    #   2. 单元化入参：模型索引携带拉取的原始数据与项目 ID。
    assert stack.received_model.data is data
    assert stack.received_model.model_id == MOCK_PROJECT_ID
    #   3. 分批编码：批大小 2，第二批 1 条。
    assert stack.batches == [
        [elements[0]["search_text"], elements[1]["search_text"]],
        [elements[2]["search_text"]],
    ]
    #   4. Milvus 行：元素字段 + 双向量 + 整数时间戳，行序与元素一致。
    assert stack.deleted_ids == [MOCK_PROJECT_ID]
    assert len(stack.inserted_rows) == 3
    for index, (row, element) in enumerate(zip(stack.inserted_rows, elements)):
        for key, value in element.items():
            assert row[key] == value
        assert row["dense_vector"] == [float(index % 2), 0.1]  # 替身向量按批内序号
        assert row["sparse_vector"] == {5: 0.5}
        assert isinstance(row["timestamp"], int)
    #   5. 账本模型行：封闭键集逐字段比较（name 为 None、snapshot 为原始数据）。
    assert len(stack.replaced) == 1
    model_row, replaced_elements = stack.replaced[0]
    assert model_row == {
        "id": MOCK_PROJECT_ID,
        "name": None,
        "platform_url": MOCK_BASE_URL,
        "revision": 1,
        "element_count": 3,
        "snapshot": data,
        "content_hash": compute_snapshot_hash(data),
    }
    assert replaced_elements == elements
    #   6. 统计字典：封闭键集比较，synced_at 单独验证 ISO 可解析。
    synced_at = result.pop("synced_at")
    assert result == {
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
    assert result["warnings"] == expected
    assert result["skipped"] is False
    assert len(stack.replaced) == 1


# ===========二、变更跳过==========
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
    }
    stack = FakeStack(call_log=call_log, model_row=unchanged_row)
    _, indexer = _make(tmp_path, stack)
    result = indexer.sync()
    assert call_log == ["fetch", "get_model"]  # 封闭序列：下游全部未触碰
    assert result == {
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
    assert result["revision"] == 1  # 强制重建取本次模型修订号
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


# ===========三、快照哈希==========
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


# ===========四、构造与延迟导入==========
def test_builder_stub_does_not_trigger_elements_import(tmp_path) -> None:
    """验证注入替身栈时构造不触发 ontology.elements 延迟导入。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；替身路径误触发缺省 builder 导入即失败。
    """
    before = set(sys.modules)
    _make(tmp_path, FakeStack())
    assert "ontology.elements" not in set(sys.modules) - before
