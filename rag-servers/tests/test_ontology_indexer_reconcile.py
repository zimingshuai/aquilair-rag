"""验证同步跳过前的集合计数对账：计数不一致或查询失败时改为重建入库。

主要 Input：一体化替身栈（FakeStack）与临时配置中的变更跳过场景。
主要 Output：计数不一致/查询失败时仍重建、成功对账时跳过的断言结果。
"""

from ingestion.ontology.indexer import compute_snapshot_hash
from ontology_fixtures import sample_model
from ontology_indexer_fakes import (
    MOCK_PROJECT_ID,
    FakeStack,
    _make,
)
from vector_store.ontology_ledger import ONTOLOGY_STATUS_INGESTED


def _unchanged_row(data: dict, element_count: int = 3) -> dict:
    """构造与当前模型哈希一致的已入库账本行。"""
    return {
        "id": MOCK_PROJECT_ID,
        "status": ONTOLOGY_STATUS_INGESTED,
        "content_hash": compute_snapshot_hash(data),
        "revision": 7,
        "element_count": element_count,
    }


def test_sync_rebuilds_when_collection_count_mismatches_ledger(tmp_path) -> None:
    """哈希一致但集合实际计数与账本不一致时不跳过，重新入库以自愈。"""
    data = sample_model()
    stack = FakeStack(model_row=_unchanged_row(data), count_value=2)
    _, indexer = _make(tmp_path, stack)
    result = indexer.sync()
    assert result["skipped"] is False
    assert "count" in stack.call_log and "mark_syncing" in stack.call_log
    assert len(stack.replaced) == 1


def test_sync_rebuilds_when_collection_count_check_fails(tmp_path) -> None:
    """计数对账查询失败时不静默跳过，而是继续重建入库。"""
    data = sample_model()
    stack = FakeStack(
        model_row=_unchanged_row(data), count_error=RuntimeError("集合不存在")
    )
    _, indexer = _make(tmp_path, stack)
    result = indexer.sync()
    assert result["skipped"] is False
    assert "mark_syncing" in stack.call_log
    assert len(stack.replaced) == 1


def test_sync_skips_when_hash_and_count_match(tmp_path) -> None:
    """哈希一致且集合实际计数与账本一致时正常跳过。"""
    data = sample_model()
    stack = FakeStack(model_row=_unchanged_row(data, element_count=3), count_value=3)
    _, indexer = _make(tmp_path, stack)
    result = indexer.sync()
    assert result["skipped"] is True
    assert stack.call_log == ["fetch", "get_model", "count"]
