"""验证账本同步中状态标记：保留既有字段、行不存在时创建与日志事件。

主要 Input：内存 Milvus 替身与预置账本行（见 ontology_ledger_fakes）。
主要 Output：mark_syncing 写出的状态行与字段保留断言结果。
"""

from pymilvus import CollectionSchema

from ontology_ledger_fakes import (
    LEDGER_COLLECTION,
    MOCK_BASE_URL,
    MOCK_PROJECT_ID,
    build_model_row,
    make_ledger,
    seed_collection,
)
from vector_store.ontology_ledger import (
    ONTOLOGY_STATUS_SYNCING,
    build_ledger_fields,
)


def test_mark_syncing_preserves_fields_and_clears_error(tmp_path, caplog) -> None:
    """已有行标记同步中时刷新状态/更新时间并清空旧错误信息。"""
    ledger, client, _ = make_ledger(tmp_path)
    original = build_model_row(status="failed", error_msg="旧错误")
    seed_collection(
        client,
        LEDGER_COLLECTION,
        CollectionSchema(build_ledger_fields()),
        [original],
    )
    ledger.mark_syncing(MOCK_PROJECT_ID, MOCK_BASE_URL)
    row = ledger.get_model(MOCK_PROJECT_ID)
    assert row["status"] == ONTOLOGY_STATUS_SYNCING
    assert row["error_msg"] == ""
    assert row["revision"] == original["revision"]
    assert row["element_count"] == original["element_count"]
    assert row["content_hash"] == original["content_hash"]
    assert row["name"] == original["name"]
    assert "====本体模型账本标记同步中==" in caplog.text


def test_mark_syncing_inserts_row_when_absent(tmp_path) -> None:
    """账本无记录时也写入同步中占位行，保证同步进度可见。"""
    ledger, _, _ = make_ledger(tmp_path)
    ledger.mark_syncing(MOCK_PROJECT_ID, MOCK_BASE_URL)
    row = ledger.get_model(MOCK_PROJECT_ID)
    assert row is not None
    assert row["status"] == ONTOLOGY_STATUS_SYNCING
    assert row["platform_url"] == MOCK_BASE_URL
    assert row["revision"] == 0 and row["element_count"] == 0
