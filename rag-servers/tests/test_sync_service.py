"""验证同步服务的删除与入库崩溃恢复边界。

主要 Input：伪造的账本文档记录、MinIO 对象和存储客户端调用。
主要 Output：删除按安全顺序执行，pending 文档能在下一轮恢复入库。
"""

import pytest

import ingestion.sync_service as sync_mod


# ===========一、删除顺序==========
def test_delete_document_marks_ledger_after_vector_cleanup(monkeypatch) -> None:
    """验证同步删除只在向量清理成功后提交账本删除状态。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；删除顺序不符合恢复约束即失败。
    """
    calls: list[str] = []
    monkeypatch.setattr(
        sync_mod.vector_store,
        "delete_by_doc_id",
        lambda doc_id: calls.append(f"vectors:{doc_id}"),
    )
    monkeypatch.setattr(
        sync_mod.document_ledger,
        "delete_document_rows",
        lambda doc_id: calls.append(f"ledger:{doc_id}"),
    )

    sync_mod.sync_service._delete_document(
        {"id": "doc-1", "object_key": "kb-a/doc-1/标准.pdf"}
    )

    assert calls == ["vectors:doc-1", "ledger:doc-1"]


def test_delete_document_vector_failure_preserves_ledger(monkeypatch) -> None:
    """验证同步删除的 Milvus 故障不会隐藏待清理文档。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；向量删除失败后仍删除账本即失败。
    """
    ledger_calls: list[str] = []

    def fail_vector_delete(doc_id: str) -> None:
        """模拟 Milvus 删除失败。

        Args:
            doc_id: 待删除的文档标识。
        Raises:
            RuntimeError: 固定模拟 Milvus 暂时不可用。
        """
        raise RuntimeError(f"Milvus 删除失败: {doc_id}")

    monkeypatch.setattr(sync_mod.vector_store, "delete_by_doc_id", fail_vector_delete)
    monkeypatch.setattr(
        sync_mod.document_ledger,
        "delete_document_rows",
        lambda doc_id: ledger_calls.append(doc_id),
    )

    with pytest.raises(RuntimeError, match="Milvus 删除失败"):
        sync_mod.sync_service._delete_document(
            {"id": "doc-1", "object_key": "kb-a/doc-1/标准.pdf"}
        )

    assert ledger_calls == []


# ===========二、入库崩溃恢复==========
def test_sync_once_retries_pending_document_with_matching_etag(monkeypatch) -> None:
    """验证硬退出遗留的 pending 文档会在下一轮重新入库。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；pending 文档未进入重试链路即失败。
    """
    object_key = "kb-a/doc-1/标准.pdf"
    pending_document = {
        "id": "doc-1",
        "knowledge_id": "kb-a",
        "object_key": object_key,
        "status": "pending",
        "etag": "etag-1",
    }
    retry_calls: list[tuple[str, str, dict, str]] = []

    monkeypatch.setattr(
        sync_mod.minio_client,
        "list_objects",
        lambda knowledge_id: [{"object_key": object_key, "etag": "etag-1"}],
    )
    monkeypatch.setattr(
        sync_mod.document_ledger,
        "get_documents_by_kb",
        lambda knowledge_id: [pending_document],
    )
    monkeypatch.setattr(
        sync_mod.sync_service,
        "_reingest_object",
        lambda key, knowledge_id, document, fingerprint: retry_calls.append(
            (key, knowledge_id, document, fingerprint)
        ),
    )

    counters = sync_mod.sync_service.sync_once("kb-a")

    assert retry_calls == [(object_key, "kb-a", pending_document, "etag-1")]
    assert counters == {"added": 0, "changed": 0, "retried": 1, "deleted": 0}


# ===========三、重建写入顺序==========
def _patch_ingest_dependencies(monkeypatch, calls: list) -> None:
    """替换入库链路的全部 I/O 依赖，记录关键步骤顺序。"""
    rows = [{"id": "chunk-new", "text": "新文本"}]
    monkeypatch.setattr(
        sync_mod.minio_client,
        "download_to",
        lambda key, path: calls.append("download"),
    )
    monkeypatch.setattr(
        sync_mod.SyncService, "_hash_file", staticmethod(lambda path: "hash-1")
    )
    monkeypatch.setattr(
        sync_mod.document_ledger,
        "upsert_document",
        lambda *args, **kwargs: calls.append("ledger_upsert"),
    )
    monkeypatch.setattr(
        sync_mod.document_processor,
        "process",
        lambda *args, **kwargs: [{"text": "新文本"}],
    )
    monkeypatch.setattr(
        sync_mod.embedding_client,
        "encode",
        lambda texts: ([[0.1]], [{1: 0.1}]),
    )
    monkeypatch.setattr(
        sync_mod, "build_vector_rows", lambda chunks, dense, sparse: rows
    )
    monkeypatch.setattr(
        sync_mod.vector_store,
        "insert_chunks",
        lambda batch: calls.append("insert"),
    )
    monkeypatch.setattr(
        sync_mod.vector_store,
        "delete_stale_by_doc",
        lambda doc_id, keep_ids: calls.append(("delete_stale", list(keep_ids))),
    )
    monkeypatch.setattr(
        sync_mod.vector_store,
        "delete_by_doc_id",
        lambda doc_id: calls.append("delete_by_doc_id"),
    )
    monkeypatch.setattr(
        sync_mod.document_ledger,
        "mark_document_status",
        lambda doc_id, status, *args: calls.append(f"status:{status}"),
    )


def test_ingest_writes_new_chunks_before_cleaning_stale(monkeypatch) -> None:
    """入库先写新分块、再清理旧分块，全过程不提前删除该文档向量。"""
    calls: list = []
    _patch_ingest_dependencies(monkeypatch, calls)
    sync_mod.sync_service._ingest_object("kb-a/doc-1/标准.pdf", "kb-a", "etag-1")
    assert calls == [
        "download",
        "ledger_upsert",
        "insert",
        ("delete_stale", ["chunk-new"]),
        "status:ingested",
    ]
    assert "delete_by_doc_id" not in calls


def test_ingest_insert_failure_preserves_old_chunks(monkeypatch) -> None:
    """新分块写入失败时不清理旧分块、不把账本标为 ingested。"""
    calls: list = []
    _patch_ingest_dependencies(monkeypatch, calls)

    def fail_insert(rows):
        """模拟新分块写入失败。"""
        raise RuntimeError("写入失败")

    monkeypatch.setattr(sync_mod.vector_store, "insert_chunks", fail_insert)
    with pytest.raises(RuntimeError, match="写入失败"):
        sync_mod.sync_service._ingest_object("kb-a/doc-1/标准.pdf", "kb-a", "etag-1")
    assert not any(
        isinstance(call, tuple) and call[0] == "delete_stale" for call in calls
    )
    assert "status:ingested" not in calls
    assert "delete_by_doc_id" not in calls
