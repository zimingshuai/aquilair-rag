"""验证 Milvus 文档账本：集合定义、幂等创建、文档行读写、状态与删除语义（不连真实服务）。

主要 Input：内存 MilvusClient 替身（见 document_ledger_fakes）与 tmp_path
写出的最小 INI 配置（假值连接参数与集合名）。
主要 Output：字段 Schema、集合幂等创建与漂移拒绝、文档登记 / 状态更新 /
指纹回填 / 删除标记、知识库行隔离与过滤表达式转义、强一致性参数的断言结果。
"""

from datetime import datetime

import pytest
from pymilvus import DataType, FieldSchema
from sources.documents.document_ledger import (
    ALL_ROW_FIELDS,
    DOCUMENT_OUTPUT_FIELDS,
    ERROR_MSG_MAX_LENGTH,
    KIND_DOCUMENT,
    KIND_KNOWLEDGE,
    LEDGER_VARCHAR_LIMITS,
    PLACEHOLDER_VECTOR_DIM,
    PLACEHOLDER_VECTOR_VALUE,
    SCALAR_INDEX_FIELDS,
    SCALAR_INDEX_TYPE,
    build_ledger_fields,
)
from document_ledger_fakes import (
    LEDGER_COLLECTION,
    MOCK_KB_ID,
    OTHER_KB_ID,
    STRONG,
    build_document_row,
    make_ledger,
    seed_collection,
)


# ===========一、账本集合定义==========
def test_build_ledger_fields_matches_spec() -> None:
    """字段名、主键、VARCHAR 字节上限、占位向量与 INT64 字段与规格一致。

    Returns:
        None；字段缺失、类型或长度上限不符即失败。
    """
    fields = {field.name: field for field in build_ledger_fields()}
    assert list(fields) == [
        "id",
        "kind",
        "knowledge_id",
        "title",
        "file_name",
        "object_key",
        "file_type",
        "content_hash",
        "etag",
        "status",
        "chunk_count",
        "error_msg",
        "description",
        "created_at",
        "updated_at",
        "placeholder_vector",
    ]
    assert fields["id"].is_primary is True
    for name, limit in LEDGER_VARCHAR_LIMITS.items():
        assert fields[name].dtype == DataType.VARCHAR
        assert fields[name].params["max_length"] == limit
    assert fields["chunk_count"].dtype == DataType.INT64
    assert fields["placeholder_vector"].dtype == DataType.FLOAT_VECTOR
    assert fields["placeholder_vector"].params["dim"] == PLACEHOLDER_VECTOR_DIM == 2
    assert PLACEHOLDER_VECTOR_VALUE == [0.0, 0.0]
    assert SCALAR_INDEX_FIELDS == ("knowledge_id", "kind")
    assert SCALAR_INDEX_TYPE == "INVERTED"
    # 输出契约：文档行外发字段不含 kind/description/占位向量。
    assert "kind" not in DOCUMENT_OUTPUT_FIELDS and "kind" in ALL_ROW_FIELDS
    assert "description" not in DOCUMENT_OUTPUT_FIELDS


def test_ensure_collection_creates_with_indexes_and_is_idempotent(tmp_path) -> None:
    """集合不存在时按定义创建、建占位向量与标量索引并加载；重复调用幂等。

    创建集合必须带强一致性默认级别（query_iterator 服务端按集合默认执行）。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；建表参数、索引、一致性级别或幂等性不符即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    ledger.ensure_collection()
    assert client.has_collection(LEDGER_COLLECTION)
    create = client.create_calls[0]
    assert create["collection_name"] == LEDGER_COLLECTION
    assert create["consistency_level"] == STRONG
    index_by_field = {item["field_name"]: item for item in create["indexes"]}
    assert index_by_field["placeholder_vector"]["index_type"] == "FLAT"
    assert index_by_field["placeholder_vector"]["metric_type"] == "IP"
    for field_name in SCALAR_INDEX_FIELDS:
        assert index_by_field[field_name]["index_type"] == "INVERTED"
    ledger.ensure_collection()
    assert len(client.create_calls) == 1
    assert client.load_calls == [LEDGER_COLLECTION, LEDGER_COLLECTION]
    assert client.collections[LEDGER_COLLECTION]["loaded"] is True


@pytest.mark.parametrize("drift", ["dtype", "missing", "extra"])
def test_ensure_collection_rejects_schema_drift(tmp_path, drift) -> None:
    """已存在集合字段类型漂移、缺字段或多字段时抛错并提示删除重建。

    Args:
        tmp_path: pytest 临时目录。
        drift: 漂移类型（dtype / missing / extra）。
    Returns:
        None；漂移被放行或未提示重建即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    fields = build_ledger_fields()
    if drift == "dtype":
        drifted = [
            FieldSchema(name="status", dtype=DataType.INT64)
            if field.name == "status"
            else field
            for field in fields
        ]
    elif drift == "missing":
        drifted = [field for field in fields if field.name != "etag"]
    else:
        drifted = fields + [FieldSchema(name="extra", dtype=DataType.INT64)]
    seed_collection(client, fields=drifted)
    with pytest.raises(RuntimeError, match="请删除集合重建"):
        ledger.ensure_collection()


# ===========二、文档登记与查询==========
def test_upsert_document_creates_pending_row_and_reads_back(tmp_path, caplog) -> None:
    """新文档登记写入 pending 行（创建时间非空、占位向量固定值）并按 ID 读回。

    Args:
        tmp_path: pytest 临时目录。
        caplog: pytest 日志捕获夹具。
    Returns:
        None；初始状态、时间或读回字段不符即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    ledger.upsert_document(
        "doc-1", MOCK_KB_ID, "标准一.pdf", f"{MOCK_KB_ID}/doc-1/标准一.pdf",
        file_type="pdf", content_hash="hash-1", file_name="标准一.pdf",
    )
    row = ledger.get_document_by_id("doc-1")
    assert row["id"] == "doc-1"
    assert row["knowledge_id"] == MOCK_KB_ID
    assert row["status"] == "pending"
    assert row["chunk_count"] == 0
    assert row["error_msg"] == ""
    assert row["title"] == "标准一.pdf"
    assert row["file_name"] == "标准一.pdf"
    assert row["etag"] == ""
    assert datetime.fromisoformat(row["created_at"])
    stored = client.collections[LEDGER_COLLECTION]["rows"]["doc-1"]
    assert stored["placeholder_vector"] == [0.0, 0.0]
    assert set(row) == set(DOCUMENT_OUTPUT_FIELDS)
    # 登记类写入是整行替换（非 merge 模式）。
    assert client.upsert_calls[-1]["partial_update"] is False
    assert "====文档账本登记完成==" in caplog.text


def test_upsert_document_update_keeps_status_and_created_at(tmp_path) -> None:
    """已存在文档重复登记：不重置状态与分块数，创建时间保留，指纹按次覆盖。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；状态被重置、创建时间漂移或指纹未更新即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    original = build_document_row("doc-1", status="failed", error_msg="OCR 失败",
                                  chunk_count=7, created_at="2025-06-01T08:00:00+00:00")
    seed_collection(client, rows=[original])
    ledger.upsert_document(
        "doc-1", MOCK_KB_ID, "标准一.pdf", f"{MOCK_KB_ID}/doc-1/标准一.pdf",
        file_type="pdf", content_hash="hash-new", file_name="标准一.pdf", etag="etag-new",
    )
    row = ledger.get_document_by_id("doc-1")
    assert row["status"] == "failed"
    assert row["error_msg"] == "OCR 失败"
    assert row["chunk_count"] == 7
    assert row["created_at"] == "2025-06-01T08:00:00+00:00"
    assert row["content_hash"] == "hash-new"
    assert row["etag"] == "etag-new"
    assert row["file_name"] == "标准一.pdf"
    # 登记类写入（含已存在行的覆盖）保持整行替换语义。
    assert client.upsert_calls[-1]["partial_update"] is False
    assert client.upsert_calls[-1]["collection_name"] == LEDGER_COLLECTION


def test_get_document_by_id_filters_knowledge_rows(tmp_path) -> None:
    """按主键查询命中知识库行时返回 None（仅文档行对外可见）。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；知识库行被当作文档返回即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    seed_collection(
        client,
        rows=[build_document_row("doc-1"), build_document_row(MOCK_KB_ID, kind=KIND_KNOWLEDGE)],
    )
    assert ledger.get_document_by_id("doc-1")["id"] == "doc-1"
    assert ledger.get_document_by_id(MOCK_KB_ID) is None
    assert ledger.get_document_by_id("missing-doc") is None
    assert client.get_calls[-1]["consistency_level"] == STRONG


def test_get_documents_by_kb_expression_order_and_isolation(tmp_path) -> None:
    """按知识库列举的过滤表达式、跨库隔离、乱序行的 id 升序与强一致性正确。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；表达式、排序、隔离或一致性参数不符即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    seed_collection(
        client,
        rows=[
            build_document_row("doc-3"),
            build_document_row("doc-1"),
            build_document_row("doc-2", knowledge_id=OTHER_KB_ID),
            build_document_row(MOCK_KB_ID, kind=KIND_KNOWLEDGE),
        ],
    )
    rows = ledger.get_documents_by_kb(MOCK_KB_ID)
    assert [row["id"] for row in rows] == ["doc-1", "doc-3"]
    call = client.query_iterator_calls[-1]
    assert call["filter"] == f'kind == "{KIND_DOCUMENT}" and knowledge_id == "{MOCK_KB_ID}"'
    assert call["batch_size"] == 1000
    assert call["output_fields"] == list(DOCUMENT_OUTPUT_FIELDS)
    assert call["consistency_level"] == STRONG


def test_get_documents_by_kb_escapes_special_characters(tmp_path) -> None:
    """知识库标识含双引号和反斜杠时表达式正确转义且查询命中。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；表达式未转义或替身无法还原匹配即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    weird_kb = 'kb"a\\b'
    seed_collection(client, rows=[build_document_row("doc-9", knowledge_id=weird_kb)])
    rows = ledger.get_documents_by_kb(weird_kb)
    assert [row["id"] for row in rows] == ["doc-9"]
    assert client.query_iterator_calls[-1]["filter"] == (
        f'kind == "{KIND_DOCUMENT}" and knowledge_id == "kb\\"a\\\\b"'
    )


def test_list_knowledge_bases_filters_sorts_and_projects(tmp_path) -> None:
    """列举知识库只返回 knowledge 行、按 id 升序且强一致读、字段裁剪正确。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；混入文档行、排序或字段集不符即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    seed_collection(
        client,
        rows=[
            build_document_row(
                OTHER_KB_ID,
                kind=KIND_KNOWLEDGE,
                knowledge_id=OTHER_KB_ID,
                description="库二",
            ),
            build_document_row("doc-1"),
            build_document_row(MOCK_KB_ID, kind=KIND_KNOWLEDGE, description="库一"),
        ],
    )
    rows = ledger.list_knowledge_bases()
    assert [row["id"] for row in rows] == sorted([MOCK_KB_ID, OTHER_KB_ID])
    expected_fields = {"id", "knowledge_id", "description", "created_at", "updated_at"}
    assert all(set(row) == expected_fields for row in rows)
    call = client.query_iterator_calls[-1]
    assert call["filter"] == f'kind == "{KIND_KNOWLEDGE}"'
    assert call["batch_size"] == 1000
    assert call["consistency_level"] == STRONG


def test_knowledge_row_not_listed_as_document(tmp_path, caplog) -> None:
    """知识库登记行写入后不被 get_documents_by_kb 列出，登记日志可辨。

    Args:
        tmp_path: pytest 临时目录。
        caplog: pytest 日志捕获夹具。
    Returns:
        None；知识库行混入文档清单或登记行为不符即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    ledger.upsert_knowledge_base(MOCK_KB_ID, MOCK_KB_ID, description="供应链库")
    stored = client.collections[LEDGER_COLLECTION]["rows"][MOCK_KB_ID]
    assert stored["kind"] == KIND_KNOWLEDGE
    assert stored["description"] == "供应链库"
    assert stored["status"] == ""
    assert stored["chunk_count"] == 0
    assert ledger.get_documents_by_kb(MOCK_KB_ID) == []
    assert ledger.get_document_by_id(MOCK_KB_ID) is None
    assert "====知识库账本登记完成==" in caplog.text


# ===========三、状态、指纹与删除==========
def test_mark_document_status_with_and_without_chunk_count(tmp_path) -> None:
    """状态更新：带 chunk_count 写新值，不带时保留原值；错误原因按次写入。

    更新类写入走 merge 模式（partial_update=True），patch 只含变更字段。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；分块数被误清、未刷新、patch 字段集不符或未走 merge 即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    seed_collection(client, rows=[build_document_row("doc-1", chunk_count=7)])
    ledger.mark_document_status("doc-1", "ingested", 9)
    row = ledger.get_document_by_id("doc-1")
    assert row["status"] == "ingested"
    assert row["chunk_count"] == 9

    ledger.mark_document_status("doc-1", "failed", None, "编码失败")
    row = ledger.get_document_by_id("doc-1")
    assert row["status"] == "failed"
    assert row["chunk_count"] == 9
    assert row["error_msg"] == "编码失败"

    #   1. 带 chunk_count 的调用：merge 模式、patch 含 chunk_count。
    write_with_count = client.upsert_calls[0]
    assert write_with_count["partial_update"] is True
    assert set(write_with_count["rows"][0]) == {
        "id", "status", "error_msg", "chunk_count", "updated_at",
    }
    #   2. chunk_count=None 的调用：patch 不带 chunk_count 字段（保留原值）。
    write_without_count = client.upsert_calls[1]
    assert write_without_count["partial_update"] is True
    assert set(write_without_count["rows"][0]) == {
        "id", "status", "error_msg", "updated_at",
    }
    #   3. patch 不携带占位向量（merge 保留原值）。
    assert "placeholder_vector" not in write_with_count["rows"][0]


def test_mark_document_status_none_error_clears_and_truncates(tmp_path) -> None:
    """error_msg 为 None 清空原因；超长失败原因截断到 1000 字符。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；原因未清空、未截断或字节超限即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    seed_collection(
        client, rows=[build_document_row("doc-1", error_msg="旧错误", chunk_count=3)]
    )
    ledger.mark_document_status("doc-1", "ingested", 5)
    assert ledger.get_document_by_id("doc-1")["error_msg"] == ""

    long_msg = "错" * (ERROR_MSG_MAX_LENGTH + 25)
    ledger.mark_document_status("doc-1", "failed", None, long_msg)
    row = ledger.get_document_by_id("doc-1")
    assert row["error_msg"] == long_msg[:ERROR_MSG_MAX_LENGTH]
    assert len(row["error_msg"]) == ERROR_MSG_MAX_LENGTH
    assert len(row["error_msg"].encode("utf-8")) <= LEDGER_VARCHAR_LIMITS["error_msg"]


def test_mark_document_status_missing_row_is_silent(tmp_path) -> None:
    """行不存在时状态更新静默返回且不新增任何账本行。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；静默路径产生写入或新行即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    ledger.ensure_collection()
    ledger.mark_document_status("ghost", "failed", 0, "不存在")
    assert client.upsert_calls == []
    assert client.collections[LEDGER_COLLECTION]["rows"] == {}
    assert ledger.get_document_by_id("ghost") is None


def test_update_document_etag_hit_and_miss(tmp_path) -> None:
    """指纹回填命中时以 merge 模式只写 etag/updated_at；行不存在静默返回。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；指纹未更新、时间未刷新、patch 字段集不符或缺失路径产生
        写入即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    seed_collection(client, rows=[build_document_row("doc-1", etag="old-etag")])
    ledger.update_document_etag("doc-1", "new-etag")
    row = ledger.get_document_by_id("doc-1")
    assert row["etag"] == "new-etag"
    assert row["updated_at"] != "2026-01-01T00:00:00+00:00"
    assert row["status"] == "ingested"
    # merge 模式：patch 只含变更字段，不带占位向量。
    write = client.upsert_calls[-1]
    assert write["partial_update"] is True
    assert set(write["rows"][0]) == {"id", "etag", "updated_at"}
    assert "placeholder_vector" not in write["rows"][0]

    upsert_count = len(client.upsert_calls)
    ledger.update_document_etag("ghost", "new-etag")
    assert len(client.upsert_calls) == upsert_count
    assert ledger.get_document_by_id("ghost") is None


def test_delete_document_rows_marks_deleted_and_returns_object_key(tmp_path) -> None:
    """删除标记以 merge 模式只写 status/updated_at 并返回对象键；不存在返回 None。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；对象键错误、状态未标记、patch 字段集不符或缺失行为不符即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    seed_collection(client, rows=[build_document_row("doc-1")])
    object_key = ledger.delete_document_rows("doc-1")
    assert object_key == f"{MOCK_KB_ID}/doc-1/doc-1.pdf"
    row = ledger.get_document_by_id("doc-1")
    assert row["status"] == "deleted"
    assert row["updated_at"] != "2026-01-01T00:00:00+00:00"
    # merge 模式：patch 只含变更字段，其余（含占位向量）保留原值。
    write = client.upsert_calls[-1]
    assert write["partial_update"] is True
    assert set(write["rows"][0]) == {"id", "status", "updated_at"}
    assert "placeholder_vector" not in write["rows"][0]
    assert ledger.delete_document_rows("ghost") is None


def test_upsert_knowledge_base_keeps_created_at(tmp_path) -> None:
    """知识库行重复登记保留原创建时间，说明按次覆盖。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；创建时间漂移即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    seed_collection(
        client,
        rows=[
            build_document_row(
                MOCK_KB_ID, kind=KIND_KNOWLEDGE, description="旧说明",
                created_at="2025-01-01T00:00:00+00:00", title="", status="",
            )
        ],
    )
    ledger.upsert_knowledge_base(MOCK_KB_ID, MOCK_KB_ID, description="新说明")
    stored = client.collections[LEDGER_COLLECTION]["rows"][MOCK_KB_ID]
    assert stored["created_at"] == "2025-01-01T00:00:00+00:00"
    assert stored["description"] == "新说明"
    assert stored["kind"] == KIND_KNOWLEDGE
