"""验证分块 Schema 字段描述与共享向量常量。

主要 Input：字段描述表。
主要 Output：字段契约一致性与混合检索输出字段全集的验证结果。

覆盖口径：字段名/类型/长度契约不被迁移破坏，字段描述可直接经
MilvusClient.create_schema 构造；索引构造与调参校验已随固定索引口径
（稠密 AUTOINDEX、稀疏 SPARSE_INVERTED_INDEX + IP）移除。
"""

from pymilvus import DataType, MilvusClient

from pipeline.store import DENSE_DIM, SPARSE_METRIC_TYPE
from sources.documents.vector_schema import (
    HYBRID_OUTPUT_FIELDS,
    build_chunk_fields,
)


# ===========一、Schema 字段描述==========
def test_build_chunk_fields_contract() -> None:
    """验证字段描述的字段名、类型与长度契约不被迁移破坏。

    Returns:
        None；断言失败说明字段漂移会传导到 Milvus 建表。
    """
    # expected：字段名 → (类型, 附加参数) 契约（顺序即建表顺序）。
    expected = [
        ("id", DataType.VARCHAR, {"is_primary": True, "max_length": 64}),
        ("dense_vector", DataType.FLOAT_VECTOR, {"dim": DENSE_DIM}),
        ("sparse_vector", DataType.SPARSE_FLOAT_VECTOR, {}),
        ("text", DataType.VARCHAR, {"max_length": 8192}),
        ("parent_id", DataType.VARCHAR, {"max_length": 64}),
        ("parent_content", DataType.VARCHAR, {"max_length": 16384}),
        ("knowledge_id", DataType.VARCHAR, {"max_length": 128}),
        ("doc_id", DataType.VARCHAR, {"max_length": 64}),
        ("object_key", DataType.VARCHAR, {"max_length": 512}),
        ("content_hash", DataType.VARCHAR, {"max_length": 64}),
        ("source", DataType.VARCHAR, {"max_length": 128}),
        ("title", DataType.VARCHAR, {"max_length": 512}),
        ("timestamp", DataType.INT64, {}),
    ]
    fields = build_chunk_fields()
    assert [(name, dtype, kwargs) for name, dtype, kwargs in fields] == expected


def test_build_chunk_fields_feeds_milvus_schema() -> None:
    """验证字段描述可直接经 MilvusClient.create_schema 构造成功。

    Returns:
        None；构造失败说明描述形式与 MilvusClient 接口不兼容。
    """
    fields = build_chunk_fields()
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    for field_name, dtype, field_kwargs in fields:
        schema.add_field(field_name=field_name, datatype=dtype, **field_kwargs)
    assert [field.name for field in schema.fields] == [name for name, _, _ in fields]


# ===========二、共享常量契约==========
def test_hybrid_output_fields_cover_parent_info() -> None:
    """验证混合检索输出字段保留父块与溯源字段全集。

    Returns:
        None；断言失败说明迁移丢失了父块或溯源输出字段。
    """
    for required in (
        "text",
        "parent_id",
        "parent_content",
        "knowledge_id",
        "doc_id",
        "object_key",
        "source",
        "title",
        "content_hash",
    ):
        assert required in HYBRID_OUTPUT_FIELDS


def test_sparse_metric_type_is_fixed_ip() -> None:
    """验证稀疏度量常量固定 IP（Milvus 稀疏仅支持内积）。

    Returns:
        None；断言失败说明稀疏度量与 Milvus 约束脱节。
    """
    assert SPARSE_METRIC_TYPE == "IP"


def test_legacy_index_tuning_symbols_removed() -> None:
    """验证索引调参时代的公开符号已从模块移除。

    Returns:
        None；断言失败说明旧符号残留（调用方可能误用）。
    """
    import sources.documents.vector_schema as vs_schema_mod

    for gone in (
        "validate_dense_params",
        "build_dense_index",
        "build_dense_search_param",
        "VALID_DENSE_INDEX_TYPES",
        "NLIST_RANGE",
        "PQ_BITS_RANGE",
        "HNSW_M_RANGE",
        "HNSW_EF_CONSTRUCTION_RANGE",
        "SPARSE_INDEX",
        "VALID_METRIC_TYPES",
    ):
        assert not hasattr(vs_schema_mod, gone), gone
