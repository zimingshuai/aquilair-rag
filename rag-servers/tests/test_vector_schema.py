"""验证分块 Schema 字段描述、稠密索引参数构造与校验。

主要 Input：字段描述表、5 种索引类型、3 种度量方式与各家族专属参数。
主要 Output：字段契约一致性、建索引配置、查询期参数与非法参数的报错行为验证结果。

覆盖口径：字段名/类型/长度契约不被迁移破坏；``build_dense_index`` /
``build_dense_search_param`` / ``validate_dense_params``（本体元数据侧仍用）
的构造、枚举、区间与家族专属校验继续生效。
"""

import pytest
from pymilvus import DataType

from core.vector_schema import (
    DENSE_DIM,
    HYBRID_OUTPUT_FIELDS,
    VALID_DENSE_INDEX_TYPES,
    VALID_METRIC_TYPES,
    build_chunk_fields,
    build_dense_index,
    build_dense_search_param,
    validate_dense_params,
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
    from pymilvus import MilvusClient

    fields = build_chunk_fields()
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    for field_name, dtype, field_kwargs in fields:
        schema.add_field(field_name=field_name, datatype=dtype, **field_kwargs)
    assert [field.name for field in schema.fields] == [name for name, _, _ in fields]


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


# ===========二、建索引参数构造（本体元数据侧仍用）==========
def test_build_dense_index_covers_all_index_types() -> None:
    """验证 5 种索引类型都能构造出各自家族的建索引参数。

    Returns:
        None；断言失败时由 pytest 报告缺失或多余的参数键。
    """
    # expected_keys：各索引类型应出现的 params 键集合。
    expected_keys = {
        "FLAT": set(),
        "IVF_FLAT": {"nlist"},
        "IVF_SQ8": {"nlist"},
        "IVF_PQ": {"nlist", "m", "nbits"},
        "HNSW": {"M", "efConstruction"},
    }
    assert set(expected_keys) == set(VALID_DENSE_INDEX_TYPES)

    for index_type, keys in expected_keys.items():
        config = build_dense_index(
            index_type,
            "IP",
            nlist=128,
            pq_m=32,
            pq_bits=8,
            hnsw_m=16,
            ef_construction=200,
        )
        assert config["index_type"] == index_type
        assert config["metric_type"] == "IP"
        assert set(config["params"]) == keys


def test_build_dense_index_accepts_every_metric_type() -> None:
    """验证 IP / COSINE / L2 三种度量方式均可构造。

    Returns:
        None；断言失败时由 pytest 报告被拒绝的度量方式。
    """
    for metric_type in VALID_METRIC_TYPES:
        config = build_dense_index("IVF_SQ8", metric_type, nlist=64)
        assert config["metric_type"] == metric_type


def test_build_dense_index_rejects_unknown_index_type() -> None:
    """验证未知索引类型在构造期即被拒绝。

    Returns:
        None；断言失败时由 pytest 报告未抛错的非法输入。
    """
    with pytest.raises(ValueError):
        build_dense_index("ANNOY", "IP", nlist=64)


def test_build_dense_search_param_by_family() -> None:
    """验证查询期参数按索引家族分别产出 nprobe / ef / 空字典。

    Returns:
        None；断言失败时由 pytest 报告参数键或数值不符。
    """
    assert build_dense_search_param("IVF_SQ8", 10, nprobe=7) == {"nprobe": 7}
    assert build_dense_search_param("IVF_PQ", 10, nprobe=0) == {"nprobe": 1}
    assert build_dense_search_param("FLAT", 10) == {}
    # hnsw_ef 低于召回量时自动抬到召回量，避免 Milvus 拒绝 ef < limit。
    assert build_dense_search_param("HNSW", 32, hnsw_ef=8) == {"ef": 32}
    assert build_dense_search_param("HNSW", 8, hnsw_ef=64) == {"ef": 64}


# ===========三、参数全量校验（本体元数据侧继续使用）==========
def test_validate_dense_params_rejects_invalid_metric() -> None:
    """验证非法度量方式被校验拦下。

    Returns:
        None；断言失败时由 pytest 报告未抛错的非法度量。
    """
    with pytest.raises(ValueError, match="metric_type"):
        validate_dense_params("IVF_SQ8", "COSIN")


def test_validate_dense_params_rejects_unknown_index_type() -> None:
    """验证未知索引类型在校验期即被拒绝。

    Returns:
        None；断言失败时由 pytest 报告未抛错的非法输入。
    """
    with pytest.raises(ValueError, match="dense_index_type"):
        validate_dense_params("ANNOY", "IP")


def test_validate_dense_params_rejects_pq_m_not_dividing_dim() -> None:
    """验证 pq_m 不整除稠密维度时被校验拦下（不等到 Milvus 报错）。

    Returns:
        None；断言失败时由 pytest 报告未抛错的 pq_m。
    """
    with pytest.raises(ValueError, match="pq_m"):
        validate_dense_params("IVF_PQ", "IP", nlist=64, pq_m=30)
    # 合法值（整除 1024）应通过。
    validate_dense_params("IVF_PQ", "IP", nlist=64, pq_m=DENSE_DIM // 32)


def test_validate_dense_params_rejects_out_of_range_numbers() -> None:
    """验证 pq_bits、HNSW M / efConstruction、nlist 越界被拦下。

    Returns:
        None；断言失败时由 pytest 报告漏检的越界参数。
    """
    with pytest.raises(ValueError, match="pq_bits"):
        validate_dense_params("IVF_PQ", "IP", nlist=64, pq_m=32, pq_bits=99)
    with pytest.raises(ValueError, match="hnsw_m"):
        validate_dense_params("HNSW", "IP", hnsw_m=0, ef_construction=200)
    with pytest.raises(ValueError, match="hnsw_ef_construction"):
        validate_dense_params("HNSW", "IP", hnsw_m=16, ef_construction=1)
    with pytest.raises(ValueError, match="nlist"):
        validate_dense_params("IVF_FLAT", "IP", nlist=0)


def test_validate_dense_params_rejects_nprobe_over_nlist() -> None:
    """验证手动模式下 nprobe 大于 nlist 被拦下。

    Returns:
        None；断言失败时由 pytest 报告漏检的 nprobe。
    """
    with pytest.raises(ValueError, match="nprobe"):
        validate_dense_params("IVF_SQ8", "IP", nlist=10, nprobe=20)
    validate_dense_params("IVF_SQ8", "IP", nlist=10, nprobe=10)


def test_validate_dense_params_ignores_other_family_params() -> None:
    """验证只校验与当前索引类型相关的参数族。

    Returns:
        None；断言失败时说明非相关家族参数被错误校验。
    """
    # FLAT 下即使给出非法的 PQ / HNSW 参数也不应报错（不会被使用）。
    validate_dense_params("FLAT", "L2", pq_m=30, hnsw_m=0, ef_construction=1)
