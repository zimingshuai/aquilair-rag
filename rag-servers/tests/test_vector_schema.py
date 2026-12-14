"""验证稠密索引参数的构造、校验与 IVF 动态规则。

主要 Input：5 种索引类型、3 种度量方式与各家族专属参数。
主要 Output：建索引配置、查询期参数与非法参数的报错行为验证结果。

覆盖审查提出的缺口：索引参数构造（FLAT/IVF_FLAT/IVF_SQ8/IVF_PQ/HNSW）、
metric 枚举、删除旧索引前的全量本地校验（pq_m 整除、pq_bits/HNSW 区间、
nlist/nprobe 关系）。
"""

import pytest

from core.vector_schema import (
    DENSE_DIM,
    VALID_DENSE_INDEX_TYPES,
    VALID_METRIC_TYPES,
    build_dense_index,
    build_dense_search_param,
    compute_ivf_params,
    validate_dense_params,
)


# ===========一、建索引参数构造==========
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


# ===========二、查询期参数构造==========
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


# ===========三、参数全量校验==========
def test_validate_dense_params_rejects_invalid_metric() -> None:
    """验证非法度量方式被校验拦下。

    Returns:
        None；断言失败时由 pytest 报告未抛错的非法度量。
    """
    with pytest.raises(ValueError, match="metric_type"):
        validate_dense_params("IVF_SQ8", "COSIN")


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


# ===========四、IVF 动态规则==========
def test_compute_ivf_params_empty_and_scaling() -> None:
    """验证空集合走保守默认，非空集合遵循 scale×√N 与每簇点数保护。

    Returns:
        None；断言失败时由 pytest 报告偏离规则的取值。
    """
    assert compute_ivf_params(0) == (10, 2)
    nlist, nprobe = compute_ivf_params(10000)
    # 4×√10000 = 400，且 10000//10 = 1000 不构成约束。
    assert nlist == 400
    assert nprobe == 60
    # 小库受"每簇 ≥10 点"保护：100 条最多 10 簇。
    assert compute_ivf_params(100)[0] == 10


def test_compute_ivf_params_honours_injected_rule() -> None:
    """验证 config.ini 注入的规则系数生效（不再是代码硬编码）。

    Returns:
        None；断言失败时说明注入参数未被使用。
    """
    nlist, nprobe = compute_ivf_params(
        10000, list_scale=8.0, points_per_list=5, max_nlist=4096, nprobe_ratio=0.5
    )
    assert nlist == 800
    assert nprobe == 400
    # max_nlist 硬顶生效。
    assert compute_ivf_params(10000, max_nlist=100)[0] == 100
