"""验证 config.ini 调参项的 fail-fast 校验。

主要 Input：临时写入的最小 INI 配置文件。
主要 Output：非法枚举值与非法数值触发 ``ValueError`` 的验证结果。

覆盖口径：``fusion_strategy`` 拼错必须报错而不是静默回退 weighted（否则
调参实验会得出错误结论）；``metric_type`` 枚举（IP/COSINE/L2）合法；
索引调参时代已结束——固定 AUTOINDEX/SPARSE_INVERTED_INDEX 后相关配置
属性不再存在。
"""

import pytest

from base.config import Config


# ===========一、测试辅助==========
def _write_config(
    tmp_path, retrieval_lines: str, embedding_lines: str = ""
) -> str:
    """写出含 [retrieval] 段（可选 [embedding] 段）的临时配置文件。

    Args:
        tmp_path: pytest 提供的临时目录。
        retrieval_lines: 追加到 ``[retrieval]`` 段内的配置行。
        embedding_lines: 追加到 ``[embedding]`` 段内的配置行；为空不写该段。
    Returns:
        临时配置文件的绝对路径字符串。
    """
    content = f"[retrieval]\n{retrieval_lines}\n"
    if embedding_lines:
        content += f"\n[embedding]\n{embedding_lines}\n"
    path = tmp_path / "config.ini"
    path.write_text(content, encoding="utf-8")
    return str(path)


# ===========二、默认配置==========
def test_project_config_passes_validation() -> None:
    """验证项目默认 config.ini 通过全部校验。

    Returns:
        None；断言失败说明线上默认配置本身不合法。
    """
    config = Config()
    assert config.FUSION_STRATEGY in ("weighted", "rrf")
    assert config.METRIC_TYPE in ("IP", "COSINE", "L2")


def test_index_tuning_attributes_removed() -> None:
    """验证索引调参时代的 Config 属性已被移除。

    Returns:
        None；断言失败说明旧属性残留（调用方可能误用）。
    """
    config = Config()
    for gone in (
        "DENSE_INDEX_TYPE",
        "PQ_M",
        "PQ_BITS",
        "HNSW_M",
        "HNSW_EF_CONSTRUCTION",
        "HNSW_EF",
        "NLIST",
        "NPROBE",
        "IVF_AUTO",
        "IVF_LIST_SCALE",
        "IVF_POINTS_PER_LIST",
        "IVF_MAX_NLIST",
        "NPROBE_RATIO",
        "IVF_STALE_FACTOR",
        "NPROBE_CACHE_SECONDS",
        "INDEX_MISMATCH_ACTION",
    ):
        assert not hasattr(config, gone), gone


# ===========三、枚举项 fail-fast==========
def test_misspelled_fusion_strategy_raises(tmp_path) -> None:
    """验证 fusion_strategy 拼错时初始化即报错。

    Returns:
        None；断言失败说明拼错值仍被静默回退。
    """
    path = _write_config(tmp_path, "fusion_strategy = weigthed")
    with pytest.raises(ValueError, match="fusion_strategy"):
        Config(path)


def test_invalid_metric_type_raises(tmp_path) -> None:
    """验证 metric_type 取值非法时报错（稠密索引度量来源）。

    Returns:
        None；断言失败说明非法度量被接受。
    """
    path = _write_config(tmp_path, "metric_type = DOT")
    with pytest.raises(ValueError, match="metric_type"):
        Config(path)


def test_invalid_parent_split_strategy_raises(tmp_path) -> None:
    """验证父块切分策略取值非法时报错。

    Returns:
        None；断言失败说明非法策略被接受。
    """
    path = _write_config(tmp_path, "parent_split_strategy = smantic")
    with pytest.raises(ValueError, match="parent_split_strategy"):
        Config(path)


# ===========四、数值项 fail-fast==========
def test_non_positive_numbers_raise(tmp_path) -> None:
    """验证 retrieval_k / recall_ratio / max_sub_queries 等须为正数。

    Returns:
        None；断言失败说明非正数被接受。
    """
    for line in (
        "retrieval_k = 0",
        "recall_ratio = 0",
        "max_sub_queries = 0",
        "rrf_k = 0",
    ):
        with pytest.raises(ValueError):
            Config(_write_config(tmp_path, line))


def test_zero_weights_raise(tmp_path) -> None:
    """验证稠密与稀疏权重不可同时为 0，也不可为负。

    Returns:
        None；断言失败说明会构造出无意义的融合器。
    """
    with pytest.raises(ValueError, match="同时为 0"):
        Config(_write_config(tmp_path, "dense_weight = 0\nsparse_weight = 0"))
    with pytest.raises(ValueError, match="不可为负"):
        Config(_write_config(tmp_path, "sparse_weight = -0.5"))


def test_overlap_not_smaller_than_chunk_size_raises(tmp_path) -> None:
    """验证重叠长度 ≥ 分块大小时初始化即报错。

    Returns:
        None；断言失败说明非法切分参数要等到切分器才暴露。
    """
    with pytest.raises(ValueError, match="parent_overlap"):
        Config(_write_config(tmp_path, "parent_chunk_size = 100\nparent_overlap = 100"))
    with pytest.raises(ValueError, match="child_overlap"):
        Config(_write_config(tmp_path, "child_chunk_size = 100\nchild_overlap = 300"))


# ===========五、向量配置数值校验==========
def test_embedding_numeric_values_validated(tmp_path) -> None:
    """验证 embedding 段 timeout / max_workers / dimensions 非法值初始化即报错。

    Returns:
        None；断言失败说明非法向量配置未被拦截。
    """
    cases = (
        ("timeout_seconds = 0", "timeout_seconds"),
        ("max_workers = 0", "max_workers"),
        ("dimensions = -1", "dimensions"),
    )
    for line, field in cases:
        with pytest.raises(ValueError, match=field):
            Config(_write_config(tmp_path, "", embedding_lines=line))
