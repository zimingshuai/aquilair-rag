"""验证 config.ini 调参项的 fail-fast 校验。

主要 Input：临时写入的最小 INI 配置文件。
主要 Output：非法枚举值与非法数值触发 ``ValueError`` 的验证结果。

覆盖口径：``fusion_strategy`` 拼错必须报错而不是静默回退 weighted（否则
调参实验会得出错误结论）；索引调参时代与文档链路下线后，相关配置属性
不再存在（调用方误用能立刻暴露）。稠密度量的枚举校验属于本体配置
（见 ``test_ontology_config.py``）。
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


def test_retired_attributes_removed() -> None:
    """验证已下线的配置属性（索引调参项、文档链路、评估）不再存在于 ``Config``。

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
        "METRIC_TYPE",
        "PARENT_CHUNK_SIZE",
        "CHILD_CHUNK_SIZE",
        "PARENT_SPLIT_STRATEGY",
        "RETRIEVAL_K",
        "RECALL_RATIO",
        "MILVUS_DATABASE_NAME",
        "MILVUS_COLLECTION_NAME",
        "MINIO_ENDPOINT",
        "SYNC_ENABLED",
        "ARK_ENDPOINT",
        "LLM_MODEL",
        "MAX_UPLOAD_MB",
        "EVAL_MAX_RECORDS",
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


# ===========四、数值项 fail-fast==========
def test_non_positive_numbers_raise(tmp_path) -> None:
    """验证 rrf_k 须为正数。

    Returns:
        None；断言失败说明非正数被接受。
    """
    with pytest.raises(ValueError, match="rrf_k"):
        Config(_write_config(tmp_path, "rrf_k = 0"))


def test_zero_weights_raise(tmp_path) -> None:
    """验证稠密与稀疏权重不可同时为 0，也不可为负。

    Returns:
        None；断言失败说明会构造出无意义的融合器。
    """
    with pytest.raises(ValueError, match="同时为 0"):
        Config(_write_config(tmp_path, "dense_weight = 0\nsparse_weight = 0"))
    with pytest.raises(ValueError, match="不可为负"):
        Config(_write_config(tmp_path, "sparse_weight = -0.5"))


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
