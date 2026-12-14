"""验证 RAG 分块配置满足切分器约束。

主要 Input：项目默认 ``config.ini``。
主要 Output：父子块重叠长度均小于对应分块大小的验证结果。
"""

from base.config import Config


# ===========一、分块配置验证==========
def test_chunk_overlap_is_smaller_than_chunk_size() -> None:
    """验证父子块重叠长度不会触发 LangChain 参数异常。

    Returns:
        None；断言失败时由 pytest 报告不合法的分块配置。
    """
    # config：从项目默认配置文件读取的分块参数。
    config = Config()

    assert config.PARENT_OVERLAP < config.PARENT_CHUNK_SIZE
    assert config.CHILD_OVERLAP < config.CHILD_CHUNK_SIZE
