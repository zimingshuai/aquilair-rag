"""提供中文递归切分与语义模型切分能力。

主要 Input：待切分文本和分块参数。
主要 Output：按规则或语义边界拆分文本的切分器类。
"""

from typing import Any

from sources.documents.edu_text_spliter.edu_chinese_recursive_text_splitter import (
    ChineseRecursiveTextSplitter,
)

__all__ = ["AliTextSplitter", "ChineseRecursiveTextSplitter"]


# ===========一、可选模型延迟导出==========
def __getattr__(name: str) -> Any:
    """按需加载依赖 ModelScope 的语义切分器。

    Args:
        name: 调用方请求的包级公开名称。
    Returns:
        请求 ``AliTextSplitter`` 时返回对应切分器类。
    Raises:
        AttributeError: 请求名称不属于公开导出时抛出。
        ImportError: 使用语义切分器但未安装 ModelScope 时抛出。
    """
    if name == "AliTextSplitter":
        from sources.documents.edu_text_spliter.edu_model_text_spliter import AliTextSplitter

        return AliTextSplitter
    raise AttributeError(f"edu_text_spliter 包没有属性 {name!r}")
