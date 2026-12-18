"""Milvus 标量过滤表达式的转义工具。

主要 Input：待嵌入表达式的标量值与字符串列表。
主要 Output：转义后的字符串值与 Milvus 表达式使用的 JSON 数组字符串。

本体检索的过滤表达式由 ``retrieval/ontology.py`` 按项目、元素类型与
启用状态拼接；本模块只负责值转义，防止值里的引号或反斜杠破坏表达式结构。
"""

import json


def escape_expr(value) -> str:
    """转义将嵌入 Milvus 表达式字符串值的反斜杠与双引号。

    Args:
        value: 待嵌入表达式的任意标量值。
    Returns:
        字符串化并完成转义后的文本。
    """
    return str(value).replace("\\", "\\\\").replace('"', '\\"')


def json_list(items: list[str]) -> str:
    """将字符串列表序列化为 Milvus 表达式使用的 JSON 数组。

    Args:
        items: 待序列化的字符串列表。
    Returns:
        正确转义后的 JSON 数组字符串。
    """
    return json.dumps(items, ensure_ascii=False)
