"""Milvus 标量过滤表达式（``field == value`` 以 ``and`` 连接）的测试解析器。

主要 Input：测试替身收到的 Milvus 过滤表达式字符串。
主要 Output：``(字段名, 取值)`` 条件列表（字符串已反转义），供替身客户端
按行数据执行过滤。

只支持本体测试用到的表达式形态：字段名 + ``==`` + 双引号字符串或布尔
字面量，条件以 ``and`` 连接；其他形态一律抛 ``ValueError``，防止替身
静默放过未覆盖的表达式。
"""


# ===========一、表达式解析==========
def parse_filter(expression: str) -> list[tuple[str, object]]:
    """解析标量过滤表达式（仅 ``field == value`` 以 ``and`` 连接）。

    Args:
        expression: Milvus 标量过滤表达式。
    Returns:
        ``(字段名, 取值)`` 条件列表；字符串值已反转义反斜杠与双引号。
    Raises:
        ValueError: 表达式形态不受支持或字符串未闭合时抛出。
    """
    conditions: list[tuple[str, object]] = []
    index = 0
    length = len(expression)
    while index < length:
        while index < length and expression[index] == " ":
            index += 1
        if index >= length:
            break
        start = index
        while index < length and (expression[index].isalnum() or expression[index] == "_"):
            index += 1
        field = expression[start:index]
        index = _skip_spaces(expression, index)
        if not field or expression[index:index + 2] != "==":
            raise ValueError(f"不支持的过滤表达式片段: {expression!r}")
        index = _skip_spaces(expression, index + 2)
        if index < length and expression[index] == '"':
            value, index = _read_quoted(expression, index + 1)
        else:
            value, index = _read_bool(expression, index)
        conditions.append((field, value))
        index = _skip_spaces(expression, index)
        if index < length:
            if not expression.startswith("and", index):
                raise ValueError(f"不支持的过滤连接词: {expression!r}")
            index += 3
    return conditions


# ===========二、字面量读取辅助==========
def _skip_spaces(text: str, index: int) -> int:
    """跳过表达式中的连续空格并返回新下标。"""
    while index < len(text) and text[index] == " ":
        index += 1
    return index


def _read_quoted(text: str, index: int) -> tuple[str, int]:
    """读取双引号字符串字面量并按反斜杠转义规则还原（返回文本与新下标）。"""
    chars: list[str] = []
    while index < len(text) and text[index] != '"':
        if text[index] == "\\":
            index += 1
            if index >= len(text):
                raise ValueError(f"字符串转义不完整: {text!r}")
        chars.append(text[index])
        index += 1
    if index >= len(text):
        raise ValueError(f"字符串未闭合: {text!r}")
    return "".join(chars), index + 1


def _read_bool(text: str, index: int) -> tuple[bool, int]:
    """读取布尔字面量 true / false（返回取值与新下标）。"""
    for literal, value in (("true", True), ("false", False)):
        if text.startswith(literal, index):
            return value, index + len(literal)
    raise ValueError(f"不支持的比较字面量: {text!r}")
