"""验证 Milvus 标量过滤表达式的值转义工具。

主要 Input：含反斜杠、双引号与中文的标量值与字符串列表。
主要 Output：转义后的字符串值与 JSON 数组字符串的断言结果。
"""

from vector_store.filters import escape_expr, json_list


# ===========一、值转义==========
def test_escape_expr_escapes_backslash_and_quotes() -> None:
    """反斜杠与双引号被转义，非字符串值先转成字符串。"""
    assert escape_expr(r'a"b\c') == r'a\"b\\c'
    assert escape_expr(42) == "42"


def test_json_list_keeps_chinese_and_escapes_inner_quotes() -> None:
    """列表序列化为 JSON 数组，中文原样保留，内部引号被转义。"""
    assert json_list(["规则一", 'a"b']) == r'["规则一", "a\"b"]'
    assert json_list([]) == "[]"
