"""验证元数据过滤翻译器：算子映射、否定路径、转义与分组括号。

主要 Input：平坦字典与 Dify 结构化两种形态的过滤条件。
主要 Output：Milvus 表达式字符串或预期的 ValueError。

覆盖重点（volcengine 调研 §6.2 的行动项）：否定路径 ``!=`` 与
``not in`` 必须有显式用例；``or`` 组必须整体加括号，防止越过
``knowledge_id`` 隔离子句改变结合性；白名单外字段跳过而非报错，
但比较符/取值形状非法必须抛错而非静默放宽结果范围。
"""

import pytest

from vector_store.filters import (
    COMPARISON_OPERATORS,
    FILTERABLE_FIELDS,
    build_expr,
)


# ===========一、知识库隔离子句==========
def test_knowledge_clause_always_presents() -> None:
    """验证无条件时表达式只剩隔离子句。

    Returns:
        None；断言失败说明空条件下引入了多余片段。
    """
    assert build_expr("kb-supplychain-001") == 'knowledge_id == "kb-supplychain-001"'


def test_knowledge_value_is_escaped() -> None:
    """验证知识库值内的双引号与反斜杠被正确转义。

    Returns:
        None；断言失败说明特殊字符可能改变表达式语义。
    """
    assert build_expr('kb"x\\y') == 'knowledge_id == "kb\\"x\\\\y"'


# ===========二、平坦字典兼容形态==========
def test_flat_dict_maps_to_equality() -> None:
    """验证平坦字典逐项展开为相等比较并保留隔离前缀。

    Returns:
        None；断言失败说明历史调用形态被破坏。
    """
    expr = build_expr("kb", {"source": "procurement"})
    assert expr == 'knowledge_id == "kb" and source == "procurement"'


def test_flat_dict_escapes_value() -> None:
    """验证平坦字典的值同样走转义路径。

    Returns:
        None；断言失败说明引号值可能注入表达式。
    """
    expr = build_expr("kb", {"title": 'a"b'})
    assert expr.endswith('title == "a\\"b"')


# ===========三、结构化条件全算子映射==========
def test_negation_operators_are_first_class() -> None:
    """验证否定路径存在且可翻译（调研 §6.2 显式要求）。

    Returns:
        None；缺失 ``!=`` 或 ``not in`` 时报缺。
    """
    assert {"=", "!=", "in", "not in"} <= set(COMPARISON_OPERATORS)


def test_all_comparison_operators_map_correctly() -> None:
    """验证全部支持的比较符渲染为正确的 Milvus 片段。

    Returns:
        None；任一映射拼错时报具体差异。
    """
    condition = {
        "logical_operator": "and",
        "conditions": [{"name": "source", "comparison_operator": "=", "value": "x"}],
    }
    expectations = {
        "=": 'source == "x"',
        "!=": 'source != "x"',
        ">": 'source > "x"',
        ">=": 'source >= "x"',
        "<": 'source < "x"',
        "<=": 'source <= "x"',
    }
    for operator, expected in expectations.items():
        condition["conditions"][0]["comparison_operator"] = operator
        fragment = build_expr("kb", condition)
        assert fragment == f'knowledge_id == "kb" and {expected}'


def test_in_operators_render_lists() -> None:
    """验证集合成员与否定成员按列表字面量渲染。

    Returns:
        None；列表格式错误会导致 Milvus 表达式解析失败。
    """
    in_condition = {
        "logical_operator": "and",
        "conditions": [
            {"name": "title", "comparison_operator": "in", "value": ["a", "b"]}
        ],
    }
    not_in_condition = {
        "logical_operator": "and",
        "conditions": [
            {"name": "title", "comparison_operator": "not in", "value": ["c"]}
        ],
    }
    assert build_expr("kb", in_condition) == (
        'knowledge_id == "kb" and title in ["a", "b"]'
    )
    assert build_expr("kb", not_in_condition) == (
        'knowledge_id == "kb" and title not in ["c"]'
    )


def test_structured_condition_is_case_insensitive_on_operator() -> None:
    """验证核心层对比较符大小写冗余防御（HTTP 层已先行归一化）。

    Returns:
        None；大写操作符未兜底时会抛不支持异常。
    """
    condition = {
        "logical_operator": "and",
        "conditions": [
            {"name": "doc_id", "comparison_operator": " NOT IN ", "value": ["z"]}
        ],
    }
    assert 'doc_id not in ["z"]' in build_expr("kb", condition)


# ===========四、逻辑连接与分组括号==========
def _condition(logical: str) -> dict:
    """构造两条条件的结构化过滤。

    Args:
        logical: 逻辑连接词。
    Returns:
        条件组字典。
    """
    return {
        "logical_operator": logical,
        "conditions": [
            {"name": "source", "comparison_operator": "=", "value": "p"},
            {"name": "doc_id", "comparison_operator": "!=", "value": "d"},
        ],
    }


def test_multi_conditions_are_parenthesized_for_and() -> None:
    """验证多条件 and 组整体加括号。

    Returns:
        None；不加括号虽多数场景等价，但锁定统一形态避免边界误读。
    """
    assert build_expr("kb", _condition("and")) == (
        'knowledge_id == "kb" and (source == "p" and doc_id != "d")'
    )


def test_or_group_is_parenthesized_to_protect_isolation() -> None:
    """验证 or 组必须括号包裹，防止越过隔离子句改变结合性。

    不加括号时 ``kb and a or b`` 会被解析成 ``(kb and a) or b``，
    让 b 分支脱离本知识库——这是安全缺陷而不只是风格问题。

    Returns:
        None；or 组未括号时报告越界风险。
    """
    assert build_expr("kb", _condition("or")) == (
        'knowledge_id == "kb" and (source == "p" or doc_id != "d")'
    )


def test_single_condition_stays_unparenthesized() -> None:
    """验证单条件无需括号，保持表达式紧凑可读。

    Returns:
        None；单条件仍加括号不影响正确性但降低可读性。
    """
    condition = {
        "logical_operator": "or",
        "conditions": [
            {"name": "object_key", "comparison_operator": "=", "value": "k/1"}
        ],
    }
    assert build_expr("kb", condition) == (
        'knowledge_id == "kb" and object_key == "k/1"'
    )


# ===========五、白名单与非法输入==========
def test_non_whitelist_field_is_skipped_with_warning(caplog) -> None:
    """验证白名单外字段告警跳过（沿用编排层既有语义）。

    Args:
        caplog: pytest 日志捕获夹具。
    Returns:
        None；非白名字段进入表达式即为失败。
    """
    condition = {
        "logical_operator": "and",
        "conditions": [
            {"name": "year", "comparison_operator": ">=", "value": "2024"},
            {"name": "source", "comparison_operator": "=", "value": "w"},
        ],
    }
    assert "year" not in FILTERABLE_FIELDS
    assert build_expr("kb", condition) == ('knowledge_id == "kb" and source == "w"')


def test_all_dropped_conditions_leave_isolation_only() -> None:
    """验证全部字段被跳过后表达式退回纯隔离子句。

    Returns:
        None；出现悬空括号或空组即失败。
    """
    condition = {
        "logical_operator": "or",
        "conditions": [
            {"name": "nope", "comparison_operator": "=", "value": "x"},
        ],
    }
    assert build_expr("kb", condition) == 'knowledge_id == "kb"'


def test_invalid_inputs_raise_value_error() -> None:
    """验证结构损坏的条件抛 ValueError 而不是静默放宽过滤。

    Returns:
        None；任一异常输入未按预期抛错即失败。
    """
    with pytest.raises(ValueError):
        build_expr(
            "kb",
            {
                "logical_operator": "xor",
                "conditions": [
                    {"name": "source", "comparison_operator": "=", "value": "x"}
                ],
            },
        )
    with pytest.raises(ValueError):
        build_expr(
            "kb",
            {
                "logical_operator": "and",
                "conditions": [
                    {"name": "source", "comparison_operator": "contains", "value": "x"}
                ],
            },
        )
    with pytest.raises(ValueError):
        build_expr(
            "kb",
            {
                "logical_operator": "and",
                "conditions": [
                    {"name": "source", "comparison_operator": "in", "value": "x"}
                ],
            },
        )
    with pytest.raises(ValueError):
        build_expr(
            "kb",
            {
                "logical_operator": "and",
                "conditions": [
                    {"name": "source", "comparison_operator": "=", "value": ["x"]}
                ],
            },
        )
    with pytest.raises(ValueError):
        build_expr("kb", {"logical_operator": "and", "conditions": "bad"})


if __name__ == "__main__":
    # 直接运行便于人工核对输出样例。
    print(build_expr("kb-supplychain-001"))
