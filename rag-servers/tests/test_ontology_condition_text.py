"""验证二元条件项渲染与条件树未知键保真（按平台真实条件项形态校准）。

主要 Input：按真实结构构造的条件 dict（left / right 操作数、按列条件
单元）、嵌套条件组与 ontology_fixtures 构造的 ModelIndex。
主要 Output：render_condition / render_condition_group /
condition_extra_lines 在二元条件项、缺省连接、一元条件、表达式追加段
与操作数未知键保真等场景断言的通过报告。
"""

from ontology.element_text import condition_extra_lines
from ontology.model import ModelIndex
from ontology.render import render_condition, render_condition_group
from ontology_fixtures import make_entity, make_model, make_property, make_relation

# _LEFT_PROP：左操作数（订单.金额属性引用，真实条件项的典型形态）。
_LEFT_PROP = {"type": "property", "objectRefCode": "OBJ_ORDER", "propertyRefCode": "PROP_AMT"}


def _index() -> ModelIndex:
    """构造带实体 / 属性 / 关系的最小索引（供操作数引用解析）。

    Returns:
        模型索引（订单实体带金额属性、用户实体、订单归属用户关系）。
    """
    order = make_entity("OBJ_ORDER", "订单", attrs=[make_property("PROP_AMT", "金额")])
    user = make_entity("OBJ_USER", "用户")
    data = make_model(
        entities=[order, user],
        relations=[make_relation("REL_ORDER_USER", "订单归属", "OBJ_ORDER", "OBJ_USER")],
    )
    return ModelIndex(data, "m")


# ===========一、二元条件项==========
def test_binary_condition_constant_right() -> None:
    """验证二元条件项：左属性操作数 + 算子 + 常量右值。

    Returns:
        None；断言失败说明二元条件项没有按左右操作数渲染。
    """
    condition = {
        "left": dict(_LEFT_PROP),
        "operator": "gt",
        "right": {"type": "constant", "value": 100, "valueType": "integer"},
        "expression": None,
        "expressionAst": None,
    }
    assert render_condition(condition, _index()) == "订单（OBJ_ORDER）.金额（PROP_AMT） gt 100"


def test_binary_condition_entity_right() -> None:
    """验证二元条件项的实体右操作数经索引解析展示。

    Returns:
        None；断言失败说明右操作数引用没有被渲染。
    """
    condition = {
        "left": dict(_LEFT_PROP),
        "operator": "eq",
        "right": {"type": "entity", "objectRefCode": "OBJ_USER"},
        "expression": None,
        "expressionAst": None,
    }
    assert render_condition(condition, _index()) == "订单（OBJ_ORDER）.金额（PROP_AMT） eq 用户（OBJ_USER）"


def test_binary_condition_unary_not_empty() -> None:
    """验证一元条件项（not_empty）：右操作数为 null 时不产生尾随分隔。

    Returns:
        None；断言失败说明一元形态输出了多余分隔或 null 字样。
    """
    condition = {
        "left": {"type": "property", "propertyRefCode": "PROP_AMT"},
        "operator": "not_empty",
        "right": None,
        "expression": None,
        "expressionAst": None,
    }
    assert render_condition(condition, _index()) == "订单.金额（PROP_AMT） not_empty"


def test_binary_condition_relation_path_operand() -> None:
    """验证带 relationPath 的属性操作数渲染关系前缀。

    Returns:
        None；断言失败说明关系路径前缀丢失或解析错误。
    """
    condition = {
        "left": {
            "type": "property",
            "objectRefCode": "OBJ_ORDER",
            "propertyRefCode": "PROP_AMT",
            "relationPath": [{"relationRefCode": "REL_ORDER_USER"}],
        },
        "operator": "lt",
        "right": {"type": "constant", "value": 5},
        "expression": None,
        "expressionAst": None,
    }
    assert render_condition(condition, _index()) == (
        "[订单归属（REL_ORDER_USER）] 订单（OBJ_ORDER）.金额（PROP_AMT） lt 5"
    )


def test_binary_condition_missing_operator() -> None:
    """验证算子缺失时左右操作数以逗号连接（与二元 AST 缺省写法一致）。

    Returns:
        None；断言失败说明缺省连接写法不符规格。
    """
    assert render_condition({"left": {"value": 1}, "right": {"value": 2}}, None) == "1 , 2"
    assert render_condition({"left": {"value": 1}}, None) == "1"  # 无右操作数时不产生尾随连接符


def test_binary_condition_expression_extra_segment() -> None:
    """验证 expression / expressionAst 非空时在二元文本后追加表达式段。

    Returns:
        None；断言失败说明表达式信息被丢弃。
    """
    condition = {"left": {"value": 1}, "operator": "eq", "right": {"value": 2}, "expression": "1 == 2"}
    assert render_condition(condition, None) == "1 eq 2；表达式：1 == 2"
    # 只有 expressionAst 时该段走 render_ast 渲染
    condition_ast = {"left": {"value": 1}, "operator": "gt", "expressionAst": {"value": 9}}
    assert render_condition(condition_ast, None) == "1 gt；表达式：9"


# ===========二、条件组与按列条件单元==========
def test_nested_group_with_binary_condition() -> None:
    """验证嵌套条件组内的二元条件项正常递归渲染。

    Returns:
        None；断言失败说明嵌套组未按既有括号规则处理二元项。
    """
    group = {
        "logic": "and",
        "items": [
            {
                "left": dict(_LEFT_PROP),
                "operator": "eq",
                "right": {"value": "已下单"},
                "expression": None,
                "expressionAst": None,
            },
            {
                "logic": "or",
                "items": [
                    {
                        "left": {"type": "property", "propertyRefCode": "PROP_AMT"},
                        "operator": "not_empty",
                        "right": None,
                    },
                ],
            },
        ],
    }
    assert render_condition_group(group, _index()) == (
        "订单（OBJ_ORDER）.金额（PROP_AMT） eq 已下单 and (订单.金额（PROP_AMT） not_empty)"
    )


def test_column_condition_with_editor_mode_and_nulls() -> None:
    """验证按列条件单元（真实形态）：null 字段与 *EditorMode 不干扰渲染。

    Returns:
        None；断言失败说明编辑器状态字段或 null 字段泄漏进渲染文本。
    """
    condition = {
        "operator": "eq",
        "rightExpression": "true",
        "rightExpressionAst": {"type": "constant", "value": True},
        "rightEditorMode": "value",
        "expression": None,
        "expressionAst": None,
        "rangeStartEditorMode": None,
        "rangeEndEditorMode": None,
        "values": None,
    }
    assert render_condition(condition, None) == "eq true"


def test_column_condition_right_expression_ast_only() -> None:
    """验证按列条件单元仅带 rightExpressionAst 时渲染语法树。

    Returns:
        None；断言失败说明右侧语法树形态没有被渲染。
    """
    condition = {"operator": "gt", "rightExpressionAst": {"value": 42}}
    assert render_condition(condition, None) == "gt 42"


# ===========三、操作数未知键保真==========
def test_operand_unknown_keys_fidelity() -> None:
    """验证操作数上已知键之外的未知非空键仍进「条件附加字段」。

    Returns:
        None；断言失败说明操作数未知键被静默丢弃。
    """
    conditions = {
        "items": [
            {
                "left": {"type": "property", "objectRefCode": "OBJ_ORDER", "propertyRefCode": "PROP_AMT", "tag": "高危"},
                "operator": "eq",
                "right": {"type": "constant", "value": 1, "hint": "右值备注"},
                "expression": None,
                "expressionAst": None,
            }
        ]
    }
    extra = condition_extra_lines(conditions)
    assert extra.startswith("  - 条件附加字段：")  # 默认两空格缩进（与规则条件小节一致）
    assert '"path":"root.items[0].left","rest":{"tag":"高危"}' in extra
    assert '"path":"root.items[0].right","rest":{"hint":"右值备注"}' in extra
