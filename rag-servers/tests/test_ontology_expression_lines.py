"""验证表达式两行渲染与规则全文三处调用点（公式行 + 引用明细行）。

主要 Input：构造的 expression / expressionAst 配置 dict、规则定义
（ruleConfig 顶层 / 分支 then / 执行结果 then）与 ModelIndex。
主要 Output：render_expression_lines 的组合覆盖断言与规则全文三处
「- 公式：」「- 引用明细：」行形态的通过报告。
"""

from ontology.element_text import render_element_text
from ontology.model import ModelIndex
from ontology.render import render_expression_lines
from ontology_fixtures import make_entity, make_model, make_property, make_rule


def _index() -> ModelIndex:
    """构造带属性的最小索引（供引用明细解析实体.属性展示）。

    Returns:
        模型索引（订单实体带金额属性）。
    """
    order = make_entity("OBJ_ORDER", "订单", attrs=[make_property("PROP_AMT", "金额")])
    return ModelIndex(make_model(entities=[order], relations=[]), "m")


# ===========一、render_expression_lines 组合==========
def test_expression_lines_formula_only() -> None:
    """只有字符串表达式时只出公式行。

    Returns:
        None；断言失败说明公式行缺失或引用明细行多余。
    """
    assert render_expression_lines({"expression": "a * b", "expressionAst": None}, None) == ["- 公式：a * b"]


def test_expression_lines_ast_only() -> None:
    """只有 AST 时只出引用明细行（携带实体与属性引用码）。

    Returns:
        None；断言失败说明引用明细行缺失或引用码丢失。
    """
    config = {"expression": None, "expressionAst": {"objectRefCode": "OBJ_ORDER", "propertyRefCode": "PROP_AMT"}}
    assert render_expression_lines(config, _index()) == ["- 引用明细：订单（OBJ_ORDER）.金额（PROP_AMT）"]


def test_expression_lines_both() -> None:
    """两者都有时公式行在前、引用明细行在后。

    Returns:
        None；断言失败说明两行顺序或内容不符规格。
    """
    config = {"expression": "qty * price", "expressionAst": {"function": "MAX", "arguments": [{"value": 1}]}}
    assert render_expression_lines(config, None) == ["- 公式：qty * price", "- 引用明细：MAX(1)"]


def test_expression_lines_neither() -> None:
    """两者都无或入参非 dict 时返回空列表。

    Returns:
        None；断言失败说明空配置产生了噪声行。
    """
    assert render_expression_lines({}, None) == []
    assert render_expression_lines({"expression": None, "expressionAst": None}, None) == []
    assert render_expression_lines(None, None) == []
    assert render_expression_lines("text", None) == []


# ===========二、规则全文三处调用点==========
def test_rule_config_expression_section_two_lines() -> None:
    """规则 ruleConfig 的「## 表达式」小节输出公式与引用明细两行。

    Returns:
        None；断言失败说明小节内未按两行形态渲染。
    """
    rule = make_rule("RULE_E", "表达式规则", ruleConfig={"expression": "qty * price", "expressionAst": {"value": 1}})
    content = render_element_text("rule", rule, None)
    assert "## 表达式\n- 公式：qty * price\n- 引用明细：1" in content


def test_rule_branch_expression_two_lines() -> None:
    """分支 then 的表达式在分支下逐行输出两行（两空格缩进）。

    Returns:
        None；断言失败说明分支表达式未按两行缩进形态渲染。
    """
    rule = make_rule(
        "RULE_B", "分支规则",
        ruleConfig={
            "branches": [{
                "name": "高额分支",
                "then": {
                    "expression": "amount * 0.9",
                    "expressionAst": {"objectRefCode": "OBJ_ORDER", "propertyRefCode": "PROP_AMT"},
                },
            }]
        },
    )
    content = render_element_text("rule", rule, _index())
    assert "  - 公式：amount * 0.9" in content
    assert "  - 引用明细：订单（OBJ_ORDER）.金额（PROP_AMT）" in content


def test_rule_then_expression_two_lines() -> None:
    """执行结果 then 的表达式输出公式与引用明细两行（无缩进）。

    Returns:
        None；断言失败说明执行结果表达式未按两行形态渲染。
    """
    rule = make_rule(
        "RULE_T", "执行结果规则",
        ruleConfig={"then": {"expression": "qty > 0", "expressionAst": {"value": True}}},
    )
    content = render_element_text("rule", rule, None)
    assert "- 公式：qty > 0" in content
    assert "- 引用明细：true" in content
