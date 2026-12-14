"""验证规则检索文本新增的结构信号行（条件 / 分支 / 决策表）。

主要 Input：ontology_fixtures 与 ontology_decision_fixtures 构造的规则
定义（ruleConfig 带 conditions / branches / decision 的组合）与 ModelIndex。
主要 Output：rule_search_text 三行各自「有则输出、无则不输出」与多节点
决策表形态断言的通过报告。
"""

from ontology.element_text import render_element_search_text
from ontology.model import ModelIndex
from ontology_decision_fixtures import make_decision_node, make_input_column, make_output_column, sample_decision
from ontology_fixtures import make_action, make_entity, make_model, make_rule


def _index() -> ModelIndex:
    """构造最小索引（订单实体带金额属性，供条件引用解析）。"""
    order = make_entity("OBJ_ORDER", "订单", attrs=[{"refCode": "PROP_AMT", "name": "金额", "type": "double"}])
    return ModelIndex(make_model(entities=[order], relations=[]), "m")


def _search(rule: dict, index: ModelIndex | None) -> str:
    """渲染规则检索文本的辅助（动作 ACT_A 随模型注册以便绑定动作解析）。"""
    data = make_model(
        entities=[make_entity("OBJ_ORDER", "订单", attrs=[{"refCode": "PROP_AMT", "name": "金额", "type": "double"}])],
        relations=[],
        rules=[rule],
        actions=[make_action("ACT_A", "动作A")],
    )
    return render_element_search_text("rule", rule, ModelIndex(data, "m") if index is None else index)


# ===========一、三行有则输出==========
def test_rule_search_text_condition_line() -> None:
    """ruleConfig 带条件时输出「条件：」行（经索引解析引用）。"""
    rule = make_rule(
        "RULE_SC", "信号条件规则",
        ruleConfig={
            "conditions": {
                "items": [
                    {
                        "left": {"objectRefCode": "OBJ_ORDER", "propertyRefCode": "PROP_AMT"},
                        "operator": "gt",
                        "right": {"value": 0},
                        "expression": None,
                        "expressionAst": None,
                    }
                ]
            }
        },
    )
    text = _search(rule, _index())
    assert "条件：订单（OBJ_ORDER）.金额（PROP_AMT） gt 0" in text


def test_rule_search_text_branch_line() -> None:
    """ruleConfig 带分支时输出「分支：」行（无条件分支只写分支名）。"""
    rule = make_rule(
        "RULE_SB", "信号分支规则",
        ruleConfig={
            "branches": [
                {"name": "高额分支", "conditions": {"items": [{"expression": "amount > 100"}]}},
                {"name": "兜底分支"},
            ]
        },
    )
    text = _search(rule, None)
    assert "分支：高额分支（amount > 100）；兜底分支" in text


def test_rule_search_text_decision_line_single_node() -> None:
    """单节点决策表输出「决策表：节点 <名>；输入：…；输出：…」形态。"""
    rule = make_rule("RULE_SD", "信号决策规则", ruleConfig={"decision": sample_decision()})
    text = _search(rule, None)
    assert "决策表：节点 订单分类；输入：金额、引用等级；输出：状态" in text


def test_rule_search_text_decision_line_multi_node() -> None:
    """多节点决策表各节点括号包输入 / 输出段，节点间用「；」连接。"""
    decision = {
        "objectRefCode": "OBJ_ORDER",
        "nodes": [
            make_decision_node(
                "NODE_1", "分类节点",
                [make_input_column("INPUT_A", "列甲", expression="1")],
                [make_output_column("OUTPUT_B", "列乙", dataType="string")],
                [],
            ),
            make_decision_node(
                "NODE_2", "兜底节点",
                [],
                [make_output_column("OUTPUT_C", "列丙")],
                [],
            ),
        ],
    }
    rule = make_rule("RULE_DM", "多节点决策规则", ruleConfig={"decision": decision})
    text = _search(rule, None)
    assert "决策表：节点 分类节点（输入：列甲；输出：列乙）；节点 兜底节点（输出：列丙）" in text


# ===========二、三行无则不输出==========
def test_rule_search_text_without_structure_signals() -> None:
    """ruleConfig 只有 then 时三行均不出现，既有行保持不变。"""
    rule = make_rule(
        "RULE_P", "纯动作规则", ruleType="trigger", ruleConfig={"then": {"actions": [{"actionRefCode": "ACT_A"}]}}
    )
    text = _search(rule, None)
    assert "条件：" not in text
    assert "分支：" not in text
    assert "决策表：" not in text
    assert "绑定动作：动作A" in text


def test_rule_search_text_structure_lines_order() -> None:
    """三行按条件、分支、决策表顺序追加在绑定动作行之后。"""
    rule = make_rule(
        "RULE_ALL", "全信号规则",
        ruleConfig={
            "conditions": {"items": [{"expression": "a > 1"}]},
            "branches": [{"name": "高额分支", "conditions": {"items": [{"expression": "amount > 100"}]}}],
            "decision": sample_decision(),
            "then": {"actions": [{"actionRefCode": "ACT_A"}]},
        },
    )
    lines = _search(rule, None).splitlines()
    assert lines[-4] == "绑定动作：动作A"
    assert lines[-3].startswith("条件：")
    assert lines[-2].startswith("分支：")
    assert lines[-1].startswith("决策表：节点 订单分类；输入：金额、引用等级；输出：状态")
