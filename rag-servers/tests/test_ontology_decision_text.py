"""验证决策表可读行渲染：输入输出列、数据行、引用明细与各层未知键保真。

主要 Input：ontology_decision_fixtures 构造的决策表假数据（含
decisionRef 输入列、枚举输出列、三类右值）与 ontology_fixtures 的
ModelIndex。
主要 Output：render_decision_lines 的行形态断言、各层未知键「其余」行、
非 dict 整体保真与规则全文「## 决策表」小节的通过报告。
"""

from ontology.element_text import render_element_text
from ontology.element_text_decision import render_decision_lines
from ontology.model import ModelIndex
from ontology_decision_fixtures import make_decision_node, make_input_column, make_output_column, sample_decision
from ontology_fixtures import make_entity, make_model, make_property, make_rule


def _index() -> ModelIndex:
    """构造带决策对象与属性的最小索引（供决策对象与引用明细解析）。

    Returns:
        模型索引（订单实体带金额属性）。
    """
    order = make_entity("OBJ_ORDER", "订单", attrs=[make_property("PROP_AMT", "金额")])
    return ModelIndex(make_model(entities=[order], relations=[]), "m")


# ===========一、决策表完整渲染==========
def test_sample_decision_renders_columns_and_rows() -> None:
    """示例决策表：决策对象、节点、输入列（含引用明细）、输出列与三行。"""
    lines = render_decision_lines(sample_decision(), _index())
    assert lines[0] == "- 决策对象：订单（OBJ_ORDER）"
    assert lines[1] == "- 节点：订单分类（NODE_1）"
    # 字符串公式占头行，AST 引用明细行补充引用码
    assert "  - 输入列：金额（INPUT_AMT）：[订单.金额]" in lines
    assert "    - 引用明细：订单（OBJ_ORDER）.金额（PROP_AMT）" in lines
    # decisionRef 输入列：无字符串公式时头行改放 AST 渲染，不重复出明细行
    assert "  - 输入列：引用等级（INPUT_LEVEL）：决策节点(NODE_9 / RULE_OTHER / OUTPUT_GRADE)" in lines
    assert "  - 输出列：状态（OUTPUT_STATUS）：string" in lines
    assert '    - 枚举选项：["已取消","已确认"]' in lines
    # 三行数据：算子原样（any 不翻译），三类右值按取值顺序渲染
    assert "  - 第 1 行：金额 gt 100；引用等级 any → 状态 = 已确认" in lines
    assert "  - 第 2 行：金额 eq 50 → 状态 = 已取消" in lines
    assert "  - 第 3 行：金额 in [A, B] → 状态 = 待定" in lines


def test_decision_row_without_conditions_or_results() -> None:
    """行只带条件或缺结果时按现有部分渲染，不产生空段噪声。"""
    node = make_decision_node(
        "NODE_2", "仅条件节点",
        [make_input_column("INPUT_A", "列甲", expression="1")],
        [make_output_column("OUTPUT_B", "列乙", dataType="boolean")],
        [{"conditions": {"INPUT_A": {"operator": "not_empty"}}}],
    )
    lines = render_decision_lines({"nodes": [node]}, None)
    assert "  - 输入列：列甲（INPUT_A）：1" in lines
    assert "  - 输出列：列乙（OUTPUT_B）：boolean" in lines
    assert "  - 第 1 行：列甲 not_empty" in lines  # 无结果时不输出箭头段


def test_decision_column_id_fallback_to_raw() -> None:
    """行条件 / 结果的列 ID 在列定义缺失时原样输出 ID。"""
    node = make_decision_node(
        "NODE_3", "缺列节点", [], [],
        [{"conditions": {"INPUT_GONE": {"operator": "eq", "rightExpression": "1"}}}],
    )
    lines = render_decision_lines({"nodes": [node]}, None)
    assert "  - 第 1 行：INPUT_GONE eq 1" in lines


# ===========二、未知键与非 dict 保真==========
def test_decision_unknown_keys_fidelity() -> None:
    """node / output / 条件单元三层的未知非空键以「其余」行保真（对齐缩进）。"""
    decision = sample_decision()
    node = decision["nodes"][0]
    node["customNode"] = "节点备注"  # node 层未知键
    node["outputs"][0]["customOut"] = "输出备注"  # output 层未知键
    node["rows"][0]["conditions"]["INPUT_AMT"]["customCond"] = "条件备注"  # 条件单元层未知键
    content = "\n".join(render_decision_lines(decision, _index()))
    assert '- 其余：{"customNode":"节点备注"}' in content  # node 层（无缩进）
    assert '  - 其余：{"customOut":"输出备注"}' in content  # output 层（两空格）
    assert '  - 其余（金额）：{"customCond":"条件备注"}' in content  # 条件单元层（列名定位）


def test_decision_non_dict_parts_fidelity() -> None:
    """非 dict 的 node / input / output / row 以紧凑 JSON 保真为一行。"""
    decision = {
        "objectRefCode": None,
        "nodes": [
            42,  # 非 dict 节点
            {
                "id": "NODE_OK", "name": "混合节点", "rows": ["坏行"],
                "inputs": ["坏输入"], "outputs": [{"id": "OUT_OK", "name": "好输出"}],
            },
        ],
    }
    lines = render_decision_lines(decision, None)
    assert "- 42" in lines  # 非 dict 节点保真
    assert "  - \"坏输入\"" in lines  # 非 dict 输入列保真
    assert "  - 输出列：好输出（OUT_OK）" in lines  # dataType 缺失只留名称段
    assert "  - 第 1 行：\"坏行\"" in lines  # 非 dict 数据行保真


def test_decision_non_dict_fidelity() -> None:
    """decision 整体非 dict 时以紧凑 JSON 保真为一行。"""
    assert render_decision_lines("raw decision", None) == ['"raw decision"']
    assert render_decision_lines(7, None) == ["7"]
    assert render_decision_lines(None, None) == ["null"]


# ===========三、规则全文决策表小节==========
def test_rule_text_decision_section() -> None:
    """规则全文「## 决策表」小节输出可读行（标题由小节输出，渲染行不含标题）。"""
    rule = make_rule("RULE_D", "决策规则", ruleConfig={"decision": sample_decision()})
    data = make_model(entities=[make_entity("OBJ_ORDER", "订单", attrs=[make_property("PROP_AMT", "金额")])], relations=[])
    content = render_element_text("rule", rule, ModelIndex(data, "m"))
    assert "## 决策表" in content
    assert "- 决策对象：订单（OBJ_ORDER）" in content  # 决策对象经索引解析
    assert "- 决策对象：" in content and '"objectRefCode"' not in content  # 不再是紧凑 JSON
    assert "  - 第 1 行：金额 gt 100；引用等级 any → 状态 = 已确认" in content


def test_rule_text_decision_object_ref_without_index() -> None:
    """无索引时决策对象引用码原样展示。"""
    rule = make_rule("RULE_D2", "无索引决策规则", ruleConfig={"decision": sample_decision()})
    content = render_element_text("rule", rule, None)
    assert "- 决策对象：OBJ_ORDER" in content
