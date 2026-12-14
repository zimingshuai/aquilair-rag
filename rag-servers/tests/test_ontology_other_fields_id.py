"""验证元素顶层平台内部主键 id 不进可读全文、嵌套结构 id 照常输出。

主要 Input：带顶层 ``id`` 的实体定义与带决策表（节点 / 输入输出列
``id`` 为业务标识）的规则定义。
主要 Output：render_element_text 对顶层 ``id`` 跳过（「## 其他字段」无
哨兵噪声）与嵌套 ``id`` 保留断言的通过报告。
"""

from ontology.element_text import render_element_text
from ontology_decision_fixtures import make_decision_node, make_input_column, make_output_column
from ontology_fixtures import make_entity, make_rule


def test_top_level_id_not_in_content() -> None:
    """元素顶层 ``id``（平台内部主键）不进全文，「其他字段」不再出现哨兵噪声。"""
    entity = make_entity("OBJ_A", "实体A", id="platform-uuid-1", description="示例描述")
    content = render_element_text("entity", entity, None)
    assert "- id：platform-uuid-1" not in content
    assert "platform-uuid-1" not in content  # 顶层主键整体不进全文
    assert "## 其他字段" not in content  # 仅剩 id 时无兜底小节
    assert "- 引用码：OBJ_A" in content  # 业务字段照常输出


def test_nested_id_kept_in_decision_content() -> None:
    """嵌套结构里的 ``id``（决策表节点与输入输出列标识）照常输出。"""
    node = make_decision_node(
        "NODE_ID_1", "分类节点",
        [make_input_column("INPUT_ID_1", "列甲", expression="1")],
        [make_output_column("OUTPUT_ID_1", "列乙", dataType="string")],
        [],
    )
    rule = make_rule("RULE_NID", "嵌套标识规则", ruleConfig={"decision": {"nodes": [node]}})
    content = render_element_text("rule", rule, None)
    assert "- 节点：分类节点（NODE_ID_1）" in content
    assert "  - 输入列：列甲（INPUT_ID_1）：1" in content
    assert "  - 输出列：列乙（OUTPUT_ID_1）：string" in content
