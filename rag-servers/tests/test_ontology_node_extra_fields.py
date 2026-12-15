"""验证动作、规则与决策表嵌套节点的未知键保真（R2 补齐）。

主要 Input：ontology_node_extra_fixtures 构造的带标记未知键的假动作 /
假规则 / 假决策表、ontology_fixtures 的 sample_model() 与 ModelIndex。
主要 Output：步骤对象、操作数、表达式语法树、决策表行内单元各层
保真行断言与干净数据无噪声断言的通过报告。
"""

from ontology.element_text import render_element_text
from ontology.element_text_decision import render_decision_lines
from ontology.element_text_extra import ast_extra_line, operand_extra_lines
from ontology.elements import build_elements
from ontology.model import ModelIndex
from ontology_fixtures import (
    make_action,
    make_algorithm,
    make_entity,
    make_function,
    make_model,
    make_property,
    make_relation,
    sample_model,
)
from ontology_node_extra_fixtures import (
    make_unknown_action,
    make_unknown_ast_rule,
    make_unknown_binding_rule,
    make_unknown_decision,
)


# ===========一、通用原语==========
def test_primitive_extra_line_shapes() -> None:
    """通用原语：非 dict / 无未知键返回空，subject 为空时省略括号段。"""
    assert operand_extra_lines(None) == []
    assert ast_extra_line("not-a-dict") == ""
    skipped = {"value": 1, "position": {"x": 1}, "valueEditorMode": "text"}
    assert ast_extra_line(skipped) == ""
    assert ast_extra_line({"value": 1, "extraTag": "EXTRA"}) == (
        '- 表达式附加字段：[{"path":"root","rest":{"extraTag":"EXTRA"}}]'
    )
    line = operand_extra_lines({"value": 1, "extraTag": "EXTRA"}, "  ", subject="demoParam")
    assert line == ['  - 操作数附加字段（demoParam）：[{"path":"root","rest":{"extraTag":"EXTRA"}}]']


# ===========二、动作步骤与操作数==========
def _action_with_index() -> tuple[dict, ModelIndex]:
    """构造带演示引用的动作索引（实体 / 属性 / 关系 / 算法 / 函数齐备）。

    Returns:
        (动作 dict, 模型索引)。
    """
    action = make_unknown_action()
    stock = make_entity(
        "OBJ_DEMO_STOCK", "演示库存", attrs=[make_property("PROP_DEMO_QTY", "演示数量")]
    )
    data = make_model(
        entities=[stock],
        relations=[make_relation("REL_DEMO_STORE", "演示门店关系", "OBJ_DEMO_STOCK", "OBJ_DEMO_STOCK")],
        actions=[action],
        algorithms=[make_algorithm("ALGO_DEMO_PLAN", "演示算法")],
        functions=[make_function("FUNC_DEMO_CALCULATE", "演示函数")],
    )
    return action, ModelIndex(data, "m")


def test_action_step_and_operand_unknown_keys() -> None:
    """动作：步骤对象、data / notification / 函数与算法映射操作数未知键保真。"""
    action, index = _action_with_index()
    content = render_element_text("action", action, index)
    lines = content.splitlines()
    # 步骤对象自身未知键：已知类型步骤下追加「其余」行
    assert '  - 其余：{"stepTag":"STEP_MARK_DATA"}' in content
    assert '  - 其余：{"stepTag":"STEP_MARK_NOTIFY"}' in content
    assert '  - 其余：{"stepTag":"STEP_MARK_FUNCTION"}' in content
    assert '  - 其余：{"stepTag":"STEP_MARK_ALGORITHM"}' in content
    # data 步骤 assignValue 操作数未知键（含 relationPath 段定位）
    assert '"path":"root","rest":{"operandTag":"OPERAND_MARK_DATA"}' in content
    assert '"path":"root.relationPath[0]","rest":{"pathTag":"PATH_MARK_DATA"}' in content
    # 顺序：赋值行 → 操作数附加字段行 → 赋值项既有「其余」行
    assign_index = next(i for i, line in enumerate(lines) if "  - 赋值：" in line)
    operand_extra_index = next(i for i, line in enumerate(lines) if "OPERAND_MARK_DATA" in line)
    assignment_rest_index = next(i for i, line in enumerate(lines) if "ASSIGNMENT_REST_MARK" in line)
    assert assign_index < operand_extra_index < assignment_rest_index
    # notification 收件人与内容操作数未知键
    assert '"path":"root","rest":{"recipientTag":"RECIPIENT_MARK"}' in content
    assert '"path":"root","rest":{"contentTag":"CONTENT_MARK"}' in content
    # function / algorithm 入参映射来源操作数（subject 为 inputName）
    assert '  - 操作数附加字段（demoInput）：' in content
    assert '"path":"root","rest":{"sourceTag":"SOURCE_MARK_FUNCTION"}' in content
    assert "  - 操作数附加字段（demoAlgoInput）：" in content
    assert '"path":"root","rest":{"sourceTag":"SOURCE_MARK_ALGORITHM"}' in content
    # 顺序：入参行 → 操作数附加字段行 → 映射项既有「其余」行
    mapping_index = next(i for i, line in enumerate(lines) if "  - 入参：demoInput ← $demoQty" in line)
    mapping_extra_index = next(i for i, line in enumerate(lines) if "SOURCE_MARK_FUNCTION" in line)
    mapping_rest_index = next(i for i, line in enumerate(lines) if "MAPPING_REST_MARK" in line)
    assert mapping_index < mapping_extra_index < mapping_rest_index


# ===========三、规则参数映射与表达式语法树==========
def test_rule_binding_operand_unknown_keys_with_param_subject() -> None:
    """规则参数映射来源操作数未知键：每个映射一行并带 paramName 定位。"""
    rule = make_unknown_binding_rule()
    action = make_action("ACT_DEMO_ALL", "演示动作")
    data = make_model(
        entities=[make_entity("OBJ_DEMO_A", "演示实体A")], relations=[], rules=[rule], actions=[action]
    )
    content = render_element_text("rule", rule, ModelIndex(data, "m"))
    lines = content.splitlines()
    assert "  - 操作数附加字段（$demoParam）：" in content
    assert '"path":"root","rest":{"sourceTag":"BIND_MARK_FIRST"}' in content
    assert "  - 操作数附加字段（$otherParam）：" in content
    assert '"path":"root","rest":{"sourceTag":"BIND_MARK_SECOND"}' in content
    # 两个映射各占一行（靠 subject 区分）
    extra_lines = [line for line in lines if line.startswith("  - 操作数附加字段（")]
    assert len(extra_lines) == 2


def test_rule_expression_ast_unknown_keys_three_locations() -> None:
    """规则表达式语法树未知键：根 / 左子树左子树 / arguments / relationPath 三段位置。"""
    rule = make_unknown_ast_rule()
    order = make_entity(
        "OBJ_DEMO_ORDER", "演示订单", attrs=[make_property("PROP_DEMO_AMOUNT", "演示金额")]
    )
    relation = make_relation("REL_DEMO_OWNER", "演示归属关系", "OBJ_DEMO_ORDER", "OBJ_DEMO_ORDER")
    data = make_model(entities=[order], relations=[relation], rules=[rule])
    content = render_element_text("rule", rule, ModelIndex(data, "m"))
    lines = content.splitlines()
    # 规则表达式小节（空前缀）
    section_extra = next(
        line for line in lines if line.startswith("- 表达式附加字段：") and "AST_ROOT_MARK" in line
    )
    assert '"path":"root","rest":{"rootTag":"AST_ROOT_MARK"}' in section_extra
    assert '"path":"root.left.left","rest":{"leftLeftTag":"AST_LEFT_LEFT_MARK"}' in section_extra
    assert '"path":"root.right.arguments[0]","rest":{"argumentTag":"AST_ARGUMENT_MARK"}' in section_extra
    assert (
        '"path":"root.right.arguments[1].relationPath[0]","rest":{"pathTag":"AST_PATH_MARK"}'
        in section_extra
    )
    # 分支内（两空格缩进）
    branch_extra = next(
        line for line in lines if line.startswith("  - 表达式附加字段：") and "BRANCH_AST_MARK" in line
    )
    assert '"path":"root","rest":{"branchTag":"BRANCH_AST_MARK"}' in branch_extra
    # 执行结果 then（与公式行同空前缀）
    then_extra = next(
        line for line in lines if line.startswith("- 表达式附加字段：") and "THEN_AST_MARK" in line
    )
    assert '"path":"root.arguments[0]","rest":{"thenTag":"THEN_AST_MARK"}' in then_extra
    # 附加字段行位于各小节既有表达式行之后
    section_start = lines.index("## 表达式")
    reference_index = next(
        i for i, line in enumerate(lines) if i > section_start and line.startswith("- 引用明细：")
    )
    assert reference_index < lines.index(section_extra)
    assert lines.index("  - 公式：demo_amount * 0.9") < lines.index(branch_extra)
    assert lines.index("- 公式：demo_qty > 0") < lines.index(then_extra)


# ===========四、决策表输入列与行内单元==========
def test_decision_input_ast_and_row_unit_unknown_keys() -> None:
    """决策表：输入列 AST、行内条件 / 结果单元 AST 未知键与「其余（列名）」定位。"""
    decision = make_unknown_decision()
    order = make_entity(
        "OBJ_DEMO_ORDER", "演示订单", attrs=[make_property("PROP_DEMO_AMOUNT", "演示金额")]
    )
    lines = render_decision_lines(decision, ModelIndex(make_model(entities=[order], relations=[]), "m"))
    # 输入列语法树未知键（四空格缩进）
    input_extra = next(line for line in lines if line.startswith("    - 表达式附加字段："))
    assert '"path":"root","rest":{"inputAstTag":"INPUT_AST_MARK"}' in input_extra
    # 行内条件单元右值 AST 与表达式 AST 各有附加字段行（同列名两行）
    cond_extra = [line for line in lines if line.startswith("  - 条件附加字段（示例金额）：")]
    assert len(cond_extra) == 2
    assert "RIGHT_AST_MARK" in cond_extra[0]
    assert "CONDITION_EXPR_MARK" in cond_extra[1]
    # 结果单元表达式 AST 附加字段行
    result_extra = next(line for line in lines if line.startswith("  - 结果附加字段（示例状态）："))
    assert "RESULT_AST_MARK" in result_extra
    # 「其余（列名）」定位行与找不到列时原样输出列 ID
    assert '  - 其余（示例金额）：{"customCond":"条件备注"}' in lines
    assert '  - 其余（示例状态）：{"customResult":"结果备注"}' in lines
    assert '  - 其余（INPUT_NOT_DEFINED）：{"missingTag":"MISSING_COL_MARK"}' in lines
    assert '  - 其余：{"rowTag":"ROW_MARK"}' in lines
    # 顺序：第 1 行 → 各单元「其余（列名）」 → 附加字段 → 行对象「其余」 → 第 2 行
    first_row = next(i for i, line in enumerate(lines) if line.startswith("  - 第 1 行："))
    second_row = next(i for i, line in enumerate(lines) if line.startswith("  - 第 2 行："))
    cond_rest = lines.index('  - 其余（示例金额）：{"customCond":"条件备注"}')
    result_rest = lines.index('  - 其余（示例状态）：{"customResult":"结果备注"}')
    cond_extra_index = lines.index(cond_extra[0])
    result_extra_index = lines.index(result_extra)
    row_rest = lines.index('  - 其余：{"rowTag":"ROW_MARK"}')
    assert first_row < cond_rest < result_rest < cond_extra_index
    assert cond_extra_index < lines.index(cond_extra[1]) < result_extra_index
    assert result_extra_index < row_rest < second_row


# ===========五、干净数据无噪声回归==========
def test_sample_model_has_no_extra_field_noise() -> None:
    """sample_model() 七类元素全文与检索文本均不出现附加字段与「其余（」。"""
    elements = build_elements(ModelIndex(sample_model(), "m"))
    assert {item["element_type"] for item in elements} == {
        "entity", "property", "relation", "rule", "action", "algorithm", "function",
    }
    for item in elements:
        for key in ("content", "search_text"):
            assert "附加字段" not in item[key], f"{item['ref_code']} {key}"
            assert "其余（" not in item[key], f"{item['ref_code']} {key}"
