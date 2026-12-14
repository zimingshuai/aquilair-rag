"""决策表测试夹具：构造贴合平台真实结构的决策表假数据。

主要 Input：各工厂函数传入的列 ID、名称、算子与表达式覆盖项。
主要 Output：决策表各层 dict 的构造工厂（输入列 / 输出列 / 条件与结果
单元 / 节点）与开箱可用的 sample_decision()（2 输入列 1 输出列 3 行）。
"""

from typing import Any


# ===========一、列与单元工厂==========
def make_input_column(column_id: str, name: str, **overrides: Any) -> dict:
    """构造决策表输入列（InputColumn）。

    Args:
        column_id: 输入列标识（业务 ID）。
        name: 输入列名称。
        **overrides: 覆盖默认值的其余字段（如 expression / expressionAst）。
    Returns:
        输入列 dict（expression 与 expressionAst 默认为 null）。
    """
    column = {"id": column_id, "name": name, "expression": None, "expressionAst": None}
    column.update(overrides)
    return column


def make_output_column(column_id: str, name: str, **overrides: Any) -> dict:
    """构造决策表输出列（OutputColumn）。

    Args:
        column_id: 输出列标识（业务 ID）。
        name: 输出列名称。
        **overrides: 覆盖默认值的其余字段（如 dataType / enumOptions）。
    Returns:
        输出列 dict。
    """
    column = {"id": column_id, "name": name}
    column.update(overrides)
    return column


def make_condition_unit(operator: str | None = None, **overrides: Any) -> dict:
    """构造按列条件单元（贴合真实形态：null 字段与 *EditorMode 齐备）。

    Args:
        operator: 条件算子（eq / any / gt 等，原样进渲染）；None 时不出算子。
        **overrides: 覆盖默认值的其余字段（如 rightExpression / values）。
    Returns:
        条件单元 dict；有算子时默认 rightEditorMode 为 value。
    """
    unit = {
        "operator": operator,
        "rightExpression": None,
        "rightExpressionAst": None,
        "rightEditorMode": None,
        "expression": None,
        "expressionAst": None,
        "rangeStartEditorMode": None,
        "rangeEndEditorMode": None,
        "values": None,
    }
    if operator is not None:
        unit["rightEditorMode"] = "value"  # 有算子的真实单元默认取值编辑模式
    unit.update(overrides)
    return unit


def make_result_unit(**overrides: Any) -> dict:
    """构造按列结果单元（贴合真实形态：expression / expressionAst / editorMode）。

    Args:
        **overrides: 覆盖默认值的字段（如 expression / expressionAst）。
    Returns:
        结果单元 dict（editorMode 默认 value）。
    """
    unit = {"expression": None, "expressionAst": None, "editorMode": "value"}
    unit.update(overrides)
    return unit


# ===========二、节点与决策表组装==========
def make_decision_node(
    node_id: str, name: str, inputs: list[dict], outputs: list[dict], rows: list[dict], **overrides: Any
) -> dict:
    """构造决策表节点（DecisionNode）。

    Args:
        node_id: 节点标识（业务 ID）。
        name: 节点名称。
        inputs: 输入列列表。
        outputs: 输出列列表。
        rows: 数据行列表。
        **overrides: 覆盖默认值的其余字段。
    Returns:
        节点 dict。
    """
    node = {"id": node_id, "name": name, "inputs": inputs, "outputs": outputs, "rows": rows}
    node.update(overrides)
    return node


def sample_decision() -> dict:
    """构造 2 输入列 1 输出列 3 行的示例决策表（全部用假名称与假引用码）。

    覆盖：字符串公式 + AST 引用明细的输入列、decisionRef 引用输入列、
    带枚举选项的输出列，以及 rightExpression / 仅 rightExpressionAst /
    values 三类右值与 any / eq / gt / in 算子。

    Returns:
        ruleConfig.decision 决策表 dict（决策对象 OBJ_ORDER）。
    """
    # amount_input：金额输入列（字符串公式 + 属性引用 AST）。
    amount_input = make_input_column(
        "INPUT_AMT", "金额",
        expression="[订单.金额]",
        expressionAst={"objectRefCode": "OBJ_ORDER", "propertyRefCode": "PROP_AMT"},
    )
    # ref_input：引用等级输入列（decisionRef 引用另一规则的决策节点输出列）。
    ref_input = make_input_column(
        "INPUT_LEVEL", "引用等级",
        expressionAst={
            "type": "decisionRef",
            "target": {"nodeId": "NODE_9", "ruleRefCode": "RULE_OTHER", "outputColumnId": "OUTPUT_GRADE"},
        },
    )
    # status_output：状态输出列（string + 枚举选项）。
    status_output = make_output_column("OUTPUT_STATUS", "状态", dataType="string", enumOptions=["已取消", "已确认"])
    # row_any：第一行（金额 gt 100 且引用等级 any → 状态 = 已确认）。
    row_any = {
        "conditions": {
            "INPUT_AMT": make_condition_unit("gt", rightExpression="100"),
            "INPUT_LEVEL": make_condition_unit("any"),
        },
        "results": {
            "OUTPUT_STATUS": make_result_unit(
                expression="已确认", expressionAst={"type": "constant", "value": "已确认"}
            )
        },
    }
    # row_eq：第二行（金额 eq 50 经 rightExpressionAst → 状态 = 已取消）。
    row_eq = {
        "conditions": {
            "INPUT_AMT": make_condition_unit(
                "eq", rightExpressionAst={"type": "constant", "value": 50, "valueType": "integer"}
            )
        },
        "results": {"OUTPUT_STATUS": make_result_unit(expression="已取消")},
    }
    # row_values：第三行（金额 in [A, B] 经 values → 状态经 expressionAst 渲染）。
    row_values = {
        "conditions": {"INPUT_AMT": make_condition_unit("in", values=["A", "B"])},
        "results": {"OUTPUT_STATUS": make_result_unit(expressionAst={"type": "constant", "value": "待定"})},
    }
    return {
        "objectRefCode": "OBJ_ORDER",  # 决策对象实体引用
        "nodes": [
            make_decision_node(
                "NODE_1", "订单分类", [amount_input, ref_input], [status_output], [row_any, row_eq, row_values]
            )
        ],
    }
