"""嵌套节点未知键保真测试夹具：构造带唯一标记未知键的假数据。

主要 Input：各工厂函数无业务入参（全部名称与引用码均为编造的假值）。
主要 Output：带标记未知键的动作、规则与决策表 dict（覆盖步骤对象、
操作数、表达式语法树与行内单元各层）。
"""

from ontology_decision_fixtures import (
    make_condition_unit,
    make_decision_node,
    make_input_column,
    make_output_column,
    make_result_unit,
)
from ontology_fixtures import make_action, make_rule


# ===========一、动作夹具==========
def make_unknown_action() -> dict:
    """构造四类步骤对象与操作数均带唯一标记未知键的动作。

    Returns:
        动作 dict：data / notification / function / algorithm 四步均带
        步骤对象未知键，赋值 / 通知 / 入参映射来源操作数均带未知键。
    """
    return make_action(
        "ACT_DEMO_ALL", "演示动作",
        parameters=[{"name": "$demoQty", "valueType": "integer", "required": True}],
        steps=[
            {
                "orderIndex": 1, "stepType": "data", "name": "演示数据步骤",
                "stepTag": "STEP_MARK_DATA",  # 步骤对象未知键
                "data": {
                    "targetEntityRefCode": "OBJ_DEMO_STOCK",
                    "operation": "update",
                    "fieldAssignments": [{
                        "propertyRefCode": "PROP_DEMO_QTY",
                        "assignValue": {
                            "type": "property",
                            "objectRefCode": "OBJ_DEMO_STOCK",
                            "propertyRefCode": "PROP_DEMO_QTY",
                            "relationPath": [
                                {"relationRefCode": "REL_DEMO_STORE", "pathTag": "PATH_MARK_DATA"}  # 路径段未知键
                            ],
                            "operandTag": "OPERAND_MARK_DATA",  # 操作数未知键
                        },
                        "assignmentTag": "ASSIGNMENT_REST_MARK",  # 赋值项未知键
                    }],
                },
            },
            {
                "orderIndex": 2, "stepType": "notification", "name": "演示通知步骤",
                "stepTag": "STEP_MARK_NOTIFY",  # 步骤对象未知键
                "notification": {
                    "channel": "email",
                    "recipients": {
                        "type": "constant",
                        "value": ["demo@example.invalid"],
                        "recipientTag": "RECIPIENT_MARK",  # 收件人操作数未知键
                    },
                    "content": {
                        "type": "parameter",
                        "name": "$demoQty",
                        "contentTag": "CONTENT_MARK",  # 内容操作数未知键
                    },
                },
            },
            {
                "orderIndex": 3, "stepType": "function", "name": "演示函数步骤",
                "stepTag": "STEP_MARK_FUNCTION",  # 步骤对象未知键
                "function": {
                    "functionRefCode": "FUNC_DEMO_CALCULATE",
                    "inputMappings": [{
                        "inputName": "demoInput",
                        "source": {
                            "type": "parameter",
                            "name": "$demoQty",
                            "sourceTag": "SOURCE_MARK_FUNCTION",  # 来源操作数未知键
                        },
                        "mappingTag": "MAPPING_REST_MARK",  # 映射项未知键
                    }],
                },
            },
            {
                "orderIndex": 4, "stepType": "algorithm", "name": "演示算法步骤",
                "stepTag": "STEP_MARK_ALGORITHM",  # 步骤对象未知键
                "algorithm": {
                    "algorithmRefCode": "ALGO_DEMO_PLAN",
                    "inputMappings": [{
                        "inputName": "demoAlgoInput",
                        "source": {
                            "type": "parameter",
                            "name": "$demoQty",
                            "sourceTag": "SOURCE_MARK_ALGORITHM",  # 来源操作数未知键
                        },
                    }],
                },
            },
        ],
    )


# ===========二、规则夹具==========
def make_unknown_binding_rule() -> dict:
    """构造动作绑定参数映射来源操作数带未知键的触发规则。

    Returns:
        规则 dict：两条映射的来源操作数各带唯一标记未知键。
    """
    return make_rule(
        "RULE_DEMO_BIND", "演示绑定规则", ruleType="trigger",
        ruleConfig={
            "then": {
                "actions": [{
                    "actionRefCode": "ACT_DEMO_ALL",
                    "parameterMappings": [
                        {
                            "paramName": "$demoParam",
                            "source": {"type": "parameter", "name": "$demoQty", "sourceTag": "BIND_MARK_FIRST"},
                        },
                        {
                            "paramName": "$otherParam",
                            "source": {"value": 1, "sourceTag": "BIND_MARK_SECOND"},
                        },
                    ],
                }],
            }
        },
    )


def _demo_rule_ast() -> dict:
    """构造覆盖四类节点路径的表达式语法树（各层带唯一标记未知键）。

    Returns:
        语法树 dict：根节点、left.left 子树、arguments 内节点与
        relationPath 段各带未知键。
    """
    return {
        "operator": "+",
        "rootTag": "AST_ROOT_MARK",  # 根节点未知键
        "left": {
            "operator": "*",
            "left": {"value": 1, "leftLeftTag": "AST_LEFT_LEFT_MARK"},  # 左子树的左子树未知键
            "right": {"value": 2},
        },
        "right": {
            "function": "DEMO_FUNC",
            "arguments": [
                {"value": 1, "argumentTag": "AST_ARGUMENT_MARK"},  # arguments 内节点未知键
                {
                    "objectRefCode": "OBJ_DEMO_ORDER",
                    "propertyRefCode": "PROP_DEMO_AMOUNT",
                    "relationPath": [
                        {"relationRefCode": "REL_DEMO_OWNER", "pathTag": "AST_PATH_MARK"}  # 路径段未知键
                    ],
                },
            ],
        },
    }


def make_unknown_ast_rule() -> dict:
    """构造规则表达式小节、分支与执行结果三处语法树均带未知键的规则。

    Returns:
        规则 dict：ruleConfig / 分支 then / 执行结果 then 的 expressionAst
        各带唯一标记未知键。
    """
    return make_rule(
        "RULE_DEMO_AST", "演示语法树规则",
        ruleConfig={
            "expression": "demo_qty * demo_price",
            "expressionAst": _demo_rule_ast(),
            "branches": [{
                "name": "演示分支",
                "then": {
                    "expression": "demo_amount * 0.9",
                    "expressionAst": {"value": 1, "branchTag": "BRANCH_AST_MARK"},
                },
            }],
            "then": {
                "expression": "demo_qty > 0",
                "expressionAst": {
                    "function": "DEMO_FUNC",
                    "arguments": [{"value": 9, "thenTag": "THEN_AST_MARK"}],
                },
            },
        },
    )


# ===========三、决策表夹具==========
def make_unknown_decision() -> dict:
    """构造输入列与行内条件 / 结果单元均带未知键的决策表。

    Returns:
        决策表 dict：输入列语法树、行内条件与结果单元另有未知键，第二条
        数据行引用未定义输入列（验证「其余（列 ID）」回退定位）。
    """
    amount_input = make_input_column(
        "INPUT_DEMO_AMOUNT", "示例金额",
        expression="[示例订单.示例金额]",
        expressionAst={
            "objectRefCode": "OBJ_DEMO_ORDER",
            "propertyRefCode": "PROP_DEMO_AMOUNT",
            "inputAstTag": "INPUT_AST_MARK",  # 输入列语法树根节点未知键
        },
    )
    status_output = make_output_column("OUTPUT_DEMO_STATUS", "示例状态", dataType="string")
    row = {
        "rowTag": "ROW_MARK",  # 数据行自身未知键
        "conditions": {
            "INPUT_DEMO_AMOUNT": make_condition_unit(
                "gt",
                rightExpression="100",
                rightExpressionAst={"type": "constant", "value": 100, "rightAstTag": "RIGHT_AST_MARK"},
                expressionAst={"type": "constant", "value": 100, "condExprTag": "CONDITION_EXPR_MARK"},
                customCond="条件备注",  # 条件单元顶层未知键
            ),
        },
        "results": {
            "OUTPUT_DEMO_STATUS": make_result_unit(
                expression="示例结果值",
                expressionAst={"type": "constant", "value": "示例结果值", "resultAstTag": "RESULT_AST_MARK"},
                customResult="结果备注",  # 结果单元顶层未知键
            ),
        },
    }
    missing_row = {
        "conditions": {
            "INPUT_NOT_DEFINED": make_condition_unit(
                "eq", rightExpression="1", missingTag="MISSING_COL_MARK"
            ),
        },
    }
    return {
        "objectRefCode": "OBJ_DEMO_ORDER",
        "nodes": [make_decision_node("NODE_DEMO_1", "示例节点", [amount_input], [status_output], [row, missing_row])],
    }
