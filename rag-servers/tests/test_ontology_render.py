"""验证本体渲染原语的形态分派、优先级与保真输出（纯函数测试，不连服务）。

主要 Input：构造的操作数 / 条件 / 条件组 / AST / 表达式配置 dict，
以及 ontology_fixtures.sample_model() 构造的 ModelIndex。
主要 Output：六个渲染函数的文本输出断言结果（形态覆盖、优先级、
引用解析、无索引原样输出、纯函数性）。
"""

import copy

from ontology.model import ModelIndex
from ontology.render import (
    json_compact,
    render_ast,
    render_condition,
    render_condition_group,
    render_expression,
    render_operand,
)
from ontology_fixtures import sample_model


# ===========一、JSON 保真输出==========
def test_json_compact_sorts_keys_and_keeps_chinese() -> None:
    """验证紧凑 JSON 中文原样、键排序、分隔符不带空格。

    Returns:
        None；断言失败说明保真输出的可复现性不成立。
    """
    assert json_compact({"b": 1, "a": "中文"}) == '{"a":"中文","b":1}'


def test_json_compact_falls_back_to_str() -> None:
    """验证不可序列化对象用 str 兜底，不抛异常。

    Returns:
        None；断言失败说明未知对象会被丢弃而非保真。
    """
    # _dummy：自定义不可序列化对象（str 输出固定文本，便于断言）。
    class _dummy:
        def __str__(self) -> str:
            return "DUMMY"

    assert json_compact(_dummy()) == "DUMMY"


# ===========二、操作数渲染==========
def test_render_operand_parameter_name() -> None:
    """验证 parameter 操作数输出 $name，且 name 已带前导 $ 时不重复加。

    Returns:
        None；断言失败说明参数引用渲染口径不符规格。
    """
    index = ModelIndex(sample_model(), "m")
    assert render_operand({"type": "parameter", "name": "stockQty"}, index) == "$stockQty"
    assert render_operand({"type": "parameter", "name": "$stockQty"}, index) == "$stockQty"


def test_render_operand_parameter_missing_name() -> None:
    """验证 parameter 操作数 name 缺失或空白时输出 $<缺失>。

    Returns:
        None；断言失败说明缺失参数名没有明确占位。
    """
    assert render_operand({"type": "parameter"}, None) == "$<缺失>"
    assert render_operand({"type": "parameter", "name": ""}, None) == "$<缺失>"


def test_render_operand_reference() -> None:
    """验证引用操作数的实体段与属性段形态（一致省略实体名、不一致保留）。

    Returns:
        None；断言失败说明实体 / 属性展示解析不符返工后的引用口径。
    """
    index = ModelIndex(sample_model(), "m")
    # 实体 + 属性且所属实体一致：属性段只展示属性名，实体名不重复
    assert render_operand(
        {"objectRefCode": "OBJ_PRODUCT", "propertyRefCode": "PROP_LAUNCH_AMOUNT"}, index
    ) == "商品（OBJ_PRODUCT）.上市金额（PROP_LAUNCH_AMOUNT）"
    # 只有属性没有实体段：展示「实体名.属性名（refCode）」
    assert render_operand({"propertyRefCode": "PROP_LAUNCH_AMOUNT"}, index) == "商品.上市金额（PROP_LAUNCH_AMOUNT）"
    # 只有实体没有属性时只输出实体
    assert render_operand({"objectRefCode": "OBJ_STORE_STOCK"}, index) == "门店库存（OBJ_STORE_STOCK）"
    # 属性解析不到时引用码原样，实体段照常
    assert render_operand({"objectRefCode": "OBJ_PRODUCT", "propertyRefCode": "PROP_NOPE"}, index) == (
        "商品（OBJ_PRODUCT）.PROP_NOPE"
    )
    # 引用不一致（属性属于商品实体，实体段是门店库存）：实体段保留且属性段带实体名
    assert render_operand(
        {"objectRefCode": "OBJ_STORE_STOCK", "propertyRefCode": "PROP_LAUNCH_AMOUNT"}, index
    ) == "门店库存（OBJ_STORE_STOCK）.商品.上市金额（PROP_LAUNCH_AMOUNT）"


def test_render_operand_reference_without_index() -> None:
    """验证操作数引用在 index 为 None 时引用码原样输出。

    Returns:
        None；断言失败说明无索引场景输出被污染。
    """
    operand = {"objectRefCode": "OBJ_PRODUCT", "propertyRefCode": "PROP_LAUNCH_AMOUNT"}
    assert render_operand(operand, None) == "OBJ_PRODUCT.PROP_LAUNCH_AMOUNT"


def test_render_operand_relation_path_prefix() -> None:
    """验证非空 relationPath 渲染为最前面前缀，关系经 display 解析。

    Returns:
        None；断言失败说明关系路径前缀缺失或解析错误。
    """
    index = ModelIndex(sample_model(), "m")
    operand = {
        "objectRefCode": "OBJ_PRODUCT",
        "propertyRefCode": "PROP_NAME",
        "relationPath": [{"relationRefCode": "REL_PRODUCT_STOCK"}],
    }
    assert render_operand(operand, index) == (
        "[商品存于库存（REL_PRODUCT_STOCK）] 商品（OBJ_PRODUCT）.商品名称（PROP_NAME）"
    )


def test_render_operand_value_types() -> None:
    """验证常量操作数各类型取值的输出口径（规格规则 3）。

    Returns:
        None；断言失败说明常量渲染不符合取值口径。
    """
    assert render_operand({"value": "低库存"}, None) == "低库存"
    assert render_operand({"value": True}, None) == "true"
    assert render_operand({"value": False}, None) == "false"
    assert render_operand({"value": 42}, None) == "42"
    assert render_operand({"value": 3.5}, None) == "3.5"
    assert render_operand({"value": None}, None) == "null"
    assert render_operand({"value": {"a": 1}}, None) == '{"a":1}'
    assert render_operand({"value": [1, "x"]}, None) == '[1,"x"]'


def test_render_operand_unknown_type_fidelity() -> None:
    """验证未知 type 的操作数保真输出（类型标记 + 含全部键的完整 JSON）。

    Returns:
        None；断言失败说明未知形态被静默丢弃或丢字段。
    """
    operand = {"type": "mystery", "foo": "bar", "n": 1}
    assert render_operand(operand, None) == '<mystery> {"foo":"bar","n":1,"type":"mystery"}'
    # type 缺失时用未知占位符
    assert render_operand({"foo": 1}, None) == '<未知> {"foo":1}'


def test_render_operand_non_dict() -> None:
    """验证操作数入参不是 dict 时：字符串原样、其他走 json_compact。

    Returns:
        None；断言失败说明非 dict 入参未被安全处理。
    """
    assert render_operand("raw", None) == "raw"
    assert render_operand(42, None) == "42"


# ===========三、表达式语法树渲染==========
def test_render_ast_binary() -> None:
    """验证二元节点输出 (左 算子 右)，算子缺失时以逗号连接。

    Returns:
        None；断言失败说明二元形态渲染不符规格。
    """
    index = ModelIndex(sample_model(), "m")
    node = {"left": {"value": 1}, "operator": "+", "right": {"value": 2}}
    assert render_ast(node, index) == "(1 + 2)"
    assert render_ast({"left": {"value": 1}, "right": {"value": 2}}, index) == "(1 , 2)"


def test_render_ast_binary_priority_over_value() -> None:
    """验证同时携带 value 与 left/right 时走二元形态（规则优先级）。

    Returns:
        None；断言失败说明规则分派顺序不符「首个匹配」约定。
    """
    node = {"left": {"value": 1}, "operator": "+", "right": {"value": 2}, "value": 9}
    assert render_ast(node, None) == "(1 + 2)"


def test_render_ast_unary() -> None:
    """验证一元节点输出 算子 操作数，算子缺失时只输出操作数。

    Returns:
        None；断言失败说明一元形态渲染不符规格。
    """
    assert render_ast({"operator": "not", "operand": {"value": True}}, None) == "not true"
    assert render_ast({"operand": {"value": 5}}, None) == "5"


def test_render_ast_function() -> None:
    """验证函数调用节点：dict 参数递归、字符串参数原样、其他参数 json_compact。

    Returns:
        None；断言失败说明参数渲染分派不符规格。
    """
    node = {
        "function": "MAX",
        "arguments": ["x", {"value": 1}, {"left": {"value": 1}, "operator": "+", "right": {"value": 2}}, 3.5],
    }
    assert render_ast(node, None) == "MAX(x, 1, (1 + 2), 3.5)"
    assert render_ast({"function": "NOW"}, None) == "NOW()"


def test_render_ast_reference_with_relation_path() -> None:
    """验证引用节点同操作数规则（含关系路径前缀），type/valueType 不干扰。

    Returns:
        None；断言失败说明 AST 引用形态与操作数口径不一致。
    """
    index = ModelIndex(sample_model(), "m")
    node = {
        "objectRefCode": "OBJ_PRODUCT",
        "propertyRefCode": "PROP_SKU",
        "relationPath": [{"relationRefCode": "REL_PRODUCT_STOCK"}],
        "valueType": "string",
    }
    assert render_ast(node, index) == "[商品存于库存（REL_PRODUCT_STOCK）] 商品（OBJ_PRODUCT）.skuId（PROP_SKU）"
    # AST 路径的无实体段形态：属性段展示「实体名.属性名（refCode）」
    assert render_ast({"propertyRefCode": "PROP_LAUNCH_AMOUNT"}, index) == "商品.上市金额（PROP_LAUNCH_AMOUNT）"
    # AST 路径的引用不一致形态：实体段照常保留且属性段带实体名
    assert render_ast(
        {"objectRefCode": "OBJ_STORE_STOCK", "propertyRefCode": "PROP_LAUNCH_AMOUNT"}, index
    ) == "门店库存（OBJ_STORE_STOCK）.商品.上市金额（PROP_LAUNCH_AMOUNT）"


def test_render_ast_variable() -> None:
    """验证变量节点输出 $variableCode 且已带前导 $ 时不重复加。

    Returns:
        None；断言失败说明变量渲染口径不符规格。
    """
    assert render_ast({"variableCode": "stockQty"}, None) == "$stockQty"
    assert render_ast({"variableCode": "$stockQty"}, None) == "$stockQty"


def test_render_ast_decision_target() -> None:
    """验证决策目标节点输出三段文本，缺失段用 <缺失> 占位。

    Returns:
        None；断言失败说明决策目标渲染不符规格。
    """
    node = {"target": {"nodeId": "n1", "ruleRefCode": "RULE_A", "outputColumnId": "c1"}}
    assert render_ast(node, None) == "决策节点(n1 / RULE_A / c1)"
    assert render_ast({"target": {"nodeId": "n1"}}, None) == "决策节点(n1 / <缺失> / <缺失>)"


def test_render_ast_node_input_column() -> None:
    """验证节点输入列输出「节点<nodeId>.输入列<inputColumnId>」。

    Returns:
        None；断言失败说明输入列渲染不符规格。
    """
    assert render_ast({"nodeId": "n1", "inputColumnId": "c1"}, None) == "节点n1.输入列c1"


def test_render_ast_value_with_type_marks() -> None:
    """验证常量节点输出取值，type/valueType 标记不干扰常量判定。

    Returns:
        None；断言失败说明常量节点被误判为未知形态。
    """
    assert render_ast({"type": "literal", "valueType": "integer", "value": 42}, None) == "42"
    assert render_ast({"value": "低库存"}, None) == "低库存"


def test_render_ast_unknown_fidelity() -> None:
    """验证无法识别的 AST 节点保真输出（类型标记 + 完整 JSON）。

    Returns:
        None；断言失败说明未知节点被静默丢弃。
    """
    node = {"type": "weird", "payload": {"x": 1}}
    assert render_ast(node, None) == '<weird> {"payload":{"x":1},"type":"weird"}'
    assert render_ast({"foo": 1}, None) == '<未知> {"foo":1}'


def test_render_ast_non_dict() -> None:
    """验证 AST 入参不是 dict 时：字符串原样、其他走 json_compact。

    Returns:
        None；断言失败说明非 dict 入参未被安全处理。
    """
    assert render_ast("raw expr", None) == "raw expr"
    assert render_ast(42, None) == "42"


# ===========四、条件与条件组渲染==========
def test_render_condition_expression_first() -> None:
    """验证字符串表达式优先于 expressionAst 与算子拼装。

    Returns:
        None；断言失败说明优先级第一级不成立。
    """
    index = ModelIndex(sample_model(), "m")
    condition = {
        "expression": "stock_qty > 100",
        "expressionAst": {"value": 1},
        "operator": "<",
        "rightExpression": "0",
    }
    assert render_condition(condition, index) == "stock_qty > 100"


def test_render_condition_ast_second() -> None:
    """验证无字符串表达式时渲染 expressionAst，优先于算子拼装。

    Returns:
        None；断言失败说明优先级第二级不成立。
    """
    index = ModelIndex(sample_model(), "m")
    condition = {"expressionAst": {"value": 7}, "operator": "<", "rightExpression": "0"}
    assert render_condition(condition, index) == "7"


def test_render_condition_right_expression() -> None:
    """验证算子 + rightExpression 拼装，且 *EditorMode 不进输出。

    Returns:
        None；断言失败说明编辑器状态字段泄漏进渲染文本。
    """
    condition = {"operator": ">", "rightExpression": "100", "rightEditorMode": "advanced"}
    assert render_condition(condition, None) == "> 100"


def test_render_condition_values() -> None:
    """验证算子 + values 列表拼装：各项字符串原样、其他 json_compact。

    Returns:
        None；断言失败说明 values 拼装口径不符规格。
    """
    condition = {"operator": "in", "values": ["A", "B", 1, True]}
    assert render_condition(condition, None) == "in [A, B, 1, true]"


def test_render_condition_operator_only() -> None:
    """验证右侧全缺时只输出算子。

    Returns:
        None；断言失败说明仅有算子的条件被保真成一坨 JSON。
    """
    assert render_condition({"operator": "is not null"}, None) == "is not null"


def test_render_condition_missing_operator_fidelity() -> None:
    """验证算子缺失时整体保真输出完整 JSON（不丢信息）。

    Returns:
        None；断言失败说明保真输出丢字段或键序不符。
    """
    condition = {"rightExpression": "x", "rightEditorMode": "advanced"}
    assert render_condition(condition, None) == '{"rightEditorMode":"advanced","rightExpression":"x"}'


def test_render_condition_non_dict() -> None:
    """验证条件入参不是 dict 时：空字符串输出空串、其他走 json_compact。

    Returns:
        None；断言失败说明非 dict 入参未被安全处理。
    """
    assert render_condition("", None) == ""
    assert render_condition(42, None) == "42"


def test_render_condition_group_default_logic() -> None:
    """验证 logic 缺省取 and。

    Returns:
        None；断言失败说明缺省连接词不符规格。
    """
    index = ModelIndex(sample_model(), "m")
    group = {"items": [{"operator": ">", "rightExpression": "1"}, {"operator": "<", "rightExpression": "9"}]}
    assert render_condition_group(group, index) == "> 1 and < 9"


def test_render_condition_group_explicit_or() -> None:
    """验证显式 or 连接词原样使用。

    Returns:
        None；断言失败说明显式连接词被改写。
    """
    group = {
        "logic": "or",
        "items": [{"operator": ">", "rightExpression": "1"}, {"operator": "<", "rightExpression": "9"}],
    }
    assert render_condition_group(group, None) == "> 1 or < 9"


def test_render_condition_group_nested() -> None:
    """验证嵌套条件组递归渲染并加括号。

    Returns:
        None；断言失败说明嵌套组未加括号或未递归。
    """
    group = {
        "logic": "or",
        "items": [
            {"operator": ">", "rightExpression": "1"},
            {
                "logic": "and",
                "items": [
                    {"operator": "<", "rightExpression": "2"},
                    {"operator": "!=", "rightExpression": "3"},
                ],
            },
        ],
    }
    assert render_condition_group(group, None) == "> 1 or (< 2 and != 3)"


def test_render_condition_group_skips_empty_items() -> None:
    """验证空串项与空嵌套组跳过，不参与连接、不产生括号噪声。

    Returns:
        None；断言失败说明空项未被跳过或产生了 () 噪声。
    """
    group = {"items": ["", {"operator": ">", "rightExpression": "1"}, {"logic": "and", "items": []}]}
    assert render_condition_group(group, None) == "> 1"


def test_render_condition_group_empty() -> None:
    """验证空 items、items 缺失与非 dict 入参均输出空串。

    Returns:
        None；断言失败说明空条件组未被安全处理。
    """
    assert render_condition_group({"items": []}, None) == ""
    assert render_condition_group({}, None) == ""
    assert render_condition_group(None, None) == ""


# ===========五、配置表达式渲染==========
def test_render_expression_priority() -> None:
    """验证表达式配置的三级取值：expression > expressionAst > 空串。

    Returns:
        None；断言失败说明三级优先级不符规格。
    """
    index = ModelIndex(sample_model(), "m")
    assert render_expression(
        {"expression": "stock_qty * unit_price", "expressionAst": {"value": 1}}, index
    ) == "stock_qty * unit_price"
    assert render_expression(
        {"expressionAst": {"function": "MAX", "arguments": [{"value": 1}, {"value": 2}]}}, index
    ) == "MAX(1, 2)"
    assert render_expression({}, index) == ""


def test_render_expression_non_dict() -> None:
    """验证配置入参不是 dict 时返回空串。

    Returns:
        None；断言失败说明非 dict 配置未被安全处理。
    """
    assert render_expression(None, None) == ""
    assert render_expression("text", None) == ""


# ===========六、无索引与未知引用==========
def test_render_without_index_outputs_raw_refs() -> None:
    """验证 index 为 None 时引用码（含关系引用）原样输出。

    Returns:
        None；断言失败说明无索引场景输出被污染。
    """
    operand = {
        "objectRefCode": "OBJ_X",
        "propertyRefCode": "PROP_X",
        "relationPath": [{"relationRefCode": "REL_X"}],
    }
    assert render_operand(operand, None) == "[REL_X] OBJ_X.PROP_X"
    assert render_ast(dict(operand), None) == "[REL_X] OBJ_X.PROP_X"


def test_render_unknown_ref_passthrough() -> None:
    """验证索引中找不到的引用原样返回（展示兜底不等于吞错）。

    Returns:
        None；断言失败说明未知引用被改写或丢弃。
    """
    index = ModelIndex(sample_model(), "m")
    operand = {"objectRefCode": "OBJ_NOPE", "propertyRefCode": "PROP_NOPE"}
    assert render_operand(operand, index) == "OBJ_NOPE.PROP_NOPE"


# ===========七、纯函数性==========
def test_render_functions_do_not_mutate_input() -> None:
    """验证全部渲染函数不修改入参（调用前后深拷贝对比）。

    Returns:
        None；断言失败说明某个渲染函数有副作用。
    """
    index = ModelIndex(sample_model(), "m")
    # operand / ast_node / condition / group：覆盖引用、常量、嵌套结构的入参样例。
    operand = {"type": "parameter", "name": "stockQty", "value": [1, 2]}
    ast_node = {
        "left": {"value": 1, "relationPath": [{"relationRefCode": "REL_PRODUCT_STOCK"}]},
        "operator": "+",
        "right": {"objectRefCode": "OBJ_PRODUCT", "propertyRefCode": "PROP_SKU"},
        "value": 9,
    }
    condition = {
        "expressionAst": dict(ast_node),
        "operator": ">",
        "values": ["A"],
        "rightEditorMode": "x",
    }
    group = {"logic": "or", "items": [dict(condition), {"logic": "and", "items": [{"operator": "<"}]}]}
    snapshots = [
        copy.deepcopy(operand),
        copy.deepcopy(ast_node),
        copy.deepcopy(condition),
        copy.deepcopy(group),
        copy.deepcopy(index.data),
    ]
    render_operand(operand, index)
    render_ast(ast_node, index)
    render_condition(condition, index)
    render_condition_group(group, index)
    render_expression({"expression": "a", "expressionAst": {"value": 1}}, index)
    json_compact({"b": [1, {"c": 2}]})
    assert operand == snapshots[0]
    assert ast_node == snapshots[1]
    assert condition == snapshots[2]
    assert group == snapshots[3]
    assert index.data == snapshots[4]
