"""本体模型渲染原语：把操作数、条件、条件组与表达式语法树（AST）渲染为可读文本。

主要 Input：本体平台工作区模型内的操作数（ConditionOperand）、条件
（Condition）、条件组（ConditionGroup）、表达式语法树（ExpressionAst）
与表达式配置（RuleConfig / RuleThen / 决策表表达式）等结构 dict，以及
可选的 :class:`ModelIndex`（引用码 -> 展示名索引）。
主要 Output：各结构的可读文本渲染结果（含「公式 / 引用明细」两行形态的
``render_expression_lines``），供单元化模块拼装七类元素（实体、属性、
关系、规则、动作、算法、函数）的可读全文。

渲染总原则：
- 优先使用平台已生成的字符串表达式，其次渲染 AST，最后按字段拼装；
- 不依赖接口文档未声明的取值枚举，按节点上「有哪些字段」分派；
  算子、类型标记原样输出，不做翻译；
- 无法识别的形态保真输出（类型标记 + 完整 JSON），不丢信息、不静默丢弃；
- 全部函数为纯函数（不修改入参），index 为 None 时引用码原样输出。
"""

import json

from ontology.model import MISSING_NAME, NAME_KEY, REF_KEY, ModelIndex
from ontology.operands import OPERAND_TYPE_PARAMETER

# UNKNOWN_TYPE_MARK：type 标记缺失或无效时，保真输出使用的类型占位符。
UNKNOWN_TYPE_MARK = "<未知>"
# VALUE_ONLY_KEYS：AST 常量形态节点允许携带的字段；节点在这些字段之外
# 还出现任何非 None 字段时视为携带结构信息，转保真输出以避免丢信息。
VALUE_ONLY_KEYS = ("value", "type", "valueType")


# ===========一、JSON 保真与基础工具==========
def json_compact(value: object) -> str:
    """把任意值渲染为紧凑 JSON 文本；不可序列化的对象用 str 兜底。

    Args:
        value: 任意值（dict / list / 标量 / 未知对象均可）。
    Returns:
        紧凑 JSON 文本（中文原样、键排序、分隔符不带空格）；
        不可序列化时为 str(value)，目的是不丢任何信息。
    """
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        # 不可序列化（自定义对象、循环引用等）：str 兜底保真
        return str(value)


def _is_ref_code(value: object) -> bool:
    """判断值是否可作为引用码使用（去空白后非空的字符串）。"""
    return isinstance(value, str) and bool(value.strip())


def _json_value(value: object) -> str:
    """按操作数常量取值口径渲染单个值。

    Args:
        value: 常量值（字符串 / 布尔 / 数值 / dict / list / None 等）。
    Returns:
        取值文本：字符串原样（不加引号）、布尔 true/false、数值原样、
        dict 与 list 走 json_compact、None 输出 null。
    """
    if value is None:
        return "null"
    if isinstance(value, bool):  # bool 是 int 子类，须先于数值判断
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    return json_compact(value)


def _or_missing(value: object) -> str:
    """把决策目标各段渲染为文本；缺失或去空白后为空时用占位符。"""
    if value is None:
        return MISSING_NAME
    if isinstance(value, str):
        return value if value.strip() else MISSING_NAME
    return str(value)


def _render_fallback(node: dict) -> str:
    """无法识别形态的保真输出：类型标记 + 完整紧凑 JSON，不丢信息。

    Args:
        node: 无法按任何已知形态渲染的结构 dict。
    Returns:
        「<type> <json>」文本；type 缺失或无效时类型标记为 <未知>。
    """
    type_mark = node.get("type")  # 类型标记（原样输出，不翻译）
    if isinstance(type_mark, str) and type_mark.strip():
        return f"<{type_mark}> {json_compact(node)}"
    return f"{UNKNOWN_TYPE_MARK} {json_compact(node)}"


# ===========二、引用形态渲染==========
def _has_ref(node: dict) -> bool:
    """判断节点是否携带有效的实体 / 属性引用码。"""
    return _is_ref_code(node.get("objectRefCode")) or _is_ref_code(node.get("propertyRefCode"))


def _relation_prefix(path: object, index: ModelIndex | None) -> str:
    """把非空 relationPath 渲染为「[关系1, 关系2] 」前缀（含尾随空格）。

    Args:
        path: 关系路径数组（元素含 relationRefCode）；非 list 或空时无前缀。
        index: 模型索引；None 时关系引用码原样输出。
    Returns:
        前缀文本（各项逗号连接、方括号包裹、尾随一个空格）；无关系时为空串。
    """
    if not isinstance(path, list) or not path:
        return ""
    labels = []  # 各段关系的展示文本
    for segment in path:
        ref = segment.get("relationRefCode") if isinstance(segment, dict) else None
        if _is_ref_code(ref):
            labels.append(index.display(ref) if index is not None else ref)
        else:
            labels.append(json_compact(segment))  # 形态异常的路径段保真
    return f"[{', '.join(labels)}] "


def _name_or_missing(item: dict) -> str:
    """取元素展示名；name 缺失或去空白后为空时用占位符（与 ModelIndex 口径一致）。"""
    name = item.get(NAME_KEY)
    return name if isinstance(name, str) and name.strip() else MISSING_NAME


def _render_property_ref(property_ref: str, index: ModelIndex | None, object_ref: object) -> str:
    """渲染属性段文本：属性所属实体与实体引用一致时省略实体名，避免重复。

    Args:
        property_ref: 属性稳定引用标识。
        index: 模型索引；None 或属性解析不到时引用码原样输出。
        object_ref: 同节点的实体引用码；无实体段时为无效值（不省略实体名）。
    Returns:
        属性段文本：「属性名（refCode）」或「实体名.属性名（refCode）」。
    """
    if index is None:
        return property_ref
    entry = index.property_by_ref.get(property_ref)
    if entry is None:
        return property_ref
    entity, prop = entry  # entity：属性所属实体 dict；prop：属性 dict
    prop_name = _name_or_missing(prop)  # 属性展示名
    # 属性所属实体引用码与实体段一致时只展示属性名，实体名不重复
    if _is_ref_code(object_ref) and entity.get(REF_KEY) == object_ref:
        return f"{prop_name}（{property_ref}）"
    return f"{_name_or_missing(entity)}.{prop_name}（{property_ref}）"


def _render_ref_text(node: dict, index: ModelIndex | None) -> str:
    """渲染引用形态文本：[关系前缀] + 实体段（. 属性段）。

    实体段经 index.display 展示（解析不到原样）；属性段在属性所属实体
    与实体引用一致时只展示「属性名（refCode）」，无实体段或引用不一致
    时展示「实体名.属性名（refCode）」且实体段照常保留；index 为 None
    或属性解析不到时引用码原样。

    Args:
        node: 携带 objectRefCode / propertyRefCode / relationPath 的 dict。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        引用形态文本。
    """
    parts = []  # 依次为实体段、属性段
    object_ref = node.get("objectRefCode")
    property_ref = node.get("propertyRefCode")
    #   1. 实体段：display 展示（解析不到原样）
    if _is_ref_code(object_ref):
        parts.append(index.display(object_ref) if index is not None else object_ref)
    #   2. 属性段：按属性所属实体与实体段是否一致决定形态
    if _is_ref_code(property_ref):
        parts.append(_render_property_ref(property_ref, index, object_ref))
    return _relation_prefix(node.get("relationPath"), index) + ".".join(parts)


def render_operand(operand: dict, index: ModelIndex | None = None) -> str:
    """渲染操作数（ConditionOperand）为可读文本。

    按顺序首个匹配：parameter 参数引用 -> 实体 / 属性引用 -> 常量取值
    -> 保真输出。

    Args:
        operand: 操作数 dict；不是 dict 时字符串原样、其他走 json_compact。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        可读文本；name 缺失的参数引用输出 $<缺失>。
    """
    if not isinstance(operand, dict):
        return operand if isinstance(operand, str) else json_compact(operand)
    #   1. 动作参数引用（唯一已知 type 取值；name 已带前导 $ 时不重复加）
    if operand.get("type") == OPERAND_TYPE_PARAMETER:
        name = operand.get("name")  # 参数名，形如 $stockQty
        if not isinstance(name, str) or not name.strip():
            return f"${MISSING_NAME}"
        return name if name.startswith("$") else f"${name}"
    #   2. 实体 / 属性引用（含关系路径前缀）
    if _has_ref(operand):
        return _render_ref_text(operand, index)
    #   3. 常量取值（走到此处必然无有效引用字段）
    if "value" in operand:
        return _json_value(operand["value"])
    #   4. 未知形态保真
    return _render_fallback(operand)


# ===========三、表达式语法树渲染==========
def _render_arguments(arguments: object, index: ModelIndex | None) -> str:
    """渲染函数调用参数列表为逗号连接文本。

    Args:
        arguments: 参数数组；元素 dict 走 render_ast 递归、字符串原样、
            其他类型 json_compact（render_ast 对非 dict 入参的行为与此一致）。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        逗号连接的参数文本；arguments 缺失或非列表时为空串。
    """
    if not isinstance(arguments, list):
        return ""
    rendered = [render_ast(argument, index) for argument in arguments]
    return ", ".join(rendered)


def _has_structure_field(node: dict) -> bool:
    """判断节点是否在常量字段之外还携带结构语义或未知字段（防丢信息）。"""
    for key, value in node.items():
        if key not in VALUE_ONLY_KEYS and value is not None:
            return True
    return False


def render_ast(node: dict, index: ModelIndex | None = None) -> str:
    """渲染表达式语法树节点（ExpressionAst）为可读文本，递归。

    按顺序首个匹配：二元运算 -> 一元运算 -> 函数调用 -> 实体 / 属性引用
    -> 变量 -> 决策目标 -> 节点输入列 -> 常量取值 -> 保真输出。

    Args:
        node: AST 节点 dict；不是 dict 时字符串原样、其他走 json_compact。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        可读文本；算子、类型标记原样输出，不翻译。
    """
    if not isinstance(node, dict):
        return node if isinstance(node, str) else json_compact(node)
    left = node.get("left")  # 左子树
    right = node.get("right")  # 右子树
    operator = node.get("operator")  # 算子（原样输出，不翻译）
    #   1. 二元运算：左右子树齐备时优先，value 等其余字段让位
    if isinstance(left, dict) and isinstance(right, dict):
        joiner = f" {operator} " if operator is not None else " , "
        return f"({render_ast(left, index)}{joiner}{render_ast(right, index)})"
    #   2. 一元运算：算子前缀 + 操作数子节点
    operand = node.get("operand")
    if isinstance(operand, dict) and not isinstance(left, dict):
        if operator is None:
            return render_ast(operand, index)
        return f"{operator} {render_ast(operand, index)}"
    #   3. 函数调用
    function = node.get("function")
    if isinstance(function, str) and function.strip():
        return f"{function}({_render_arguments(node.get('arguments'), index)})"
    #   4. 实体 / 属性引用（含关系路径前缀，同操作数规则）
    if _has_ref(node):
        return _render_ref_text(node, index)
    #   5. 变量引用（已带前导 $ 时不重复加）
    variable_code = node.get("variableCode")
    if isinstance(variable_code, str) and variable_code.strip():
        return variable_code if variable_code.startswith("$") else f"${variable_code}"
    #   6. 决策目标：决策节点(<nodeId> / <ruleRefCode> / <outputColumnId>)
    target = node.get("target")
    if isinstance(target, dict):
        return "决策节点({} / {} / {})".format(
            _or_missing(target.get("nodeId")),
            _or_missing(target.get("ruleRefCode")),
            _or_missing(target.get("outputColumnId")),
        )
    #   7. 节点输入列
    node_id = node.get("nodeId")
    column_id = node.get("inputColumnId")
    if node_id is not None and column_id is not None:
        return f"节点{node_id}.输入列{column_id}"
    #   8. 常量取值：仅当节点不再携带其他结构语义或未知字段
    if "value" in node and not _has_structure_field(node):
        return _json_value(node["value"])
    #   9. 未知形态保真
    return _render_fallback(node)


# ===========四、条件与条件组渲染==========
def _render_binary_condition(condition: dict, index: ModelIndex | None) -> str:
    """渲染二元条件项：left 操作数 + 算子 [+ right 操作数]。

    Args:
        condition: 含 left / operator / right 的条件 dict（left 必为 dict）。
        index: 模型索引；None 时操作数引用码原样输出。
    Returns:
        二元条件项文本：operator 缺失时左右操作数以逗号连接（与二元 AST
        的缺省连接写法一致，无右操作数时不产生尾随连接符）；operator 非
        None 时输出「left 算子 [right]」；condition 的 expression /
        expressionAst 非空时（真实数据两者为 null）在文本后追加
        「；表达式：<render_expression 结果>」段保真。
    """
    operator = condition.get("operator")
    right = condition.get("right")
    if operator is None:
        # 缺省连接：与二元 AST 的写法一致
        parts = [render_operand(condition.get("left"), index)]
        if isinstance(right, dict):
            parts.append(render_operand(right, index))
        text = " , ".join(parts)
    else:
        text = f"{render_operand(condition.get('left'), index)} {operator}"
        if isinstance(right, dict):
            text += f" {render_operand(right, index)}"
    extra = render_expression(condition, index)  # 字符串公式 > AST 渲染
    if extra:
        text += f"；表达式：{extra}"
    return text


def render_condition(condition: dict, index: ModelIndex | None = None) -> str:
    """渲染单个条件（Condition）为可读文本。

    按顺序首个匹配：二元条件项（left 操作数） -> 字符串表达式 ->
    expressionAst -> 算子拼装右侧。
    *EditorMode 字段是界面编辑器状态，不参与渲染。

    Args:
        condition: 条件 dict；不是 dict 时空字符串输出空串、其他走 json_compact。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        可读文本；无 left 操作数且算子缺失时整体保真输出完整 JSON。
    """
    if not isinstance(condition, dict):
        return "" if condition == "" else json_compact(condition)
    #   1. 二元条件项：left 为操作数 dict（真实条件项形态）
    if isinstance(condition.get("left"), dict):
        return _render_binary_condition(condition, index)
    #   2. 平台已生成的字符串表达式优先
    expression = condition.get("expression")
    if isinstance(expression, str) and expression.strip():
        return expression
    #   3. 表达式语法树次之
    ast_node = condition.get("expressionAst")
    if isinstance(ast_node, dict):
        return render_ast(ast_node, index)
    #   4. 算子 + 右侧拼装（按列条件单元）；算子缺失时无法构成该形态，整体保真
    operator = condition.get("operator")
    if operator is None:
        return json_compact(condition)
    right_expression = condition.get("rightExpression")
    if isinstance(right_expression, str) and right_expression.strip():
        return f"{operator} {right_expression}"
    #   5. 右侧语法树再次之（按列条件单元可能只带 rightExpressionAst）
    right_ast = condition.get("rightExpressionAst")
    if isinstance(right_ast, dict):
        return f"{operator} {render_ast(right_ast, index)}"
    values = condition.get("values")
    if isinstance(values, list) and values:
        rendered = [value if isinstance(value, str) else json_compact(value) for value in values]
        return f"{operator} [{', '.join(rendered)}]"
    return str(operator)


def render_condition_group(group: dict, index: ModelIndex | None = None) -> str:
    """渲染条件组（ConditionGroup）为「项 <logic> 项」文本。

    嵌套条件组（自身含 items 键的项）递归渲染并加括号；渲染结果为
    空串的项跳过，不参与连接。

    Args:
        group: 条件组 dict；logic 缺省取 and；空 items 或入参不是 dict
            时输出空串。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        连接后的文本；无有效项时为空串。
    """
    if not isinstance(group, dict):
        return ""
    items = group.get("items")
    if not isinstance(items, list):
        return ""
    logic = group.get("logic")  # 组内逻辑连接词（如 and / or），缺省 and
    joiner = f" {logic} " if isinstance(logic, str) and logic.strip() else " and "
    parts = []  # 非空项的渲染文本
    for item in items:
        if isinstance(item, dict) and "items" in item:
            text = render_condition_group(item, index)
            if not text:
                continue  # 空嵌套组不产生括号噪声
            parts.append(f"({text})")
        else:
            text = render_condition(item, index)
            if text:
                parts.append(text)
    return joiner.join(parts)


# ===========五、配置表达式渲染==========
def render_expression(config: dict, index: ModelIndex | None = None) -> str:
    """从表达式配置对象（如 RuleConfig / RuleThen）取可读表达式文本。

    三级取值：expression 字符串 > expressionAst 渲染 > 空串。

    Args:
        config: 含 expression / expressionAst 的配置 dict；入参不是
            dict 时返回空串。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        表达式文本；两者都缺失时为空串。
    """
    if not isinstance(config, dict):
        return ""
    expression = config.get("expression")
    if isinstance(expression, str) and expression.strip():
        return expression
    ast_node = config.get("expressionAst")
    if isinstance(ast_node, dict):
        return render_ast(ast_node, index)
    return ""


def render_expression_lines(config: object, index: ModelIndex | None = None) -> list[str]:
    """把表达式配置渲染为「公式」与「引用明细」两行（各自有则输出）。

    与 :func:`render_expression` 的区别：字符串公式与 AST 引用明细分行
    输出，AST 携带的属性引用码、实体引用码与关系路径不丢。

    Args:
        config: 含 expression / expressionAst 的配置 dict（如 RuleConfig /
            RuleThen）；不是 dict 时返回空列表。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        行列表：expression 为非空字符串时产出「- 公式：…」；expressionAst
        为 dict 时产出「- 引用明细：…」；两者都有则两行都有，只有其一则
        只出一行，都没有则空列表。
    """
    if not isinstance(config, dict):
        return []
    lines = []
    expression = config.get("expression")
    if isinstance(expression, str) and expression.strip():
        lines.append(f"- 公式：{expression}")
    ast_node = config.get("expressionAst")
    if isinstance(ast_node, dict):
        lines.append(f"- 引用明细：{render_ast(ast_node, index)}")
    return lines


# ===========六、模块调试入口==========
if __name__ == "__main__":
    # demo_model：最小示例模型（商品实体含 2 属性 + 一条存于关系），供渲染演示。
    demo_model = {
        "entities": [{
            "refCode": "OBJ_PRODUCT",  # 商品实体引用标识
            "name": "商品",
            "attrs": [
                {"refCode": "PROP_SKU", "name": "skuId"},  # 商品 SKU 属性
                {"refCode": "PROP_PRICE", "name": "售价"},  # 商品售价属性
            ],
        }],
        "relations": [{
            "refCode": "REL_STORED",  # 商品存于门店的关系引用
            "name": "存于",
            "source": "OBJ_PRODUCT",
            "target": "OBJ_STORE",
        }],
    }
    # demo_index：示例模型索引（可解析实体 / 属性 / 关系展示名）。
    demo_index = ModelIndex(demo_model, "demo-model")
    # demo_refs：引用操作数与引用 AST 节点（实体.属性 + 关系路径）。
    demo_refs = {
        "objectRefCode": "OBJ_PRODUCT",
        "propertyRefCode": "PROP_PRICE",
        "relationPath": [{"relationRefCode": "REL_STORED"}],
    }
    print("引用操作数 :", render_operand(demo_refs, demo_index))
    # demo_parameter：动作参数操作数（name 自带前导 $）。
    print("参数操作数 :", render_operand({"type": "parameter", "name": "$stockQty"}, demo_index))
    # demo_constants：各类型常量操作数（字符串 / 布尔 / 列表）。
    print("常量操作数 :", render_operand({"value": "低库存"}, demo_index),
          "|", render_operand({"value": False}, demo_index),
          "|", render_operand({"value": [1, "x"]}, demo_index))
    # demo_binary：二元运算 AST（常量子节点）。
    demo_binary = {"left": {"value": 1}, "operator": "+", "right": {"value": 2}}
    print("二元 AST   :", render_ast(demo_binary, demo_index))
    # demo_unary：一元运算 AST（算子 + 操作数子节点）。
    demo_unary = {"operator": "not", "operand": {"value": True}}
    print("一元 AST   :", render_ast(demo_unary, demo_index))
    # demo_function：函数调用 AST（子节点参数 + 字符串参数）。
    demo_function = {"function": "MAX", "arguments": [demo_binary, "x"]}
    print("函数 AST   :", render_ast(demo_function, demo_index))
    # demo_condition：算子 + 右侧的条件（*EditorMode 不参与渲染）。
    demo_condition = {"operator": ">", "rightExpression": "100", "rightEditorMode": "advanced"}
    print("条件       :", render_condition(demo_condition, demo_index))
    # demo_binary_condition：真实二元条件项形态（左操作数 + 算子 + 右操作数）。
    demo_binary_condition = {
        "left": {"type": "property", "objectRefCode": "OBJ_PRODUCT", "propertyRefCode": "PROP_PRICE"},
        "operator": "eq",
        "right": {"type": "constant", "value": 10, "valueType": "integer"},
        "expression": None,
        "expressionAst": None,
    }
    print("二元条件   :", render_condition(demo_binary_condition, demo_index))
    # demo_group：条件组（显式 or + 嵌套 and 子组）。
    demo_group = {
        "logic": "or",
        "items": [
            demo_condition,
            {"logic": "and", "items": [{"operator": "<", "rightExpression": "5"}]},
        ],
    }
    print("条件组     :", render_condition_group(demo_group, demo_index))
    # demo_config：含平台字符串表达式的配置对象（expression 优先）。
    print("配置表达式 :", render_expression({"expression": "stock_qty * unit_price"}, demo_index))
    # demo_lines：表达式两行形态（公式行 + AST 引用明细行）。
    demo_lines = render_expression_lines(
        {"expression": "a * b", "expressionAst": {"left": {"value": 1}, "operator": "*", "right": {"value": 2}}},
        demo_index,
    )
    print("表达式两行 :", *demo_lines, sep="\n  ")
    # index 为 None 时引用码原样输出。
    print("无索引引用 :", render_operand(demo_refs, None))
