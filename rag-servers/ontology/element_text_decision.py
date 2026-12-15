"""本体元素渲染（四）：规则决策表（decision）的可读行渲染。

主要 Input：ruleConfig.decision 决策表结构 dict（决策对象 objectRefCode、
节点 nodes、节点内的输入列 inputs / 输出列 outputs / 数据行 rows）与可选
的 :class:`ontology.model.ModelIndex`（决策对象引用码 -> 展示名索引）。
主要 Output：决策表的可读行列表 ``render_decision_lines``（不含小节标题，
由 ``ontology.element_text_rule`` 在「## 决策表」小节调用），各层未知键以
「其余：」行保真输出，任何决策表字段都不会丢。

渲染约定：
- 决策对象经 ``ref_display`` 展示为「名称（refCode）」；
- 节点 / 输入列 / 输出列的 ``id`` 是业务标识，照常输出；
- 行内条件按输入列、结果按输出列的 ``id -> name`` 换名，找不到时原样
  输出列 ID；算子（含 any）原样输出，不翻译。
"""

from ontology.element_text import (
    is_blank,
    name_text,
    ref_display,
    ref_or_missing,
    render_value,
    rest_json_line,
)
from ontology.element_text_extra import ast_extra_line
from ontology.model import MISSING_NAME, ModelIndex
from ontology.render import json_compact, render_ast

# 各层结构的已知键；出现这些之外的非空键时经 rest_json_line 以「其余：」行
# 保真输出。*EditorMode（如 rightEditorMode / rangeStartEditorMode）由
# is_skipped_key 统一排除。
_DECISION_KNOWN_KEYS = ("objectRefCode", "nodes")
_NODE_KNOWN_KEYS = ("id", "name", "inputs", "outputs", "rows")
_INPUT_KNOWN_KEYS = ("id", "name", "expression", "expressionAst")
_OUTPUT_KNOWN_KEYS = ("id", "name", "dataType", "enumOptions")
_ROW_KNOWN_KEYS = ("conditions", "results")
# _CONDITION_UNIT_KNOWN_KEYS / _RESULT_UNIT_KNOWN_KEYS：行内条件单元与结果
# 单元的已知键。
_CONDITION_UNIT_KNOWN_KEYS = (
    "operator",
    "rightExpression",
    "rightExpressionAst",
    "expression",
    "expressionAst",
    "values",
)
_RESULT_UNIT_KNOWN_KEYS = ("expression", "expressionAst", "editorMode")


def _id_text(value: object) -> str:
    """渲染节点 / 列的 ID 文本（业务标识，保真不丢）。

    Args:
        value: 节点或列的 id 字段值。
    Returns:
        ID 文本：有效字符串原样、其他值经 render_value 保真（数值等）、
        缺失或空白用 <缺失> 占位。
    """
    if isinstance(value, str) and value.strip():
        return value
    if value is None or (isinstance(value, str) and not value.strip()):
        return MISSING_NAME
    return render_value(value)


# ===========一、节点输入列与输出列渲染==========
def _input_lines(inputs: object, index: ModelIndex | None) -> list[str]:
    """渲染节点输入列行与引用明细行（两空格缩进，明细行四空格缩进）。

    Args:
        inputs: 节点的输入列列表；非 list 时不输出。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        输入列行列表：头行冒号后放字符串公式，缺失时改放 AST 渲染文本；
        字符串公式已占头行且 expressionAst 为 dict 时，AST 的引用码与
        关系路径以「引用明细」行补充（避免同一 AST 渲染文本重复出现）。
    """
    if not isinstance(inputs, list):
        return []
    lines = []
    for item in inputs:
        if not isinstance(item, dict):
            lines.append(f"  - {json_compact(item)}")  # 非法输入列保真
            continue
        head = f"  - 输入列：{name_text(item)}（{_id_text(item.get('id'))}）"
        expression = item.get("expression")
        ast_node = item.get("expressionAst")
        if isinstance(expression, str) and expression.strip():
            head += f"：{expression}"
        elif isinstance(ast_node, dict):
            head += f"：{render_ast(ast_node, index)}"  # 无字符串公式时改放 AST 渲染
        lines.append(head)
        # 字符串公式已占头行时，AST 携带的引用码与关系路径以明细行补充
        if isinstance(expression, str) and expression.strip() and isinstance(ast_node, dict):
            lines.append(f"    - 引用明细：{render_ast(ast_node, index)}")
        rest_line = rest_json_line(item, _INPUT_KNOWN_KEYS, "其余", "  ")
        if rest_line:
            lines.append(rest_line)
        ast_line = ast_extra_line(ast_node, "    ")
        if ast_line:
            lines.append(ast_line)
    return lines


def _output_lines(outputs: object) -> list[str]:
    """渲染节点输出列行与枚举选项行（两空格缩进，枚举行四空格缩进）。

    Args:
        outputs: 节点的输出列列表；非 list 时不输出。
    Returns:
        输出列行列表：dataType 为空时头行只留名称段；enumOptions 非空时
        输出「枚举选项」行。
    """
    if not isinstance(outputs, list):
        return []
    lines = []
    for item in outputs:
        if not isinstance(item, dict):
            lines.append(f"  - {json_compact(item)}")  # 非法输出列保真
            continue
        head = f"  - 输出列：{name_text(item)}（{_id_text(item.get('id'))}）"
        if not is_blank(item.get("dataType")):
            head += f"：{render_value(item['dataType'])}"
        lines.append(head)
        if not is_blank(item.get("enumOptions")):
            lines.append(f"    - 枚举选项：{render_value(item['enumOptions'])}")
        rest_line = rest_json_line(item, _OUTPUT_KNOWN_KEYS, "其余", "  ")
        if rest_line:
            lines.append(rest_line)
    return lines


# ===========二、数据行渲染==========
def _right_value_text(unit: dict, index: ModelIndex | None) -> str:
    """取条件单元右值文本：rightExpression 字符串 > rightExpressionAst > values。

    Args:
        unit: 行内条件单元 dict。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        右值文本；三类右值都缺失时为空串（一元条件无右值）。
    """
    right_expression = unit.get("rightExpression")
    if isinstance(right_expression, str) and right_expression.strip():
        return right_expression
    right_ast = unit.get("rightExpressionAst")
    if isinstance(right_ast, dict):
        return render_ast(right_ast, index)
    values = unit.get("values")
    if isinstance(values, list) and values:
        rendered = [value if isinstance(value, str) else json_compact(value) for value in values]
        return f"[{', '.join(rendered)}]"
    return ""


def _condition_unit_text(
    column_id: object, unit: object, input_names: dict, index: ModelIndex | None
) -> str:
    """渲染行内单个条件项「<输入列名> <operator>[ <右值>]」。

    Args:
        column_id: 行条件 dict 的键（输入列 ID）。
        unit: 条件单元；非 dict 时走紧凑 JSON 保真。
        input_names: 本节点输入列 ID -> 列名映射（找不到时原样输出 ID）。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        条件项文本；算子缺失时整项以「列名：紧凑 JSON」保真。
    """
    column_name = input_names.get(column_id, column_id)
    if not isinstance(unit, dict):
        return f"{column_name} {json_compact(unit)}"  # 非法条件单元保真
    operator = unit.get("operator")
    if operator is None:
        return f"{column_name}：{json_compact(unit)}"  # 无算子的形态保真
    text = f"{column_name} {operator}"  # 算子原样输出（any 等不翻译）
    right = _right_value_text(unit, index)
    if right:
        text += f" {right}"
    return text


def _result_unit_text(column_id: object, unit: object, output_names: dict, index: ModelIndex | None) -> str:
    """渲染行内单个结果项「<输出列名> = <表达式>」。

    Args:
        column_id: 行结果 dict 的键（输出列 ID）。
        unit: 结果单元；非 dict 时走紧凑 JSON 保真。
        output_names: 本节点输出列 ID -> 列名映射（找不到时原样输出 ID）。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        结果项文本：值取 expression 字符串，缺失时用 render_ast(expressionAst)。
    """
    column_name = output_names.get(column_id, column_id)
    if not isinstance(unit, dict):
        return f"{column_name} = {json_compact(unit)}"  # 非法结果单元保真
    expression = unit.get("expression")
    if isinstance(expression, str) and expression.strip():
        value_text = expression
    else:
        value_text = render_ast(unit.get("expressionAst"), index)
    return f"{column_name} = {value_text}"


def _unit_rest_lines(row: dict, known_keys: tuple[str, ...], section: str, names: dict) -> list[str]:
    """收集行内条件或结果单元的「其余（列名）」保真行（缩进与所在行对齐）。

    Args:
        row: 数据行 dict。
        known_keys: 条件或结果单元的已知键元组。
        section: "conditions" 或 "results"。
        names: 本节点列 ID -> 列名映射（找不到列时原样输出列 ID）。
    Returns:
        保真行列表；单元无未知非空键时为空列表。
    """
    lines = []
    units = row.get(section)
    if isinstance(units, dict):
        for column_id, unit in units.items():
            if isinstance(unit, dict):
                column_name = names.get(column_id, column_id)
                rest_line = rest_json_line(unit, known_keys, f"其余（{column_name}）", "  ")
                if rest_line:
                    lines.append(rest_line)
    return lines


def _unit_extra_lines(
    row: dict, section: str, ast_keys: tuple[str, ...], label: str, names: dict
) -> list[str]:
    """收集行内条件或结果单元语法树的附加字段行（带列名定位）。

    Args:
        row: 数据行 dict。
        section: "conditions" 或 "results"。
        ast_keys: 需要检查的语法树键名元组（按顺序逐个产出）。
        label: 附加字段行中文字段名（条件附加字段 / 结果附加字段）。
        names: 本节点列 ID -> 列名映射（找不到列时原样输出列 ID）。
    Returns:
        附加字段行列表；语法树无未知键或单元不是 dict 时为空列表。
    """
    lines = []
    units = row.get(section)
    if not isinstance(units, dict):
        return lines
    for column_id, unit in units.items():
        if not isinstance(unit, dict):
            continue
        column_name = names.get(column_id, column_id)
        for ast_key in ast_keys:
            ast_node = unit.get(ast_key)
            if isinstance(ast_node, dict):
                extra_line = ast_extra_line(ast_node, "  ", f"{label}（{column_name}）")
                if extra_line:
                    lines.append(extra_line)
    return lines


def _row_lines(node: dict, index: ModelIndex | None) -> list[str]:
    """渲染节点数据行「第 N 行：条件 → 结果」及各单元未知键保真行。

    Args:
        node: 决策节点 dict（用其 inputs / outputs 建列 ID -> 列名映射）。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        数据行列表：行号从 1 起按 rows 顺序；多个条件 / 结果各以「；」
        连接，条件与结果之间用「 → 」；行号与内容都保留，不静默丢弃。
    """
    rows = node.get("rows")
    if not isinstance(rows, list):
        return []
    # input_names / output_names：本节点列 ID -> 列名映射
    input_names = {item.get("id"): name_text(item) for item in node.get("inputs") or [] if isinstance(item, dict)}
    output_names = {item.get("id"): name_text(item) for item in node.get("outputs") or [] if isinstance(item, dict)}
    lines = []
    for row_index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            lines.append(f"  - 第 {row_index} 行：{json_compact(row)}")  # 非法数据行保真
            continue
        condition_texts = []
        conditions = row.get("conditions")
        if isinstance(conditions, dict):
            condition_texts = [_condition_unit_text(cid, unit, input_names, index) for cid, unit in conditions.items()]
        result_texts = []
        results = row.get("results")
        if isinstance(results, dict):
            result_texts = [_result_unit_text(cid, unit, output_names, index) for cid, unit in results.items()]
        parts = []
        if condition_texts:
            parts.append("；".join(condition_texts))
        if result_texts:
            parts.append("；".join(result_texts))
        lines.append(f"  - 第 {row_index} 行：{' → '.join(parts)}")
        lines.extend(_unit_rest_lines(row, _CONDITION_UNIT_KNOWN_KEYS, "conditions", input_names))
        lines.extend(_unit_rest_lines(row, _RESULT_UNIT_KNOWN_KEYS, "results", output_names))
        lines.extend(
            _unit_extra_lines(
                row, "conditions", ("rightExpressionAst", "expressionAst"), "条件附加字段", input_names
            )
        )
        lines.extend(_unit_extra_lines(row, "results", ("expressionAst",), "结果附加字段", output_names))
        row_rest = rest_json_line(row, _ROW_KNOWN_KEYS, "其余", "  ")
        if row_rest:
            lines.append(row_rest)
    return lines


# ===========三、决策表行入口==========
def render_decision_lines(decision: object, index: ModelIndex | None = None) -> list[str]:
    """渲染决策表为可读行列表（不含「## 决策表」标题，标题由调用方输出）。

    Args:
        decision: ruleConfig.decision 决策表结构；非 dict 时整体以紧凑
            JSON 保真为一行。
        index: 模型索引；None 时决策对象引用码原样输出。
    Returns:
        行列表：决策对象（objectRefCode 非空时）→ 各节点（节点行、输入列、
        输出列与数据行）；各层未知非空键以「其余：」行保真。
    """
    if not isinstance(decision, dict):
        return [json_compact(decision)]
    lines = []
    object_ref = decision.get("objectRefCode")
    if not is_blank(object_ref):
        lines.append(f"- 决策对象：{ref_display(object_ref, index)}")
    decision_rest = rest_json_line(decision, _DECISION_KNOWN_KEYS, "其余")
    if decision_rest:
        lines.append(decision_rest)
    for node in decision.get("nodes") or []:
        if not isinstance(node, dict):
            lines.append(f"- {json_compact(node)}")  # 非法节点保真
            continue
        lines.append(f"- 节点：{name_text(node)}（{_id_text(node.get('id'))}）")
        node_rest = rest_json_line(node, _NODE_KNOWN_KEYS, "其余")
        if node_rest:
            lines.append(node_rest)
        lines.extend(_input_lines(node.get("inputs"), index))
        lines.extend(_output_lines(node.get("outputs")))
        lines.extend(_row_lines(node, index))
    return lines


# ===========四、模块调试入口==========
if __name__ == "__main__":
    # demo_decision：最小决策表（1 输入列 1 输出列 1 行）。
    demo_decision = {
        "objectRefCode": "OBJ_ORDER",  # 决策对象实体引用
        "nodes": [
            {
                "id": "NODE_1",  # 节点标识
                "name": "订单分类",
                "inputs": [{
                    "id": "INPUT_AMT", "name": "金额", "expression": "[订单.金额]",
                    "expressionAst": {"objectRefCode": "OBJ_ORDER", "propertyRefCode": "PROP_AMT"},
                }],
                "outputs": [{"id": "OUTPUT_LEVEL", "name": "等级", "dataType": "string", "enumOptions": ["高", "低"]}],
                "rows": [{
                    "conditions": {
                        "INPUT_AMT": {"operator": "gt", "rightExpression": "100", "rightEditorMode": "value"}
                    },
                    "results": {
                        "OUTPUT_LEVEL": {
                            "expression": "高",
                            "expressionAst": {"value": "高"},
                            "editorMode": "value",
                        }
                    },
                }],
            }
        ],
    }
    print(*render_decision_lines(demo_decision, None), sep="\n")
