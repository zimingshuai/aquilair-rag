"""本体元素渲染（四）：动作与动作步骤的可读全文与检索文本。

主要 Input：动作（MetadataAction）定义 dict 与可选的
:class:`ontology.model.ModelIndex`。
主要 Output：动作全文 ``render_action_text``（含四类步骤与未知类型的
步骤渲染）与检索文本 ``action_search_text``，由
``ontology.element_text_logic`` 的四类分派调用。

步骤类型只认协议四类（notification / data / function / algorithm），
未知类型整步保真输出；操作数渲染一律走 ``ontology.render``。
"""

from ontology.element_text import (
    SPECIALIZED_TEXT_KEYS,
    TYPE_LABELS,
    element_header,
    field_line,
    is_blank,
    join_lines,
    name_text,
    package_lines,
    property_ref_display,
    ref_display,
    ref_name,
    ref_or_missing,
    render_other_fields,
    render_value,
    rest_json_line,
    search_text_header,
)
from ontology.element_text_extra import operand_extra_lines
from ontology.model import (
    STEP_TYPE_ALGORITHM,
    STEP_TYPE_DATA,
    STEP_TYPE_FUNCTION,
    STEP_TYPE_NOTIFICATION,
    STEP_TYPES,
    ModelIndex,
)
from ontology.render import json_compact, render_operand

# _ACTION_KEYS：动作「已专门渲染」键集合的局部别名（统一集合在 ontology.element_text）。
_ACTION_KEYS = SPECIALIZED_TEXT_KEYS["action"]
# _STEP_TYPE_LABELS：四类已知步骤类型 -> 步骤行类型标记（中文 + 原始 stepType，
# 便于用户按平台原名检索）。
_STEP_TYPE_LABELS = {
    STEP_TYPE_DATA: "数据 data",
    STEP_TYPE_NOTIFICATION: "通知 notification",
    STEP_TYPE_FUNCTION: "函数 function",
    STEP_TYPE_ALGORITHM: "算法 algorithm",
}
# _PARAM_KNOWN_KEYS：动作参数项的已知键；其余未知键保真输出。
_PARAM_KNOWN_KEYS = ("name", "valueType", "required")
# _STEP_CONFIG_KNOWN_KEYS：各类步骤配置对象的已知键；其余未知键保真输出。
_STEP_CONFIG_KNOWN_KEYS = {
    STEP_TYPE_DATA: ("targetEntityRefCode", "operation", "fieldAssignments"),
    STEP_TYPE_NOTIFICATION: ("channel", "recipients", "content"),
    STEP_TYPE_FUNCTION: ("functionRefCode", "functionVersion", "packageRef", "inputMappings"),
    STEP_TYPE_ALGORITHM: ("algorithmRefCode", "inputMappings"),
}
# _ASSIGNMENT_KNOWN_KEYS / _MAPPING_KNOWN_KEYS：赋值项与入参映射项的已知键。
_ASSIGNMENT_KNOWN_KEYS = ("propertyRefCode", "assignValue")
_MAPPING_KNOWN_KEYS = ("inputName", "source")
# _STEP_KNOWN_KEYS：步骤对象本身的已知键（含四类步骤配置键）；其余键保真。
_STEP_KNOWN_KEYS = (
    "orderIndex", "stepType", "name", "warningStatus", "notification", "data", "function", "algorithm"
)


# ===========一、步骤排序与通用细节==========
def _step_type_label(step_type: object) -> str:
    """步骤类型标记：已知四类取中文标记，未知类型保真「未知类型 <stepType>」。"""
    if step_type in _STEP_TYPE_LABELS:
        return _STEP_TYPE_LABELS[step_type]
    return f"未知类型 {ref_or_missing(step_type)}"


def _sorted_steps(action: dict) -> list[tuple[int, dict]]:
    """动作步骤按 orderIndex 升序稳定排序；orderIndex 缺失或非数值的排最后。

    Args:
        action: 动作定义 dict。
    Returns:
        (排序后序位从 1 开始, 步骤 dict) 列表；非 dict 步骤跳过。
    """
    steps = [(position, step) for position, step in enumerate(action.get("steps") or [], 1) if isinstance(step, dict)]
    # sort_key：数值 orderIndex 优先升序（携带原位置保证稳定），缺失/非数值排最后。
    ordered = sorted(
        steps,
        key=lambda pair: (
            (0, pair[1].get("orderIndex"), pair[0])
            if isinstance(pair[1].get("orderIndex"), (int, float))
            else (1, 0, pair[0])
        ),
    )
    # 返回 (排序后序位从 1 开始, 步骤)；序位用于 orderIndex 缺失时的显示兜底
    return [(rank, step) for rank, (_, step) in enumerate(ordered, 1)]


def _step_number(rank: int, step: dict) -> str:
    """步骤序号文本：orderIndex 有效时显示原值，缺失时显示排序后序位。"""
    order = step.get("orderIndex")
    return str(order) if isinstance(order, (int, float)) else str(rank)


def _input_mapping_text(mapping: object, index: ModelIndex | None) -> str:
    """渲染单条入参映射「<inputName> ← <source 操作数>」；非法形态保真。"""
    if not isinstance(mapping, dict):
        return json_compact(mapping)
    source_text = render_operand(mapping.get("source"), index)
    return f"{ref_or_missing(mapping.get('inputName'))} ← {source_text}"


def _step_detail_lines(step_type: str, config: dict, index: ModelIndex | None) -> list[str]:
    """渲染已知类型步骤的缩进细节行（配置对象与 stepType 同名）。

    Args:
        step_type: 步骤类型（协议四类之一）。
        config: 步骤配置 dict（缺失时按空配置处理）。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        细节行列表。
    """
    prefix = "  "
    lines = []
    if step_type == STEP_TYPE_DATA:
        # 数据步骤：目标实体、操作、逐条赋值（属性经 property_ref_display 保留引用码）
        if not is_blank(config.get("targetEntityRefCode")):
            lines.append(f"{prefix}- 目标实体：{ref_display(config['targetEntityRefCode'], index)}")
        if not is_blank(config.get("operation")):
            lines.append(f"{prefix}- 操作：{render_value(config['operation'])}")
        for assignment in config.get("fieldAssignments") or []:
            if not isinstance(assignment, dict):
                lines.append(f"{prefix}- 赋值：{json_compact(assignment)}")
                continue
            prop_text = property_ref_display(assignment.get("propertyRefCode"), index)
            assign_text = render_operand(assignment.get("assignValue"), index)
            lines.append(f"{prefix}- 赋值：{prop_text} ← {assign_text}")
            lines.extend(operand_extra_lines(assignment.get("assignValue"), prefix))
            rest_line = rest_json_line(assignment, _ASSIGNMENT_KNOWN_KEYS, "其余", prefix)
            if rest_line:
                lines.append(rest_line)
    elif step_type == STEP_TYPE_NOTIFICATION:
        # 通知步骤：渠道、收件人、内容（收件人与内容均为操作数）
        for label, key in (("渠道", "channel"), ("收件人", "recipients"), ("内容", "content")):
            if is_blank(config.get(key)):
                continue
            text = render_value(config[key]) if key == "channel" else render_operand(config[key], index)
            lines.append(f"{prefix}- {label}：{text}")
            if key != "channel":
                lines.extend(operand_extra_lines(config[key], prefix))
    elif step_type == STEP_TYPE_FUNCTION:
        # 函数步骤：函数、函数版本、部署包、逐条入参映射
        if not is_blank(config.get("functionRefCode")):
            lines.append(f"{prefix}- 函数：{ref_display(config['functionRefCode'], index)}")
        if not is_blank(config.get("functionVersion")):
            lines.append(f"{prefix}- 函数版本：{render_value(config['functionVersion'])}")
        lines.extend(package_lines(config.get("packageRef"), prefix=prefix))
        lines.extend(_mapping_lines(config, prefix, index))
    else:
        # 算法步骤：算法、逐条入参映射
        if not is_blank(config.get("algorithmRefCode")):
            lines.append(f"{prefix}- 算法：{ref_display(config['algorithmRefCode'], index)}")
        lines.extend(_mapping_lines(config, prefix, index))
    # 步骤配置对象本身的其余未知键保真（平台日后扩展字段不丢）
    rest_line = rest_json_line(config, _STEP_CONFIG_KNOWN_KEYS[step_type], "其余", prefix)
    if rest_line:
        lines.append(rest_line)
    return lines


def _mapping_lines(config: dict, prefix: str, index: ModelIndex | None) -> list[str]:
    """渲染函数 / 算法步骤的逐条入参映射行（每项未知键以「其余」保真）。"""
    lines = []
    for mapping in config.get("inputMappings") or []:
        lines.append(f"{prefix}- 入参：{_input_mapping_text(mapping, index)}")
        if not isinstance(mapping, dict):
            continue
        lines.extend(
            operand_extra_lines(mapping.get("source"), prefix, subject=ref_or_missing(mapping.get("inputName")))
        )
        rest_line = rest_json_line(mapping, _MAPPING_KNOWN_KEYS, "其余", prefix)
        if rest_line:
            lines.append(rest_line)
    return lines


def _step_lines(rank: int, step: dict, index: ModelIndex | None) -> list[str]:
    """渲染单个步骤：起头行 + 缩进细节行；未知类型整步保真输出。"""
    step_type = step.get("stepType")
    number = _step_number(rank, step)
    if step_type not in STEP_TYPES:
        return [f"{number}. [{_step_type_label(step_type)}] {json_compact(step)}"]
    lines = [f"{number}. [{_step_type_label(step_type)}] {name_text(step)}"]
    config = step.get(step_type)
    lines.extend(_step_detail_lines(step_type, config if isinstance(config, dict) else {}, index))
    if not is_blank(step.get("warningStatus")):
        lines.append(f"  - 告警状态：{render_value(step['warningStatus'])}")
    step_rest = rest_json_line(step, _STEP_KNOWN_KEYS, "其余", "  ")
    if step_rest:
        lines.append(step_rest)
    return lines


# ===========二、动作全文==========
def _action_parameter_lines(action: dict) -> list[str]:
    """渲染动作「## 参数」行：- $name（valueType，必填）；每项未知键以「其余」保真。"""
    lines = []
    for parameter in action.get("parameters") or []:
        if not isinstance(parameter, dict):
            lines.append(f"- {json_compact(parameter)}")
            continue
        head = f"- {ref_or_missing(parameter.get('name'))}"
        segments = []
        if not is_blank(parameter.get("valueType")):
            segments.append(render_value(parameter["valueType"]))
        if parameter.get("required") is True:
            segments.append("必填")
        if segments:
            head += f"（{'，'.join(segments)}）"
        lines.append(head)
        rest_line = rest_json_line(parameter, _PARAM_KNOWN_KEYS, "其余", "  ")
        if rest_line:
            lines.append(rest_line)
    return lines


def _action_validation_lines(action: dict, index: ModelIndex | None) -> list[str]:
    """渲染动作「## 准入规则」：引用码列表经 display；明细列表逐项写启用状态。"""
    lines = []
    for value in action.get("validationRuleRefCodes") or []:
        if isinstance(value, str) and value.strip():
            lines.append(f"- {ref_display(value, index)}")
        elif not is_blank(value):
            lines.append(f"- {render_value(value)}")
    for rule in action.get("validationRules") or []:
        if not isinstance(rule, dict):
            lines.append(f"- {json_compact(rule)}")
            continue
        ref = rule.get("refCode")
        head = f"- {ref_display(ref, index)}"
        if isinstance(rule.get("enabled"), bool):
            head += f"（启用：{'是' if rule['enabled'] else '否'}）"
        lines.append(head)
    return lines


def _used_by_rule_lines(element: dict, index: ModelIndex | None) -> list[str]:
    """渲染「## 被以下规则引用」（rules_using_action 反向索引）。"""
    if index is None or not (isinstance(element.get("refCode"), str) and element["refCode"].strip()):
        return []
    return [
        f"- {ref_display(rule.get('refCode'), index)}"
        for rule in index.rules_using_action.get(element["refCode"], [])
    ]


def render_action_text(action: dict, index: ModelIndex | None = None) -> str:
    """渲染动作元素的可读全文（参数 / 准入规则 / 步骤 / 被引用规则）。

    Args:
        action: 动作定义 dict。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        动作全文文本。
    """
    lines = element_header(TYPE_LABELS["action"], action)
    for line in (
        field_line("执行模式", action.get("executionMode")),
        field_line("是否可数据探索", action.get("dataExplorable")),
        field_line("描述", action.get("description")),
        field_line("告警提示", action.get("warning")),
        field_line("标记码", action.get("markingCodes")),
        field_line("继承标记码", action.get("inheritedMarkingCodes")),
    ):
        if line:
            lines.append(line)
    param_lines = _action_parameter_lines(action)
    if param_lines:
        lines.append("## 参数")
        lines.extend(param_lines)
    validation_lines = _action_validation_lines(action, index)
    if validation_lines:
        lines.append("## 准入规则")
        lines.extend(validation_lines)
    step_lines = [line for rank, step in _sorted_steps(action) for line in _step_lines(rank, step, index)]
    if step_lines:
        lines.append("## 步骤")
        lines.extend(step_lines)
    used_lines = _used_by_rule_lines(action, index)
    if used_lines:
        lines.append("## 被以下规则引用")
        lines.extend(used_lines)
    lines.extend(render_other_fields(action, _ACTION_KEYS))
    return join_lines(lines)


# ===========三、动作检索文本==========
def action_search_text(action: dict, index: ModelIndex | None = None) -> str:
    """渲染动作检索文本：首行 + 描述 + 参数 + 步骤标记 + 调用的函数 / 算法。"""
    lines = [search_text_header(TYPE_LABELS["action"], action)]
    if not is_blank(action.get("description")):
        lines.append(f"描述：{render_value(action['description'])}")
    param_names = [
        ref_or_missing(parameter.get("name"))
        for parameter in (action.get("parameters") or [])
        if isinstance(parameter, dict)
    ]
    if param_names:
        lines.append(f"参数：{'、'.join(param_names)}")
    step_texts = []
    function_names = []
    algorithm_names = []
    for _, step in _sorted_steps(action):
        step_type = step.get("stepType")
        step_texts.append(f"[{_step_type_label(step_type)}] {name_text(step)}")
        config = step.get(step_type) if step_type in STEP_TYPES else None
        if isinstance(config, dict):
            # 收集步骤调用的函数 / 算法名称（找不到引用元素时原样引用码）
            function_map = index.function_by_ref if index is not None else {}
            algorithm_map = index.algorithm_by_ref if index is not None else {}
            if not is_blank(config.get("functionRefCode")):
                function_names.append(ref_name(function_map, config["functionRefCode"]))
            if not is_blank(config.get("algorithmRefCode")):
                algorithm_names.append(ref_name(algorithm_map, config["algorithmRefCode"]))
    if step_texts:
        lines.append(f"步骤：{'、'.join(step_texts)}")
    if function_names:
        lines.append(f"调用函数：{'、'.join(function_names)}")
    if algorithm_names:
        lines.append(f"调用算法：{'、'.join(algorithm_names)}")
    return "\n".join(lines)
