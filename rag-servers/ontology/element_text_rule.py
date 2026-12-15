"""本体元素渲染（三）：规则的可读全文与检索文本。

主要 Input：规则（MetadataRule）定义 dict 与可选的
:class:`ontology.model.ModelIndex`。
主要 Output：规则全文 ``render_rule_text`` 与检索文本 ``rule_search_text``，
由 ``ontology.element_text_logic`` 的四类分派调用。

ruleConfig 的六个已知形态（conditions / expression / expressionAst /
branches / decision / then）全部渲染；条件、表达式与操作数一律走
``ontology.render``，决策表可读行渲染走 ``ontology.element_text_decision``，
不臆造算子取值枚举。
"""

from ontology.element_text import (
    SPECIALIZED_TEXT_KEYS,
    TYPE_LABELS,
    condition_extra_lines,
    element_header,
    field_line,
    is_blank,
    join_lines,
    name_text,
    property_ref_display,
    ref_display,
    ref_line,
    ref_name,
    ref_or_missing,
    render_other_fields,
    render_value,
    rest_json_line,
    search_text_header,
)
from ontology.element_text_decision import render_decision_lines
from ontology.element_text_extra import ast_extra_line, operand_extra_lines
from ontology.model import ModelIndex, iter_rule_bindings
from ontology.render import (
    json_compact,
    render_condition_group,
    render_expression_lines,
    render_operand,
)

# _RULE_KEYS：规则「已专门渲染」键集合的局部别名（统一集合在 ontology.element_text）。
_RULE_KEYS = SPECIALIZED_TEXT_KEYS["rule"]
# _SCHEDULE_KNOWN_KEYS / _COOLDOWN_KNOWN_KEYS：调度与冷却的已知键；其余键保真。
_SCHEDULE_KNOWN_KEYS = ("cron",)
_COOLDOWN_KNOWN_KEYS = ("value", "unit")
# _RULE_CONFIG_KNOWN_KEYS / _BRANCH_KNOWN_KEYS / _THEN_KNOWN_KEYS / _MAPPING_KNOWN_KEYS：
# ruleConfig 顶层、分支项、then 对象与参数映射项的已知键；其余未知键保真输出。
_RULE_CONFIG_KNOWN_KEYS = ("conditions", "expression", "expressionAst", "branches", "decision", "then")
_BRANCH_KNOWN_KEYS = ("name", "type", "orderIndex", "conditions", "then")
_THEN_KNOWN_KEYS = ("expression", "expressionAst", "actions")
_MAPPING_KNOWN_KEYS = ("paramName", "source")
# _BINDING_KNOWN_KEYS：动作绑定项的已知键；其余未知键保真输出。
_BINDING_KNOWN_KEYS = ("actionRefCode", "parameterMappings")


# ===========一、动作绑定行（执行结果与分支共用）==========
def _binding_lines(then: object, index: ModelIndex | None, prefix: str = "") -> list[str]:
    """渲染动作绑定行「- 动作「名」（ref）：参数映射 $p ← <操作数>」。

    映射项的未知键合并为一条「其余」行挂在绑定行下（键名可见即保真）。

    Args:
        then: RuleThen 配置 dict；非 dict 或无 actions 时返回空列表。
        index: 模型索引；None 时动作名退化为引用码。
        prefix: 行首缩进（分支内两空格，执行结果为空串）。
    Returns:
        绑定行列表。
    """
    if not isinstance(then, dict) or not isinstance(then.get("actions"), list):
        return []
    lines = []
    for binding in then["actions"]:
        if not isinstance(binding, dict):
            lines.append(f"{prefix}- {json_compact(binding)}")
            continue
        ref = binding.get("actionRefCode")
        action = index.action_by_ref.get(ref) if (index is not None and isinstance(ref, str) and ref.strip()) else None
        action_name = name_text(action) if action is not None else ref_or_missing(ref)
        head = f"{prefix}- 动作「{action_name}」（{ref_or_missing(ref)}）"
        merged_rest: dict = {}  # 各映射项未知键合并（同名键后值覆盖，键名仍可见）
        mappings = binding.get("parameterMappings")
        if isinstance(mappings, list) and mappings:
            parts = []
            for mapping in mappings:
                if not isinstance(mapping, dict):
                    parts.append(json_compact(mapping))
                    continue
                source_text = render_operand(mapping.get("source"), index)
                parts.append(f"{ref_or_missing(mapping.get('paramName'))} ← {source_text}")
                merged_rest.update({
                    key: value
                    for key, value in mapping.items()
                    if key not in _MAPPING_KNOWN_KEYS and not is_blank(value)
                })
            head += f"：参数映射 {'，'.join(parts)}"
        lines.append(head)
        for mapping in mappings if isinstance(mappings, list) else []:
            if isinstance(mapping, dict):
                param_text = ref_or_missing(mapping.get("paramName"))
                lines.extend(operand_extra_lines(mapping.get("source"), f"{prefix}  ", subject=param_text))
        if merged_rest:
            lines.append(f"{prefix}  - 其余：{json_compact(merged_rest)}")
        # 绑定项本身（actionRefCode / parameterMappings 之外）的未知键保真
        binding_rest = rest_json_line(binding, _BINDING_KNOWN_KEYS, "其余", f"{prefix}  ")
        if binding_rest:
            lines.append(binding_rest)
    return lines


# ===========二、规则字段行辅助==========
def _then_rest_line(then: object, prefix: str) -> str:
    """then 对象其余未知键的「其余」保真行；非 dict 或无未知键时为空串。"""
    if not isinstance(then, dict):
        return ""
    return rest_json_line(then, _THEN_KNOWN_KEYS, "其余", prefix)


def _branch_lines(branches: object, index: ModelIndex | None) -> list[str]:
    """渲染规则的「## 分支」内容：名称（类型，序号）+ 条件 + 结果表达式 + 动作。"""
    if not isinstance(branches, list):
        return []
    lines = []
    for branch in branches:
        if not isinstance(branch, dict):
            lines.append(f"- {json_compact(branch)}")  # 非法分支保真
            continue
        marks = []
        if not is_blank(branch.get("type")):
            marks.append(f"类型：{render_value(branch['type'])}")
        if not is_blank(branch.get("orderIndex")):
            marks.append(f"序号：{render_value(branch['orderIndex'])}")
        head = f"- {name_text(branch)}"
        if marks:
            head += f"（{'，'.join(marks)}）"
        lines.append(head)
        conditions_text = render_condition_group(branch.get("conditions"), index)
        if conditions_text:
            lines.append(f"  - 条件：{conditions_text}")
        branch_extra = condition_extra_lines(branch.get("conditions"), "    ")
        if branch_extra:
            lines.append(branch_extra)  # 分支条件树的未知键保真（四空格缩进）
        branch_then = branch.get("then")
        # 结果表达式：公式行与引用明细行各占一行（AST 引用码与关系路径不丢）
        lines.extend(f"  {line}" for line in render_expression_lines(branch_then, index))
        branch_ast = branch_then.get("expressionAst") if isinstance(branch_then, dict) else None
        branch_extra = ast_extra_line(branch_ast, "  ")
        if branch_extra:
            lines.append(branch_extra)
        lines.extend(_binding_lines(branch_then, index, prefix="  "))
        # 分支 then 与分支项本身的其余未知键保真
        then_rest = _then_rest_line(branch_then, "  ")
        if then_rest:
            lines.append(then_rest)
        branch_rest = rest_json_line(branch, _BRANCH_KNOWN_KEYS, "其余", "  ")
        if branch_rest:
            lines.append(branch_rest)
    return lines


def _schedule_lines(rule: dict) -> list[str]:
    """渲染规则调度行：cron 表达式优先可读展示，其余键以「调度配置」保真。"""
    schedule = rule.get("schedule")
    if not isinstance(schedule, dict) or not schedule:
        return []
    lines = []
    if not is_blank(schedule.get("cron")):
        lines.append(f"- 调度：cron {render_value(schedule['cron'])}")
    rest_line = rest_json_line(schedule, _SCHEDULE_KNOWN_KEYS, "调度配置")
    if rest_line:
        lines.append(rest_line)
    return lines


def _cooldown_lines(rule: dict) -> list[str]:
    """渲染规则冷却行：值 + 单位可读展示，其余键以「冷却配置」保真。"""
    cooldown = rule.get("cooldown")
    if not isinstance(cooldown, dict) or not cooldown:
        return []
    lines = []
    value = cooldown.get("value")
    unit = cooldown.get("unit")
    if not is_blank(value):
        text = render_value(value)
        if not is_blank(unit):
            text += f" {render_value(unit)}"
        lines.append(f"- 冷却：{text}")
    rest_line = rest_json_line(cooldown, _COOLDOWN_KNOWN_KEYS, "冷却配置")
    if rest_line:
        lines.append(rest_line)
    return lines


# ===========三、规则全文==========
def _rule_config_lines(rule: dict, index: ModelIndex | None) -> list[str]:
    """渲染 ruleConfig 的全部小节：条件 / 表达式 / 分支 / 决策表 / 执行结果 / 绑定的动作。"""
    config = rule.get("ruleConfig")
    if not isinstance(config, dict):
        return []
    lines = []
    conditions_text = render_condition_group(config.get("conditions"), index)
    extra_line = condition_extra_lines(config.get("conditions"))
    if conditions_text or extra_line:
        lines.append("## 条件")
        if conditions_text:
            lines.append(conditions_text)
        if extra_line:
            lines.append(extra_line)  # 条件树未知键（说明 / 标签等）保真
    expression_lines = render_expression_lines(config, index)
    if expression_lines:
        lines.append("## 表达式")
        lines.extend(expression_lines)  # 公式行与引用明细行（各自有则输出）
        expression_extra = ast_extra_line(config.get("expressionAst"))
        if expression_extra:
            lines.append(expression_extra)
    branch_lines = _branch_lines(config.get("branches"), index)
    if branch_lines:
        lines.append("## 分支")
        lines.extend(branch_lines)
    if not is_blank(config.get("decision")):
        lines.append("## 决策表")
        lines.extend(render_decision_lines(config["decision"], index))
    then = config.get("then")
    then_lines = []
    then_lines.extend(render_expression_lines(then, index))  # 公式行 + 引用明细行
    then_extra = ast_extra_line(then.get("expressionAst") if isinstance(then, dict) else None)
    if then_extra:
        then_lines.append(then_extra)
    then_lines.extend(_binding_lines(then, index))
    then_rest = _then_rest_line(then, "  ")
    if then_rest:
        then_lines.append(then_rest)
    if then_lines:
        lines.append("## 执行结果")
        lines.extend(then_lines)
    lines.extend(_bound_action_lines(rule, index))
    # ruleConfig 顶层其余未知键保真（平台日后扩展字段不丢）
    config_rest = rest_json_line(config, _RULE_CONFIG_KNOWN_KEYS, "其余")
    if config_rest:
        lines.append(config_rest)
    return lines


def _bound_action_lines(rule: dict, index: ModelIndex | None) -> list[str]:
    """渲染「## 绑定的动作」：全部动作绑定按 refCode 去重（保持出现顺序）。"""
    seen_refs: list[str] = []
    for binding in iter_rule_bindings(rule):
        ref = binding.get("actionRefCode")
        if isinstance(ref, str) and ref.strip() and ref not in seen_refs:
            seen_refs.append(ref)
    if not seen_refs:
        return []
    return ["## 绑定的动作"] + [f"- {ref_display(ref, index)}" for ref in seen_refs]


def render_rule_text(rule: dict, index: ModelIndex | None = None) -> str:
    """渲染规则元素的可读全文。

    Args:
        rule: 规则定义 dict。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        规则全文文本。
    """
    lines = element_header(TYPE_LABELS["rule"], rule)
    for line in (
        field_line("规则类型", rule.get("ruleType")),
        field_line("模式", rule.get("mode")),
        field_line("描述", rule.get("description")),
        field_line("失败消息", rule.get("failureMessage")),
        field_line("告警提示", rule.get("warning")),
        ref_line("输出实体", rule.get("outputEntityRefCode"), index),
        f"- 输出属性：{property_ref_display(rule.get('outputPropertyRefCode'), index)}"
        if not is_blank(rule.get("outputPropertyRefCode"))
        else "",
        field_line("输出属性名", rule.get("outputPropertyName")),
        field_line("初始化策略", rule.get("initializationStrategy")),
        field_line("严重级别", rule.get("severity")),
        field_line("执行周期", rule.get("executionCycle")),
        *_schedule_lines(rule),
        *_cooldown_lines(rule),
        field_line("标记码", rule.get("markingCodes")),
        field_line("继承标记码", rule.get("inheritedMarkingCodes")),
    ):
        if line:
            lines.append(line)
    lines.extend(_rule_config_lines(rule, index))
    lines.extend(render_other_fields(rule, _RULE_KEYS))
    return join_lines(lines)


# ===========四、规则检索文本==========
def _branch_search_line(branches: object, index: ModelIndex | None) -> str:
    """渲染检索文本的「分支」行：分支名（条件）。

    Args:
        branches: ruleConfig.branches 列表；非 list 或无有效分支时返回空串。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        「分支：…」行文本，各分支以「；」连接；分支无条件时只写分支名。
    """
    if not isinstance(branches, list):
        return ""
    parts = []  # 各分支的文本段
    for branch in branches:
        if not isinstance(branch, dict):
            continue
        conditions_text = render_condition_group(branch.get("conditions"), index)
        if conditions_text:
            parts.append(f"{name_text(branch)}（{conditions_text}）")
        else:
            parts.append(name_text(branch))
    return f"分支：{'；'.join(parts)}" if parts else ""


def _decision_search_line(decision: object) -> str:
    """渲染检索文本的「决策表」行：节点名与输入 / 输出列名。

    Args:
        decision: ruleConfig.decision；非 dict 时返回空串。
    Returns:
        单节点形态「决策表：节点 <名>；输入：…；输出：…」；多节点形态
        「决策表：节点 <名>（输入：…；输出：…）；节点 <名>（…）」；无
        有效节点时为空串。
    """
    if not isinstance(decision, dict):
        return ""
    node_texts = []  # 各节点的 (节点名, 输入/输出段列表)
    for node in decision.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        inputs_text = "、".join(name_text(item) for item in node.get("inputs") or [] if isinstance(item, dict))
        outputs_text = "、".join(name_text(item) for item in node.get("outputs") or [] if isinstance(item, dict))
        segments = []  # 节点段内的输入 / 输出小段（空列表不输出该段）
        if inputs_text:
            segments.append(f"输入：{inputs_text}")
        if outputs_text:
            segments.append(f"输出：{outputs_text}")
        node_texts.append((name_text(node), segments))
    if not node_texts:
        return ""
    if len(node_texts) == 1:
        # 单节点：节点名后直接接输入 / 输出段（无括号）
        node_name, segments = node_texts[0]
        return f"决策表：{'；'.join([f'节点 {node_name}', *segments])}"
    # 多节点：各节点段括号包输入 / 输出，段间用「；」连接
    rendered = [
        f"节点 {node_name}（{'；'.join(segments)}）" if segments else f"节点 {node_name}"
        for node_name, segments in node_texts
    ]
    return f"决策表：{'；'.join(rendered)}"


def rule_search_text(rule: dict, index: ModelIndex | None = None) -> str:
    """渲染规则检索文本：首行 + 描述 + 规则类型 + 输出 + 绑定动作
    + 结构信号行（条件 / 分支 / 决策表，各自有则输出）。"""
    lines = [search_text_header(TYPE_LABELS["rule"], rule)]
    if not is_blank(rule.get("description")):
        lines.append(f"描述：{render_value(rule['description'])}")
    if not is_blank(rule.get("ruleType")):
        lines.append(f"规则类型：{render_value(rule['ruleType'])}")
    # 输出：优先属性（实体.属性），其次输出实体，再次输出属性名
    output_text = ""
    if not is_blank(rule.get("outputPropertyRefCode")):
        output_text = property_ref_display(rule["outputPropertyRefCode"], index)
    elif not is_blank(rule.get("outputEntityRefCode")):
        output_text = ref_display(rule["outputEntityRefCode"], index)
    elif not is_blank(rule.get("outputPropertyName")):
        output_text = render_value(rule["outputPropertyName"])
    if output_text:
        lines.append(f"输出：{output_text}")
    action_names = []
    seen: set[str] = set()
    for binding in iter_rule_bindings(rule):
        ref = binding.get("actionRefCode")
        if isinstance(ref, str) and ref.strip() and ref not in seen:
            seen.add(ref)
            action_names.append(ref_name(index.action_by_ref, ref))
    if action_names:
        lines.append(f"绑定动作：{'、'.join(action_names)}")
    # 结构信号行：条件 / 分支 / 决策表（各自有则输出，供 Agent 检索命中）
    config = rule.get("ruleConfig")
    if isinstance(config, dict):
        conditions_text = render_condition_group(config.get("conditions"), index)
        if conditions_text:
            lines.append(f"条件：{conditions_text}")
        branch_line = _branch_search_line(config.get("branches"), index)
        if branch_line:
            lines.append(branch_line)
        decision_line = _decision_search_line(config.get("decision"))
        if decision_line:
            lines.append(decision_line)
    return "\n".join(lines)
