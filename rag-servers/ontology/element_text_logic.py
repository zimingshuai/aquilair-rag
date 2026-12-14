"""本体元素渲染（五）：算法与函数的全文、检索文本与四类元素分派。

主要 Input：算法（MetadataAlgorithm）、函数（MetadataFunction）定义
dict 与可选的 :class:`ontology.model.ModelIndex`。
主要 Output：算法 / 函数全文与检索文本，以及
``render_logic_text`` / ``render_logic_search_text`` 对规则 / 动作 /
算法 / 函数四类的分派（供 ``ontology.element_text`` 统一入口调用）。

算法 / 函数的 webhook 端点与部署包（对象存储桶、对象键、入口模块、
入口函数）属于定义信息而非密钥，照常输出。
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
    ref_display,
    ref_or_missing,
    render_other_fields,
    render_value,
    rest_json_line,
    search_text_header,
)
from ontology.model import ModelIndex
from ontology.render import json_compact
from ontology.element_text_action import action_search_text, render_action_text
from ontology.element_text_rule import render_rule_text, rule_search_text

# _ALGORITHM_KEYS / _FUNCTION_KEYS：算法与函数「已专门渲染」键集合的局部别名。
_ALGORITHM_KEYS = SPECIALIZED_TEXT_KEYS["algorithm"]
_FUNCTION_KEYS = SPECIALIZED_TEXT_KEYS["function"]
# 算法输入 / 输出项、函数入口参数项与依赖组内各项的已知键；其余未知键保真输出。
_ALGO_INPUT_KNOWN_KEYS = ("name", "type", "required", "description")
_ALGO_OUTPUT_KNOWN_KEYS = ("name", "dataType", "enumOptions")
_FUNC_INPUT_KNOWN_KEYS = ("name", "valueType", "kind", "required")
_DEP_ITEM_KNOWN_KEYS = ("type", "refCode", "name")
# _DEP_GROUP_KEYS：函数依赖（dependencies）的已知组名；组外未知键保真输出。
_DEP_GROUP_KEYS = ("upstream", "downstream", "relatedActions")


# ===========一、反向引用小节与算法全文==========
def _used_by_action_lines(element: dict, index: ModelIndex | None, index_attr: str) -> list[str]:
    """渲染「## 被以下动作引用」（算法 / 函数的反向索引，index_attr 指定索引名）。"""
    if index is None or not (isinstance(element.get("refCode"), str) and element["refCode"].strip()):
        return []
    return [
        f"- {ref_display(action.get('refCode'), index)}"
        for action in getattr(index, index_attr).get(element["refCode"], [])
    ]


def render_algorithm_text(algorithm: dict, index: ModelIndex | None = None) -> str:
    """渲染算法元素的可读全文（版本 / 输入输出 / 被引用动作）。

    Args:
        algorithm: 算法定义 dict。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        算法全文文本。
    """
    lines = element_header(TYPE_LABELS["algorithm"], algorithm)
    for line in (
        field_line("版本", algorithm.get("version")),
        field_line("分类", algorithm.get("category")),
        field_line("描述", algorithm.get("description")),
        field_line("告警提示", algorithm.get("warning")),
        field_line("webhook 端点", algorithm.get("webhookEndpoint")),
        field_line("连通状态", algorithm.get("connectivityStatus")),
        field_line("标记码", algorithm.get("markingCodes")),
        field_line("继承标记码", algorithm.get("inheritedMarkingCodes")),
    ):
        if line:
            lines.append(line)
    input_lines = []
    for item in algorithm.get("inputs") or []:
        if not isinstance(item, dict):
            input_lines.append(f"- {json_compact(item)}")
            continue
        head = f"- {ref_or_missing(item.get('name'))}"
        segments = []
        if not is_blank(item.get("type")):
            segments.append(render_value(item["type"]))
        if item.get("required") is True:
            segments.append("必填")
        if segments:
            head += f"（{'，'.join(segments)}）"
        if not is_blank(item.get("description")):
            head += f"：{render_value(item['description'])}"
        input_lines.append(head)
        rest_line = rest_json_line(item, _ALGO_INPUT_KNOWN_KEYS, "其余", "  ")
        if rest_line:
            input_lines.append(rest_line)
    if input_lines:
        lines.append("## 输入参数")
        lines.extend(input_lines)
    output_lines = []
    for item in algorithm.get("outputs") or []:
        if not isinstance(item, dict):
            output_lines.append(f"- {json_compact(item)}")
            continue
        head = f"- {ref_or_missing(item.get('name'))}"
        if not is_blank(item.get("dataType")):
            head += f"（{render_value(item['dataType'])}）"
        if not is_blank(item.get("enumOptions")):
            head += f"：枚举选项 {render_value(item['enumOptions'])}"
        output_lines.append(head)
        rest_line = rest_json_line(item, _ALGO_OUTPUT_KNOWN_KEYS, "其余", "  ")
        if rest_line:
            output_lines.append(rest_line)
    if output_lines:
        lines.append("## 输出")
        lines.extend(output_lines)
    used_lines = _used_by_action_lines(algorithm, index, "actions_using_algorithm")
    if used_lines:
        lines.append("## 被以下动作引用")
        lines.extend(used_lines)
    lines.extend(render_other_fields(algorithm, _ALGORITHM_KEYS))
    return join_lines(lines)


# ===========二、函数全文==========
def _dependency_lines(function: dict) -> list[str]:
    """渲染函数「## 依赖」：上游 / 下游 / 相关动作三组，每项一行「名（refCode）」。

    组内每一项占一行（便于未知键以「其余」行挂在该项之下）；dependencies
    组名之外的未知键以「其他依赖」保真。

    Args:
        function: 函数定义 dict。
    Returns:
        依赖行列表；dependencies 缺失或为空时为空列表。
    """
    dependencies = function.get("dependencies")
    if not isinstance(dependencies, dict) or not dependencies:
        return []
    lines = []
    for label, key in (("上游", "upstream"), ("下游", "downstream"), ("相关动作", "relatedActions")):
        items = dependencies.get(key)
        if not isinstance(items, list) or not items:
            continue
        for item in items:
            if isinstance(item, dict):
                lines.append(f"- {label}：{name_text(item)}（{ref_or_missing(item.get('refCode'))}）")
                rest_line = rest_json_line(item, _DEP_ITEM_KNOWN_KEYS, "其余", "  ")
                if rest_line:
                    lines.append(rest_line)
            else:
                lines.append(f"- {label}：{json_compact(item)}")
    rest_line = rest_json_line(dependencies, _DEP_GROUP_KEYS, "其他依赖")
    if rest_line:
        lines.append(rest_line)
    return lines


def render_function_text(function: dict, index: ModelIndex | None = None) -> str:
    """渲染函数元素的可读全文（入口参数 / 依赖 / 部署包 / 被引用动作）。

    Args:
        function: 函数定义 dict。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        函数全文文本。
    """
    lines = element_header(TYPE_LABELS["function"], function)
    for line in (
        field_line("状态", function.get("status")),
        field_line("版本", function.get("version")),
        field_line("描述", function.get("description")),
        field_line("告警提示", function.get("warning")),
        field_line("标记码", function.get("markingCodes")),
        field_line("继承标记码", function.get("inheritedMarkingCodes")),
    ):
        if line:
            lines.append(line)
    input_lines = []
    for item in function.get("inputs") or []:
        if not isinstance(item, dict):
            input_lines.append(f"- {json_compact(item)}")
            continue
        head = f"- {ref_or_missing(item.get('name'))}"
        segments = [
            render_value(item[key])
            for key in ("valueType", "kind")
            if not is_blank(item.get(key))
        ]
        if item.get("required") is True:
            segments.append("必填")
        if segments:
            head += f"（{'，'.join(segments)}）"
        input_lines.append(head)
        rest_line = rest_json_line(item, _FUNC_INPUT_KNOWN_KEYS, "其余", "  ")
        if rest_line:
            input_lines.append(rest_line)
    if input_lines:
        lines.append("## 入口参数")
        lines.extend(input_lines)
    dependency_lines = _dependency_lines(function)
    if dependency_lines:
        lines.append("## 依赖")
        lines.extend(dependency_lines)
    package = package_lines(function.get("packageRef"))
    if package:
        lines.append("## 部署包")
        lines.extend(package)
    used_lines = _used_by_action_lines(function, index, "actions_using_function")
    if used_lines:
        lines.append("## 被以下动作引用")
        lines.extend(used_lines)
    lines.extend(render_other_fields(function, _FUNCTION_KEYS))
    return join_lines(lines)


# ===========三、算法与函数检索文本==========
def algorithm_search_text(algorithm: dict, index: ModelIndex | None = None) -> str:
    """渲染算法检索文本：首行 + 描述 + 输入名列表 + 输出名列表。"""
    lines = [search_text_header(TYPE_LABELS["algorithm"], algorithm)]
    if not is_blank(algorithm.get("description")):
        lines.append(f"描述：{render_value(algorithm['description'])}")
    for label, key in (("输入", "inputs"), ("输出", "outputs")):
        names = [
            ref_or_missing(item.get("name"))
            for item in (algorithm.get(key) or [])
            if isinstance(item, dict)
        ]
        if names:
            lines.append(f"{label}：{'、'.join(names)}")
    return "\n".join(lines)


def function_search_text(function: dict, index: ModelIndex | None = None) -> str:
    """渲染函数检索文本：首行 + 描述 + 状态 + 入参名列表。"""
    lines = [search_text_header(TYPE_LABELS["function"], function)]
    if not is_blank(function.get("description")):
        lines.append(f"描述：{render_value(function['description'])}")
    if not is_blank(function.get("status")):
        lines.append(f"状态：{render_value(function['status'])}")
    input_names = [
        ref_or_missing(item.get("name"))
        for item in (function.get("inputs") or [])
        if isinstance(item, dict)
    ]
    if input_names:
        lines.append(f"入参：{'、'.join(input_names)}")
    return "\n".join(lines)


# ===========四、四类元素分派入口==========
def render_logic_text(element_type: str, definition: dict, index: ModelIndex | None = None) -> str:
    """分派规则 / 动作 / 算法 / 函数的可读全文渲染。

    Args:
        element_type: 元素类型（rule / action / algorithm / function）。
        definition: 元素定义 dict。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        可读全文文本。
    Raises:
        ValueError: element_type 不在本模块负责的四类之内。
    """
    if element_type == "rule":
        return render_rule_text(definition, index)
    if element_type == "action":
        return render_action_text(definition, index)
    if element_type == "algorithm":
        return render_algorithm_text(definition, index)
    if element_type == "function":
        return render_function_text(definition, index)
    raise ValueError(f"未知的元素类型：{element_type}")


def render_logic_search_text(element_type: str, definition: dict, index: ModelIndex | None = None) -> str:
    """分派规则 / 动作 / 算法 / 函数的检索文本渲染。

    Args:
        element_type: 元素类型（rule / action / algorithm / function）。
        definition: 元素定义 dict。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        检索文本。
    Raises:
        ValueError: element_type 不在本模块负责的四类之内。
    """
    if element_type == "rule":
        return rule_search_text(definition, index)
    if element_type == "action":
        return action_search_text(definition, index)
    if element_type == "algorithm":
        return algorithm_search_text(definition, index)
    if element_type == "function":
        return function_search_text(definition, index)
    raise ValueError(f"未知的元素类型：{element_type}")
