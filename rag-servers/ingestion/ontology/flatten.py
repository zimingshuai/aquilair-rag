"""本体元素编码文本渲染：确定性字段模板（默认）与旧版字符串叶子（A/B 对照）。

主要 Input：元素定义 dict（工作区模型中的 rule / action / function 等元素）、
元素类型字符串与 :class:`ingestion.ontology.model.ModelIndex`（引用码 -> 展示名索引）。
主要 Output：``render_search_text`` 产出的编码文本——确定性模板自然语言：
首行「类型：名称（refCode）」，之后按定义键顺序递归输出「字段标签：值」行
（键名、数字、布尔与嵌套结构全部进入文本）；``render_search_text_leaves``
保留旧版字符串叶子渲染，仅作 A/B 对照基线，不用于生产入库。

渲染约定：
- 字段标签取 ``ingestion.ontology.key_labels.KEY_LABELS``，未收录的键退回原键名；
- 值为 None / 空串 / 空 list / 空 dict 的字段不输出，``position`` 与键名以
  ``EditorMode`` 结尾的界面状态字段不输出，元素顶层 ``id`` / ``refCode`` /
  ``name`` 不输出（首行已含类型、名称与引用码；嵌套结构里的照常输出）；
- 字符串命中模型内已知元素或属性的 refCode 时解析为展示文本：元素为
  「名称（refCode）」、属性为「实体名.属性名（refCode）」；
- 布尔渲染为「是 / 否」，数值原样输出；嵌套 dict / list 每层缩进两个空格；
- 编码文本整体按 UTF-8 字节截断到 ``SEARCH_TEXT_MAX_LENGTH``。
"""

from ingestion.ontology.key_labels import KEY_LABELS
from ingestion.ontology.model import MISSING_NAME, NAME_KEY, REF_KEY, ModelIndex

# ===========一、公共常量==========
# TYPE_LABELS：元素类型 -> 中文类型名（编码文本首行用）。
TYPE_LABELS = {
    "entity": "实体",
    "property": "属性",
    "relation": "关系",
    "rule": "规则",
    "action": "动作",
    "algorithm": "算法",
    "function": "函数",
}


# ===========二、通用原语==========
def is_skipped_key(key: str) -> bool:
    """判断键是否为不输出字段：``position`` 或以 ``EditorMode`` 结尾。

    Args:
        key: 定义 dict 的键名。
    Returns:
        该键属于界面状态字段时 True（不输出）。
    """
    return key == "position" or key.endswith("EditorMode")


def name_text(item: dict) -> str:
    """取元素展示名称；name 缺失或去空白后为空时用占位符（与索引口径一致）。

    Args:
        item: 元素定义 dict（或含 name 的嵌套 dict）。
    Returns:
        展示名称文本；缺失时为 ``MISSING_NAME``。
    """
    name = item.get("name")
    return name if isinstance(name, str) and name.strip() else MISSING_NAME


def ref_or_missing(ref: object) -> str:
    """引用值文本：无效引用（缺失 / 非字符串 / 空白）显示占位符。

    Args:
        ref: 原始引用值。
    Returns:
        有效引用原样返回；无效时返回 ``MISSING_NAME``。
    """
    return ref if isinstance(ref, str) and ref.strip() else MISSING_NAME


def _resolve_ref_name(text: str, model: ModelIndex | None) -> str:
    """把字符串中命中的元素 / 属性引用码解析为名称（旧版叶子渲染用），未命中原样返回。"""
    if model is None:
        return text
    if text in model.property_by_ref:
        # property_by_ref：属性 refCode -> (所属实体 dict, 属性 dict)
        return name_text(model.property_by_ref[text][1])
    for by_ref in (
        model.entity_by_ref,
        model.relation_by_ref,
        model.rule_by_ref,
        model.action_by_ref,
        model.algorithm_by_ref,
        model.function_by_ref,
    ):
        item = by_ref.get(text)
        if item is not None:
            return name_text(item)
    return text


def _resolve_ref_display(text: str, model: ModelIndex | None) -> str:
    """把字符串中命中的元素 / 属性引用码解析为展示文本（保留 refCode），未命中原样返回。

    Args:
        text: 字段字符串值。
        model: 模型索引；None 时原样返回。
    Returns:
        属性引用为「实体名.属性名（refCode）」，元素引用为「名称（refCode）」，
        未命中时为原文。
    """
    if model is None:
        return text
    if text in model.property_by_ref:
        return f"{model.property_display(text)}（{text}）"
    displayed = model.display(text)
    return displayed if displayed != text else text


# ===========三、模板渲染（默认）==========
def _is_blank(value: object) -> bool:
    """判断字段值是否为空（None、空白字符串、空列表、空字典）；0 与 False 不算空。"""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, dict)):
        return not value
    return False


def _scalar_text(value: object, model: ModelIndex | None) -> str:
    """渲染标量值：布尔为「是 / 否」、字符串解析引用、数值等原样转字符串。

    Args:
        value: 标量字段值（非 None）。
        model: 模型索引；None 时字符串原样输出。
    Returns:
        标量展示文本。
    """
    if isinstance(value, bool):  # bool 是 int 子类，须先于数值判断
        return "是" if value else "否"
    if isinstance(value, str):
        return _resolve_ref_display(value, model)
    return str(value)


def _render_list_items(items: list, indent: str, model: ModelIndex | None) -> list[str]:
    """渲染列表项：dict 项递归展开字段，标量项输出值行，空项与空嵌套跳过。

    Args:
        items: 待渲染的列表。
        indent: 列表项行首缩进（每层两个空格）。
        model: 模型索引；None 时引用码原样输出。
    Returns:
        列表项渲染行列表。
    """
    lines: list[str] = []
    for item in items:
        if _is_blank(item):
            continue
        if isinstance(item, dict):
            lines.extend(_render_fields(item, indent, model, top_level=False))
        elif isinstance(item, list):
            lines.extend(_render_list_items(item, indent, model))
        else:
            lines.append(f"{indent}- {_scalar_text(item, model)}")
    return lines


def _render_fields(
    mapping: dict, indent: str, model: ModelIndex | None, top_level: bool
) -> list[str]:
    """按定义键顺序递归渲染「字段标签：值」行（空值跳过，未知键用原键名作标签）。

    Args:
        mapping: 待渲染的 dict（顶层元素定义或嵌套结构）。
        indent: 行首缩进（顶层为空串，嵌套每层两个空格）。
        model: 模型索引；None 时引用码原样输出。
        top_level: 是否顶层元素定义（顶层额外跳过 id / refCode / name，首行已含）。
    Returns:
        字段行列表（含嵌套结构的子行）；嵌套内容全为空时不输出空标题行。
    """
    lines: list[str] = []
    for key, value in mapping.items():
        if is_skipped_key(key):
            continue
        if top_level and key in ("id", REF_KEY, NAME_KEY):
            continue
        if _is_blank(value):
            continue
        # label：字段中文标签；未收录的键退回原键名保真
        label = KEY_LABELS.get(key, key)
        if isinstance(value, dict):
            child_lines = _render_fields(value, f"{indent}  ", model, top_level=False)
        elif isinstance(value, list):
            child_lines = _render_list_items(value, f"{indent}  ", model)
        else:
            lines.append(f"{indent}- {label}：{_scalar_text(value, model)}")
            continue
        if child_lines:
            lines.append(f"{indent}- {label}：")
            lines.extend(child_lines)
    return lines


def _header_text(definition: dict, element_type: str) -> str:
    """构造编码文本首行「类型：名称（refCode）」。"""
    return (
        f"{TYPE_LABELS[element_type]}：{name_text(definition)}"
        f"（{ref_or_missing(definition.get(REF_KEY))}）"
    )


def _clip_search_text(text: str) -> str:
    """按编码文本上限截断（函数内延迟导入，避免与 elements 模块循环依赖）。"""
    from ingestion.ontology.elements import clip_utf8
    from vector_store.schemas import SEARCH_TEXT_MAX_LENGTH

    return clip_utf8(text, SEARCH_TEXT_MAX_LENGTH)


def render_search_text(definition: dict, element_type: str, model: ModelIndex) -> str:
    """渲染元素的编码文本（确定性模板自然语言：首行标识 + 递归字段行）。

    Args:
        definition: 元素定义 dict（平台原始定义）。
        element_type: 元素类型（``TYPE_LABELS`` 的键之一）。
        model: 工作区模型索引（用于解析引用码为展示名）。
    Returns:
        编码文本：整体按 UTF-8 字节截断到 ``SEARCH_TEXT_MAX_LENGTH``。
    Raises:
        ValueError: element_type 不在 ``TYPE_LABELS`` 内时抛出。
    """
    if element_type not in TYPE_LABELS:
        raise ValueError(f"未知的元素类型：{element_type}")
    lines = [
        _header_text(definition, element_type),
        *_render_fields(definition, "", model, top_level=True),
    ]
    return _clip_search_text("\n".join(lines))


# ===========四、旧版字符串叶子渲染（A/B 对照基线）==========
def _collect_string_leaves(node: object, model: ModelIndex | None, top_level: bool = False) -> list[str]:
    """递归收集 dict / list 中的非空字符串叶子（解析引用名，跳过界面状态字段）。

    Args:
        node: 待遍历的定义节点（dict / list / 标量）。
        model: 模型索引；None 时引用码原样输出。
        top_level: 是否顶层元素定义（顶层额外跳过 ``id``）。
    Returns:
        按出现顺序收集的字符串叶子列表（已做引用名解析，未去重）。
    """
    leaves: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if is_skipped_key(key) or (top_level and key == "id"):
                continue
            if isinstance(value, str):
                if value.strip():
                    leaves.append(_resolve_ref_name(value, model))
            elif isinstance(value, (dict, list)):
                leaves.extend(_collect_string_leaves(value, model, top_level=False))
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, str):
                if item.strip():
                    leaves.append(_resolve_ref_name(item, model))
            elif isinstance(item, (dict, list)):
                leaves.extend(_collect_string_leaves(item, model, top_level=False))
    return leaves


def render_search_text_leaves(definition: dict, element_type: str, model: ModelIndex) -> str:
    """渲染旧版编码文本（首行类型/名称/引用码 + 全部字符串叶子去重保序）。

    仅作 A/B 对照基线保留，不用于生产入库路径；新入库一律走
    ``render_search_text`` 的确定性模板。

    Args:
        definition: 元素定义 dict（平台原始定义）。
        element_type: 元素类型（``TYPE_LABELS`` 的键之一）。
        model: 工作区模型索引（用于解析引用码为名称）。
    Returns:
        编码文本：整体按 UTF-8 字节截断到 ``SEARCH_TEXT_MAX_LENGTH``。
    Raises:
        ValueError: element_type 不在 ``TYPE_LABELS`` 内时抛出。
    """
    if element_type not in TYPE_LABELS:
        raise ValueError(f"未知的元素类型：{element_type}")
    # unique_leaves：去重保序后的字符串叶子（dict.fromkeys 保持首次出现顺序）
    unique_leaves = list(dict.fromkeys(_collect_string_leaves(definition, model, top_level=True)))
    text = _header_text(definition, element_type)
    if unique_leaves:
        text = f"{text}\n{' '.join(unique_leaves)}"
    return _clip_search_text(text)


# ===========五、模块调试入口==========
if __name__ == "__main__":
    # demo_model：最小示例模型（含实体属性、规则、动作、函数引用）。
    demo_model = {
        "entities": [
            {
                "refCode": "OBJ_ORDER",  # 订单实体引用标识
                "name": "订单",
                "attrs": [{"refCode": "PROP_AMOUNT", "name": "金额"}],  # 订单金额属性
            }
        ],
        "relations": [],
        "rules": [
            {
                "refCode": "RULE_AUDIT",  # 示例规则引用标识
                "name": "大额订单审计",
                "ruleConfig": {"expression": "金额 > 10000"},  # 规则表达式
            }
        ],
        "actions": [
            {"refCode": "ACT_NOTIFY", "name": "发送提醒", "steps": []},  # 通知动作
        ],
        "functions": [
            {"refCode": "FUNC_AUDIT", "name": "审计函数", "inputs": []},  # 审计函数
        ],
        "workspaceRevision": 1,
    }
    # demo_index：示例模型索引（用于解析引用码展示名）。
    demo_index = ModelIndex(demo_model, "demo-model")
    # demo_rule：示例规则定义（带界面坐标与嵌套未知字段，观察跳过与保真）。
    demo_rule = {
        "refCode": "RULE_AUDIT",
        "name": "大额订单审计",
        "position": {"x": 1, "y": 2},  # 画布坐标（不输出）
        "enabled": True,
        "description": "金额超过阈值时触发提醒",
        "outputPropertyRefCode": "PROP_AMOUNT",  # 属性引用（解析为实体.属性）
        "ruleConfig": {
            "expression": "金额 > 10000",
            "then": {"actions": [{"actionRefCode": "ACT_NOTIFY"}]},  # 动作引用
        },
        "customField": "未知字段原样保真",  # 未收录键以原键名输出
    }
    print("--- 编码文本（模板版，默认）---")
    print(render_search_text(demo_rule, "rule", demo_index))
    print("--- 编码文本（旧版字符串叶子，A/B 对照）---")
    print(render_search_text_leaves(demo_rule, "rule", demo_index))
