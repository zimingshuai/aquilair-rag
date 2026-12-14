"""本体元素渲染（一）：通用原语与七类元素的统一分派入口。

主要 Input：七类元素定义 dict（ObjectType / ObjectProperty / LinkType /
MetadataRule / MetadataAction / MetadataAlgorithm / MetadataFunction）、
可选的 :class:`ontology.model.ModelIndex`（引用码 -> 展示名索引）与属性的
所属实体 dict。
主要 Output：通用渲染原语（字段行 / 引用展示 / 其他字段兜底 / 部署包 /
检索文本首行等）与 ``render_element_text`` / ``render_element_search_text``
统一分派入口；各类元素的渲染分布在：

- ``ontology.element_text_entity``：实体 / 属性 / 关系；
- ``ontology.element_text_rule``：规则；
- ``ontology.element_text_action``：动作（含步骤渲染）；
- ``ontology.element_text_logic``：算法 / 函数与四类分派。

渲染总原则：
- 首行 ``# <类型中文名>：<名称>``，字段行 ``- <中文字段名>：<值>``，
  子节标题 ``## <小节名>``，嵌套项缩进两个空格；
- 值为 None / 空串 / 空列表 / 空字典的字段不输出；``position`` 与键名以
  ``EditorMode`` 结尾的界面状态字段不输出；
- 元素顶层的平台内部主键 ``id`` 不输出（载荷保真），嵌套结构里的
  ``id``（如决策表节点与输入输出列标识）照常输出；
- 定义里未被专门渲染的其余键（含平台日后新增字段）统一落入末尾
  ``## 其他字段`` 小节；嵌套结构（步骤配置、各类映射项、条件树等）里
  已知键之外的键以「其余：」行保真输出，任何定义字段都不会丢。
"""

from ontology.model import MISSING_NAME, ModelIndex
from ontology.render import json_compact

# ===========一、通用渲染原语==========
# SPECIALIZED_TEXT_KEYS：七类元素「已专门渲染」的原始键集合。原始定义里
# 不在该集合、也不属于不输出字段的键，统一进入「## 其他字段」兜底小节。
SPECIALIZED_TEXT_KEYS: dict[str, frozenset[str]] = {
    "entity": frozenset({
        "refCode", "code", "name", "enabled", "description", "icon",
        "tableName", "attrs", "markingCodes", "inheritedMarkingCodes",
        "dataPermission",
    }),
    "property": frozenset({
        "refCode", "code", "name", "type", "required", "isKey",
        "defaultValue", "description", "orderIndex", "enumValues",
        "isDerived", "sourceRuleCode", "columnName", "titleKey",
        "searchable", "valueTypeId", "markingCodes", "inheritedMarkingCodes",
    }),
    "relation": frozenset({
        "refCode", "code", "name", "source", "target", "cardinality",
        "description", "sourcePropertyRefCode", "targetPropertyRefCode",
        "markingCodes", "inheritedMarkingCodes",
    }),
    "rule": frozenset({
        "refCode", "code", "name", "enabled", "ruleType", "mode",
        "warning", "description", "failureMessage", "ruleConfig",
        "outputEntityRefCode", "outputPropertyRefCode", "outputPropertyName",
        "initializationStrategy", "severity", "executionCycle", "schedule",
        "cooldown", "markingCodes", "inheritedMarkingCodes",
    }),
    "action": frozenset({
        "refCode", "code", "name", "enabled", "dataExplorable", "warning",
        "description", "executionMode", "parameters", "validationRuleRefCodes",
        "validationRules", "steps", "markingCodes", "inheritedMarkingCodes",
    }),
    "algorithm": frozenset({
        "refCode", "code", "name", "enabled", "version", "warning",
        "category", "description", "webhookEndpoint", "connectivityStatus",
        "inputs", "outputs", "markingCodes", "inheritedMarkingCodes",
    }),
    "function": frozenset({
        "refCode", "code", "name", "description", "enabled", "warning",
        "status", "version", "packageRef", "inputs", "dependencies",
        "markingCodes", "inheritedMarkingCodes",
    }),
}

# TYPE_LABELS：元素类型 -> 中文类型名（全文首行与检索文本首行共用）。
TYPE_LABELS = {
    "entity": "实体",
    "property": "属性",
    "relation": "关系",
    "rule": "规则",
    "action": "动作",
    "algorithm": "算法",
    "function": "函数",
}

# _PACKAGE_KEYS：部署包（packageRef）的已知键；其余未知键保真输出。
_PACKAGE_KEYS = ("entryModule", "entryFunc", "ossBucket", "ossObjectKey")


def is_skipped_key(key: str) -> bool:
    """判断键是否为不输出字段：``position`` 或以 ``EditorMode`` 结尾。"""
    return key == "position" or key.endswith("EditorMode")


def is_blank(value: object) -> bool:
    """判断值是否为空：None、空串、去空白后为空的串、空列表、空字典。"""
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return isinstance(value, (list, dict)) and not value


def bool_text(flag: bool) -> str:
    """把布尔值渲染为「是」/「否」。"""
    return "是" if flag else "否"


def render_value(value: object) -> str:
    """按内容约定渲染单个值：布尔是/否、字符串原样、数值原样，其余 JSON 保真。

    Args:
        value: 任意标量或结构值。
    Returns:
        值文本；列表 / 字典走 ``json_compact``。
    """
    if isinstance(value, bool):  # bool 是 int 子类，须先于数值判断
        return bool_text(value)
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    return json_compact(value)


def field_line(label: str, value: object) -> str:
    """渲染字段行「- <label>：<值>」；值为空时返回空串（调用方过滤）。"""
    if is_blank(value):
        return ""
    return f"- {label}：{render_value(value)}"


def true_field_line(label: str, value: object) -> str:
    """布尔项为真时输出「- <label>：是」；为假或缺失时不输出（规格约定）。"""
    if value is True:
        return f"- {label}：是"
    return ""


def name_text(item: dict) -> str:
    """取元素展示名称；name 缺失或去空白后为空时用占位符（与索引口径一致）。"""
    name = item.get("name")
    return name if isinstance(name, str) and name.strip() else MISSING_NAME


def ref_or_missing(ref: object) -> str:
    """引用值文本：无效引用（缺失 / 非字符串 / 空白）显示占位符。"""
    return ref if isinstance(ref, str) and ref.strip() else MISSING_NAME


def ref_display(ref: object, index: ModelIndex | None) -> str:
    """把有效引用码渲染为「名称（refCode）」；无索引或无效引用时兜底。"""
    ref_text = ref_or_missing(ref)
    if index is None or ref_text == MISSING_NAME:
        return ref_text
    return index.display(ref_text)


def property_ref_display(ref: object, index: ModelIndex | None) -> str:
    """把属性引用码渲染为「实体名.属性名（refCode）」，保留引用码供 Agent 取详情。

    索引里找不到该属性时引用码原样返回（不加括号段，避免 ref（ref）噪声）。
    """
    ref_text = ref_or_missing(ref)
    if index is None or ref_text == MISSING_NAME:
        return ref_text
    if ref_text not in index.property_by_ref:
        return ref_text
    return f"{index.property_display(ref_text)}（{ref_text}）"


def ref_line(label: str, ref: object, index: ModelIndex | None) -> str:
    """渲染引用字段行；引用为空时不输出。"""
    if is_blank(ref):
        return ""
    return f"- {label}：{ref_display(ref, index)}"


def property_ref_line(label: str, ref: object, index: ModelIndex | None) -> str:
    """渲染属性引用字段行（实体.属性展示）；引用为空时不输出。"""
    if is_blank(ref):
        return ""
    return f"- {label}：{property_ref_display(ref, index)}"


def join_lines(lines: list[str]) -> str:
    """把非空行按换行连接为全文。"""
    return "\n".join(line for line in lines if line)


def element_header(kind_cn: str, definition: dict) -> list[str]:
    """渲染元素首部：首行「# 类型：名称」+ 引用码 / 编码 / 启用行。

    Args:
        kind_cn: 中文类型名。
        definition: 元素定义 dict。
    Returns:
        首部行列表（编码缺失时不输出该行；无 enabled 键时不输出启用行）。
    """
    lines = [f"# {kind_cn}：{name_text(definition)}"]
    lines.append(f"- 引用码：{ref_or_missing(definition.get('refCode'))}")
    lines.append(field_line("编码", definition.get("code")))
    if "enabled" in definition:
        # 启用口径：仅严格 False 视为停用，与单元构建（ontology.elements）一致。
        lines.append(f"- 启用：{bool_text(definition.get('enabled') is not False)}")
    return lines


def render_other_fields(definition: dict, specialized_keys: frozenset[str]) -> list[str]:
    """渲染「## 其他字段」兜底小节：未专门渲染且非空的键按出现顺序逐行输出。

    键名 ``id``（平台内部主键）跳过不输出，完整定义仍保存在单元载荷
    payload 里；嵌套结构里的 ``id``（决策表节点与输入输出列标识等业务
    标识）不受此影响，照常输出。

    Args:
        definition: 元素定义 dict。
        specialized_keys: 该元素类型已专门渲染的原始键集合。
    Returns:
        小节行列表；无兜底字段时为空列表。
    """
    lines = []
    for key, value in definition.items():
        if key == "id" or key in specialized_keys or is_skipped_key(key) or is_blank(value):
            continue
        lines.append(f"- {key}：{render_value(value)}")
    return ["## 其他字段", *lines] if lines else []


def rest_json_line(source: dict, known_keys: tuple[str, ...], label: str, prefix: str = "") -> str:
    """渲染结构化字段中除已知键外的其余非空键（未知键保真为紧凑 JSON）。

    Args:
        source: 结构化字段 dict（如 schedule / cooldown / packageRef）。
        known_keys: 已被可读渲染的键名元组。
        label: 保真行的中文字段名（如「调度配置」）。
        prefix: 行首缩进。
    Returns:
        保真行文本；无其余非空键时为空串。
    """
    rest = {
        key: value
        for key, value in source.items()
        if key not in known_keys and not is_skipped_key(key) and not is_blank(value)
    }
    return f"{prefix}- {label}：{json_compact(rest)}" if rest else ""


def package_lines(package_ref: object, prefix: str = "") -> list[str]:
    """渲染部署包（packageRef）行：入口模块 / 入口函数 / 对象存储桶 / 对象键。

    Args:
        package_ref: packageRef dict；非 dict 或为空时返回空列表。
        prefix: 行首缩进（动作步骤内两空格，函数元素为空串）。
    Returns:
        部署包行列表；packageRef 携带未知键时以「完整配置」保真。
    """
    if not isinstance(package_ref, dict) or not package_ref:
        return []
    lines = []
    for label, key in (
        ("入口模块", "entryModule"),
        ("入口函数", "entryFunc"),
        ("对象存储桶", "ossBucket"),
        ("对象键", "ossObjectKey"),
    ):
        line = field_line(label, package_ref.get(key))
        if line:
            lines.append(prefix + line)
    rest_line = rest_json_line(package_ref, _PACKAGE_KEYS, "完整配置", prefix)
    if rest_line:
        lines.append(rest_line)
    return lines


# _CONDITION_KNOWN_KEYS：条件树（ConditionGroup / Condition）节点的已知键；
# left / right 是二元条件项的操作数节点（收集未知键时改用操作数已知键递归）；
# *EditorMode 与 position 由 is_skipped_key 统一排除。
_CONDITION_KNOWN_KEYS = (
    "logic",
    "items",
    "left",
    "right",
    "operator",
    "rightExpression",
    "rightExpressionAst",
    "expression",
    "expressionAst",
    "values",
)

# _OPERAND_KNOWN_KEYS：条件项操作数（ConditionOperand）节点的已知键；
# 操作数上出现这些之外的未知非空键时仍以「条件附加字段」保真输出。
_OPERAND_KNOWN_KEYS = (
    "type",
    "objectRefCode",
    "propertyRefCode",
    "name",
    "value",
    "valueType",
    "relationPath",
)


def collect_unknown_keys(node: object, known_keys: tuple[str, ...], path: str = "root") -> list[dict]:
    """递归收集嵌套结构各节点的未知非空键，返回带节点路径的条目列表。

    条件树节点（ConditionGroup / Condition）里表达式语义之外的键（说明、
    标签等平台扩展字段）经本函数收集，避免渲染表达式时静默丢失。
    二元条件项的 left / right 操作数节点改用操作数已知键递归
    （路径形如 ``root.items[0].left``）。

    Args:
        node: 待收集的嵌套结构（dict 节点 / list 容器 / 标量）。
        known_keys: 节点已知键元组（*EditorMode 与 position 自动排除）。
        path: 当前节点的路径标记（递归内部使用，调用方传默认值）。
    Returns:
        条目列表，每条形如 ``{"path": "items[0]", "rest": {"标签": "高危"}}``；
        节点自身有未知非空键才产生条目。
    """
    entries: list[dict] = []
    if isinstance(node, dict):
        rest = {
            key: value
            for key, value in node.items()
            if key not in known_keys and not is_skipped_key(key) and not is_blank(value)
        }
        if rest:
            entries.append({"path": path, "rest": rest})
        items = node.get("items")
        if isinstance(items, list):
            for index, item in enumerate(items):
                entries.extend(collect_unknown_keys(item, known_keys, f"{path}.items[{index}]"))
        # left / right 为操作数 dict 时改用操作数已知键递归（操作数未知键保真）
        for operand_key in ("left", "right"):
            operand = node.get(operand_key)
            if isinstance(operand, dict):
                entries.extend(collect_unknown_keys(operand, _OPERAND_KNOWN_KEYS, f"{path}.{operand_key}"))
    elif isinstance(node, list):
        for index, item in enumerate(node):
            entries.extend(collect_unknown_keys(item, known_keys, f"{path}[{index}]"))
    return entries


def condition_extra_lines(conditions: object, prefix: str = "  ") -> str:
    """渲染条件树的「条件附加字段」保真行；条件树无未知键时为空串。

    Args:
        conditions: ConditionGroup dict（分支或 ruleConfig 的 conditions）。
        prefix: 行首缩进（规则条件小节两空格，分支内四空格）。
    Returns:
        保真行文本，形如 ``<prefix>- 条件附加字段：<紧凑 JSON>``。
    """
    entries = collect_unknown_keys(conditions, _CONDITION_KNOWN_KEYS)
    if not entries:
        return ""
    return f"{prefix}- 条件附加字段：{json_compact(entries)}"


def search_text_header(kind_cn: str, definition: dict) -> str:
    """渲染检索文本首行「<类型中文名> <名称>（<refCode> / <code>）」。

    refCode / code 按存在性组合进括号段；两者都缺失时无括号段。
    """
    valid = [
        value
        for value in (definition.get("refCode"), definition.get("code"))
        if isinstance(value, str) and value.strip()
    ]
    if valid:
        return f"{kind_cn} {name_text(definition)}（{' / '.join(valid)}）"
    return f"{kind_cn} {name_text(definition)}"


def entity_name(index: ModelIndex | None, ref: object) -> str:
    """取实体展示名：索引中找得到用名称，否则原样引用码（无效引用用占位符）。"""
    entity = index.entity_by_ref.get(ref) if index is not None and isinstance(ref, str) else None
    if entity is not None:
        return name_text(entity)
    return ref_or_missing(ref)


def ref_name(by_ref: dict, ref: object) -> str:
    """取被引用元素名称；找不到被引用元素时原样返回引用码。"""
    item = by_ref.get(ref) if isinstance(ref, str) and ref.strip() else None
    if item is None:
        return ref_or_missing(ref)
    return name_text(item)


# ===========二、统一分派入口==========
def render_element_text(
    element_type: str, definition: dict, index: ModelIndex | None = None, parent: dict | None = None
) -> str:
    """渲染任意元素的可读全文（七类统一入口）。

    Args:
        element_type: 元素类型（ELEMENT_TYPES 之一）。
        definition: 元素定义 dict。
        index: 模型索引；None 时引用码原样输出。
        parent: 属性的所属实体 dict；其余类型忽略。
    Returns:
        可读全文文本。
    Raises:
        ValueError: element_type 不在七类之内。
    """
    if element_type in ("entity", "property", "relation"):
        from ontology.element_text_entity import render_entity_content

        return render_entity_content(element_type, definition, index, parent)
    # 规则 / 动作 / 算法 / 函数的渲染在 logic 模块（函数内延迟导入，避免循环依赖）
    from ontology.element_text_logic import render_logic_text

    return render_logic_text(element_type, definition, index)


def render_element_search_text(
    element_type: str, definition: dict, index: ModelIndex | None = None, parent: dict | None = None
) -> str:
    """渲染任意元素的送编码检索文本（七类统一入口）。

    Args:
        element_type: 元素类型（ELEMENT_TYPES 之一）。
        definition: 元素定义 dict。
        index: 模型索引；None 时引用码原样输出。
        parent: 属性的所属实体 dict；其余类型忽略。
    Returns:
        检索文本。
    Raises:
        ValueError: element_type 不在七类之内。
    """
    if element_type in ("entity", "property", "relation"):
        from ontology.element_text_entity import render_entity_search

        return render_entity_search(element_type, definition, index, parent)
    from ontology.element_text_logic import render_logic_search_text

    return render_logic_search_text(element_type, definition, index)


# ===========三、模块调试入口==========
if __name__ == "__main__":
    # demo_model：内联最小模型（实体 2 属性 + 关系），供观察三类渲染效果。
    demo_model = {
        "entities": [
            {
                "refCode": "OBJ_GOODS",  # 商品实体引用标识
                "code": "goods",
                "name": "商品",
                "enabled": True,
                "description": "在售商品档案",
                "tableName": "biz_goods",
                "attrs": [
                    {
                        "refCode": "PROP_GOODS_NAME",
                        "code": "goods_name",
                        "name": "商品名称",
                        "type": "string",
                        "required": True,
                    },
                    {
                        "refCode": "PROP_PRICE",
                        "code": "price",
                        "name": "售价",
                        "type": "double",
                        "description": "单位为元",
                    },
                ],
            },
            {"refCode": "OBJ_WAREHOUSE", "code": "warehouse", "name": "仓库", "enabled": True, "attrs": []},
        ],
        "relations": [
            {
                "refCode": "REL_STORED_IN",  # 商品存于仓库关系引用
                "code": "stored_in",
                "name": "存于",
                "source": "OBJ_GOODS",
                "target": "OBJ_WAREHOUSE",
                "cardinality": "1:n",
                "sourcePropertyRefCode": "PROP_GOODS_NAME",
            }
        ],
        "workspaceRevision": 1,
    }
    # demo_index：示例模型索引。
    demo_index = ModelIndex(demo_model, "demo-model")
    # goods：商品实体（观察属性块 / 出边关系渲染）。
    goods = demo_model["entities"][0]
    print(render_element_text("entity", goods, demo_index))
    print("\n" + "=" * 40)
    # price：售价属性（观察所属实体 / 反向关系渲染）。
    print(render_element_text("property", goods["attrs"][1], demo_index))
    print("\n" + "=" * 40)
    # stored_in：存于关系。
    print(render_element_text("relation", demo_model["relations"][0], demo_index))
    print("\n" + "=" * 40)
    print("[search_text 实体]", render_element_search_text("entity", goods, demo_index), sep="\n")
    print("[search_text 属性]", render_element_search_text("property", goods["attrs"][0], demo_index), sep="\n")
