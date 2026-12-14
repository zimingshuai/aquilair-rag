"""本体元素渲染（二）：实体 / 属性 / 关系的可读全文与检索文本。

主要 Input：实体（ObjectType）、属性（ObjectProperty）、关系（LinkType）
的定义 dict、可选的 :class:`ontology.model.ModelIndex` 与属性的所属实体
dict。
主要 Output：三类元素的全文 ``content``（``render_entity_content`` 分派）
与检索文本 ``search_text``（``render_entity_search`` 分派），由
``ontology.element_text`` 的统一入口调用。

复用 ``ontology.element_text`` 的通用原语；条件的渲染走
``ontology.render``，不臆造任何取值枚举。
"""

from ontology.element_text import (
    SPECIALIZED_TEXT_KEYS,
    TYPE_LABELS,
    bool_text,
    element_header,
    entity_name,
    field_line,
    is_blank,
    join_lines,
    name_text,
    property_ref_display,
    property_ref_line,
    ref_line,
    ref_or_missing,
    ref_display,
    render_other_fields,
    render_value,
    search_text_header,
    true_field_line,
)
from ontology.model import ModelIndex
from ontology.render import json_compact, render_condition_group

# _PERM_KNOWN_KEYS：数据权限（dataPermission）的已知键；其余未知键保真输出。
_PERM_KNOWN_KEYS = ("relation", "conditions")
# 三类元素「已专门渲染」键集合的局部别名（统一集合定义在 ontology.element_text）。
_ENTITY_KEYS = SPECIALIZED_TEXT_KEYS["entity"]
_PROPERTY_KEYS = SPECIALIZED_TEXT_KEYS["property"]
_RELATION_KEYS = SPECIALIZED_TEXT_KEYS["relation"]


# ===========一、属性渲染（实体属性块与独立属性全文共用）==========
def _property_detail_lines(
    prop: dict,
    index: ModelIndex | None,
    parent: dict | None,
    prefix: str = "",
    include_code: bool = False,
) -> list[str]:
    """渲染属性的字段细节行（不含首行与反向小节）。

    Args:
        prop: 属性定义 dict。
        index: 模型索引；None 时引用码原样输出。
        parent: 所属实体 dict；None 时不输出所属实体行。
        prefix: 行首缩进（实体属性块内两空格，独立属性全文为空串）。
        include_code: 是否输出编码行（独立属性全文与实体属性块均输出）。
    Returns:
        细节行列表。
    """
    lines = []
    if include_code:
        code_line = field_line("编码", prop.get("code"))  # 属性编码（独立单元与实体属性块都带）
        if code_line:
            lines.append(prefix + code_line)
    if isinstance(parent, dict):
        owner_line = ref_line("所属实体", parent.get("refCode"), index)  # 所属实体行（仅独立属性全文输出）
        if owner_line:
            lines.append(prefix + owner_line)
    raw_lines = (
        true_field_line("必填", prop.get("required")),
        true_field_line("主键", prop.get("isKey")),
        field_line("默认值", prop.get("defaultValue")),
        field_line("描述", prop.get("description")),
        field_line("枚举值", prop.get("enumValues")),
        true_field_line("派生", prop.get("isDerived")),
        ref_line("来源规则", prop.get("sourceRuleCode"), index),
        field_line("列名", prop.get("columnName")),
        true_field_line("标题键", prop.get("titleKey")),
        true_field_line("可搜索", prop.get("searchable")),
        field_line("值类型 id", prop.get("valueTypeId")),
        field_line("排序", prop.get("orderIndex")),
        field_line("标记码", prop.get("markingCodes")),
        field_line("继承标记码", prop.get("inheritedMarkingCodes")),
    )
    lines.extend(f"{prefix}{line}" for line in raw_lines if line)
    return lines


def _resolve_parent(prop: dict, index: ModelIndex | None, parent: dict | None) -> dict | None:
    """解析属性所属实体：parent 缺省时经 property_by_ref 反查（仅精确匹配本属性）。"""
    if parent is None and index is not None:
        entry = index.property_by_ref.get(prop.get("refCode"))
        if entry is not None and entry[1] is prop:
            return entry[0]
    return parent


def _property_output_rule_lines(prop: dict, index: ModelIndex | None) -> list[str]:
    """渲染属性「## 输出本属性的规则」小节（outputPropertyRefCode 指向本属性）。"""
    if index is None or not (isinstance(prop.get("refCode"), str) and prop["refCode"].strip()):
        return []
    return [
        f"- {name_text(rule)}（{ref_or_missing(rule.get('refCode'))}）"
        for rule in index.rules_output_property.get(prop["refCode"], [])
    ]


def _property_relation_lines(prop: dict, index: ModelIndex | None) -> list[str]:
    """渲染属性「## 关联本属性的关系」小节（源侧 / 目标侧标注）。"""
    if index is None or not (isinstance(prop.get("refCode"), str) and prop["refCode"].strip()):
        return []
    lines = []
    for relation in index.relations:
        if not isinstance(relation, dict):
            continue
        for side_key, side_label in (("sourcePropertyRefCode", "源侧"), ("targetPropertyRefCode", "目标侧")):
            if relation.get(side_key) == prop["refCode"]:
                lines.append(f"- {name_text(relation)}（{ref_or_missing(relation.get('refCode'))}）：{side_label}")
    return lines


def render_property_text(prop: dict, index: ModelIndex | None = None, parent: dict | None = None) -> str:
    """渲染属性元素的可读全文。

    Args:
        prop: 属性定义 dict。
        index: 模型索引；None 时引用码原样输出、反向小节省略。
        parent: 所属实体 dict；None 时经 ``index.property_by_ref`` 反查。
    Returns:
        属性全文文本。
    """
    parent = _resolve_parent(prop, index, parent)
    lines = [f"# 属性：{name_text(prop)}"]
    lines.append(f"- 引用码：{ref_or_missing(prop.get('refCode'))}")
    lines.append(field_line("编码", prop.get("code")))
    lines.append(field_line("类型", prop.get("type")))  # 独立全文单独列类型（实体属性块内类型跟在块首行）
    lines.extend(_property_detail_lines(prop, index, parent))
    out_rule_lines = _property_output_rule_lines(prop, index)
    if out_rule_lines:
        lines.append("## 输出本属性的规则")
        lines.extend(out_rule_lines)
    relation_lines = _property_relation_lines(prop, index)
    if relation_lines:
        lines.append("## 关联本属性的关系")
        lines.extend(relation_lines)
    lines.extend(render_other_fields(prop, _PROPERTY_KEYS))
    return join_lines(lines)


def _property_block_lines(prop: dict, index: ModelIndex | None) -> list[str]:
    """渲染实体「## 属性」下的单个属性块：首行 + 缩进细节行。"""
    head = f"- {name_text(prop)}（{ref_or_missing(prop.get('refCode'))}）"
    if not is_blank(prop.get("type")):
        head += f"：{render_value(prop['type'])}"
    # 实体属性块：首行（名（ref）：类型）+ 编码行 + 缩进细节行
    return [head, *_property_detail_lines(prop, index, None, prefix="  ", include_code=True)]


# ===========二、实体渲染==========
def _entity_relation_lines(entity: dict, index: ModelIndex | None, incoming: bool) -> list[str]:
    """渲染实体的出边 / 入边关系行。

    Args:
        entity: 实体定义 dict。
        index: 模型索引。
        incoming: True 渲染入边（relations_to），False 渲染出边（relations_from）。
    Returns:
        关系行列表。
    """
    if index is None or not (isinstance(entity.get("refCode"), str) and entity["refCode"].strip()):
        return []
    if incoming:
        bucket = index.relations_to.get(entity["refCode"], [])
    else:
        bucket = index.relations_from.get(entity["refCode"], [])
    lines = []
    for relation in bucket:
        #   1. 方向段：出边「本实体 → 目标」，入边「源 → 本实体」
        other_ref = relation.get("source") if incoming else relation.get("target")
        direction = f"{ref_display(other_ref, index)} → 本实体" if incoming else f"本实体 → {ref_display(other_ref, index)}"
        parts = [direction]
        #   2. 基数与两侧关联属性（非空才输出）
        if not is_blank(relation.get("cardinality")):
            parts.append(f"基数：{render_value(relation['cardinality'])}")
        if not is_blank(relation.get("sourcePropertyRefCode")):
            parts.append(f"源关联属性：{property_ref_display(relation['sourcePropertyRefCode'], index)}")
        if not is_blank(relation.get("targetPropertyRefCode")):
            parts.append(f"目标关联属性：{property_ref_display(relation['targetPropertyRefCode'], index)}")
        lines.append(f"- {name_text(relation)}（{ref_or_missing(relation.get('refCode'))}）：{'；'.join(parts)}")
    return lines


def _data_permission_lines(entity: dict, index: ModelIndex | None) -> list[str]:
    """渲染实体「## 数据权限」小节：关联关系与条件（经条件组渲染），未知键保真。"""
    perm = entity.get("dataPermission")
    if not isinstance(perm, dict) or not perm:
        return []
    lines = []
    relation_value = perm.get("relation")
    if not is_blank(relation_value):
        text = ref_display(relation_value, index) if isinstance(relation_value, str) else render_value(relation_value)
        lines.append(f"- 关联关系：{text}")
    conditions = perm.get("conditions")
    if isinstance(conditions, dict):
        rendered = render_condition_group(conditions, index)
    elif isinstance(conditions, list) and conditions:
        rendered = render_condition_group({"items": conditions}, index)  # 列表形态包装为条件组
    else:
        rendered = "" if is_blank(conditions) else render_value(conditions)
    if rendered:
        lines.append(f"- 条件：{rendered}")
    for key, value in perm.items():
        # 数据权限的其余未知键保真输出，避免平台扩展字段丢失
        if key in _PERM_KNOWN_KEYS or is_blank(value):
            continue
        lines.append(f"- {key}：{render_value(value)}")
    return lines


def _entity_output_rule_lines(entity: dict, index: ModelIndex | None) -> list[str]:
    """渲染实体「## 输出到本实体的规则」小节（outputEntityRefCode 指向本实体）。"""
    if index is None or not (isinstance(entity.get("refCode"), str) and entity["refCode"].strip()):
        return []
    return [
        f"- {name_text(rule)}（{ref_or_missing(rule.get('refCode'))}）"
        for rule in index.rules
        if isinstance(rule, dict) and rule.get("outputEntityRefCode") == entity["refCode"]
    ]


def render_entity_text(entity: dict, index: ModelIndex | None = None) -> str:
    """渲染实体元素的可读全文（含属性块、双向关系、数据权限与输出规则）。

    Args:
        entity: 实体定义 dict。
        index: 模型索引；None 时引用类小节省略。
    Returns:
        实体全文文本。
    """
    lines = element_header(TYPE_LABELS["entity"], entity)
    for line in (
        field_line("描述", entity.get("description")),
        field_line("表名", entity.get("tableName")),
        field_line("图标", entity.get("icon")),
        field_line("标记码", entity.get("markingCodes")),
        field_line("继承标记码", entity.get("inheritedMarkingCodes")),
    ):
        if line:
            lines.append(line)
    prop_lines = [
        line
        for prop in (entity.get("attrs") or [])
        for line in (_property_block_lines(prop, index) if isinstance(prop, dict) else [f"- {json_compact(prop)}"])
    ]
    if prop_lines:
        lines.append("## 属性")
        lines.extend(prop_lines)
    for title, incoming in (("## 出边关系", False), ("## 入边关系", True)):
        relation_lines = _entity_relation_lines(entity, index, incoming)
        if relation_lines:
            lines.append(title)
            lines.extend(relation_lines)
    perm_lines = _data_permission_lines(entity, index)
    if perm_lines:
        lines.append("## 数据权限")
        lines.extend(perm_lines)
    rule_lines = _entity_output_rule_lines(entity, index)
    if rule_lines:
        lines.append("## 输出到本实体的规则")
        lines.extend(rule_lines)
    lines.extend(render_other_fields(entity, _ENTITY_KEYS))
    return join_lines(lines)


def render_relation_text(relation: dict, index: ModelIndex | None = None) -> str:
    """渲染关系元素的可读全文。

    Args:
        relation: 关系定义 dict。
        index: 模型索引；None 时引用码原样输出。
    Returns:
        关系全文文本。
    """
    lines = [f"# 关系：{name_text(relation)}"]
    lines.append(f"- 引用码：{ref_or_missing(relation.get('refCode'))}")
    lines.append(field_line("编码", relation.get("code")))
    for line in (
        ref_line("源实体", relation.get("source"), index),
        ref_line("目标实体", relation.get("target"), index),
        field_line("基数", relation.get("cardinality")),
        field_line("描述", relation.get("description")),
        property_ref_line("源关联属性", relation.get("sourcePropertyRefCode"), index),
        property_ref_line("目标关联属性", relation.get("targetPropertyRefCode"), index),
        field_line("标记码", relation.get("markingCodes")),
        field_line("继承标记码", relation.get("inheritedMarkingCodes")),
    ):
        if line:
            lines.append(line)
    lines.extend(render_other_fields(relation, _RELATION_KEYS))
    return join_lines(lines)


# ===========三、实体 / 属性 / 关系检索文本==========
def entity_search_text(entity: dict, index: ModelIndex | None = None) -> str:
    """渲染实体检索文本：首行 + 描述 + 属性名列表 + 出边关系列表。"""
    lines = [search_text_header(TYPE_LABELS["entity"], entity)]
    if not is_blank(entity.get("description")):
        lines.append(f"描述：{render_value(entity['description'])}")
    prop_names = [name_text(prop) for prop in (entity.get("attrs") or []) if isinstance(prop, dict)]
    if prop_names:
        lines.append(f"属性：{'、'.join(prop_names)}")
    if index is not None and isinstance(entity.get("refCode"), str) and entity["refCode"].strip():
        texts = [
            f"{name_text(relation)}（{entity_name(index, relation.get('target'))}）"
            for relation in index.relations_from.get(entity["refCode"], [])
        ]
        if texts:
            lines.append(f"关系：{'、'.join(texts)}")
    return "\n".join(lines)


def property_search_text(
    prop: dict, index: ModelIndex | None = None, parent: dict | None = None
) -> str:
    """渲染属性检索文本：首行 + 所属实体 + 类型 + 必填。"""
    parent = _resolve_parent(prop, index, parent)
    lines = [search_text_header(TYPE_LABELS["property"], prop)]
    if isinstance(parent, dict):
        lines.append(f"所属实体：{name_text(parent)}")
    if not is_blank(prop.get("type")):
        lines.append(f"类型：{render_value(prop['type'])}")
    lines.append(f"必填：{bool_text(prop.get('required') is True)}")
    return "\n".join(lines)


def relation_search_text(relation: dict, index: ModelIndex | None = None) -> str:
    """渲染关系检索文本：首行 + 源 → 目标方向行（纯实体名）+ 基数。"""
    lines = [search_text_header(TYPE_LABELS["relation"], relation)]
    lines.append(f"{entity_name(index, relation.get('source'))} → {entity_name(index, relation.get('target'))}")
    if not is_blank(relation.get("cardinality")):
        lines.append(f"基数：{render_value(relation['cardinality'])}")
    return "\n".join(lines)


# ===========四、三类分派入口（供统一入口调用）==========
def render_entity_content(
    element_type: str, definition: dict, index: ModelIndex | None = None, parent: dict | None = None
) -> str:
    """分派实体 / 属性 / 关系的可读全文渲染。

    Args:
        element_type: 元素类型（entity / property / relation）。
        definition: 元素定义 dict。
        index: 模型索引；None 时引用码原样输出。
        parent: 属性的所属实体 dict；其余类型忽略。
    Returns:
        可读全文文本。
    Raises:
        ValueError: element_type 不在三类之内。
    """
    if element_type == "entity":
        return render_entity_text(definition, index)
    if element_type == "property":
        return render_property_text(definition, index, parent)
    if element_type == "relation":
        return render_relation_text(definition, index)
    raise ValueError(f"未知的元素类型：{element_type}")


def render_entity_search(
    element_type: str, definition: dict, index: ModelIndex | None = None, parent: dict | None = None
) -> str:
    """分派实体 / 属性 / 关系的检索文本渲染。

    Args:
        element_type: 元素类型（entity / property / relation）。
        definition: 元素定义 dict。
        index: 模型索引；None 时引用码原样输出。
        parent: 属性的所属实体 dict；其余类型忽略。
    Returns:
        检索文本。
    Raises:
        ValueError: element_type 不在三类之内。
    """
    if element_type == "entity":
        return entity_search_text(definition, index)
    if element_type == "property":
        return property_search_text(definition, index, parent)
    if element_type == "relation":
        return relation_search_text(definition, index)
    raise ValueError(f"未知的元素类型：{element_type}")
