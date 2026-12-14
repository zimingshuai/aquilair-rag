"""本体单元载荷构建：definition 深拷贝剔除 position、derived 反向关联与内容哈希。

主要 Input：七类元素定义 dict、:class:`ontology.model.ModelIndex`（已建好
引用索引的工作区模型）与属性的所属实体 dict。
主要 Output：``build_payload`` 产出的载荷 dict——``definition`` 为原始定义
剔除全部 ``position`` 键的深拷贝、``derived`` 为反向关联（只存引用码与
名称）；``payload_hash`` 为载荷规范化 JSON 的 sha256 十六进制摘要。
供 ``ontology.elements`` 组装检索单元时使用。

反向关联结构（按元素类型）：
- 实体：relations_from / relations_to（引用码、名称、对端、基数）与 output_rules；
- 属性：所属实体、输出本属性的规则、两侧关联本属性的关系（side 标注）；
- 关系：空 dict；
- 规则：全部动作绑定去重；动作：被引用规则与准入规则；
- 算法 / 函数：被步骤引用的动作。
"""

import hashlib
import json

from ontology.element_text import name_text, ref_or_missing
from ontology.model import REF_KEY, ModelIndex, iter_rule_bindings


# ===========一、definition 深拷贝剔除 position==========
def strip_positions(value: object) -> object:
    """递归重建值并剔除所有 ``position`` 键（dict / list 逐层处理，等价深拷贝）。"""
    if isinstance(value, dict):
        return {key: strip_positions(item) for key, item in value.items() if key != "position"}
    if isinstance(value, list):
        return [strip_positions(item) for item in value]
    return value


# ===========二、反向关联（payload.derived）==========
def _ref_entry(by_ref: dict, ref: object) -> dict:
    """构造 {ref_code, name} 引用项；找不到被引用元素时只保留 ref_code。"""
    item = by_ref.get(ref) if isinstance(ref, str) and ref.strip() else None
    if item is None:
        return {"ref_code": ref_or_missing(ref)}
    return {"ref_code": ref, "name": name_text(item)}


def _entity_derived(model: ModelIndex, entity: dict) -> dict:
    """实体反向关联：出边 / 入边关系（引用码、名称、对端、基数）与输出规则。"""
    ref = entity.get(REF_KEY)
    relations_from = [
        {
            "ref_code": relation.get(REF_KEY),
            "name": name_text(relation),
            "target": relation.get("target"),
            "cardinality": relation.get("cardinality"),
        }
        for relation in model.relations_from.get(ref, [])
    ]
    relations_to = [
        {
            "ref_code": relation.get(REF_KEY),
            "name": name_text(relation),
            "source": relation.get("source"),
            "cardinality": relation.get("cardinality"),
        }
        for relation in model.relations_to.get(ref, [])
    ]
    output_rules = [
        {"ref_code": rule.get(REF_KEY), "name": name_text(rule)}
        for rule in model.rules
        if isinstance(rule, dict) and rule.get("outputEntityRefCode") == ref
    ]
    return {"relations_from": relations_from, "relations_to": relations_to, "output_rules": output_rules}


def _property_derived(model: ModelIndex, prop: dict, parent: dict) -> dict:
    """属性反向关联：所属实体、输出本属性的规则、两侧关联本属性的关系。"""
    ref = prop.get(REF_KEY)
    output_rules = [
        {"ref_code": rule.get(REF_KEY), "name": name_text(rule)}
        for rule in model.rules_output_property.get(ref, [])
    ]
    relation_refs = []
    for relation in model.relations:
        if not isinstance(relation, dict):
            continue
        for side_key, side in (("sourcePropertyRefCode", "source"), ("targetPropertyRefCode", "target")):
            if relation.get(side_key) == ref:
                relation_refs.append({"ref_code": relation.get(REF_KEY), "name": name_text(relation), "side": side})
    return {
        "entity": {"ref_code": parent.get(REF_KEY), "name": name_text(parent)},
        "output_rules": output_rules,
        "relation_refs": relation_refs,
    }


def _rule_derived(model: ModelIndex, rule: dict) -> dict:
    """规则反向关联：全部动作绑定按 refCode 去重后的引用项。"""
    entries = []
    seen: set[str] = set()
    for binding in iter_rule_bindings(rule):
        ref = binding.get("actionRefCode")
        if isinstance(ref, str) and ref.strip() and ref not in seen:
            seen.add(ref)
            entries.append(_ref_entry(model.action_by_ref, ref))
    return {"actions": entries}


def _action_derived(model: ModelIndex, action: dict) -> dict:
    """动作反向关联：被哪些规则引用、准入规则引用（两类来源合并去重）。"""
    ref = action.get(REF_KEY)
    used_by_rules = [
        {"ref_code": rule.get(REF_KEY), "name": name_text(rule)}
        for rule in model.rules_using_action.get(ref, [])
    ]
    validation_refs: list[str] = []
    seen: set[str] = set()
    raw_refs = action.get("validationRuleRefCodes")
    if isinstance(raw_refs, list):
        for value in raw_refs:
            if isinstance(value, str) and value.strip() and value not in seen:
                seen.add(value)
                validation_refs.append(value)
    rule_items = action.get("validationRules")
    if isinstance(rule_items, list):
        for item in rule_items:
            if not isinstance(item, dict):
                continue
            value = item.get("refCode")
            if isinstance(value, str) and value.strip() and value not in seen:
                seen.add(value)
                validation_refs.append(value)
    return {
        "used_by_rules": used_by_rules,
        "validation_rules": [_ref_entry(model.rule_by_ref, value) for value in validation_refs],
    }


def _usage_derived(model: ModelIndex, element: dict, index_attr: str) -> dict:
    """算法 / 函数反向关联：被哪些动作的步骤引用（index_attr 指定反向索引名）。"""
    ref = element.get(REF_KEY)
    used_by_actions = [
        {"ref_code": action.get(REF_KEY), "name": name_text(action)}
        for action in getattr(model, index_attr).get(ref, [])
    ]
    return {"used_by_actions": used_by_actions}


def build_derived(element_type: str, definition: dict, model: ModelIndex, parent: dict | None = None) -> dict:
    """按元素类型构建 payload.derived 反向关联。

    Args:
        element_type: 元素类型（ELEMENT_TYPES 之一）。
        definition: 元素定义 dict。
        model: 工作区模型索引。
        parent: 属性的所属实体 dict；其余类型忽略。
    Returns:
        反向关联 dict（结构见模块 docstring 与各 ``_*_derived`` 帮助函数）。
    Raises:
        ValueError: element_type 不在七类之内。
    """
    if element_type == "entity":
        return _entity_derived(model, definition)
    if element_type == "property":
        return _property_derived(model, definition, parent if isinstance(parent, dict) else {})
    if element_type == "relation":
        return {}
    if element_type == "rule":
        return _rule_derived(model, definition)
    if element_type == "action":
        return _action_derived(model, definition)
    if element_type == "algorithm":
        return _usage_derived(model, definition, "actions_using_algorithm")
    if element_type == "function":
        return _usage_derived(model, definition, "actions_using_function")
    raise ValueError(f"未知的元素类型：{element_type}")


# ===========三、载荷组装与内容哈希==========
def build_payload(element_type: str, definition: dict, model: ModelIndex, parent: dict | None = None) -> dict:
    """组装单元载荷：definition 剔除全部 position，derived 按元素类型构建。

    Args:
        element_type: 元素类型（ELEMENT_TYPES 之一）。
        definition: 元素定义 dict（不修改入参）。
        model: 工作区模型索引。
        parent: 属性的所属实体 dict；其余类型忽略。
    Returns:
        载荷 dict（键固定为 definition 与 derived）。
    """
    return {
        "definition": strip_positions(definition),
        "derived": build_derived(element_type, definition, model, parent),
    }


def payload_hash(payload: dict) -> str:
    """计算载荷哈希：规范化 JSON（紧凑、键排序、不可序列化兜底 str）的 sha256 十六进制。

    Args:
        payload: 载荷 dict（definition + derived）。
    Returns:
        十六进制摘要文本（64 字符）。
    """
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ===========四、模块调试入口==========
if __name__ == "__main__":
    from ontology.model import ModelIndex

    # demo_model：内联最小模型（实体带属性与输出规则，中文示例数据）。
    demo_model = {
        "entities": [
            {
                "refCode": "OBJ_GADGET",  # 小工具实体引用标识
                "code": "gadget",
                "name": "小工具",
                "enabled": True,
                "position": {"x": 3, "y": 4},  # 界面坐标（载荷中剔除）
                "attrs": [{"refCode": "PROP_TITLE", "code": "title", "name": "标题", "type": "string"}],
            }
        ],
        "rules": [
            {
                "refCode": "RULE_TITLE",  # 标题计算规则
                "code": "title_rule",
                "name": "标题计算",
                "outputEntityRefCode": "OBJ_GADGET",
                "outputPropertyRefCode": "PROP_TITLE",
            }
        ],
        "workspaceRevision": 1,
    }
    # index：示例模型索引。
    index = ModelIndex(demo_model, "demo-model")
    # gadget_payload：实体单元载荷（观察 position 剔除与 derived 结构）。
    gadget_payload = build_payload("entity", demo_model["entities"][0], index)
    print("definition（position 已剔除）:", gadget_payload["definition"])
    print("derived:", gadget_payload["derived"])
    print("content_hash:", payload_hash(gadget_payload))
    # title_payload：属性单元载荷（观察 entity 归属与 output_rules）。
    # title_payload：属性单元载荷（观察 entity 归属与 output_rules）。
    demo_entity = demo_model["entities"][0]
    title_payload = build_payload("property", demo_entity["attrs"][0], index, parent=demo_entity)
    print("属性 derived:", title_payload["derived"])
