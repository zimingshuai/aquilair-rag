"""本体单元载荷构建：definition 深拷贝剔除 position、derived 反向关联与内容哈希。

主要 Input：可入库元素定义 dict（rule / action / function）与
:class:`ingestion.ontology.model.ModelIndex`（已建好引用索引的工作区模型）。
主要 Output：``build_payload`` 产出的载荷 dict——``definition`` 为原始定义
剔除全部 ``position`` 键的深拷贝、``derived`` 为反向关联（只存引用码与
名称）；``payload_hash`` 为载荷规范化 JSON 的 sha256 十六进制摘要。
供 ``ingestion.ontology.elements`` 组装检索单元时使用。

反向关联结构（按元素类型）：
- 规则：全部动作绑定去重；
- 动作：被引用规则与准入规则；
- 函数：被步骤引用的动作。
"""

import hashlib
import json

from ingestion.ontology.flatten import name_text, ref_or_missing
from ingestion.ontology.model import REF_KEY, ModelIndex, iter_rule_bindings


# ===========一、definition 深拷贝剔除 position==========
def strip_positions(value: object) -> object:
    """递归重建值并剔除所有 ``position`` 键（dict / list 逐层处理，等价深拷贝）。

    Args:
        value: 任意嵌套结构（dict / list / 标量）。
    Returns:
        剔除 ``position`` 后的新结构；标量原样返回。
    """
    if isinstance(value, dict):
        return {key: strip_positions(item) for key, item in value.items() if key != "position"}
    if isinstance(value, list):
        return [strip_positions(item) for item in value]
    return value


# ===========二、反向关联（payload.derived）==========
def _ref_entry(by_ref: dict, ref: object) -> dict:
    """构造 {ref_code, name} 引用项；找不到被引用元素时只保留 ref_code。

    Args:
        by_ref: 被引用元素的正向索引（refCode -> 元素 dict）。
        ref: 引用码原文。
    Returns:
        引用项 dict（ref_code 必有，name 仅在被引用元素存在时输出）。
    """
    item = by_ref.get(ref) if isinstance(ref, str) and ref.strip() else None
    if item is None:
        return {"ref_code": ref_or_missing(ref)}
    return {"ref_code": ref, "name": name_text(item)}


def _rule_derived(model: ModelIndex, rule: dict) -> dict:
    """规则反向关联：全部动作绑定按 refCode 去重后的引用项。

    Args:
        model: 工作区模型索引。
        rule: 规则定义 dict。
    Returns:
        反向关联 dict（键 actions）。
    """
    entries = []
    seen: set[str] = set()
    for binding in iter_rule_bindings(rule):
        ref = binding.get("actionRefCode")
        if isinstance(ref, str) and ref.strip() and ref not in seen:
            seen.add(ref)
            entries.append(_ref_entry(model.action_by_ref, ref))
    return {"actions": entries}


def _action_derived(model: ModelIndex, action: dict) -> dict:
    """动作反向关联：被哪些规则引用、准入规则引用（两类来源合并去重）。

    Args:
        model: 工作区模型索引。
        action: 动作定义 dict。
    Returns:
        反向关联 dict（键 used_by_rules / validation_rules）。
    """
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
    """函数反向关联：被哪些动作的步骤引用（index_attr 指定反向索引名）。

    Args:
        model: 工作区模型索引。
        element: 函数定义 dict。
        index_attr: 反向索引属性名（函数为 ``actions_using_function``）。
    Returns:
        反向关联 dict（键 used_by_actions）。
    """
    ref = element.get(REF_KEY)
    used_by_actions = [
        {"ref_code": action.get(REF_KEY), "name": name_text(action)}
        for action in getattr(model, index_attr).get(ref, [])
    ]
    return {"used_by_actions": used_by_actions}


def build_derived(element_type: str, definition: dict, model: ModelIndex) -> dict:
    """按元素类型构建 payload.derived 反向关联（只支持 rule / action / function）。

    Args:
        element_type: 元素类型（rule / action / function）。
        definition: 元素定义 dict。
        model: 工作区模型索引。
    Returns:
        反向关联 dict（结构见模块 docstring 与各 ``_*_derived`` 帮助函数）。
    Raises:
        ValueError: element_type 不在 rule / action / function 之内。
    """
    if element_type == "rule":
        return _rule_derived(model, definition)
    if element_type == "action":
        return _action_derived(model, definition)
    if element_type == "function":
        return _usage_derived(model, definition, "actions_using_function")
    raise ValueError(f"不可入库的元素类型：{element_type}")


# ===========三、载荷组装与内容哈希==========
def build_payload(element_type: str, definition: dict, model: ModelIndex) -> dict:
    """组装单元载荷：definition 剔除全部 position，derived 按元素类型构建。

    Args:
        element_type: 元素类型（rule / action / function）。
        definition: 元素定义 dict（不修改入参）。
        model: 工作区模型索引。
    Returns:
        载荷 dict（键固定为 definition 与 derived）。
    Raises:
        ValueError: element_type 不可入库时抛出。
    """
    return {
        "definition": strip_positions(definition),
        "derived": build_derived(element_type, definition, model),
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
    from ingestion.ontology.model import ModelIndex

    # demo_model：最小模型（规则绑定动作，动作步骤调用函数）。
    demo_model = {
        "entities": [],
        "relations": [],
        "rules": [
            {
                "refCode": "RULE_NOTIFY",  # 示例规则引用标识
                "name": "大额提醒规则",
                "position": {"x": 3, "y": 4},  # 界面坐标（载荷中剔除）
                "ruleConfig": {"then": {"actions": [{"actionRefCode": "ACT_NOTIFY"}]}},
            }
        ],
        "actions": [
            {
                "refCode": "ACT_NOTIFY",  # 示例动作引用标识
                "name": "发送提醒",
                "steps": [{"stepType": "function", "function": {"functionRefCode": "FUNC_AUDIT"}}],
            }
        ],
        "functions": [{"refCode": "FUNC_AUDIT", "name": "审计函数"}],
        "workspaceRevision": 1,
    }
    # index：示例模型索引。
    index = ModelIndex(demo_model, "demo-model")
    # rule_payload：规则单元载荷（观察 position 剔除与 derived 结构）。
    rule_payload = build_payload("rule", demo_model["rules"][0], index)
    print("definition（position 已剔除）:", rule_payload["definition"])
    print("derived:", rule_payload["derived"])
    print("content_hash:", payload_hash(rule_payload))
    # action_payload：动作单元载荷（观察被引用规则与准入规则）。
    action_payload = build_payload("action", demo_model["actions"][0], index)
    print("动作 derived:", action_payload["derived"])
    # function_payload：函数单元载荷（观察被动作步骤引用）。
    function_payload = build_payload("function", demo_model["functions"][0], index)
    print("函数 derived:", function_payload["derived"])
