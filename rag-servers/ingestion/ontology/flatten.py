"""本体元素通用 JSON 扁平化渲染：把元素定义 dict 的字符串叶子渲染为编码文本。

主要 Input：元素定义 dict（工作区模型中的 rule / action / function 等元素）、
元素类型字符串与 :class:`ingestion.ontology.model.ModelIndex`（引用码 -> 展示名索引）。
主要 Output：``render_search_text`` 产出的编码文本（首行类型/名称/引用码，
之后收集全部字符串叶子并解析引用名、去重保序、按 UTF-8 字节截断）。

渲染约定：
- 字符串命中模型内已知元素或属性的 refCode 时解析为展示名；
- ``position`` 与键名以 ``EditorMode`` 结尾的界面状态字段不收集；元素顶层
  ``id`` 不收集（嵌套结构里的 ``id`` 是业务标识，照常收集）。
"""

from ingestion.ontology.model import MISSING_NAME, REF_KEY, ModelIndex

# ===========一、公共常量==========
# TYPE_LABELS：元素类型 -> 中文类型名（检索文本首行用）。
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
    """判断键是否为不收集字段：``position`` 或以 ``EditorMode`` 结尾。

    Args:
        key: 定义 dict 的键名。
    Returns:
        该键属于界面状态字段时 True（不收集）。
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
    """把字符串中命中的元素 / 属性引用码解析为名称，未命中原样返回。"""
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


# ===========三、编码文本渲染==========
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


def render_search_text(definition: dict, element_type: str, model: ModelIndex) -> str:
    """渲染元素的编码文本（首行类型/名称/引用码 + 全部字符串叶子去重保序）。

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
    # 延迟导入：elements 模块在顶层导入本模块，函数内导入避免循环依赖
    from ingestion.ontology.elements import clip_utf8
    from vector_store.schemas import SEARCH_TEXT_MAX_LENGTH

    # header：首行「类型：名称（refCode）」
    header = (
        f"{TYPE_LABELS[element_type]}：{name_text(definition)}"
        f"（{ref_or_missing(definition.get(REF_KEY))}）"
    )
    # unique_leaves：去重保序后的字符串叶子（dict.fromkeys 保持首次出现顺序）
    unique_leaves = list(dict.fromkeys(_collect_string_leaves(definition, model, top_level=True)))
    text = f"{header}\n{' '.join(unique_leaves)}" if unique_leaves else header
    return clip_utf8(text, SEARCH_TEXT_MAX_LENGTH)


# ===========四、模块调试入口==========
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
    # demo_rule：示例规则定义（带界面坐标与嵌套未知字段，观察跳过与编码收集）。
    demo_rule = {
        "refCode": "RULE_AUDIT",
        "name": "大额订单审计",
        "position": {"x": 1, "y": 2},  # 画布坐标（不收集）
        "enabled": True,
        "description": "金额超过阈值时触发提醒",
        "outputPropertyRefCode": "PROP_AMOUNT",  # 属性引用（解析为属性名称）
        "ruleConfig": {
            "expression": "金额 > 10000",
            "then": {"actions": [{"actionRefCode": "ACT_NOTIFY"}]},  # 动作引用
        },
        "customField": "未知字段原样保真",  # 未收录键同样收集
    }
    print("--- 编码文本 ---")
    print(render_search_text(demo_rule, "rule", demo_index))
