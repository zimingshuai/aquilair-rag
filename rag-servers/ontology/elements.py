"""本体检索单元构建：把指定入库类型的工作区元素转为可检索的单元 dict。

主要 Input：:class:`ontology.model.ModelIndex`（已建好引用索引的工作区模型）
与入库元素类型集合 ``indexed_types``。
主要 Output：``build_elements`` 产出的元素 dict 列表——每个单元含 id /
model_id / element_type / ref_code / name / enabled / parent_id /
search_text / content / payload / content_hash 十一个固定键，供同步
编排写入 Milvus 本体元数据集合。

单元契约要点：
- 只构建 ``indexed_types`` 内的类型（从模型对应段取，段名见
  ``ontology.model.SECTION_BY_TYPE``）；规则 / 动作 / 函数的 ``parent_id`` 为自身；
- ``enabled``：仅严格 False 视为停用；
- ``payload``：由 ``ontology.element_payload`` 构建（definition 剔除全部
  ``position`` 键 + derived 反向关联），``content_hash`` 为其内容摘要；
- 标识字段（id / ref_code / name）超长直接抛 ValueError（不截断），
  ``search_text`` / ``content`` 超长按 UTF-8 字节截断并记录中文警告日志。
"""

from base.create_logger import logger
from ontology.element_payload import build_payload, payload_hash
from ontology.flatten import (
    TYPE_LABELS,
    name_text,
    render_content,
    render_search_text,
)
from ontology.model import INDEXABLE_ELEMENT_TYPES, REF_KEY, SECTION_BY_TYPE, ModelIndex
from ontology.schema import (
    CONTENT_MAX_LENGTH,
    ID_MAX_LENGTH,
    NAME_MAX_LENGTH,
    REF_CODE_MAX_LENGTH,
    SEARCH_TEXT_MAX_LENGTH,
)

# CONTENT_TRUNCATION_MARK：content 截断后追加在末尾的说明行。
CONTENT_TRUNCATION_MARK = "…[可读全文超长已截断，完整定义见 payload]"
# ELEMENT_FIELD_KEYS：元素 dict 的 11 个固定键（下游同步编排的消费契约）。
ELEMENT_FIELD_KEYS = (
    "id", "model_id", "element_type", "ref_code", "name", "enabled",
    "parent_id", "search_text", "content", "payload", "content_hash",
)


# ===========一、UTF-8 长度工具==========
def utf8_size(text: str) -> int:
    """计算文本的 UTF-8 字节数（Milvus VARCHAR 上限按字节计）。

    Args:
        text: 待计算的文本。
    Returns:
        UTF-8 编码后的字节数。
    """
    return len(text.encode("utf-8"))


def clip_utf8(text: str, max_bytes: int) -> str:
    """把文本截断到 UTF-8 字节数不超过上限，且不切出半个字符。

    Args:
        text: 原始文本。
        max_bytes: 字节上限（非负）。
    Returns:
        截断后的文本；未超限时原样返回。超限时按字节前缀截断并丢弃
        末尾残缺字符（decode ignore），结果字节数必然不超过上限。
    """
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def element_id(model_id: str, element_type: str, ref_code: str) -> str:
    """拼装元素主键 id：``<model_id>:<element_type>:<ref_code>``。

    Args:
        model_id: 所属本体项目 ID。
        element_type: 元素类型。
        ref_code: 元素稳定引用标识。
    Returns:
        元素主键 id 字符串。
    """
    return f"{model_id}:{element_type}:{ref_code}"


def _ensure_identity_length(label: str, field: str, value: str, limit: int) -> None:
    """校验标识字段字节长度，超限抛 ValueError（标识与名称不截断）。

    Args:
        label: 元素定位文本（类型「名称」（refCode））。
        field: 字段名（id / ref_code / name）。
        value: 字段值。
        limit: 字节上限。
    Returns:
        None。
    Raises:
        ValueError: 实际字节数超过上限，消息含元素、字段、实际字节数与上限。
    """
    size = utf8_size(value)
    if size > limit:
        message = f"{label} 的 {field} 超长：实际 {size} 字节，上限 {limit} 字节（标识与名称不截断，请检查平台数据）"
        raise ValueError(message)


# ===========二、长度截断与启用口径==========
def _clip_search_text(search_text: str, label: str) -> str:
    """检索文本超限时按字节截断，并记录中文警告日志（事件名定界）。

    Args:
        search_text: 原始检索文本。
        label: 元素定位文本（日志定位用）。
    Returns:
        截断后的检索文本。
    """
    size = utf8_size(search_text)
    if size <= SEARCH_TEXT_MAX_LENGTH:
        return search_text
    logger.warning("====检索文本超长已截断==: %s，实际 %d 字节，上限 %d 字节", label, size, SEARCH_TEXT_MAX_LENGTH)
    return clip_utf8(search_text, SEARCH_TEXT_MAX_LENGTH)


def _clip_content(content: str, label: str) -> str:
    """可读全文超限时截断并追加截断标记行，保证追加后仍不超过上限。

    Args:
        content: 原始可读全文。
        label: 元素定位文本（日志定位用）。
    Returns:
        截断（必要时追加截断标记）后的可读全文。
    """
    size = utf8_size(content)
    if size <= CONTENT_MAX_LENGTH:
        return content
    mark_size = utf8_size(CONTENT_TRUNCATION_MARK) + 1  # +1 为标记前的换行符
    logger.warning("====可读全文超长已截断==: %s，实际 %d 字节，上限 %d 字节", label, size, CONTENT_MAX_LENGTH)
    clipped = clip_utf8(content, CONTENT_MAX_LENGTH - mark_size)
    return f"{clipped}\n{CONTENT_TRUNCATION_MARK}"


def _enabled_value(definition: dict) -> bool:
    """启用口径：仅严格 False 视为停用（缺失、非布尔值均视为启用）。

    Args:
        definition: 元素定义 dict。
    Returns:
        是否启用。
    """
    return definition.get("enabled") is not False


# ===========三、单元组装==========
def _build_element(model: ModelIndex, element_type: str, definition: dict) -> dict:
    """组装单个检索单元 dict（11 个固定键，含长度校验与截断处理）。

    Args:
        model: 工作区模型索引。
        element_type: 元素类型。
        definition: 元素定义 dict（须含有效 refCode）。
    Returns:
        元素 dict。
    Raises:
        ValueError: refCode 无效，或 id / ref_code / name 超 UTF-8 字节上限。
    """
    ref = definition.get(REF_KEY)
    if not (isinstance(ref, str) and ref.strip()):
        message = f"{TYPE_LABELS[element_type]}元素缺少有效 refCode，无法构建检索单元：{definition.get('name')}"
        raise ValueError(message)
    name = name_text(definition)
    label = f"{TYPE_LABELS[element_type]}「{name}」（{ref}）"
    id_value = element_id(model.model_id, element_type, ref)
    #   1. 标识与名称超限直接报错（截断会破坏标识唯一性与名称语义）
    _ensure_identity_length(label, "id", id_value, ID_MAX_LENGTH)
    _ensure_identity_length(label, "ref_code", ref, REF_CODE_MAX_LENGTH)
    _ensure_identity_length(label, "name", name, NAME_MAX_LENGTH)
    #   2. 渲染全文与检索文本（超限走截断 + 警告日志）
    search_text = _clip_search_text(render_search_text(definition, element_type, model), label)
    content = _clip_content(render_content(definition, element_type, model), label)
    #   3. 载荷与哈希（definition 剔除全部 position 键，见 ontology.element_payload）
    payload = build_payload(element_type, definition, model)
    return {
        "id": id_value, "model_id": model.model_id, "element_type": element_type, "ref_code": ref,
        "name": name, "enabled": _enabled_value(definition), "parent_id": id_value,
        "search_text": search_text, "content": content, "payload": payload,
        "content_hash": payload_hash(payload),
    }


# ===========四、构建入口==========
def build_elements(model: ModelIndex, indexed_types: tuple[str, ...]) -> list[dict]:
    """把指定入库类型的工作区元素构建为检索单元列表。

    只构建 ``indexed_types`` 内的类型，按 ``indexed_types`` 的顺序从模型
    对应段取元素；非 dict 的段内元素由校验层（ontology.validate）拦截，
    此处跳过。

    Args:
        model: 已建好索引的工作区模型（ontology.model.ModelIndex）。
        indexed_types: 入库元素类型集合（须属于 ``INDEXABLE_ELEMENT_TYPES``）。
    Returns:
        元素 dict 列表（键固定为 ELEMENT_FIELD_KEYS 的 11 键）。
    Raises:
        ValueError: indexed_types 含不可入库类型，或某元素缺少有效
            refCode、id / ref_code / name 超长。
    """
    elements: list[dict] = []
    for element_type in indexed_types:
        section = SECTION_BY_TYPE.get(element_type)
        if section is None:
            raise ValueError(
                f"不可入库的元素类型：{element_type}，可选：{list(INDEXABLE_ELEMENT_TYPES)}"
            )
        for definition in getattr(model, section):
            if isinstance(definition, dict):
                elements.append(_build_element(model, element_type, definition))
    return elements


# ===========五、模块调试入口==========
if __name__ == "__main__":
    from ontology.model import ModelIndex

    # demo_model：最小模型（覆盖规则 / 动作 / 函数三类入库元素，中文示例数据）。
    demo_model = {
        "entities": [
            {
                "refCode": "OBJ_ORDER",  # 订单实体引用标识
                "name": "订单",
                "attrs": [{"refCode": "PROP_AMOUNT", "name": "订单金额", "type": "double"}],
            }
        ],
        "relations": [],
        "rules": [
            {  # 大额订单触发规则（条件 + 绑定动作带参数映射）
                "refCode": "RULE_BIG_AMOUNT",
                "code": "big_amount",
                "name": "大额订单提醒",
                "ruleType": "trigger",
                "enabled": True,
                "position": {"x": 10, "y": 20},  # 界面坐标（载荷中剔除）
                "ruleConfig": {
                    "tags": ["大额", "提醒"],
                    "conditions": {"items": [{"operator": ">", "rightExpression": "10000"}]},
                    "then": {
                        "actions": [
                            {
                                "actionRefCode": "ACT_NOTIFY",
                                "parameterMappings": [
                                    {"paramName": "$amount", "source": {"type": "parameter", "name": "$amount"}}
                                ],
                            }
                        ]
                    },
                },
            }
        ],
        "actions": [
            {  # 通知动作（数据 + 通知两步骤）
                "refCode": "ACT_NOTIFY",
                "code": "notify",
                "name": "发送大额提醒",
                "enabled": True,
                "parameters": [{"name": "$amount", "valueType": "double", "required": True}],
                "steps": [
                    {
                        "orderIndex": 1,
                        "stepType": "data",
                        "name": "标记已提醒",
                        "data": {
                            "targetEntityRefCode": "OBJ_ORDER",
                            "operation": "update",
                            "fieldAssignments": [
                                {"propertyRefCode": "PROP_AMOUNT", "assignValue": {"value": "done"}}
                            ],
                        },
                    },
                    {
                        "orderIndex": 2,
                        "stepType": "notification",
                        "name": "发送邮件",
                        "notification": {"channel": "email", "content": {"type": "parameter", "name": "$amount"}},
                    },
                ],
            }
        ],
        "functions": [
            {  # 订单审计函数
                "refCode": "FUNC_AUDIT",
                "code": "audit",
                "name": "订单审计",
                "status": "published",
                "enabled": True,
                "inputs": [{"name": "orderNo", "valueType": "string", "required": True, "kind": "basic"}],
            }
        ],
        "workspaceRevision": 2,
    }
    # index：示例模型索引。
    index = ModelIndex(demo_model, "demo-model")
    # elements：按可入库类型构建出的检索单元列表。
    elements = build_elements(index, INDEXABLE_ELEMENT_TYPES)
    print(f"共构建 {len(elements)} 个检索单元（示例模型，position 已从载荷剔除）")
    for element in elements:
        print("=" * 60)
        hash_head = element["content_hash"][:8]  # 哈希前 8 位（打印观察用）
        print(f"[{element['element_type']}] {element['id']}（启用：{element['enabled']}，哈希前 8 位：{hash_head}）")
        print("--- search_text ---")
        print(element["search_text"])
        print("--- content ---")
        print(element["content"])
