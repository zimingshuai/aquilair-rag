"""单元化元素行的入库契约校验（同步链路的写库前闸门）。

主要 Input：单元化产出的元素字典列表与本次同步的本体项目 ID。
主要 Output：契约满足时静默通过；任一元素违规立即抛 ``ValueError``
（点名元素序号、元素 ID 与违规字段）。

被 ``ontology/indexer.py`` 在写 Milvus 之前调用——单元化模块的缺陷
不能写坏库。纯函数：不修改入参、不产生副作用；校验规则与账本
``replace_model`` 及元素集合 Schema 所需的业务字段一致。
"""

from ontology.schema import ELEMENT_TYPES


# ===========一、契约常量==========
# REQUIRED_ELEMENT_KEYS：单元化元素行的必需键全集（契约校验基准，
# 与账本 replace_model 与 Milvus 行所需的业务字段一致）。
REQUIRED_ELEMENT_KEYS = (
    "id",
    "model_id",
    "element_type",
    "ref_code",
    "name",
    "enabled",
    "parent_id",
    "search_text",
    "content",
    "payload",
    "content_hash",
)
# STRING_ELEMENT_KEYS：契约上必须为字符串的元素字段（id 单独要求非空）。
STRING_ELEMENT_KEYS = ("name", "parent_id", "search_text", "content", "content_hash")


# ===========二、契约校验==========
def validate_elements(elements: list[dict], model_id: str) -> None:
    """校验单元化元素行的入库契约（单元化模块的缺陷不能写坏库）。

    纯函数：不修改入参；任一元素不满足契约立即抛 ``ValueError`` 并点名
    元素序号、元素 ID 与违规字段。

    Args:
        elements: 单元化产出的元素字典列表。
        model_id: 本体项目 ID（每行的 ``model_id`` 必须与之一致）。
    Returns:
        None。
    Raises:
        ValueError: 任一元素缺必需键、id 非空字符串约束被破坏或全列表
            重复、model_id 不符、元素类型非法、字符串字段类型错误、
            enabled 非布尔或 payload 非字典时抛出。
    """
    # seen_ids：已登记的元素 id -> 首次出现的序号（重复检测）。
    seen_ids: dict[str, int] = {}
    for index, element in enumerate(elements):
        # position_text：出错时定位到元素序号与元素 ID 的消息前缀。
        position_text = f"第 {index + 1} 个元素（id={element.get('id')!r}）"
        missing = [key for key in REQUIRED_ELEMENT_KEYS if key not in element]
        if missing:
            raise ValueError(f"{position_text}缺少必需键：{missing}")
        #   1. id：必须为非空字符串且全列表唯一。
        element_id = element["id"]
        if not isinstance(element_id, str) or not element_id.strip():
            raise ValueError(
                f"第 {index + 1} 个元素：id 必须为非空字符串，实际为 {element_id!r}"
            )
        if element_id in seen_ids:
            raise ValueError(
                f"第 {index + 1} 个元素：id 重复：{element_id!r}"
                f"（首次出现在第 {seen_ids[element_id] + 1} 个）"
            )
        seen_ids[element_id] = index
        #   2. model_id 必须与本次同步的项目一致。
        if element["model_id"] != model_id:
            raise ValueError(
                f"{position_text}：model_id={element['model_id']!r} 与项目 {model_id!r} 不符"
            )
        #   3. element_type 必须在元素类型全集内。
        if element["element_type"] not in ELEMENT_TYPES:
            raise ValueError(
                f"{position_text}：element_type={element['element_type']!r} 非法，"
                f"可选：{ELEMENT_TYPES}"
            )
        #   4. 字符串字段类型检查。
        for key in STRING_ELEMENT_KEYS:
            if not isinstance(element[key], str):
                raise ValueError(
                    f"{position_text}：{key} 必须为字符串，实际为 {element[key]!r}"
                )
        #   5. enabled 必须是布尔值。
        if not isinstance(element["enabled"], bool):
            raise ValueError(
                f"{position_text}：enabled 必须为布尔值，实际为 {element['enabled']!r}"
            )
        #   6. payload 必须是字典。
        if not isinstance(element["payload"], dict):
            raise ValueError(
                f"{position_text}：payload 必须为字典，实际为 {element['payload']!r}"
            )
