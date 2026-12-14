"""验证检索单元构建：顺序与契约、启用口径、载荷与哈希、UTF-8 长度处理。

主要 Input：ontology_fixtures.sample_model 与工厂构造的模型数据。
主要 Output：build_elements 契约断言、payload.derived 结构断言、
content_hash 稳定性断言与长度超限行为断言的通过报告。
"""

import copy

import pytest

from ontology.elements import (
    CONTENT_TRUNCATION_MARK,
    ELEMENT_FIELD_KEYS,
    build_elements,
    clip_utf8,
    element_id,
    payload_hash,
    utf8_size,
)
from ontology.model import MISSING_NAME, ModelIndex
from ontology.schema import (
    CONTENT_MAX_LENGTH,
    ELEMENT_TYPES,
    ID_MAX_LENGTH,
    NAME_MAX_LENGTH,
    REF_CODE_MAX_LENGTH,
    SEARCH_TEXT_MAX_LENGTH,
)
from ontology_fixtures import (
    make_action,
    make_entity,
    make_model,
    make_property,
    make_relation,
    make_rule,
    sample_model,
)


def _build(data: dict, model_id: str = "m") -> list[dict]:
    return build_elements(ModelIndex(data, model_id))


# ===========一、顺序与输出契约==========
def test_build_elements_order_follows_spec() -> None:
    """顺序：实体后紧跟其属性，再关系、规则、动作、算法、函数。"""
    elements = _build(sample_model())
    ids = [element["id"] for element in elements]
    assert ids == [
        "m:entity:OBJ_PRODUCT",
        "m:property:PROP_SKU",
        "m:property:PROP_NAME",
        "m:property:PROP_LAUNCH_AMOUNT",
        "m:entity:OBJ_STORE_STOCK",
        "m:property:PROP_STORE_CODE",
        "m:property:PROP_STOCK_QTY",
        "m:property:PROP_STOCK_SKU",
        "m:relation:REL_PRODUCT_STOCK",
        "m:rule:RULE_LAUNCH_AMOUNT",
        "m:rule:RULE_LOW_STOCK",
        "m:action:ACT_LOW_STOCK_NOTIFY",
        "m:action:ACT_CALL_RISK_FN",
        "m:algorithm:ALGO_REPLENISH",
        "m:function:FUNC_STOCK_RISK",
    ]


def test_element_output_contract() -> None:
    """契约：恰好 11 个固定键、类型正确、model_id 正确、id 全列表唯一。"""
    elements = _build(sample_model())
    ids = []
    for element in elements:
        assert set(element.keys()) == set(ELEMENT_FIELD_KEYS)
        assert isinstance(element["id"], str)
        assert isinstance(element["model_id"], str) and element["model_id"] == "m"
        assert isinstance(element["element_type"], str) and element["element_type"] in ELEMENT_TYPES
        assert isinstance(element["ref_code"], str) and isinstance(element["name"], str)
        assert isinstance(element["enabled"], bool)
        assert isinstance(element["parent_id"], str)
        assert isinstance(element["search_text"], str) and element["search_text"]
        assert isinstance(element["content"], str) and element["content"]
        assert isinstance(element["payload"], dict) and set(element["payload"]) == {"definition", "derived"}
        assert isinstance(element["content_hash"], str) and len(element["content_hash"]) == 64
        ids.append(element["id"])
    assert len(set(ids)) == len(ids)  # id 全列表唯一


def test_parent_id_rules() -> None:
    """parent_id：属性指向所属实体单元 id，其余等于自身 id。"""
    by_id = {element["id"]: element for element in _build(sample_model())}
    prop = by_id["m:property:PROP_SKU"]
    assert prop["parent_id"] == "m:entity:OBJ_PRODUCT"
    entity = by_id["m:entity:OBJ_PRODUCT"]
    assert entity["parent_id"] == entity["id"]
    for ref in ("m:relation:REL_PRODUCT_STOCK", "m:rule:RULE_LOW_STOCK", "m:action:ACT_LOW_STOCK_NOTIFY"):
        assert by_id[ref]["parent_id"] == by_id[ref]["id"]


def test_element_id_format() -> None:
    """id 拼装格式：<model_id>:<element_type>:<ref_code>。"""
    assert element_id("proj-1", "entity", "OBJ_A") == "proj-1:entity:OBJ_A"


def test_build_empty_model() -> None:
    """空模型构建出空列表。"""
    assert _build(make_model(entities=[], relations=[])) == []


# ===========二、enabled 三种口径==========
def test_enabled_rules() -> None:
    """启用口径：仅严格 False 停用；属性继承实体；关系恒 True。"""
    data = make_model(
        entities=[
            make_entity("OBJ_OFF", "停用实体", enabled=False, attrs=[make_property("PROP_X", "属性X")]),
            make_entity("OBJ_ON", "启用实体"),
        ],
        relations=[make_relation("REL_A", "关系A", "OBJ_ON", "OBJ_ON")],
        rules=[make_rule("RULE_A", "规则A", enabled=False), make_rule("RULE_B", "规则B", enabled="yes")],
        actions=[make_action("ACT_A", "动作A")],  # enabled 缺失
    )
    by_id = {element["id"]: element for element in _build(data)}
    assert by_id["m:entity:OBJ_OFF"]["enabled"] is False
    assert by_id["m:property:PROP_X"]["enabled"] is False  # 随所属实体停用
    assert by_id["m:entity:OBJ_ON"]["enabled"] is True
    assert by_id["m:relation:REL_A"]["enabled"] is True  # 接口无该字段，恒 True
    assert by_id["m:rule:RULE_A"]["enabled"] is False  # 严格 False 才停用
    assert by_id["m:rule:RULE_B"]["enabled"] is True  # 非布尔值视为启用
    assert by_id["m:action:ACT_A"]["enabled"] is True  # 缺失视为启用


# ===========三、payload：definition 与 derived==========
def test_payload_definition_strips_position_and_keeps_input_intact() -> None:
    """payload.definition 剔除全部 position（含嵌套），且入参模型不被修改。"""
    data = sample_model()
    entity = data["entities"][0]
    entity["position"] = {"x": 1}
    entity["attrs"][0]["position"] = 3
    entity["markingCodes"] = [{"mark": "m", "position": [1, 2]}]  # 嵌套 list 内 dict 的 position
    snapshot = copy.deepcopy(data)
    elements = _build(data)
    target = next(element for element in elements if element["id"] == "m:entity:OBJ_PRODUCT")
    definition = target["payload"]["definition"]
    assert "position" not in definition
    assert "position" not in definition["attrs"][0]
    assert "position" not in definition["markingCodes"][0]
    assert definition["attrs"][0]["name"] == "skuId"
    assert data == snapshot  # 构建是纯函数，不修改入参模型


def test_derived_structure_for_every_type() -> None:
    """derived：七类的精确结构（样例模型全量核对）。"""
    by_id = {element["id"]: element for element in _build(sample_model())}
    assert by_id["m:entity:OBJ_PRODUCT"]["payload"]["derived"] == {
        "relations_from": [{
            "ref_code": "REL_PRODUCT_STOCK", "name": "商品存于库存",
            "target": "OBJ_STORE_STOCK", "cardinality": "1:n",
        }],
        "relations_to": [],
        "output_rules": [{"ref_code": "RULE_LAUNCH_AMOUNT", "name": "上市金额计算"}],
    }
    assert by_id["m:property:PROP_LAUNCH_AMOUNT"]["payload"]["derived"] == {
        "entity": {"ref_code": "OBJ_PRODUCT", "name": "商品"},
        "output_rules": [{"ref_code": "RULE_LAUNCH_AMOUNT", "name": "上市金额计算"}],
        "relation_refs": [],
    }
    assert by_id["m:property:PROP_SKU"]["payload"]["derived"]["relation_refs"] == [
        {"ref_code": "REL_PRODUCT_STOCK", "name": "商品存于库存", "side": "source"}
    ]
    assert by_id["m:property:PROP_STOCK_SKU"]["payload"]["derived"]["relation_refs"] == [
        {"ref_code": "REL_PRODUCT_STOCK", "name": "商品存于库存", "side": "target"}
    ]
    assert by_id["m:relation:REL_PRODUCT_STOCK"]["payload"]["derived"] == {}
    assert by_id["m:rule:RULE_LOW_STOCK"]["payload"]["derived"] == {
        "actions": [{"ref_code": "ACT_LOW_STOCK_NOTIFY", "name": "低库存通知"}]
    }
    assert by_id["m:action:ACT_LOW_STOCK_NOTIFY"]["payload"]["derived"] == {
        "used_by_rules": [{"ref_code": "RULE_LOW_STOCK", "name": "低库存触发"}],
        "validation_rules": [],
    }
    assert by_id["m:algorithm:ALGO_REPLENISH"]["payload"]["derived"] == {"used_by_actions": []}
    assert by_id["m:function:FUNC_STOCK_RISK"]["payload"]["derived"] == {
        "used_by_actions": [{"ref_code": "ACT_CALL_RISK_FN", "name": "风险评估调用"}]
    }


def test_derived_missing_element_and_missing_name() -> None:
    """derived：被引用元素不存在只留 ref_code；名称缺失用 MISSING_NAME 占位。"""
    rule = make_rule(
        "RULE_A", "规则A",
        ruleConfig={"then": {"actions": [
            {"actionRefCode": "ACT_GHOST"},  # 不存在的动作
            {"actionRefCode": "ACT_B"},      # 存在但无 name
        ]}},
    )
    data = make_model(
        entities=[make_entity("OBJ_A", "实体A")],
        relations=[],
        rules=[rule],
        actions=[{"refCode": "ACT_B"}],
    )
    elements = _build(data)
    rule_element = next(element for element in elements if element["id"] == "m:rule:RULE_A")
    assert rule_element["payload"]["derived"]["actions"] == [
        {"ref_code": "ACT_GHOST"},
        {"ref_code": "ACT_B", "name": MISSING_NAME},
    ]


# ===========四、content_hash 稳定性==========
def test_content_hash_stable_and_sensitive() -> None:
    """哈希：相同内容相同；position 变化不影响；其他内容变化则不同。"""
    base = _build(copy.deepcopy(sample_model()))
    again = _build(copy.deepcopy(sample_model()))
    assert [element["content_hash"] for element in base] == [element["content_hash"] for element in again]
    # position 变化不影响哈希（载荷已剔除 position）
    moved = copy.deepcopy(sample_model())
    moved["entities"][0]["position"] = {"x": 9}
    moved["relations"][0]["position"] = 5
    base_by_id = {element["id"]: element["content_hash"] for element in base}
    for element in _build(moved):
        assert element["content_hash"] == base_by_id[element["id"]]
    # 其他内容变化则哈希不同
    changed = copy.deepcopy(sample_model())
    changed["entities"][0]["description"] = "变化的描述"
    entity_hash = next(
        element["content_hash"] for element in _build(changed) if element["id"] == "m:entity:OBJ_PRODUCT"
    )
    assert entity_hash != base_by_id["m:entity:OBJ_PRODUCT"]


# ===========五、UTF-8 长度工具==========
def test_utf8_size_counts_bytes() -> None:
    """utf8_size：空串、ASCII、中文、emoji 与混合文本的字节数。"""
    assert utf8_size("") == 0
    assert utf8_size("abc") == 3
    assert utf8_size("中文") == 6
    assert utf8_size("a中😀b") == 1 + 3 + 4 + 1  # emoji 占 4 字节


def test_clip_utf8_never_splits_character() -> None:
    """clip_utf8：截断后不超过上限且不切出半个字符（中文 / emoji / 混合）。"""
    assert clip_utf8("中文", 100) == "中文"  # 未超限原样返回
    assert clip_utf8("中" * 100, 10) == "中" * 3  # 第 4 字会切出半个字符，整体舍弃
    assert utf8_size(clip_utf8("中" * 100, 10)) == 9
    mixed = "a中😀b"  # 1+3+4+1 = 9 字节
    assert clip_utf8(mixed, 9) == mixed
    assert clip_utf8(mixed, 8) == "a中😀"  # emoji 完整保留
    assert clip_utf8(mixed, 7) == "a中"  # emoji 装不下则整体舍弃
    assert clip_utf8(mixed, 4) == "a中"
    assert clip_utf8(mixed, 3) == "a"
    assert clip_utf8(mixed, 0) == ""


# ===========六、长度超限行为==========
def test_identity_over_length_raises_value_error() -> None:
    """id / ref_code / name 超限抛 ValueError，消息点名元素、字段、实际字节数与上限。"""
    with pytest.raises(ValueError) as exc_info:
        _build(make_model(entities=[make_entity("OBJ_A", "长" * 200)], relations=[]))  # name 600 字节
    message = str(exc_info.value)
    assert "实体" in message and "name" in message and "600" in message and str(NAME_MAX_LENGTH) in message
    with pytest.raises(ValueError) as exc_info:
        _build(make_model(entities=[make_entity("R" * 300, "实体")], relations=[]))  # ref_code 300 字节
    message = str(exc_info.value)
    assert "ref_code" in message and "300" in message and str(REF_CODE_MAX_LENGTH) in message
    with pytest.raises(ValueError) as exc_info:
        _build(make_model(entities=[make_entity("O" * 510, "实体")], relations=[]))  # id 超过 512 字节
    assert "id" in str(exc_info.value)


def test_missing_ref_code_raises_value_error() -> None:
    """refCode 缺失的元素无法构建，抛 ValueError 点名类型与名称。"""
    data = make_model(entities=[make_entity("OBJ_A", "实体A")], relations=[], functions=[{"name": "无引用函数"}])
    with pytest.raises(ValueError) as exc_info:
        _build(data)
    assert "函数" in str(exc_info.value) and "refCode" in str(exc_info.value)


def test_long_search_text_and_content_truncated() -> None:
    """search_text / content 超限被截断：截断后不超限，content 带截断标记。"""
    entity = make_entity("OBJ_BIG", "大实体", description="描" * 30000)  # 描述 9 万字节，两类文本均超限
    elements = _build(make_model(entities=[entity], relations=[]))
    target = elements[0]
    assert utf8_size(target["search_text"]) <= SEARCH_TEXT_MAX_LENGTH
    assert utf8_size(target["content"]) <= CONTENT_MAX_LENGTH
    assert target["content"].startswith("# 实体：大实体")
    assert target["content"].endswith(CONTENT_TRUNCATION_MARK)
    # 未超限的元素不受影响
    normal = _build(make_model(entities=[make_entity("OBJ_OK", "正常实体")], relations=[]))[0]
    assert CONTENT_TRUNCATION_MARK not in normal["content"]
