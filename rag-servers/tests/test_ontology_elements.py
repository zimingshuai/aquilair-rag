"""验证检索单元构建：只构建配置类型、顺序与契约、启用口径、载荷与哈希、UTF-8 长度处理。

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
from ontology.model import (
    INDEXABLE_ELEMENT_TYPES,
    MISSING_NAME,
    SECTION_BY_TYPE,
    ModelIndex,
)
from ontology.schema import (
    CONTENT_MAX_LENGTH,
    ID_MAX_LENGTH,
    NAME_MAX_LENGTH,
    REF_CODE_MAX_LENGTH,
    SEARCH_TEXT_MAX_LENGTH,
)
from ontology_fixtures import (
    make_action,
    make_function,
    make_model,
    make_rule,
    sample_model,
)


def _build(data: dict, model_id: str = "m", indexed_types=INDEXABLE_ELEMENT_TYPES) -> list[dict]:
    """按入库类型构建检索单元（缺省为规则 / 动作 / 函数三类）。

    Args:
        data: 工作区模型 dict。
        model_id: 项目 ID（测试假值）。
        indexed_types: 入库元素类型元组。
    Returns:
        检索单元列表。
    """
    return build_elements(ModelIndex(data, model_id), indexed_types)


# ===========一、顺序与输出契约==========
def test_build_elements_order_follows_spec() -> None:
    """只按配置类型构建：顺序为规则、动作、函数（未入库类型不出现）。"""
    elements = _build(sample_model())
    ids = [element["id"] for element in elements]
    assert ids == [
        "m:rule:RULE_LAUNCH_AMOUNT",
        "m:rule:RULE_LOW_STOCK",
        "m:action:ACT_LOW_STOCK_NOTIFY",
        "m:action:ACT_CALL_RISK_FN",
        "m:function:FUNC_STOCK_RISK",
    ]


def test_build_elements_only_configured_types() -> None:
    """只构建 indexed_types 内类型，且按该元组顺序从模型对应段取元素。"""
    elements = _build(sample_model(), indexed_types=("function", "rule"))
    assert [element["element_type"] for element in elements] == ["function", "rule", "rule"]
    assert [element["ref_code"] for element in elements] == [
        "FUNC_STOCK_RISK",
        "RULE_LAUNCH_AMOUNT",
        "RULE_LOW_STOCK",
    ]
    with pytest.raises(ValueError, match="entity"):
        _build(sample_model(), indexed_types=("entity",))


def test_element_output_contract() -> None:
    """契约：恰好 11 个固定键、类型正确、model_id 正确、id 全列表唯一。"""
    elements = _build(sample_model())
    ids = []
    for element in elements:
        assert set(element.keys()) == set(ELEMENT_FIELD_KEYS)
        assert isinstance(element["id"], str)
        assert isinstance(element["model_id"], str) and element["model_id"] == "m"
        assert isinstance(element["element_type"], str) and element["element_type"] in INDEXABLE_ELEMENT_TYPES
        assert isinstance(element["ref_code"], str) and isinstance(element["name"], str)
        assert isinstance(element["enabled"], bool)
        assert isinstance(element["parent_id"], str)
        assert isinstance(element["search_text"], str) and element["search_text"]
        assert isinstance(element["content"], str) and element["content"]
        assert isinstance(element["payload"], dict) and set(element["payload"]) == {"definition", "derived"}
        assert isinstance(element["content_hash"], str) and len(element["content_hash"]) == 64
        ids.append(element["id"])
    assert len(set(ids)) == len(ids)  # id 全列表唯一


def test_parent_id_is_self_for_all_indexed_types() -> None:
    """parent_id：规则 / 动作 / 函数均指向自身 id（不切分、无父子层级）。"""
    for element in _build(sample_model()):
        assert element["parent_id"] == element["id"]


def test_element_id_format() -> None:
    """id 拼装格式：<model_id>:<element_type>:<ref_code>。"""
    assert element_id("proj-1", "action", "ACT_A") == "proj-1:action:ACT_A"


def test_build_empty_model() -> None:
    """空模型构建出空列表。"""
    assert _build(make_model(entities=[], relations=[])) == []


def test_section_by_type_keys_match_indexable_types() -> None:
    """SECTION_BY_TYPE 的键集与 INDEXABLE_ELEMENT_TYPES 完全一致。"""
    assert tuple(SECTION_BY_TYPE) == INDEXABLE_ELEMENT_TYPES


# ===========二、enabled 口径==========
def test_enabled_rules() -> None:
    """启用口径：仅严格 False 停用；缺失或非布尔值视为启用。"""
    data = make_model(
        entities=[],
        relations=[],
        rules=[make_rule("RULE_A", "规则A", enabled=False), make_rule("RULE_B", "规则B", enabled="yes")],
        actions=[make_action("ACT_A", "动作A")],  # enabled 缺失
        functions=[make_function("FUNC_A", "函数A", enabled=False)],
    )
    by_id = {element["id"]: element for element in _build(data)}
    assert by_id["m:rule:RULE_A"]["enabled"] is False  # 严格 False 才停用
    assert by_id["m:rule:RULE_B"]["enabled"] is True  # 非布尔值视为启用
    assert by_id["m:action:ACT_A"]["enabled"] is True  # 缺失视为启用
    assert by_id["m:function:FUNC_A"]["enabled"] is False


# ===========三、payload：definition 与 derived==========
def test_payload_definition_strips_position_and_keeps_input_intact() -> None:
    """payload.definition 剔除全部 position（含嵌套），且入参模型不被修改。"""
    rule = make_rule(
        "RULE_A", "规则A",
        position={"x": 1},
        markingCodes=[{"mark": "m", "position": [1, 2]}],  # 嵌套 list 内 dict 的 position
        ruleConfig={"then": {"actions": [{"actionRefCode": "ACT_A", "position": {"x": 2}}]}},
    )
    data = make_model(entities=[], relations=[], rules=[rule], actions=[make_action("ACT_A", "动作A")])
    snapshot = copy.deepcopy(data)
    target = _build(data)[0]
    definition = target["payload"]["definition"]
    assert "position" not in definition
    assert "position" not in definition["markingCodes"][0]
    assert "position" not in definition["ruleConfig"]["then"]["actions"][0]
    assert definition["ruleConfig"]["then"]["actions"][0]["actionRefCode"] == "ACT_A"
    assert data == snapshot  # 构建是纯函数，不修改入参模型


def test_derived_structure_for_indexed_types() -> None:
    """derived：规则 / 动作 / 函数三类精确结构（样例模型核对）。"""
    by_id = {element["id"]: element for element in _build(sample_model())}
    assert by_id["m:rule:RULE_LOW_STOCK"]["payload"]["derived"] == {
        "actions": [{"ref_code": "ACT_LOW_STOCK_NOTIFY", "name": "低库存通知"}]
    }
    assert by_id["m:action:ACT_LOW_STOCK_NOTIFY"]["payload"]["derived"] == {
        "used_by_rules": [{"ref_code": "RULE_LOW_STOCK", "name": "低库存触发"}],
        "validation_rules": [],
    }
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
        entities=[],
        relations=[],
        rules=[rule],
        actions=[{"refCode": "ACT_B"}],
    )
    rule_element = next(element for element in _build(data) if element["id"] == "m:rule:RULE_A")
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
    moved["rules"][0]["position"] = {"x": 9}
    moved["actions"][0]["steps"][0]["position"] = 5
    base_by_id = {element["id"]: element["content_hash"] for element in base}
    for element in _build(moved):
        assert element["content_hash"] == base_by_id[element["id"]]
    # 其他内容变化则哈希不同
    changed = copy.deepcopy(sample_model())
    changed["rules"][0]["description"] = "变化的描述"
    rule_hash = next(
        element["content_hash"]
        for element in _build(changed)
        if element["id"] == "m:rule:RULE_LAUNCH_AMOUNT"
    )
    assert rule_hash != base_by_id["m:rule:RULE_LAUNCH_AMOUNT"]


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
        _build(make_model(entities=[], relations=[], rules=[make_rule("RULE_A", "长" * 200)]))  # name 600 字节
    message = str(exc_info.value)
    assert "规则" in message and "name" in message and "600" in message and str(NAME_MAX_LENGTH) in message
    with pytest.raises(ValueError) as exc_info:
        _build(make_model(entities=[], relations=[], functions=[make_function("R" * 300, "函数")]))  # 300 字节
    message = str(exc_info.value)
    assert "ref_code" in message and "300" in message and str(REF_CODE_MAX_LENGTH) in message
    with pytest.raises(ValueError) as exc_info:
        _build(make_model(entities=[], relations=[], functions=[make_function("O" * 510, "函数")]))  # id 超 512
    assert "id" in str(exc_info.value)
    assert str(ID_MAX_LENGTH) in str(exc_info.value)


def test_missing_ref_code_raises_value_error() -> None:
    """refCode 缺失的元素无法构建，抛 ValueError 点名类型与名称。"""
    data = make_model(entities=[], relations=[], functions=[{"name": "无引用函数"}])
    with pytest.raises(ValueError) as exc_info:
        _build(data)
    assert "函数" in str(exc_info.value) and "refCode" in str(exc_info.value)


def test_long_search_text_and_content_truncated() -> None:
    """search_text / content 超限被截断：截断后不超限，content 带截断标记。"""
    rule = make_rule("RULE_BIG", "大规则", description="描" * 30000)  # 描述 9 万字节，两类文本均超限
    target = _build(make_model(entities=[], relations=[], rules=[rule]))[0]
    assert utf8_size(target["search_text"]) <= SEARCH_TEXT_MAX_LENGTH
    assert utf8_size(target["content"]) <= CONTENT_MAX_LENGTH
    assert target["content"].startswith("# 规则：大规则")
    assert target["content"].endswith(CONTENT_TRUNCATION_MARK)
    # 未超限的元素不受影响
    normal = _build(make_model(entities=[], relations=[], rules=[make_rule("RULE_OK", "正常规则")]))[0]
    assert CONTENT_TRUNCATION_MARK not in normal["content"]
