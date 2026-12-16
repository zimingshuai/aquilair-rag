"""验证工作区模型索引 ModelIndex：counts、正向 / 反向索引与展示辅助。

主要 Input：ontology_fixtures 构造的最小工作区模型。
主要 Output：索引结构与展示行为正确性的通过或失败报告。
"""

from ingestion.ontology.model import ModelIndex
from ontology_fixtures import (
    make_action,
    make_algorithm,
    make_entity,
    make_function,
    make_model,
    make_rule,
    sample_model,
)

# ===========一、counts 与正向索引==========
def test_counts_reflect_model_content() -> None:
    """counts 按模型内出现次数统计六段、属性总数与修订号。"""
    data = sample_model()
    index = ModelIndex(data, "m")
    property_total = sum(len(entity["attrs"]) for entity in data["entities"])
    assert index.counts() == {
        "entities": len(data["entities"]),
        "relations": len(data["relations"]),
        "rules": len(data["rules"]),
        "actions": len(data["actions"]),
        "algorithms": len(data["algorithms"]),
        "functions": len(data["functions"]),
        "properties": property_total,
        "revision": data["workspaceRevision"],
    }


def test_forward_indexes_hold_original_dicts() -> None:
    """六类正向索引按 refCode 保存原始元素 dict；属性索引保存 (实体, 属性) 对。"""
    data = sample_model()
    product = data["entities"][0]
    sku = product["attrs"][0]
    index = ModelIndex(data, "m")
    assert index.entity_by_ref[product["refCode"]] is product
    assert index.relation_by_ref[data["relations"][0]["refCode"]] is data["relations"][0]
    assert index.rule_by_ref[data["rules"][0]["refCode"]] is data["rules"][0]
    assert index.action_by_ref[data["actions"][0]["refCode"]] is data["actions"][0]
    assert index.algorithm_by_ref[data["algorithms"][0]["refCode"]] is data["algorithms"][0]
    assert index.function_by_ref[data["functions"][0]["refCode"]] is data["functions"][0]
    assert index.property_by_ref[sku["refCode"]] == (product, sku)


def test_first_occurrence_wins_on_duplicate_ref() -> None:
    """同一 refCode 重复出现时正向索引保留第一个元素。"""
    first = make_entity("OBJ_DUP", "第一个")
    second = make_entity("OBJ_DUP", "第二个")
    index = ModelIndex(make_model(entities=[first, second], relations=[]), "m")
    assert index.entity_by_ref["OBJ_DUP"] is first


def test_missing_sections_treated_as_empty() -> None:
    """缺失段按空列表、缺失索引按空字典处理。"""
    index = ModelIndex({}, "m")
    assert index.entities == [] and index.relations == []
    assert index.rules == [] and index.actions == []
    assert index.algorithms == [] and index.functions == []
    assert index.entity_by_ref == {} and index.property_by_ref == {}


def test_revision_defaults_to_zero_when_missing() -> None:
    """workspaceRevision 缺失时 revision 为 0；存在时取该值。"""
    assert ModelIndex({}, "m").revision == 0
    data = sample_model()
    assert ModelIndex(data, "m").revision == data["workspaceRevision"]


# ===========二、反向索引==========
def test_relations_from_and_to() -> None:
    """relations_from / relations_to 按源 / 目标实体挂载关系。"""
    data = sample_model()
    relation = data["relations"][0]
    index = ModelIndex(data, "m")
    assert index.relations_from[relation["source"]] == [relation]
    assert index.relations_to[relation["target"]] == [relation]


def test_rules_using_action_including_branch_path() -> None:
    """rules_using_action 同时覆盖 then.actions 与 branches[].then.actions 两条路径。"""
    action = make_action("ACT_X", "分支动作")
    rule_then = make_rule(
        "RULE_THEN", "单场景规则", ruleType="trigger",
        ruleConfig={"then": {"actions": [{"actionRefCode": "ACT_X"}]}},
    )
    rule_branch = make_rule(
        "RULE_BRANCH", "多场景规则", ruleType="trigger",
        ruleConfig={"branches": [{"type": "if", "then": {"actions": [{"actionRefCode": "ACT_X"}]}}]},
    )
    index = ModelIndex(
        make_model(entities=[], relations=[], rules=[rule_then, rule_branch], actions=[action]), "m",
    )
    assert index.rules_using_action["ACT_X"] == [rule_then, rule_branch]


def test_actions_using_function_and_algorithm() -> None:
    """actions_using_function / actions_using_algorithm 按步骤引用挂载动作。"""
    function = make_function("FUNC_X", "示例函数")
    algorithm = make_algorithm("ALGO_X", "示例算法")
    fn_action = make_action(
        "ACT_FN", "调函数动作",
        steps=[{"orderIndex": 1, "stepType": "function", "name": "调用函数",
                "function": {"functionRefCode": "FUNC_X"}}],
    )
    algo_action = make_action(
        "ACT_ALGO", "调算法动作",
        steps=[{"orderIndex": 1, "stepType": "algorithm", "name": "调用算法",
                "algorithm": {"algorithmRefCode": "ALGO_X"}}],
    )
    index = ModelIndex(
        make_model(entities=[], relations=[], actions=[fn_action, algo_action],
                   algorithms=[algorithm], functions=[function]),
        "m",
    )
    assert index.actions_using_function["FUNC_X"] == [fn_action]
    assert index.actions_using_algorithm["ALGO_X"] == [algo_action]


def test_rules_output_property() -> None:
    """rules_output_property 按 outputPropertyRefCode 挂载规则。"""
    data = sample_model()
    calc_rule = data["rules"][0]
    index = ModelIndex(data, "m")
    assert index.rules_output_property[calc_rule["outputPropertyRefCode"]] == [calc_rule]


def test_element_without_ref_code_not_indexed() -> None:
    """缺 refCode 的元素不进入任何索引（正向索引与反向索引都不收录）。"""
    no_ref_action = make_action(None, "无引用动作")
    rule = make_rule(
        "RULE_X", "引用规则", ruleType="trigger",
        ruleConfig={"then": {"actions": [{"actionRefCode": None}]}},
    )
    index = ModelIndex(
        make_model(entities=[], relations=[], rules=[rule], actions=[no_ref_action]), "m",
    )
    assert index.action_by_ref == {}
    assert index.rules_using_action == {}


# ===========三、展示辅助==========
def test_display_known_and_unknown_refs() -> None:
    """display 返回「名称（refCode）」；未知引用原样返回。"""
    data = sample_model()
    product = data["entities"][0]
    index = ModelIndex(data, "m")
    assert index.display(product["refCode"]) == f"{product['name']}（{product['refCode']}）"
    missing_ref = "OBJ_NOT_IN_MODEL"
    assert index.display(missing_ref) == missing_ref


def test_property_display_known_and_unknown_refs() -> None:
    """property_display 返回「实体名.属性名」；未知引用原样返回。"""
    data = sample_model()
    product = data["entities"][0]
    sku = product["attrs"][0]
    index = ModelIndex(data, "m")
    assert index.property_display(sku["refCode"]) == f"{product['name']}.{sku['name']}"
    missing_ref = "PROP_NOT_IN_MODEL"
    assert index.property_display(missing_ref) == missing_ref
