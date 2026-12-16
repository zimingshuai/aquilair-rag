"""验证工作区模型引用完整性校验：错误 1~7 与警告 1~6 的负向用例。

主要 Input：ontology_fixtures.sample_model 深拷贝后注入缺陷的模型。
主要 Output：每条校验规则至少一个负向用例，以及纯函数性与顺序稳定性的通过报告。
"""

import copy

from ingestion.ontology.model import ModelIndex
from ingestion.ontology.validate import PENDING_MARK_PREFIX, validate_model
from ontology_fixtures import sample_model

# ===========一、正向样例与错误1（必填段）==========
def test_sample_model_has_no_error_and_warning() -> None:
    """正向样例模型必须零错误零警告。"""
    result = validate_model(ModelIndex(sample_model(), "m"))
    assert result.errors == []
    assert result.warnings == []
    assert result.ok


def test_error_missing_entities_section() -> None:
    """错误1：entities 段缺失必须单独报错。"""
    data = sample_model()
    del data["entities"]
    result = validate_model(ModelIndex(data, "m"))
    assert "工作区模型缺少 entities 段" in result.errors


def test_error_missing_relations_section() -> None:
    """错误1：relations 段缺失必须单独报错。"""
    data = sample_model()
    del data["relations"]
    result = validate_model(ModelIndex(data, "m"))
    assert "工作区模型缺少 relations 段" in result.errors


def test_error_data_not_dict() -> None:
    """错误1：模型 data 不是 dict 时按两个必填段同时缺失报告。"""
    result = validate_model(ModelIndex(None, "m"))
    assert "工作区模型缺少 entities 段" in result.errors
    assert "工作区模型缺少 relations 段" in result.errors


# ===========二、错误2（refCode / name 缺失）==========
def test_error_entity_missing_ref_code() -> None:
    """错误2：实体缺少 refCode 必须报错。"""
    data = sample_model()
    entity = data["entities"][0]
    del entity["refCode"]
    result = validate_model(ModelIndex(data, "m"))
    assert any(f"实体「{entity['name']}」（<缺失>）：缺少 refCode" in message for message in result.errors)


def test_error_rule_missing_name() -> None:
    """错误2：规则缺少 name 必须报错。"""
    data = sample_model()
    rule = data["rules"][0]
    del rule["name"]
    result = validate_model(ModelIndex(data, "m"))
    assert any(f"规则「<缺失>」（{rule['refCode']}）：缺少 name" in message for message in result.errors)


def test_error_property_missing_ref_code() -> None:
    """错误2：属性缺少 refCode 必须报错（定位前缀为属性）。"""
    data = sample_model()
    prop = data["entities"][0]["attrs"][0]
    del prop["refCode"]
    result = validate_model(ModelIndex(data, "m"))
    assert any(f"属性「{prop['name']}」（<缺失>）：缺少 refCode" in message for message in result.errors)


def test_error_property_missing_name() -> None:
    """错误2：属性缺少 name 必须报错。"""
    data = sample_model()
    prop = data["entities"][0]["attrs"][0]
    del prop["name"]
    result = validate_model(ModelIndex(data, "m"))
    assert any(f"属性「<缺失>」（{prop['refCode']}）：缺少 name" in message for message in result.errors)


# ===========三、错误3（refCode 重复）==========
def test_error_duplicate_entity_ref_code() -> None:
    """错误3：同段实体 refCode 重复必须报错并指出先出现者。"""
    data = sample_model()
    entities = data["entities"]
    entities[1]["refCode"] = entities[0]["refCode"]
    result = validate_model(ModelIndex(data, "m"))
    assert any(
        f"实体「{entities[1]['name']}」" in message and f"refCode 与「{entities[0]['name']}」重复" in message
        for message in result.errors
    )


def test_error_duplicate_property_ref_code_across_entities() -> None:
    """错误3：跨实体属性 refCode 重复必须报错。"""
    data = sample_model()
    source_prop = data["entities"][0]["attrs"][0]
    data["entities"][1]["attrs"].append(dict(source_prop, name="重复属性"))
    result = validate_model(ModelIndex(data, "m"))
    assert any(
        "属性「重复属性」" in message and f"refCode 与「{source_prop['name']}」重复" in message
        for message in result.errors
    )


# ===========四、错误4（关系引用）==========
def test_error_relation_source_entity_missing() -> None:
    """错误4：关系源实体引用不存在必须报错。"""
    data = sample_model()
    data["relations"][0]["source"] = "OBJ_NOT_REGISTERED"
    result = validate_model(ModelIndex(data, "m"))
    assert any("源实体引用不存在：OBJ_NOT_REGISTERED" in message for message in result.errors)


def test_error_relation_target_entity_missing() -> None:
    """错误4：关系目标实体引用不存在必须报错。"""
    data = sample_model()
    data["relations"][0]["target"] = "OBJ_NOT_REGISTERED"
    result = validate_model(ModelIndex(data, "m"))
    assert any("目标实体引用不存在：OBJ_NOT_REGISTERED" in message for message in result.errors)


def test_error_relation_source_property_not_owned() -> None:
    """错误4：源关联属性不属于源实体必须报错。"""
    data = sample_model()
    foreign_prop = data["entities"][1]["attrs"][1]  # 门店库存的属性（不属于源实体商品）
    data["relations"][0]["sourcePropertyRefCode"] = foreign_prop["refCode"]
    result = validate_model(ModelIndex(data, "m"))
    assert any(
        f"源关联属性引用不存在或不属于源实体：{foreign_prop['refCode']}" in message
        for message in result.errors
    )


def test_error_relation_target_property_not_owned() -> None:
    """错误4：目标关联属性不属于目标实体必须报错。"""
    data = sample_model()
    foreign_prop = data["entities"][0]["attrs"][1]  # 商品的属性（不属于目标实体门店库存）
    data["relations"][0]["targetPropertyRefCode"] = foreign_prop["refCode"]
    result = validate_model(ModelIndex(data, "m"))
    assert any(
        f"目标关联属性引用不存在或不属于目标实体：{foreign_prop['refCode']}" in message
        for message in result.errors
    )


# ===========五、错误5（规则输出与动作引用）==========
def test_error_rule_output_entity_missing() -> None:
    """错误5：规则输出实体引用不存在必须报错。"""
    data = sample_model()
    data["rules"][0]["outputEntityRefCode"] = "OBJ_NOT_REGISTERED"
    result = validate_model(ModelIndex(data, "m"))
    assert any("输出实体引用不存在：OBJ_NOT_REGISTERED" in message for message in result.errors)


def test_error_rule_output_property_not_owned() -> None:
    """错误5：输出属性不属于输出实体必须报错。"""
    data = sample_model()
    foreign_prop = data["entities"][1]["attrs"][1]  # 门店库存的属性（不属于输出实体商品）
    data["rules"][0]["outputPropertyRefCode"] = foreign_prop["refCode"]
    result = validate_model(ModelIndex(data, "m"))
    assert any(
        f"输出属性引用不存在或不属于输出实体：{foreign_prop['refCode']}" in message
        for message in result.errors
    )


def test_error_rule_action_missing() -> None:
    """错误5：规则绑定的动作不存在必须报错。"""
    data = sample_model()
    binding = data["rules"][1]["ruleConfig"]["then"]["actions"][0]
    binding["actionRefCode"] = "ACT_NOT_REGISTERED"
    result = validate_model(ModelIndex(data, "m"))
    assert any("引用的动作不存在：ACT_NOT_REGISTERED" in message for message in result.errors)


# ===========六、错误6（动作步骤）==========
def test_error_step_unknown_type() -> None:
    """错误6：步骤类型不在协议取值内必须报错。"""
    data = sample_model()
    step = data["actions"][0]["steps"][0]
    step["stepType"] = "deploy"
    result = validate_model(ModelIndex(data, "m"))
    assert any(
        f"步骤 1「{step['name']}」" in message and "未知步骤类型：deploy" in message
        for message in result.errors
    )


def test_error_data_step_target_entity_missing() -> None:
    """错误6：数据步骤目标实体引用不存在必须报错。"""
    data = sample_model()
    data["actions"][0]["steps"][0]["data"]["targetEntityRefCode"] = "OBJ_NOT_REGISTERED"
    result = validate_model(ModelIndex(data, "m"))
    assert any("目标实体引用不存在：OBJ_NOT_REGISTERED" in message for message in result.errors)


def test_error_data_step_assignment_field_not_owned() -> None:
    """错误6：赋值字段不属于目标实体必须报错。"""
    data = sample_model()
    foreign_prop = data["entities"][0]["attrs"][1]  # 商品的属性（不属于目标实体门店库存）
    data["actions"][0]["steps"][0]["data"]["fieldAssignments"][0]["propertyRefCode"] = foreign_prop["refCode"]
    result = validate_model(ModelIndex(data, "m"))
    assert any(
        f"赋值字段引用不存在或不属于目标实体：{foreign_prop['refCode']}" in message
        for message in result.errors
    )


def test_error_function_step_function_missing() -> None:
    """错误6：函数步骤引用的函数不存在必须报错。"""
    data = sample_model()
    data["actions"][1]["steps"][0]["function"]["functionRefCode"] = "FUNC_NOT_REGISTERED"
    result = validate_model(ModelIndex(data, "m"))
    assert any("引用的函数不存在：FUNC_NOT_REGISTERED" in message for message in result.errors)


def test_error_algorithm_step_algorithm_missing() -> None:
    """错误6：算法步骤引用的算法不存在必须报错。"""
    data = sample_model()
    step = data["actions"][1]["steps"][0]
    step["stepType"] = "algorithm"  # 把函数步骤改造成算法步骤
    step["algorithm"] = {"algorithmRefCode": "ALGO_NOT_REGISTERED"}
    del step["function"]
    result = validate_model(ModelIndex(data, "m"))
    assert any("引用的算法不存在：ALGO_NOT_REGISTERED" in message for message in result.errors)


# ===========七、错误7（准入规则引用）==========
def test_error_validation_rule_missing() -> None:
    """错误7：动作挂载的准入规则引用不存在必须报错。"""
    data = sample_model()
    data["actions"][0]["validationRuleRefCodes"] = ["RULE_NOT_REGISTERED"]
    result = validate_model(ModelIndex(data, "m"))
    assert any("准入规则引用不存在：RULE_NOT_REGISTERED" in message for message in result.errors)


# ===========八、警告1（未声明参数）==========
def test_warning_undeclared_parameter_in_data_step() -> None:
    """警告1：数据步骤赋值使用未声明的参数必须知会。"""
    data = sample_model()
    action = data["actions"][0]
    operand = action["steps"][0]["data"]["fieldAssignments"][0]["assignValue"]
    action["parameters"] = []  # 清空参数声明
    result = validate_model(ModelIndex(data, "m"))
    assert any(f"使用了未声明的参数：{operand['name']}" in message for message in result.warnings)


def test_warning_undeclared_parameter_in_notification_step() -> None:
    """警告1：通知步骤内容使用未声明参数必须知会。"""
    data = sample_model()
    action = data["actions"][0]
    # 数据步骤赋值改为常量，隔离出通知步骤内容这一处未声明参数
    action["steps"][0]["data"]["fieldAssignments"][0]["assignValue"] = {"type": "constant", "value": "固定值"}
    content_operand = action["steps"][1]["notification"]["content"]
    action["parameters"] = []
    result = validate_model(ModelIndex(data, "m"))
    assert any(f"使用了未声明的参数：{content_operand['name']}" in message for message in result.warnings)


def test_warning_undeclared_parameter_in_function_step() -> None:
    """警告1：函数步骤入参来源使用未声明参数必须知会。"""
    data = sample_model()
    action = data["actions"][1]
    source_operand = action["steps"][0]["function"]["inputMappings"][0]["source"]
    action["parameters"] = []
    result = validate_model(ModelIndex(data, "m"))
    assert any(f"使用了未声明的参数：{source_operand['name']}" in message for message in result.warnings)


# ===========九、警告2（参数映射）==========
def test_warning_param_mapping_undeclared() -> None:
    """警告2：规则参数映射引用动作未声明的参数必须知会。"""
    data = sample_model()
    mapping = data["rules"][1]["ruleConfig"]["then"]["actions"][0]["parameterMappings"][0]
    mapping["paramName"] = "$notDeclared"
    result = validate_model(ModelIndex(data, "m"))
    assert any("动作参数映射引用了动作未声明的参数：$notDeclared" in message for message in result.warnings)


def test_warning_param_mapping_skipped_when_action_missing() -> None:
    """警告2：目标动作不存在时不再重复报参数映射警告（错误5 已覆盖）。"""
    data = sample_model()
    binding = data["rules"][1]["ruleConfig"]["then"]["actions"][0]
    binding["actionRefCode"] = "ACT_NOT_REGISTERED"
    result = validate_model(ModelIndex(data, "m"))
    assert all("动作参数映射" not in message for message in result.warnings)
    assert any("引用的动作不存在：ACT_NOT_REGISTERED" in message for message in result.errors)


# ===========十、警告3~4（函数签名与发布状态）==========
def test_warning_function_input_mismatch() -> None:
    """警告3：函数入参映射与函数签名不一致必须知会。"""
    data = sample_model()
    mapping = data["actions"][1]["steps"][0]["function"]["inputMappings"][0]
    mapping["inputName"] = "noSuchInput"
    result = validate_model(ModelIndex(data, "m"))
    assert any("函数入参映射与函数签名不一致：noSuchInput" in message for message in result.warnings)


def test_warning_function_not_published() -> None:
    """警告4：引用的函数未发布必须知会。"""
    data = sample_model()
    data["functions"][0]["status"] = "draft"
    result = validate_model(ModelIndex(data, "m"))
    assert any("引用的函数未发布（状态：draft）" in message for message in result.warnings)


# ===========十一、警告5（停用依赖）==========
def test_warning_disabled_action_dependency_reported_once() -> None:
    """警告5：规则引用已停用动作必须知会，且同一规则多路径引用只报一条。"""
    data = sample_model()
    action = data["actions"][0]
    rule = data["rules"][1]
    action["enabled"] = False
    # 同一规则在 then 与分支两处引用同一动作：仍只报一条
    rule["ruleConfig"]["branches"] = [
        {"type": "if", "then": {"actions": [dict(rule["ruleConfig"]["then"]["actions"][0])]}},
    ]
    result = validate_model(ModelIndex(data, "m"))
    disabled = [message for message in result.warnings if "依赖了已停用的元素" in message]
    assert disabled == [
        f"规则「{rule['name']}」（{rule['refCode']}）：依赖了已停用的元素：{action['name']}（{action['refCode']}）"
    ]


def test_warning_disabled_function_dependency() -> None:
    """警告5：动作步骤依赖的函数已停用必须知会。"""
    data = sample_model()
    action = data["actions"][1]
    data["functions"][0]["enabled"] = False
    result = validate_model(ModelIndex(data, "m"))
    assert any(
        f"动作「{action['name']}」" in message and "依赖了已停用的元素" in message
        for message in result.warnings
    )


def test_warning_disabled_entity_dependency_reported_once() -> None:
    """警告5：同一动作两个步骤依赖同一停用实体只报一条。"""
    data = sample_model()
    action = data["actions"][0]
    data["entities"][1]["enabled"] = False
    second_step = copy.deepcopy(action["steps"][0])  # 复制数据步骤：两步骤指向同一实体
    second_step["orderIndex"] = 2
    second_step["name"] = "再次回写库存"
    action["steps"].append(second_step)
    result = validate_model(ModelIndex(data, "m"))
    disabled = [message for message in result.warnings if "依赖了已停用的元素" in message]
    assert len(disabled) == 1
    assert data["entities"][1]["name"] in disabled[0]


# ===========十二、警告6（待处理标记）==========
def test_warning_pending_mark_name() -> None:
    """警告6：名称以待处理标记开头必须知会。"""
    data = sample_model()
    entity = data["entities"][0]
    pending_name = PENDING_MARK_PREFIX + "待讨论的商品"
    entity["name"] = pending_name
    result = validate_model(ModelIndex(data, "m"))
    assert any(
        f"实体「{pending_name}」（{entity['refCode']}）：名称带有待处理标记：{pending_name}" in message
        for message in result.warnings
    )


# ===========十三、纯函数性与顺序稳定性==========
def test_validate_is_pure_and_repeatable() -> None:
    """同一模型多次调用结果一致，且不修改入参模型。"""
    data = sample_model()
    snapshot = copy.deepcopy(data)
    index = ModelIndex(data, "m")
    first = validate_model(index)
    second = validate_model(index)
    assert first.errors == second.errors
    assert first.warnings == second.warnings
    assert first is not second
    assert data == snapshot


def test_multiple_issues_reported_in_model_order() -> None:
    """多条问题全部报出且顺序按模型内出现顺序稳定（实体 -> 关系 -> 规则 -> 动作）。"""
    data = sample_model()
    del data["entities"][0]["name"]  # 错误2：实体缺 name
    data["relations"][0]["target"] = "OBJ_NOT_REGISTERED"  # 错误4：目标实体不存在
    data["relations"][0]["targetPropertyRefCode"] = None  # 清空目标关联属性，避免连锁错误干扰顺序断言
    data["rules"][0]["outputEntityRefCode"] = "OBJ_NOT_REGISTERED"  # 错误5：输出实体不存在
    data["rules"][0]["outputPropertyRefCode"] = None  # 清空输出属性，避免连锁错误干扰顺序断言
    data["actions"][1]["parameters"] = []  # 警告1：未声明参数
    result = validate_model(ModelIndex(data, "m"))
    assert len(result.errors) == 3
    assert "缺少 name" in result.errors[0]
    assert "目标实体引用不存在" in result.errors[1]
    assert "输出实体引用不存在" in result.errors[2]
    assert any("使用了未声明的参数" in message for message in result.warnings)
    # 再次调用（全新索引）顺序与内容完全一致
    again = validate_model(ModelIndex(copy.deepcopy(data), "m"))
    assert again.errors == result.errors
    assert again.warnings == result.warnings
