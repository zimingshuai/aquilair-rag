"""工作区模型引用完整性校验。

主要 Input：ingestion.ontology.model.ModelIndex（已建好引用索引的工作区模型）。
主要 Output：ValidationResult——errors 为必须拒绝入库的错误清单，warnings
为可入库但需知会的警告清单；消息按模型内出现顺序排列，定位前缀统一为
「元素类型「名称」（refCode）：问题」。
"""

from dataclasses import dataclass, field
from typing import Any

from ingestion.ontology.model import (
    MISSING_NAME,
    MODEL_SECTIONS,
    NAME_KEY,
    REF_KEY,
    STEP_TYPE_ALGORITHM,
    STEP_TYPE_DATA,
    STEP_TYPE_FUNCTION,
    STEP_TYPES,
    ModelIndex,
    iter_action_steps,
    iter_rule_bindings,
)
from ingestion.ontology.operands import iter_parameter_operands, iter_step_dependencies

# ===========一、协议常量与校验结果==========
# PENDING_MARK_PREFIX：平台"待讨论 / 待处理"名称标记前缀（名称以它开头需知会）。
PENDING_MARK_PREFIX = "【"
# PUBLISHED_STATUS：函数"已发布"状态取值（MetadataFunction.status）。
PUBLISHED_STATUS = "published"
# _SECTION_KINDS：模型段名 -> 定位前缀中的中文元素类型名。
_SECTION_KINDS = {
    "entities": "实体",
    "relations": "关系",
    "rules": "规则",
    "actions": "动作",
    "algorithms": "算法",
    "functions": "函数",
}
# _DEPENDENCY_INDEXES：步骤依赖种类 -> ModelIndex 正向索引属性名（警告5查询用）。
_DEPENDENCY_INDEXES = {
    "entity": "entity_by_ref",
    "function": "function_by_ref",
    "algorithm": "algorithm_by_ref",
}


@dataclass
class ValidationResult:
    """校验结果容器。

    Input: 无（作为纯输出容器构造，errors / warnings 默认为空列表）。
    Return: errors 错误文案列表、warnings 警告文案列表；``ok`` 属性表示
        是否可入库（errors 为空即 True，警告不影响入库）。
    """

    # errors：必须拒绝入库的错误消息列表。
    errors: list[str] = field(default_factory=list)
    # warnings：可入库但需知会的警告消息列表。
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """是否可入库（无错误即通过）。"""
        return not self.errors


# ===========二、定位与取值辅助==========
def _is_nonempty_str(value: Any) -> bool:
    """判断值是否为去空白后非空的字符串。"""
    return isinstance(value, str) and bool(value.strip())


def _ref_text(value: Any) -> str:
    """引用值的消息文本：无效引用（缺失 / 非字符串 / 空白）统一显示占位符。"""
    return value if _is_nonempty_str(value) else MISSING_NAME


def _label(kind: str, item: dict) -> str:
    """生成「元素类型「名称」（refCode）」定位前缀，缺失部分用占位符。

    Args:
        kind: 中文元素类型名（实体 / 属性 / 关系 / 规则 / 动作 / 算法 / 函数）。
        item: 元素 dict。
    Returns:
        定位前缀文本。
    """
    name = item.get(NAME_KEY)
    ref = item.get(REF_KEY)
    name_text = name if _is_nonempty_str(name) else MISSING_NAME
    ref_text = ref if _is_nonempty_str(ref) else MISSING_NAME
    return f"{kind}「{name_text}」（{ref_text}）"


def _action_parameter_names(action: dict) -> set[str]:
    """收集动作声明的参数名集合（parameters[].name，形如 $xxx）。"""
    names: set[str] = set()
    parameters = action.get("parameters")
    if isinstance(parameters, list):
        for parameter in parameters:
            if isinstance(parameter, dict) and _is_nonempty_str(parameter.get("name")):
                names.add(parameter["name"])
    return names


def _step_name_text(step: dict) -> str:
    """步骤名的消息文本：缺失或去空白后为空时用占位符。"""
    name = step.get(NAME_KEY)
    return name if _is_nonempty_str(name) else MISSING_NAME


# ===========三、段与元素身份检查（错误1~3）==========
def _check_sections(model: ModelIndex, result: ValidationResult) -> None:
    """错误1：模型 data 与必填段 entities / relations 的完整性检查。"""
    data = model.data
    if not isinstance(data, dict):
        # data 整体损坏：按两个必填段同时缺失报告。
        result.errors.append("工作区模型缺少 entities 段")
        result.errors.append("工作区模型缺少 relations 段")
        return
    if not isinstance(data.get("entities"), list):
        result.errors.append("工作区模型缺少 entities 段")
    if not isinstance(data.get("relations"), list):
        result.errors.append("工作区模型缺少 relations 段")


def _check_element_identity(
    label: str, element: dict, seen: dict[str, str], result: ValidationResult
) -> None:
    """单个元素的 refCode / name 完整性与 refCode 重复检查（错误2 / 错误3）。

    Args:
        label: 元素定位前缀（元素类型「名称」（refCode））。
        element: 元素 dict。
        seen: 当前范围内已登记的 refCode -> 先出现者名称，函数内更新。
        result: 校验结果容器，函数内追加条目。
    Returns:
        None。
    """
    ref = element.get(REF_KEY)
    if not _is_nonempty_str(ref):
        result.errors.append(f"{label}：缺少 refCode")
    if not _is_nonempty_str(element.get(NAME_KEY)):
        result.errors.append(f"{label}：缺少 name")
    if not _is_nonempty_str(ref):
        return
    if ref in seen:
        result.errors.append(f"{label}：refCode 与「{seen[ref]}」重复")
    else:
        # 先出现者名称：缺失时用占位符，与定位前缀口径一致。
        first_name = element.get(NAME_KEY)
        seen[ref] = first_name if _is_nonempty_str(first_name) else MISSING_NAME


def _check_elements(model: ModelIndex, result: ValidationResult) -> None:
    """错误2 / 错误3：六类元素的 refCode / name 完整性与段内 refCode 重复检查。"""
    for section in MODEL_SECTIONS:
        kind = _SECTION_KINDS[section]
        # seen：段内已出现的 refCode -> 先出现者名称（重复检测）。
        seen: dict[str, str] = {}
        for item in getattr(model, section):
            element = item if isinstance(item, dict) else {}
            _check_element_identity(_label(kind, element), element, seen, result)


def _check_properties(model: ModelIndex, result: ValidationResult) -> None:
    """错误2 / 错误3：全部属性（跨实体整体）的 refCode / name 完整性与重复检查。"""
    seen: dict[str, str] = {}
    for entity in model.entities:
        if not isinstance(entity, dict):
            continue
        attrs = entity.get("attrs")
        if not isinstance(attrs, list):
            continue
        for prop in attrs:
            prop = prop if isinstance(prop, dict) else {}
            _check_element_identity(_label("属性", prop), prop, seen, result)


# ===========四、关系与规则引用检查（错误4~5、警告2/5）==========
def _check_relations(model: ModelIndex, result: ValidationResult) -> None:
    """错误4：关系的源 / 目标实体引用与关联属性归属检查。"""
    for item in model.relations:
        relation = item if isinstance(item, dict) else {}
        label = _label("关系", relation)
        #   1. 源 / 目标实体必须已索引（缺失引用同样视为不存在）
        source = relation.get("source")
        target = relation.get("target")
        source_entity = model.entity_by_ref.get(source) if _is_nonempty_str(source) else None
        target_entity = model.entity_by_ref.get(target) if _is_nonempty_str(target) else None
        if source_entity is None:
            result.errors.append(f"{label}：源实体引用不存在：{_ref_text(source)}")
        if target_entity is None:
            result.errors.append(f"{label}：目标实体引用不存在：{_ref_text(target)}")
        #   2. 关联属性必须存在且归属对应实体（引用为空表示未配置，跳过）
        source_prop_ref = relation.get("sourcePropertyRefCode")
        if _is_nonempty_str(source_prop_ref):
            prop_entry = model.property_by_ref.get(source_prop_ref)
            if prop_entry is None or prop_entry[0] is not source_entity:
                result.errors.append(f"{label}：源关联属性引用不存在或不属于源实体：{source_prop_ref}")
        target_prop_ref = relation.get("targetPropertyRefCode")
        if _is_nonempty_str(target_prop_ref):
            prop_entry = model.property_by_ref.get(target_prop_ref)
            if prop_entry is None or prop_entry[0] is not target_entity:
                result.errors.append(f"{label}：目标关联属性引用不存在或不属于目标实体：{target_prop_ref}")


def _check_rules(model: ModelIndex, result: ValidationResult) -> None:
    """错误5 + 警告2 / 警告5（规则部分）：输出引用、动作绑定、参数映射与停用依赖。"""
    # disabled_reported：已报告的 (规则对象 id, 动作 refCode) 停用对（警告5去重）。
    disabled_reported: set[tuple[int, str]] = set()
    for item in model.rules:
        rule = item if isinstance(item, dict) else {}
        label = _label("规则", rule)
        #   1. 错误5：输出实体引用必须存在（引用为空表示未配置，跳过）
        out_entity_ref = rule.get("outputEntityRefCode")
        out_entity = model.entity_by_ref.get(out_entity_ref) if _is_nonempty_str(out_entity_ref) else None
        if _is_nonempty_str(out_entity_ref) and out_entity is None:
            result.errors.append(f"{label}：输出实体引用不存在：{out_entity_ref}")
        #   2. 错误5：输出属性必须存在且属于输出实体（引用为空表示未配置，跳过）
        out_prop_ref = rule.get("outputPropertyRefCode")
        if _is_nonempty_str(out_prop_ref):
            prop_entry = model.property_by_ref.get(out_prop_ref)
            if prop_entry is None or prop_entry[0] is not out_entity:
                result.errors.append(f"{label}：输出属性引用不存在或不属于输出实体：{out_prop_ref}")
        #   3. 逐动作绑定：错误5（动作存在性）+ 警告2（参数映射）+ 警告5（停用）
        for binding in iter_rule_bindings(rule):
            action_ref = binding.get("actionRefCode")
            action = model.action_by_ref.get(action_ref) if _is_nonempty_str(action_ref) else None
            if action is None:
                result.errors.append(f"{label}：引用的动作不存在：{_ref_text(action_ref)}")
                continue
            # 警告2：参数映射的 paramName 必须在目标动作的声明参数中
            mappings = binding.get("parameterMappings")
            if isinstance(mappings, list):
                # declared_params：目标动作声明的参数名集合。
                declared_params = _action_parameter_names(action)
                for mapping in mappings:
                    if not isinstance(mapping, dict):
                        continue
                    param_name = mapping.get("paramName")
                    if _is_nonempty_str(param_name) and param_name not in declared_params:
                        result.warnings.append(f"{label}：动作参数映射引用了动作未声明的参数：{param_name}")
            # 警告5：目标动作已停用（每对引用关系只报一次）
            if action.get("enabled") is False and (id(rule), action_ref) not in disabled_reported:
                disabled_reported.add((id(rule), action_ref))
                result.warnings.append(f"{label}：依赖了已停用的元素：{model.display(action_ref)}")


# ===========五、动作步骤检查（错误6~7、警告1/3/4/5）==========
def _check_actions(model: ModelIndex, result: ValidationResult) -> None:
    """错误6 / 错误7 + 警告1 / 3 / 4 / 5（动作部分）。

    Args:
        model: 工作区模型索引。
        result: 校验结果容器，函数内追加条目。
    Returns:
        None。
    """
    # disabled_reported：已报告的 (动作对象 id, 被引用 refCode) 停用对（警告5去重）。
    disabled_reported: set[tuple[int, str]] = set()
    for item in model.actions:
        action = item if isinstance(item, dict) else {}
        label = _label("动作", action)
        #   1. 错误7：准入规则引用必须存在
        validation_refs = action.get("validationRuleRefCodes")
        if isinstance(validation_refs, list):
            for rule_ref in validation_refs:
                if not _is_nonempty_str(rule_ref) or rule_ref not in model.rule_by_ref:
                    result.errors.append(f"{label}：准入规则引用不存在：{_ref_text(rule_ref)}")
        #   2. 逐步骤检查（错误6 + 警告1/3/4）
        _check_action_steps(action, label, model, result)
        #   3. 警告5：步骤依赖的实体 / 函数 / 算法已停用（每对引用关系只报一次）
        for _, step in iter_action_steps(action):
            for dep_kind, dep_ref in iter_step_dependencies(step):
                dependency = getattr(model, _DEPENDENCY_INDEXES[dep_kind]).get(dep_ref)
                if (
                    dependency is not None
                    and dependency.get("enabled") is False
                    and (id(action), dep_ref) not in disabled_reported
                ):
                    disabled_reported.add((id(action), dep_ref))
                    result.warnings.append(f"{label}：依赖了已停用的元素：{model.display(dep_ref)}")


def _check_action_steps(action: dict, label: str, model: ModelIndex, result: ValidationResult) -> None:
    """单个动作的逐步骤检查：未知类型、各类型配置引用与未声明参数（错误6、警告1/3/4）。

    Args:
        action: 当前动作 dict。
        label: 动作定位前缀。
        model: 工作区模型索引。
        result: 校验结果容器，函数内追加条目。
    Returns:
        None。
    """
    # declared_params：动作声明的参数名集合（警告1判定依据）。
    declared_params = _action_parameter_names(action)
    # undeclared_reported：该动作已报告的未声明参数名（同一动作内同一参数只报一次）。
    undeclared_reported: set[str] = set()
    for index, step in iter_action_steps(action):
        # step_label：步骤定位前缀（动作前缀 + 步骤 N「步骤名」，N 按 steps 物理序号）。
        step_label = f"{label}：步骤 {index}「{_step_name_text(step)}」"
        step_type = step.get("stepType")
        if step_type not in STEP_TYPES:
            result.errors.append(f"{step_label}：未知步骤类型：{_ref_text(step_type)}")
            continue
        # step_config：与 stepType 同名的配置对象；缺失时按空配置处理。
        step_config = step.get(step_type)
        step_config = step_config if isinstance(step_config, dict) else {}
        if step_type == STEP_TYPE_DATA:
            _check_data_step(step_config, step_label, model, result)
        elif step_type == STEP_TYPE_FUNCTION:
            _check_function_step(step_config, step_label, model, result)
        elif step_type == STEP_TYPE_ALGORITHM:
            _check_algorithm_step(step_config, step_label, model, result)
        # notification 步骤无外部引用配置，无需检查
        # 警告1：步骤操作数引用了动作未声明的参数
        for operand in iter_parameter_operands(step):
            param_name = operand.get("name")
            if (
                _is_nonempty_str(param_name)
                and param_name not in declared_params
                and param_name not in undeclared_reported
            ):
                undeclared_reported.add(param_name)
                result.warnings.append(f"{label}：使用了未声明的参数：{param_name}")


def _check_data_step(step_config: dict, step_label: str, model: ModelIndex, result: ValidationResult) -> None:
    """data 步骤检查（错误6）：目标实体引用与赋值字段归属。"""
    # target_ref / target：目标实体引用与已索引实体 dict（无效引用时为 None）。
    target_ref = step_config.get("targetEntityRefCode")
    target = model.entity_by_ref.get(target_ref) if _is_nonempty_str(target_ref) else None
    if target is None:
        result.errors.append(f"{step_label}：目标实体引用不存在：{_ref_text(target_ref)}")
    assignments = step_config.get("fieldAssignments")
    if not isinstance(assignments, list):
        return
    for assignment in assignments:
        if not isinstance(assignment, dict):
            continue
        prop_ref = assignment.get("propertyRefCode")
        prop_entry = model.property_by_ref.get(prop_ref) if _is_nonempty_str(prop_ref) else None
        if prop_entry is None or prop_entry[0] is not target:
            result.errors.append(f"{step_label}：赋值字段引用不存在或不属于目标实体：{_ref_text(prop_ref)}")


def _check_function_step(step_config: dict, step_label: str, model: ModelIndex, result: ValidationResult) -> None:
    """function 步骤检查（错误6 + 警告3 / 警告4）：函数引用、签名一致性与发布状态。"""
    # func_ref / func：函数引用与已索引函数 dict（无效引用时为 None）。
    func_ref = step_config.get("functionRefCode")
    func = model.function_by_ref.get(func_ref) if _is_nonempty_str(func_ref) else None
    if func is None:
        result.errors.append(f"{step_label}：引用的函数不存在：{_ref_text(func_ref)}")
    #   1. 警告3：入参映射的 inputName 必须在函数签名中（函数不存在时已报错误，不再重复）
    input_names: set[str] = set()
    if func is not None:
        inputs = func.get("inputs")
        if isinstance(inputs, list):
            input_names = {
                item.get("name")
                for item in inputs
                if isinstance(item, dict) and _is_nonempty_str(item.get("name"))
            }
    mappings = step_config.get("inputMappings")
    if isinstance(mappings, list):
        for mapping in mappings:
            if not isinstance(mapping, dict):
                continue
            input_name = mapping.get("inputName")
            if _is_nonempty_str(input_name) and input_name not in input_names:
                result.warnings.append(f"{step_label}：函数入参映射与函数签名不一致：{input_name}")
    #   2. 警告4：函数存在但状态不是已发布
    if func is not None and func.get("status") != PUBLISHED_STATUS:
        status_text = func.get("status") if _is_nonempty_str(func.get("status")) else MISSING_NAME
        result.warnings.append(f"{step_label}：引用的函数未发布（状态：{status_text}）：{model.display(func_ref)}")


def _check_algorithm_step(step_config: dict, step_label: str, model: ModelIndex, result: ValidationResult) -> None:
    """algorithm 步骤检查（错误6）：算法引用必须存在。"""
    algo_ref = step_config.get("algorithmRefCode")
    algorithm = model.algorithm_by_ref.get(algo_ref) if _is_nonempty_str(algo_ref) else None
    if algorithm is None:
        result.errors.append(f"{step_label}：引用的算法不存在：{_ref_text(algo_ref)}")


# ===========六、待处理标记检查（警告6）与校验入口==========
def _check_pending_names(model: ModelIndex, result: ValidationResult) -> None:
    """警告6：六类元素名称以待处理标记开头时知会。"""
    for section in MODEL_SECTIONS:
        kind = _SECTION_KINDS[section]
        for item in getattr(model, section):
            element = item if isinstance(item, dict) else {}
            name = element.get(NAME_KEY)
            if isinstance(name, str) and name.startswith(PENDING_MARK_PREFIX):
                result.warnings.append(f"{_label(kind, element)}：名称带有待处理标记：{name}")


def validate_model(model: ModelIndex) -> ValidationResult:
    """校验工作区模型引用完整性，产出错误与警告清单。

    纯函数：不修改入参，多条消息按模型内出现顺序排列。

    Args:
        model: 已建好索引的工作区模型（ingestion.ontology.model.ModelIndex）。
    Returns:
        ValidationResult；errors 任一条存在即不可入库。
    """
    result = ValidationResult()
    _check_sections(model, result)       # 错误1：必填段完整性
    _check_elements(model, result)       # 错误2/3：六类元素身份
    _check_properties(model, result)     # 错误2/3：全部属性
    _check_relations(model, result)      # 错误4：关系引用
    _check_rules(model, result)          # 错误5 + 警告2/5
    _check_actions(model, result)        # 错误6/7 + 警告1/3/4/5
    _check_pending_names(model, result)  # 警告6：待处理标记
    return result


# ===========七、模块调试入口==========
if __name__ == "__main__":
    # broken_model：含一处引用断裂（目标实体不存在）与一处未声明参数的样例模型。
    broken_model = {
        "entities": [
            {"refCode": "OBJ_A", "name": "实体A", "attrs": [{"refCode": "PROP_A", "name": "属性A"}]},
        ],
        "relations": [
            {"refCode": "REL_A", "name": "关系A", "source": "OBJ_A", "target": "OBJ_MISSING"},
        ],
        "actions": [
            {
                "refCode": "ACT_A",  # 动作A：通知步骤内容引用了未声明参数
                "name": "动作A",
                "steps": [
                    {
                        "stepType": "notification",  # 通知步骤
                        "name": "发送通知",
                        "notification": {"content": {"type": "parameter", "name": "$undeclared"}},
                    },
                ],
            },
        ],
        "workspaceRevision": 1,
    }
    # report：校验结果（预期 1 条目标实体引用错误 + 1 条未声明参数警告）。
    report = validate_model(ModelIndex(broken_model, "demo-model"))
    print("errors:")
    for message in report.errors:
        print("  -", message)
    print("warnings:")
    for message in report.warnings:
        print("  -", message)
