"""动作步骤的引用扫描：收集步骤内引用动作参数的操作数与对外依赖引用。

主要 Input：动作步骤 dict（ActionStep，含 stepType 与对应配置对象）。
主要 Output：步骤内 ``type=parameter`` 的操作数列表与步骤对外依赖
（实体 / 函数 / 算法）引用列表，供引用完整性校验（ingestion.ontology.validate）
检查「使用了未声明的参数」与「依赖了已停用的元素」。
"""

from ingestion.ontology.model import (
    STEP_TYPE_ALGORITHM,
    STEP_TYPE_DATA,
    STEP_TYPE_FUNCTION,
    STEP_TYPE_NOTIFICATION,
    STEP_TYPES,
)

# OPERAND_TYPE_PARAMETER：操作数类型取值——引用动作参数（name 形如 $xxx）。
OPERAND_TYPE_PARAMETER = "parameter"


def iter_parameter_operands(step: dict) -> list[dict]:
    """扫描步骤内所有 ``type=parameter`` 的操作数。

    扫描位置（与平台协议一致）：
    - notification 步骤：recipients、content；
    - data 步骤：fieldAssignments[].assignValue；
    - function / algorithm 步骤：inputMappings[].source。

    Args:
        step: 动作步骤 dict；stepType 未知或配置缺失时返回空列表。
    Returns:
        parameter 类型操作数 dict 列表，按步骤内出现顺序排列。
    """
    operands: list[dict] = []
    step_type = step.get("stepType")
    # step_config：与 stepType 同名的配置对象；未知类型或非 dict 时无从扫描。
    step_config = step.get(step_type) if step_type in STEP_TYPES else None
    if not isinstance(step_config, dict):
        return operands
    if step_type == STEP_TYPE_NOTIFICATION:
        #   1. 通知步骤：recipients 与 content 两个操作数
        for key in ("recipients", "content"):
            operand = step_config.get(key)
            if _is_parameter_operand(operand):
                operands.append(operand)
    elif step_type == STEP_TYPE_DATA:
        #   2. 数据步骤：各字段赋值的 assignValue
        assignments = step_config.get("fieldAssignments")
        if isinstance(assignments, list):
            for assignment in assignments:
                if not isinstance(assignment, dict):
                    continue
                operand = assignment.get("assignValue")
                if _is_parameter_operand(operand):
                    operands.append(operand)
    elif step_type in (STEP_TYPE_FUNCTION, STEP_TYPE_ALGORITHM):
        #   3. 函数 / 算法步骤：各入参映射的 source
        mappings = step_config.get("inputMappings")
        if isinstance(mappings, list):
            for mapping in mappings:
                if not isinstance(mapping, dict):
                    continue
                operand = mapping.get("source")
                if _is_parameter_operand(operand):
                    operands.append(operand)
    return operands


def _is_parameter_operand(operand: object) -> bool:
    """判断值是否为 parameter 类型的操作数 dict。"""
    return isinstance(operand, dict) and operand.get("type") == OPERAND_TYPE_PARAMETER


def iter_step_dependencies(step: dict) -> list[tuple[str, str]]:
    """收集步骤对外依赖的有效引用，返回 (种类, refCode) 列表。

    种类：entity（data 步骤目标实体）、function（函数步骤）、algorithm（算法步骤）；
    notification 步骤无外部依赖。

    Args:
        step: 动作步骤 dict。
    Returns:
        (种类, refCode) 元组列表；无效引用（缺失 / 非字符串 / 空白）跳过。
    """
    dependencies: list[tuple[str, str]] = []
    step_type = step.get("stepType")
    # step_config：与 stepType 同名的配置对象；未知类型或非 dict 时无从取引用。
    step_config = step.get(step_type) if step_type in STEP_TYPES else None
    if not isinstance(step_config, dict):
        return dependencies
    # ref_spec：当前步骤类型对应的 (依赖种类, 配置字段名)；通知步骤为 None。
    ref_spec = {
        STEP_TYPE_DATA: ("entity", "targetEntityRefCode"),
        STEP_TYPE_FUNCTION: ("function", "functionRefCode"),
        STEP_TYPE_ALGORITHM: ("algorithm", "algorithmRefCode"),
    }.get(step_type)
    if ref_spec is None:
        return dependencies
    kind, ref_key = ref_spec
    ref = step_config.get(ref_key)
    if isinstance(ref, str) and ref.strip():
        dependencies.append((kind, ref))
    return dependencies
