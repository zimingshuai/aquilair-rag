"""测试夹具工厂：构造最小工作区模型与「新品上市」正向样例。

主要 Input：各工厂函数传入的 refCode、名称与字段覆盖项。
主要 Output：贴合本体平台 OpenAPI 字段名与取值的最小元素 dict、
模型组装函数 make_model，以及开箱可用的正向样例 sample_model()
（校验零错误零警告）。
"""

from typing import Any

# ===========一、元素工厂==========
def make_property(ref_code: str, name: str, **overrides: Any) -> dict:
    """构造最小对象属性（ObjectProperty）。

    Args:
        ref_code: 属性稳定引用标识。
        name: 属性名称。
        **overrides: 覆盖默认值的其余 ObjectProperty 字段。
    Returns:
        属性 dict。
    """
    prop = {
        "refCode": ref_code,        # 稳定引用标识
        "code": ref_code.lower(),   # 页面编码（默认由 refCode 小写推导）
        "name": name,               # 属性名称
        "type": "string",           # 属性类型
        "required": False,          # 是否必填
        "isKey": False,             # 是否主键
    }
    prop.update(overrides)
    return prop


def make_entity(ref_code: str, name: str, attrs: list[dict] | None = None, **overrides: Any) -> dict:
    """构造最小实体（ObjectType）。

    Args:
        ref_code: 实体稳定引用标识。
        name: 实体名称。
        attrs: 属性列表；None 时为空列表。
        **overrides: 覆盖默认值的其余 ObjectType 字段。
    Returns:
        实体 dict。
    """
    entity = {
        "refCode": ref_code,        # 稳定引用标识
        "code": ref_code.lower(),   # 页面编码（默认由 refCode 小写推导）
        "name": name,               # 实体名称
        "enabled": True,            # 是否启用
        "attrs": list(attrs) if attrs else [],  # 属性列表
    }
    entity.update(overrides)
    return entity


def make_relation(ref_code: str, name: str, source: str, target: str, **overrides: Any) -> dict:
    """构造最小关系（LinkType）。

    Args:
        ref_code: 关系稳定引用标识。
        name: 关系名称。
        source: 源实体 refCode。
        target: 目标实体 refCode。
        **overrides: 覆盖默认值的其余 LinkType 字段（如 sourcePropertyRefCode）。
    Returns:
        关系 dict。
    """
    relation = {
        "refCode": ref_code,        # 稳定引用标识
        "code": ref_code.lower(),   # 页面编码（默认由 refCode 小写推导）
        "name": name,               # 关系名称
        "source": source,           # 源实体 refCode
        "target": target,           # 目标实体 refCode
        "cardinality": "1:n",       # 关系基数
    }
    relation.update(overrides)
    return relation


def make_rule(ref_code: str, name: str, **overrides: Any) -> dict:
    """构造最小规则（MetadataRule），默认为计算规则。

    Args:
        ref_code: 规则稳定引用标识。
        name: 规则名称。
        **overrides: 覆盖默认值的其余 MetadataRule 字段（如 ruleType / ruleConfig）。
    Returns:
        规则 dict。
    """
    rule = {
        "refCode": ref_code,        # 稳定引用标识
        "code": ref_code.lower(),   # 页面编码（默认由 refCode 小写推导）
        "name": name,               # 规则名称
        "ruleType": "calculation",  # 规则类型：计算规则
        "enabled": True,            # 是否启用
    }
    rule.update(overrides)
    return rule


def make_action(ref_code: str, name: str, **overrides: Any) -> dict:
    """构造最小动作（MetadataAction）。

    Args:
        ref_code: 动作稳定引用标识。
        name: 动作名称。
        **overrides: 覆盖默认值的其余 MetadataAction 字段（如 parameters / steps）。
    Returns:
        动作 dict。
    """
    # page_code：页面编码默认由 refCode 小写推导；refCode 为 None（缺引用用例）时一并置空。
    page_code = ref_code.lower() if isinstance(ref_code, str) else None
    action = {
        "refCode": ref_code,        # 稳定引用标识
        "code": page_code,          # 页面编码
        "name": name,               # 动作名称
        "enabled": True,            # 是否启用
        "parameters": [],           # 动作显式参数声明
        "steps": [],                # 动作步骤列表
    }
    action.update(overrides)
    return action


def make_function(ref_code: str, name: str, **overrides: Any) -> dict:
    """构造最小函数（MetadataFunction），默认已发布。

    Args:
        ref_code: 函数稳定引用标识。
        name: 函数名称。
        **overrides: 覆盖默认值的其余 MetadataFunction 字段（如 status / inputs）。
    Returns:
        函数 dict。
    """
    function = {
        "refCode": ref_code,        # 稳定引用标识
        "code": ref_code.lower(),   # 页面编码（默认由 refCode 小写推导）
        "name": name,               # 函数名称
        "status": "published",      # 函数状态：已发布
        "enabled": True,            # 是否启用
        "inputs": [],               # 函数入口参数
    }
    function.update(overrides)
    return function


def make_algorithm(ref_code: str, name: str, **overrides: Any) -> dict:
    """构造最小算法（MetadataAlgorithm）。

    Args:
        ref_code: 算法稳定引用标识。
        name: 算法名称。
        **overrides: 覆盖默认值的其余 MetadataAlgorithm 字段。
    Returns:
        算法 dict。
    """
    algorithm = {
        "refCode": ref_code,        # 稳定引用标识
        "code": ref_code.lower(),   # 页面编码（默认由 refCode 小写推导）
        "name": name,               # 算法名称
        "enabled": True,            # 是否启用
    }
    algorithm.update(overrides)
    return algorithm


# ===========二、模型组装==========
def make_model(
    entities: list[dict],
    relations: list[dict],
    rules: list[dict] | None = None,
    actions: list[dict] | None = None,
    algorithms: list[dict] | None = None,
    functions: list[dict] | None = None,
    revision: int = 1,
) -> dict:
    """把各段元素组装为工作区模型 dict（WorkspaceData 形态）。

    Args:
        entities: 实体列表（必填段）。
        relations: 关系列表（必填段）。
        rules: 规则列表；None 时为空列表。
        actions: 动作列表；None 时为空列表。
        algorithms: 算法列表；None 时为空列表。
        functions: 函数列表；None 时为空列表。
        revision: 工作区修订号。
    Returns:
        工作区模型 dict。
    """
    return {
        "entities": list(entities),
        "relations": list(relations),
        "rules": list(rules or []),
        "actions": list(actions or []),
        "algorithms": list(algorithms or []),
        "functions": list(functions or []),
        "workspaceRevision": revision,
    }


# ===========三、「新品上市」正向样例==========
def sample_model() -> dict:
    """构造开箱即用的「新品上市」最小工作区模型（校验零错误零警告）。

    内容：2 个实体（共 6 个属性，其中 1 个 isDerived）、1 条关系（带两侧
    关联属性）、1 条计算规则、1 条触发规则（绑定动作并带参数映射）、
    2 个动作（数据 + 通知步骤 / 函数步骤，均声明参数）、1 个已发布函数、
    1 个算法。

    Returns:
        工作区模型 dict。
    """
    # stock_qty_operand：通知与赋值共用的动作参数操作数（引用 $stockQty）。
    stock_qty_operand = {"type": "parameter", "name": "$stockQty"}
    # product / store_stock：商品与门店库存两个实体。
    product = make_entity(
        "OBJ_PRODUCT", "商品",
        attrs=[
            make_property("PROP_SKU", "skuId", isKey=True),
            make_property("PROP_NAME", "商品名称"),
            make_property("PROP_LAUNCH_AMOUNT", "上市金额", type="double", isDerived=True),
        ],
    )
    store_stock = make_entity(
        "OBJ_STORE_STOCK", "门店库存",
        attrs=[
            make_property("PROP_STORE_CODE", "门店编码", isKey=True),
            make_property("PROP_STOCK_QTY", "库存数量", type="integer"),
            make_property("PROP_STOCK_SKU", "商品SKU"),
        ],
    )
    # relation：商品存于库存（两侧关联属性分别属于源 / 目标实体）。
    relation = make_relation(
        "REL_PRODUCT_STOCK", "商品存于库存", "OBJ_PRODUCT", "OBJ_STORE_STOCK",
        sourcePropertyRefCode="PROP_SKU", targetPropertyRefCode="PROP_STOCK_SKU",
    )
    # calc_rule：计算规则（输出上市金额属性）。
    calc_rule = make_rule(
        "RULE_LAUNCH_AMOUNT", "上市金额计算",
        outputEntityRefCode="OBJ_PRODUCT",
        outputPropertyRefCode="PROP_LAUNCH_AMOUNT",
        ruleConfig={"expression": "stock_qty * unit_price"},
    )
    # trigger_rule：触发规则（单场景绑定通知动作并映射 $stockQty 参数）。
    trigger_rule = make_rule(
        "RULE_LOW_STOCK", "低库存触发", ruleType="trigger",
        ruleConfig={"then": {"actions": [{
            "actionRefCode": "ACT_LOW_STOCK_NOTIFY",
            "parameterMappings": [{"paramName": "$stockQty", "source": stock_qty_operand}],
        }]}},
    )
    # notify_action：通知动作（数据步骤回写库存数量 + 通知步骤发送提醒）。
    notify_action = make_action(
        "ACT_LOW_STOCK_NOTIFY", "低库存通知",
        parameters=[{"name": "$stockQty", "valueType": "integer", "required": True}],
        steps=[
            {
                "orderIndex": 1, "stepType": "data", "name": "回写库存数量",
                "data": {
                    "targetEntityRefCode": "OBJ_STORE_STOCK",
                    "operation": "update",
                    "fieldAssignments": [{"propertyRefCode": "PROP_STOCK_QTY", "assignValue": stock_qty_operand}],
                },
            },
            {
                "orderIndex": 2, "stepType": "notification", "name": "发送低库存提醒",
                "notification": {
                    "channel": "email",
                    "recipients": {"type": "constant", "value": "ops@aquilair.example"},
                    "content": stock_qty_operand,
                },
            },
        ],
    )
    # risk_action：风险评估动作（函数步骤调用已发布函数）。
    risk_action = make_action(
        "ACT_CALL_RISK_FN", "风险评估调用",
        parameters=[{"name": "$sku", "valueType": "string", "required": True}],
        steps=[{
            "orderIndex": 1, "stepType": "function", "name": "调用风险评估",
            "function": {
                "functionRefCode": "FUNC_STOCK_RISK",
                "inputMappings": [{"inputName": "skuThreshold", "source": {"type": "parameter", "name": "$sku"}}],
            },
        }],
    )
    # stock_function / replenish_algorithm：已发布函数与补货算法。
    stock_function = make_function(
        "FUNC_STOCK_RISK", "库存风险评估",
        inputs=[{"name": "skuThreshold", "valueType": "double", "required": True, "kind": "basic"}],
    )
    replenish_algorithm = make_algorithm("ALGO_REPLENISH", "补货建议算法")
    return make_model(
        entities=[product, store_stock],
        relations=[relation],
        rules=[calc_rule, trigger_rule],
        actions=[notify_action, risk_action],
        algorithms=[replenish_algorithm],
        functions=[stock_function],
        revision=1,
    )
