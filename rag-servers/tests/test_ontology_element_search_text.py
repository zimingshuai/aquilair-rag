"""验证元素检索文本（search_text）：各类首行格式与关键词行。

主要 Input：ontology_fixtures.sample_model 与工厂构造的元素定义、ModelIndex。
主要 Output：七类元素 search_text 首行与关键词行断言的通过报告。
"""

from ontology.element_text import render_element_search_text
from ontology.model import ModelIndex
from ontology_fixtures import (
    make_action,
    make_algorithm,
    make_entity,
    make_function,
    make_model,
    make_relation,
    make_rule,
    sample_model,
)


def _index(data: dict) -> ModelIndex:
    return ModelIndex(data, "m")


# ===========一、实体与属性==========
def test_entity_search_text_format() -> None:
    """实体检索文本：首行（名称 + refCode / code）、属性行、关系行。"""
    data = sample_model()
    index = _index(data)
    text = render_element_search_text("entity", data["entities"][0], index)
    assert text.splitlines()[0] == "实体 商品（OBJ_PRODUCT / obj_product）"
    assert "属性：skuId、商品名称、上市金额" in text
    assert "关系：商品存于库存（门店库存）" in text


def test_entity_search_text_without_code_and_index() -> None:
    """实体检索文本：code 缺失时括号段只含 refCode；无索引时不列关系行。"""
    entity = make_entity("OBJ_A", "实体A")
    del entity["code"]
    text = render_element_search_text("entity", entity, None)
    assert text.splitlines()[0] == "实体 实体A（OBJ_A）"
    assert "关系：" not in text


def test_property_search_text_format() -> None:
    """属性检索文本：首行、所属实体、类型与必填（否也输出）。"""
    data = sample_model()
    text = render_element_search_text("property", data["entities"][0]["attrs"][0], _index(data))
    assert text.splitlines()[0] == "属性 skuId（PROP_SKU / prop_sku）"
    assert "所属实体：商品" in text
    assert "类型：string" in text
    assert "必填：否" in text


def test_relation_search_text_format() -> None:
    """关系检索文本：首行、源 → 目标方向行与基数行。"""
    data = sample_model()
    text = render_element_search_text("relation", data["relations"][0], _index(data))
    assert text.splitlines()[0] == "关系 商品存于库存（REL_PRODUCT_STOCK / rel_product_stock）"
    assert "商品 → 门店库存" in text
    assert "基数：1:n" in text


# ===========二、规则与动作==========
def test_rule_search_text_format() -> None:
    """规则检索文本：首行、描述、规则类型、输出（属性优先）与绑定动作。"""
    data = sample_model()
    index = _index(data)
    trigger = data["rules"][1]
    text = render_element_search_text("rule", trigger, index)
    assert text.splitlines()[0] == "规则 低库存触发（RULE_LOW_STOCK / rule_low_stock）"
    assert "规则类型：trigger" in text
    assert "绑定动作：低库存通知" in text
    # 计算规则：输出属性经 property_ref_display 渲染，引用码保留在检索文本中
    calc_text = render_element_search_text("rule", data["rules"][0], index)
    assert "输出：商品.上市金额（PROP_LAUNCH_AMOUNT）" in calc_text
    assert "表达式" not in calc_text  # 检索文本不渲染表达式细节


def test_action_search_text_format() -> None:
    """动作检索文本：首行、参数、步骤标记序列与调用的函数 / 算法。"""
    data = sample_model()
    index = _index(data)
    text = render_element_search_text("action", data["actions"][0], index)
    assert text.splitlines()[0] == "动作 低库存通知（ACT_LOW_STOCK_NOTIFY / act_low_stock_notify）"
    assert "参数：$stockQty" in text
    assert "步骤：[数据 data] 回写库存数量、[通知 notification] 发送低库存提醒" in text
    risk_text = render_element_search_text("action", data["actions"][1], index)
    assert "步骤：[函数 function] 调用风险评估" in risk_text
    assert "调用函数：库存风险评估" in risk_text


def test_action_search_text_lists_called_algorithm() -> None:
    """动作检索文本：算法步骤输出「调用算法」行。"""
    action = make_action(
        "ACT_A", "动作A",
        steps=[
            {"orderIndex": 1, "stepType": "algorithm", "name": "预测", "algorithm": {"algorithmRefCode": "ALGO_A"}},
            {"orderIndex": 2, "stepType": "deploy", "name": "未知步骤"},
        ],
    )
    data = make_model(
        entities=[make_entity("OBJ_A", "实体A")],
        relations=[],
        actions=[action],
        algorithms=[make_algorithm("ALGO_A", "补货算法")],
    )
    text = render_element_search_text("action", action, _index(data))
    assert "步骤：[算法 algorithm] 预测、[未知类型 deploy] 未知步骤" in text
    assert "调用算法：补货算法" in text


# ===========三、算法与函数==========
def test_algorithm_search_text_format() -> None:
    """算法检索文本：首行、描述、输入名与输出名列表。"""
    algorithm = make_algorithm(
        "ALGO_A", "补货算法",
        description="生成补货建议",
        inputs=[{"name": "stock", "type": "integer"}],
        outputs=[{"name": "建议", "dataType": "string"}],
    )
    data = make_model(entities=[make_entity("OBJ_A", "实体A")], relations=[], algorithms=[algorithm])
    text = render_element_search_text("algorithm", algorithm, _index(data))
    assert text.splitlines()[0] == "算法 补货算法（ALGO_A / algo_a）"
    assert "描述：生成补货建议" in text
    assert "输入：stock" in text
    assert "输出：建议" in text


def test_function_search_text_format() -> None:
    """函数检索文本：首行、描述、状态与入参名列表。"""
    data = sample_model()
    text = render_element_search_text("function", data["functions"][0], _index(data))
    assert text.splitlines()[0] == "函数 库存风险评估（FUNC_STOCK_RISK / func_stock_risk）"
    assert "状态：published" in text
    assert "入参：skuThreshold" in text


def test_rule_search_text_includes_condition_line() -> None:
    """规则的检索文本输出条件行（条件渲染文本进检索文本，供检索命中）。"""
    rule = make_rule(
        "RULE_C", "条件规则",
        ruleConfig={
            "conditions": {"items": [{"expression": "a > 1"}]},
            "then": {"actions": [{"actionRefCode": "ACT_A"}]},
        },
    )
    data = make_model(
        entities=[make_entity("OBJ_A", "实体A")], relations=[], rules=[rule], actions=[make_action("ACT_A", "动作A")]
    )
    text = render_element_search_text("rule", rule, _index(data))
    assert "条件：a > 1" in text  # 条件渲染文本进检索文本
    assert "绑定动作：动作A" in text
