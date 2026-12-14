"""验证元素可读全文渲染：信息完整性、小节结构与字段取舍。

主要 Input：ontology_fixtures.sample_model 与工厂构造的元素定义 dict、
ModelIndex 索引。
主要 Output：每类元素 content 的键归属断言（专门渲染 / 其他字段兜底 /
跳过字段不出现）与结构小节断言的通过报告（检索文本在
test_ontology_element_search_text.py 单独验证）。
"""

import pytest

from ontology.element_text import SPECIALIZED_TEXT_KEYS, is_skipped_key, render_element_text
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

# _index：用给定模型数据构建索引的辅助（model_id 固定为 m）。
def _index(data: dict) -> ModelIndex:
    return ModelIndex(data, "m")


def _assert_keys_accounted(definition: dict, element_type: str, content: str) -> None:
    """信息完整性兜底断言：每个定义键要么专门渲染、要么落入其他字段行。

    Args:
        definition: 元素定义 dict。
        element_type: 元素类型。
        content: 该元素的可读全文。
    Returns:
        None；断言失败时由 pytest 报告未归账的键。
    """
    specialized = SPECIALIZED_TEXT_KEYS[element_type]
    for key in definition:
        if is_skipped_key(key) or key in specialized:
            continue
        assert f"- {key}：" in content, f"键 {key} 未出现在可读全文中"


# ===========一、实体与属性==========
def test_entity_content_covers_sample_model() -> None:
    """实体全文：首部、属性块、出边关系、输出规则与键归属全部验证。"""
    data = sample_model()
    index = _index(data)
    entity = data["entities"][0]
    content = render_element_text("entity", entity, index)
    assert content.startswith("# 实体：商品")
    assert "- 引用码：OBJ_PRODUCT" in content
    assert "- 编码：obj_product" in content
    assert "- 启用：是" in content
    assert "## 属性" in content
    assert "- skuId（PROP_SKU）：string" in content
    assert "  - 编码：prop_sku" in content  # 实体内属性块也带属性编码
    assert "  - 主键：是" in content
    assert "- 上市金额（PROP_LAUNCH_AMOUNT）：double" in content
    assert "  - 编码：prop_launch_amount" in content
    assert "  - 派生：是" in content
    assert "- 上市金额计算（RULE_LAUNCH_AMOUNT）" in content  # 属性来源规则经 display
    assert "## 出边关系" in content
    assert (
        "- 商品存于库存（REL_PRODUCT_STOCK）：本实体 → 门店库存（OBJ_STORE_STOCK）；"
        "基数：1:n；源关联属性：商品.skuId（PROP_SKU）；目标关联属性：门店库存.商品SKU（PROP_STOCK_SKU）"
        in content
    )
    assert "PROP_SKU" in content and "PROP_STOCK_SKU" in content  # 关联属性引用码保留在全文中
    assert "- 上市金额计算（RULE_LAUNCH_AMOUNT）" in content  # 输出到本实体的规则
    _assert_keys_accounted(entity, "entity", content)


def test_entity_data_permission_and_incoming_relation() -> None:
    """实体全文：入边关系方向相反、数据权限的条件组渲染、未知内部键保真。"""
    entity = make_entity("OBJ_A", "实体A", description="示例描述")
    other = make_entity("OBJ_B", "实体B")
    data = make_model(entities=[entity, other], relations=[make_relation("REL_B_A", "B拥有A", "OBJ_B", "OBJ_A")])
    entity["dataPermission"] = {
        "relation": "REL_B_A",
        "conditions": {"logic": "and", "items": [{"operator": ">", "rightExpression": "10"}]},
        "customMark": "私有标记",  # 数据权限的未知内部键也应输出
    }
    content = render_element_text("entity", entity, _index(data))
    assert "## 入边关系" in content
    assert "- B拥有A（REL_B_A）：实体B（OBJ_B） → 本实体；基数：1:n" in content
    assert "## 数据权限" in content
    assert "- 关联关系：B拥有A（REL_B_A）" in content
    assert "- 条件：> 10" in content
    assert "- customMark：私有标记" in content


def test_property_content_covers_definition_and_reverse() -> None:
    """属性全文：定义字段、所属实体反查、输出规则与两侧关联关系标注。"""
    data = sample_model()
    index = _index(data)
    product = data["entities"][0]
    launch = product["attrs"][2]  # 上市金额：派生 + 有输出规则
    content = render_element_text("property", launch, index)
    assert content.startswith("# 属性：上市金额")
    assert "- 引用码：PROP_LAUNCH_AMOUNT" in content
    assert "- 所属实体：商品（OBJ_PRODUCT）" in content
    assert "- 类型：double" in content
    assert "- 派生：是" in content
    assert "## 输出本属性的规则" in content
    assert "- 上市金额计算（RULE_LAUNCH_AMOUNT）" in content
    _assert_keys_accounted(launch, "property", content)
    # 源侧关联属性（商品 skuId）
    sku_content = render_element_text("property", product["attrs"][0], index)
    assert "## 关联本属性的关系" in sku_content
    assert "- 商品存于库存（REL_PRODUCT_STOCK）：源侧" in sku_content
    # 目标侧关联属性（门店库存的商品SKU）
    stock_sku_content = render_element_text("property", data["entities"][1]["attrs"][2], index)
    assert "- 商品存于库存（REL_PRODUCT_STOCK）：目标侧" in stock_sku_content
    # 主键属性：布尔真值列出
    assert "- 主键：是" in sku_content


def test_relation_content_covers_definition() -> None:
    """关系全文：源 / 目标实体、基数、两侧关联属性（保留引用码）与键归属。"""
    data = sample_model()
    relation = data["relations"][0]
    content = render_element_text("relation", relation, _index(data))
    assert content.startswith("# 关系：商品存于库存")
    assert "- 引用码：REL_PRODUCT_STOCK" in content
    assert "- 源实体：商品（OBJ_PRODUCT）" in content
    assert "- 目标实体：门店库存（OBJ_STORE_STOCK）" in content
    assert "- 基数：1:n" in content
    assert "- 源关联属性：商品.skuId（PROP_SKU）" in content
    assert "- 目标关联属性：门店库存.商品SKU（PROP_STOCK_SKU）" in content
    assert "PROP_SKU" in content and "PROP_STOCK_SKU" in content  # 引用码原值出现在全文
    _assert_keys_accounted(relation, "relation", content)


# ===========二、规则小节渲染==========
def test_rule_content_renders_config_sections() -> None:
    """规则全文：条件、表达式、分支（含参数映射）、决策表、执行结果与绑定动作。"""
    rule = make_rule(
        "RULE_R", "综合规则",
        executionCycle="daily",
        schedule={"cron": "0 8 * * *", "timezone": "Asia/Shanghai"},
        cooldown={"value": 30, "unit": "minute"},
        outputPropertyName="计算结果",
        ruleConfig={
            "conditions": {
                "logic": "or",
                "tag": "高危",  # 条件组节点未知键
                "items": [
                    {"expression": "a > 1", "label": "条件一"},  # Condition 节点未知键
                    {"logic": "and", "items": [{"operator": "<", "rightExpression": "5"}]},
                ],
            },
            "expression": "qty * price",
            "branches": [
                {
                    "name": "高额分支", "type": "if", "orderIndex": 1,
                    "conditions": {"items": [{"expression": "amount > 100"}]},
                    "customMark": "分支标记",  # 分支项未知键
                    "then": {
                        "expression": "amount * 0.9",
                        "customThen": "分支结果",  # then 对象未知键
                        "actions": [
                            {
                                "actionRefCode": "ACT_A",
                                "priority": "高",  # 绑定项自身未知键
                                "parameterMappings": [
                                    {"paramName": "$qty", "source": {"value": 3}, "weight": 2}  # 映射项未知键
                                ],
                            }
                        ],
                    },
                },
            ],
            "decision": {"objectRefCode": "OBJ_X", "nodes": [{"id": 1}]},
            "then": {"actions": [{"actionRefCode": "ACT_A"}]},
            "customRule": "规则级",  # ruleConfig 顶层未知键
        },
    )
    data = make_model(
        entities=[make_entity("OBJ_A", "实体A")],
        relations=[],
        rules=[rule],
        actions=[make_action("ACT_A", "动作A")],
    )
    content = render_element_text("rule", rule, _index(data))
    assert content.startswith("# 规则：综合规则")
    assert "- 规则类型：calculation" in content
    assert "- 执行周期：daily" in content
    assert "- 调度：cron 0 8 * * *" in content
    assert "- 调度配置：{\"timezone\":\"Asia/Shanghai\"}" in content
    assert "- 冷却：30 minute" in content
    assert "- 输出属性名：计算结果" in content
    assert "## 条件" in content
    assert "a > 1 or (< 5)" in content  # 条件组渲染（嵌套组加括号）
    assert "a > 1" in content and '"label":"条件一"' in content  # 条件表达式不受附加字段影响
    assert "- 条件附加字段：" in content
    assert '"path":"root","rest":{"tag":"高危"}' in content  # 条件组未知键（带节点路径）
    assert '"path":"root.items[0]","rest":{"label":"条件一"}' in content  # Condition 节点未知键
    assert "## 表达式" in content
    assert "- 公式：qty * price" in content  # 字符串公式渲染为公式行
    assert "## 分支" in content
    assert "- 高额分支（类型：if，序号：1）" in content
    assert "  - 条件：amount > 100" in content
    assert "  - 公式：amount * 0.9" in content  # 分支结果表达式为公式行
    assert "  - 动作「动作A」（ACT_A）：参数映射 $qty ← 3" in content  # 分支动作含参数映射
    assert '    - 其余：{"weight":2}' in content  # 映射项未知键（绑定行下两格缩进）
    assert '    - 其余：{"priority":"高"}' in content  # 绑定项自身未知键保真
    assert '  - 其余：{"customThen":"分支结果"}' in content  # 分支 then 的未知键保真
    assert '  - 其余：{"customMark":"分支标记"}' in content  # 分支项未知键保真
    assert '- 其余：{"customRule":"规则级"}' in content  # ruleConfig 顶层未知键保真
    assert "## 决策表" in content
    assert "- 决策对象：OBJ_X" in content  # 决策表可读渲染（未收录引用码原样展示）
    assert "- 节点：<缺失>（1）" in content  # 节点名缺失占位，非字符串 ID 保真
    assert "## 执行结果" in content
    assert "- 动作「动作A」（ACT_A）" in content
    assert "## 绑定的动作" in content
    assert content.count("\n- 动作A（ACT_A）") == 1  # 多路径引用去重后只保留一行
    _assert_keys_accounted(rule, "rule", content)


def test_rule_then_expression_and_mapping() -> None:
    """规则执行结果：then 表达式行与多条参数映射的渲染。"""
    rule = make_rule(
        "RULE_T", "多映射规则",
        ruleConfig={
            "then": {
                "expression": "qty > 0",
                "actions": [{
                    "actionRefCode": "ACT_A",
                    "parameterMappings": [
                        {"paramName": "$a", "source": {"value": "常量"}},
                        {"paramName": "$b", "source": {"type": "parameter", "name": "$qty"}},
                    ],
                }],
            }
        },
    )
    data = make_model(
        entities=[make_entity("OBJ_A", "实体A")], relations=[], rules=[rule], actions=[make_action("ACT_A", "动作A")]
    )
    content = render_element_text("rule", rule, _index(data))
    assert "- 公式：qty > 0" in content  # 执行结果 then 的公式行
    assert "- 动作「动作A」（ACT_A）：参数映射 $a ← 常量，$b ← $qty" in content
    # 干净模型不产生任何保真行（无未知键即无「其余」与「条件附加字段」）
    assert "其余：" not in content
    assert "条件附加字段" not in content


# ===========三、算法与函数渲染==========
def test_algorithm_content_renders_io_and_usage() -> None:
    """算法全文：版本 / 分类 / 端点 / 连通状态、输入输出与被引用动作。"""
    algorithm = make_algorithm(
        "ALGO_A", "补货算法",
        version="v1",
        category="优化",
        description="生成补货建议",
        webhookEndpoint="https://example.invalid/hook",
        connectivityStatus="online",
        inputs=[
            {"name": "stock", "type": "integer", "required": True, "description": "当前库存"},
            {"name": "mode", "type": "string", "required": False},
        ],
        outputs=[{"id": "out_1", "name": "建议", "dataType": "string", "enumOptions": ["补货", "观望"]}],
    )
    algo_step = {"orderIndex": 1, "stepType": "algorithm", "algorithm": {"algorithmRefCode": "ALGO_A"}}
    action = make_action("ACT_A", "动作A", steps=[algo_step])
    data = make_model(entities=[make_entity("OBJ_A", "实体A")], relations=[], actions=[action], algorithms=[algorithm])
    content = render_element_text("algorithm", algorithm, _index(data))
    assert content.startswith("# 算法：补货算法")
    assert "- 版本：v1" in content
    assert "- 分类：优化" in content
    assert "- 描述：生成补货建议" in content
    assert "- webhook 端点：https://example.invalid/hook" in content
    assert "- 连通状态：online" in content
    assert "## 输入参数" in content
    assert "- stock（integer，必填）：当前库存" in content
    assert "- mode（string）" in content  # 非必填不写「必填」段
    assert "## 输出" in content
    assert '- 建议（string）：枚举选项 ["补货","观望"]' in content
    assert "## 被以下动作引用" in content
    assert "- 动作A（ACT_A）" in content
    _assert_keys_accounted(algorithm, "algorithm", content)


def test_function_content_renders_inputs_deps_package() -> None:
    """函数全文：状态 / 版本、入口参数、三组依赖、部署包与被引用动作。"""
    function = make_function(
        "FUNC_A", "风控函数",
        version="v3",
        description="评估库存风险",
        inputs=[
            {"name": "sku", "valueType": "string", "required": True, "kind": "basic"},
            {"name": "opt", "valueType": "integer", "kind": "advanced"},
        ],
        dependencies={
            "upstream": [{"type": "function", "refCode": "FUNC_UP", "name": "上游函数"}],
            "downstream": [{"type": "action", "refCode": "ACT_D", "name": "下游动作"}],
            "relatedActions": [{"type": "action", "refCode": "ACT_A", "name": "相关动作"}],
        },
        packageRef={
            "ossBucket": "fn-pkg",
            "ossObjectKey": "risk/handler.py",
            "entryModule": "handler",
            "entryFunc": "evaluate",
        },
    )
    func_step = {"orderIndex": 1, "stepType": "function", "function": {"functionRefCode": "FUNC_A"}}
    action = make_action("ACT_A", "动作A", steps=[func_step])
    data = make_model(entities=[make_entity("OBJ_A", "实体A")], relations=[], actions=[action], functions=[function])
    content = render_element_text("function", function, _index(data))
    assert content.startswith("# 函数：风控函数")
    assert "- 状态：published" in content
    assert "- 版本：v3" in content
    assert "- 描述：评估库存风险" in content
    assert "## 入口参数" in content
    assert "- sku（string，basic，必填）" in content
    assert "- opt（integer，advanced）" in content
    assert "## 依赖" in content
    assert "- 上游：上游函数（FUNC_UP）" in content
    assert "- 下游：下游动作（ACT_D）" in content
    assert "- 相关动作：相关动作（ACT_A）" in content
    assert "## 部署包" in content
    assert "- 入口模块：handler" in content
    assert "- 入口函数：evaluate" in content
    assert "- 对象存储桶：fn-pkg" in content
    assert "- 对象键：risk/handler.py" in content
    assert "## 被以下动作引用" in content
    assert "- 动作A（ACT_A）" in content
    _assert_keys_accounted(function, "function", content)


# ===========四、字段取舍与兜底==========
def test_content_omits_position_and_editor_mode() -> None:
    """position 与 *EditorMode 界面状态字段不进入可读全文。"""
    entity = make_entity("OBJ_A", "实体A", position={"x": 1, "y": 2}, layoutEditorMode="free", description="描述")
    content = render_element_text("entity", entity, None)
    assert "position" not in content
    assert "EditorMode" not in content
    assert "- 描述：描述" in content


def test_unknown_fields_fall_into_other_section() -> None:
    """未知字段（平台日后新增）落入「## 其他字段」，按出现顺序逐行输出。"""
    relation = make_relation("REL_A", "关系A", "OBJ_S", "OBJ_T", customFlag="特例", futureList=[1, 2])
    content = render_element_text("relation", relation, None)
    assert "## 其他字段" in content
    assert "- customFlag：特例" in content
    assert "- futureList：[1,2]" in content


def test_unknown_element_type_rejected() -> None:
    """分派入口对七类之外的元素类型抛 ValueError（fail-fast，不静默）。"""
    with pytest.raises(ValueError):
        render_element_text("unknown", {"name": "x"}, None)
