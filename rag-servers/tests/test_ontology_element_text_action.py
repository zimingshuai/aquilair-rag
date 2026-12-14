"""验证动作元素的可读全文：步骤渲染、排序与准入规则。

主要 Input：工厂构造的动作定义 dict（四类步骤、未知类型、orderIndex
缺失）与 ModelIndex。
主要 Output：动作 content 的步骤行 / 细节行 / 排序 / 键归属断言的通过报告
（其余元素在 test_ontology_element_text.py 验证）。
"""

from ontology.element_text import SPECIALIZED_TEXT_KEYS, render_element_text
from ontology.model import ModelIndex
from ontology_fixtures import (
    make_action,
    make_algorithm,
    make_entity,
    make_function,
    make_model,
    make_property,
    make_rule,
)


def _index(data: dict) -> ModelIndex:
    return ModelIndex(data, "m")


def _assert_keys_accounted(definition: dict, content: str) -> None:
    """信息完整性兜底断言：动作定义里未专门渲染的非跳过键必须落在其他字段。"""
    for key in definition:
        if key == "position" or key.endswith("EditorMode") or key in SPECIALIZED_TEXT_KEYS["action"]:
            continue
        assert f"- {key}：" in content, f"键 {key} 未出现在可读全文中"


# ===========一、四类步骤与排序==========
def test_action_content_renders_all_step_types() -> None:
    """动作全文：四类步骤、未知类型保真、orderIndex 排序（缺失排最后）与细节行。"""
    action = make_action(
        "ACT_ALL", "全类型动作",
        executionMode="sync",
        dataExplorable=False,
        parameters=[{"name": "$qty", "valueType": "integer", "required": True}],
        steps=[
            {"orderIndex": 4, "stepType": "deploy", "name": "部署", "target": "prod"},  # 未知类型
            {  # orderIndex 缺失：排最后，序号用序位 5
                "stepType": "notification", "name": "通知", "warningStatus": "warned",
                "notification": {
                    "channel": "email",
                    "recipients": {"value": ["a@b.c"]},
                    "content": {"type": "parameter", "name": "$qty"},
                },
            },
            {  # 数据步骤（配置对象与赋值项均带未知键，验证「其余」保真）
                "orderIndex": 1, "stepType": "data", "name": "回写",
                "data": {
                    "targetEntityRefCode": "OBJ_A",
                    "operation": "update",
                    "customFlag": "步骤级",  # 步骤配置对象未知键
                    "fieldAssignments": [
                        {
                            "propertyRefCode": "PROP_A",
                            "assignValue": {"type": "parameter", "name": "$qty"},
                            "note": "赋值备注",
                        }
                    ],
                },
            },
            {  # 函数步骤（含部署包、版本与映射项未知键）
                "orderIndex": 2, "stepType": "function", "name": "调函数",
                "function": {
                    "functionRefCode": "FUNC_A",
                    "functionVersion": "v2",
                    "packageRef": {"entryModule": "mod", "entryFunc": "run"},
                    "inputMappings": [
                        {"inputName": "q", "source": {"type": "parameter", "name": "$qty"}, "hint": "映射备注"}
                    ],
                },
            },
            {  # 算法步骤
                "orderIndex": 3, "stepType": "algorithm", "name": "调算法",
                "algorithm": {
                    "algorithmRefCode": "ALGO_A",
                    "inputMappings": [{"inputName": "x", "source": {"value": 1}}],
                },
            },
        ],
    )
    data = make_model(
        entities=[make_entity("OBJ_A", "实体A", attrs=[make_property("PROP_A", "属性A")])],
        relations=[],
        actions=[action],
        algorithms=[make_algorithm("ALGO_A", "算法A")],
        functions=[make_function("FUNC_A", "函数A")],
    )
    content = render_element_text("action", action, _index(data))
    assert content.startswith("# 动作：全类型动作")
    assert "- 执行模式：sync" in content
    assert "- 是否可数据探索：否" in content
    assert "## 参数" in content
    assert "- $qty（integer，必填）" in content
    # 步骤顺序：orderIndex 升序，缺失的排最后（序号 5）；标签带原始 stepType
    assert "1. [数据 data] 回写" in content
    assert "2. [函数 function] 调函数" in content
    assert "3. [算法 algorithm] 调算法" in content
    assert '4. [未知类型 deploy] {"name":"部署","orderIndex":4,"stepType":"deploy","target":"prod"}' in content
    assert "5. [通知 notification] 通知" in content
    # 数据步骤细节（赋值属性经 property_ref_display 保留引用码）
    assert "  - 目标实体：实体A（OBJ_A）" in content
    assert "  - 操作：update" in content
    assert "  - 赋值：实体A.属性A（PROP_A） ← $qty" in content
    assert "PROP_A" in content  # 赋值字段的引用码原值出现在全文
    assert '  - 其余：{"note":"赋值备注"}' in content  # 赋值项未知键保真
    assert '  - 其余：{"customFlag":"步骤级"}' in content  # 步骤配置对象未知键保真
    assert '  - 其余：{"hint":"映射备注"}' in content  # 入参映射项未知键保真
    # 通知步骤细节
    assert "  - 渠道：email" in content
    assert '  - 收件人：["a@b.c"]' in content
    assert "  - 内容：$qty" in content
    assert "  - 告警状态：warned" in content
    # 函数步骤细节（含部署包）
    assert "  - 函数：函数A（FUNC_A）" in content
    assert "  - 函数版本：v2" in content
    assert "  - 入口模块：mod" in content
    assert "  - 入口函数：run" in content
    assert "  - 入参：q ← $qty" in content
    # 算法步骤细节
    assert "  - 算法：算法A（ALGO_A）" in content
    assert "  - 入参：x ← 1" in content
    _assert_keys_accounted(action, content)


# ===========二、准入规则与被引用==========
def test_action_validation_and_used_by_rules() -> None:
    """动作全文：准入规则两类来源分别渲染、被引用规则小节。"""
    action = make_action(
        "ACT_A", "动作A",
        validationRuleRefCodes=["RULE_V"],
        validationRules=[{"refCode": "RULE_V", "enabled": False}],
    )
    trigger = make_rule("RULE_T", "触发规则", ruleConfig={"then": {"actions": [{"actionRefCode": "ACT_A"}]}})
    data = make_model(
        entities=[make_entity("OBJ_A", "实体A")],
        relations=[],
        rules=[make_rule("RULE_V", "校验规则"), trigger],
        actions=[action],
    )
    content = render_element_text("action", action, _index(data))
    assert "## 准入规则" in content
    assert "- 校验规则（RULE_V）\n- 校验规则（RULE_V）（启用：否）" in content  # 引用码与明细两行相邻
    assert "## 被以下规则引用" in content
    assert "- 触发规则（RULE_T）" in content
    # 干净动作（步骤与参数无未知键）不产生任何「其余」保真行
    assert "其余：" not in content
