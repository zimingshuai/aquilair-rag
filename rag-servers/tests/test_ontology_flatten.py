"""验证通用 JSON 扁平化渲染：可读全文格式、字段保真与编码文本收集规则。

主要 Input：构造的最小工作区模型索引与元素定义 dict（覆盖嵌套 dict /
list、未知键、引用码、界面状态字段与超长文本）。
主要 Output：render_content / render_search_text / is_skipped_key /
name_text / ref_or_missing 各项契约断言的通过报告。
"""

import pytest

from ontology.flatten import (
    KEY_LABELS,
    TYPE_LABELS,
    is_skipped_key,
    name_text,
    ref_or_missing,
    render_content,
    render_search_text,
)
from ontology.model import MISSING_NAME, ModelIndex
from ontology.schema import SEARCH_TEXT_MAX_LENGTH
from ontology.elements import utf8_size


def _index() -> ModelIndex:
    """构造带实体、属性、规则、动作、函数的最小模型索引。

    Returns:
        模型索引（引用码可解析为名称）。
    """
    data = {
        "entities": [
            {
                "refCode": "OBJ_A",  # 订单实体
                "name": "订单",
                "attrs": [{"refCode": "PROP_AMT", "name": "金额"}],  # 金额属性
            }
        ],
        "relations": [],
        "rules": [{"refCode": "RULE_A", "name": "计算规则"}],
        "actions": [{"refCode": "ACT_A", "name": "通知动作"}],
        "functions": [{"refCode": "FUNC_A", "name": "审计函数"}],
        "workspaceRevision": 1,
    }
    return ModelIndex(data, "m")


# ===========一、通用原语==========
def test_type_labels_cover_seven_types() -> None:
    """TYPE_LABELS 保留七类元素类型的中文名。

    Returns:
        None；类型名缺失即失败。
    """
    assert TYPE_LABELS["rule"] == "规则"
    assert TYPE_LABELS["action"] == "动作"
    assert TYPE_LABELS["function"] == "函数"
    assert len(TYPE_LABELS) == 7
    assert "refCode" in KEY_LABELS


def test_is_skipped_key_rules() -> None:
    """position 与 *EditorMode 结尾的键不输出，其余键输出。

    Returns:
        None；跳过口径不符即失败。
    """
    assert is_skipped_key("position") is True
    assert is_skipped_key("rightExpressionEditorMode") is True
    assert is_skipped_key("editorMode") is False  # 仅跳过以 EditorMode 结尾的键
    assert is_skipped_key("name") is False
    assert is_skipped_key("steps") is False


def test_name_text_and_ref_or_missing() -> None:
    """名称与引用缺失时用占位符，有效值原样返回。

    Returns:
        None；占位符或原样返回不符即失败。
    """
    assert name_text({"name": "规则A"}) == "规则A"
    assert name_text({}) == MISSING_NAME
    assert name_text({"name": "  "}) == MISSING_NAME
    assert ref_or_missing("RULE_A") == "RULE_A"
    assert ref_or_missing(None) == MISSING_NAME
    assert ref_or_missing("  ") == MISSING_NAME


# ===========二、可读全文 render_content==========
def test_render_content_format_order_and_fidelity() -> None:
    """全文首行、键顺序、空值跳过、嵌套缩进、引用解析、未知键保真与跳过规则。

    Returns:
        None；任一行与钉死格式不符即失败。
    """
    model = _index()
    definition = {
        "refCode": "RULE_B",
        "name": "金额规则",
        "id": "internal-id",              # 顶层 id 不输出
        "position": {"x": 1},             # 画布坐标不输出
        "enabled": False,
        "description": "",                # 空串不输出
        "emptyList": [],
        "emptyDict": {},
        "level": 3,
        "target": "ACT_A",                # 元素引用码解析为名称（ref）
        "property": "PROP_AMT",           # 属性引用码解析为 实体.属性（ref）
        "note": "普通文本",
        "rightEditorMode": "advanced",    # *EditorMode 不输出
        "steps": [
            {
                "orderIndex": 1,
                "stepType": "function",
                "name": "调用函数",
                "functionRefCode": "FUNC_A",
                "id": "node-1",           # 嵌套 id 照常输出
            },
            "尾部说明",
        ],
        "mapping": {"channel": "email", "nested": {"flag": True}},
        "customField": {"任意": "值"},    # 未知键以原键名保真
    }
    expected = "\n".join([
        "# 规则：金额规则",
        "- 启用：否",
        "- level：3",
        "- 目标：通知动作（ACT_A）",
        "- property：订单.金额（PROP_AMT）",
        "- note：普通文本",
        "- 步骤：",
        "  - 排序：1",
        "  - stepType：function",
        "  - 名称：调用函数",
        "  - 函数：审计函数（FUNC_A）",
        "  - id：node-1",
        "  - 尾部说明",
        "- mapping：",
        "  - 渠道：email",
        "  - nested：",
        "    - flag：是",
        "- customField：",
        "  - 任意：值",
    ])
    assert render_content(definition, "rule", model) == expected


def test_render_content_unknown_type_raises() -> None:
    """未知元素类型抛 ValueError（点名类型）。

    Returns:
        None；未抛错或消息缺类型即失败。
    """
    with pytest.raises(ValueError, match="widget"):
        render_content({"name": "x"}, "widget", _index())


# ===========三、编码文本 render_search_text==========
def test_render_search_text_header_dedupe_and_ref_resolution() -> None:
    """检索文本首行、字符串叶子收集、去重保序与引用码替换为名称。

    Returns:
        None；首行或叶子文本不符即失败。
    """
    model = _index()
    definition = {
        "refCode": "RULE_A",
        "name": "计算规则",
        "id": "skip-id",                  # 顶层 id 不收集
        "position": {"x": 1},             # position 不收集
        "rightEditorMode": "advanced",    # *EditorMode 不收集
        "tags": ["库存", "计算", "库存"],  # 重复值去重保序
        "description": "按库存计算",
        "outputPropertyRefCode": "PROP_AMT",
        "outputEntityRefCode": "OBJ_A",
        "ruleConfig": {
            "expression": "数量 * 单价",
            "then": {"actions": [{"actionRefCode": "ACT_A"}]},
        },
    }
    expected = (
        "规则：计算规则（RULE_A）\n"
        "计算规则 库存 计算 按库存计算 金额 订单 数量 * 单价 通知动作"
    )
    assert render_search_text(definition, "rule", model) == expected


def test_render_search_text_clips_by_utf8_bytes() -> None:
    """超长检索文本按 UTF-8 字节截断到上限，且不切出半个字符。

    Returns:
        None；超限、前缀缺失或截断出残缺字符即失败。
    """
    definition = {
        "refCode": "FUNC_LONG",
        "name": "长函数",
        "description": "中" * 20000,  # 描述 6 万字节，远超检索文本上限
    }
    text = render_search_text(definition, "function", _index())
    assert utf8_size(text) <= SEARCH_TEXT_MAX_LENGTH
    assert text.startswith("函数：长函数（FUNC_LONG）\n")
    assert text.endswith("中")  # 完整中文字符收尾，无残缺编码


def test_render_search_text_unknown_type_raises() -> None:
    """未知元素类型抛 ValueError（点名类型）。

    Returns:
        None；未抛错或消息缺类型即失败。
    """
    with pytest.raises(ValueError, match="widget"):
        render_search_text({"name": "x"}, "widget", _index())
