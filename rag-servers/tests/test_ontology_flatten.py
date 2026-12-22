"""验证编码文本渲染：模板字段遍历（中文标签、数字布尔、引用解析）与旧版叶子对照。

主要 Input：构造的最小工作区模型索引与元素定义 dict（覆盖嵌套 dict /
list、未知键、引用码、界面状态字段、空值与超长文本）。
主要 Output：render_search_text / render_search_text_leaves / is_skipped_key /
name_text / ref_or_missing 各项契约断言的通过报告。
"""

import pytest

from ingestion.ontology.flatten import (
    TYPE_LABELS,
    is_skipped_key,
    name_text,
    ref_or_missing,
    render_search_text,
    render_search_text_leaves,
)
from ingestion.ontology.model import MISSING_NAME, ModelIndex
from vector_store.schemas import SEARCH_TEXT_MAX_LENGTH
from ingestion.ontology.elements import utf8_size


def _index() -> ModelIndex:
    """构造带实体、属性、规则、动作、函数的最小模型索引。

    Returns:
        模型索引（引用码可解析为展示文本）。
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


# ===========二、模板渲染 render_search_text==========
def test_render_search_text_template_fields_and_ref_resolution() -> None:
    """模板渲染：首行标识 + 字段中文标签、嵌套缩进、引用解析保留 refCode、跳过口径。

    Returns:
        None；任一行文本或顺序不符即失败。
    """
    model = _index()
    definition = {
        "refCode": "RULE_A",
        "name": "计算规则",
        "id": "skip-id",                  # 顶层 id 不输出（首行已标识）
        "enabled": True,                  # 布尔渲染为「是」
        "position": {"x": 1},             # position 不输出
        "rightEditorMode": "advanced",    # *EditorMode 不输出
        "tags": ["库存", "计算"],          # 列表标量项
        "description": "按库存计算",
        "outputPropertyRefCode": "PROP_AMT",
        "outputEntityRefCode": "OBJ_A",
        "ruleConfig": {
            "expression": "数量 * 单价",
            "then": {"actions": [{"actionRefCode": "ACT_A", "position": {"x": 2}}]},
        },
    }
    expected = (
        "规则：计算规则（RULE_A）\n"
        "- 启用：是\n"
        "- tags：\n"
        "  - 库存\n"
        "  - 计算\n"
        "- 描述：按库存计算\n"
        "- 输出属性：订单.金额（PROP_AMT）\n"
        "- 输出实体：订单（OBJ_A）\n"
        "- 规则配置：\n"
        "  - 公式：数量 * 单价\n"
        "  - 执行结果：\n"
        "    - 动作：\n"
        "      - 动作引用：通知动作（ACT_A）"
    )
    assert render_search_text(definition, "rule", model) == expected


def test_render_search_text_includes_numbers_booleans_and_unknown_keys() -> None:
    """数字、布尔、未知键与嵌套列表进入文本；空值、空容器与界面状态键跳过。

    Returns:
        None；非字符串值缺失、未知键丢失或空值未跳过即失败。
    """
    model = _index()
    definition = {
        "refCode": "ACT_A",
        "name": "通知动作",
        "enabled": True,
        "orderIndex": 2,                  # 数字进入文本
        "description": "   ",             # 空白串不输出
        "emptyList": [],
        "emptyDict": {},
        "nothing": None,
        "noteEditorMode": "advanced",     # *EditorMode 不输出
        "steps": [
            {"name": "第一步", "stepType": "function", "functionRefCode": "FUNC_A"},
            ["内层列表", {"actionRefCode": "ACT_A"}],
        ],
        "meta": {"owner": "PROP_AMT", "empty": "", "flag": False, "nested": {"x": 0}},
    }
    expected = (
        "动作：通知动作（ACT_A）\n"
        "- 启用：是\n"
        "- 排序：2\n"
        "- 步骤：\n"
        "  - 名称：第一步\n"
        "  - 步骤类型：function\n"
        "  - 函数：审计函数（FUNC_A）\n"
        "  - 内层列表\n"
        "  - 动作引用：通知动作（ACT_A）\n"
        "- meta：\n"
        "  - owner：订单.金额（PROP_AMT）\n"
        "  - flag：否\n"
        "  - nested：\n"
        "    - x：0"
    )
    assert render_search_text(definition, "action", model) == expected


def test_render_search_text_without_fields_returns_header_only() -> None:
    """无可输出字段时只返回首行；名称与引用码缺失用占位符。

    Returns:
        None；首行或占位符不符即失败。
    """
    text = render_search_text(
        {"refCode": "RULE_X", "name": "空规则", "id": "x", "position": {}, "tags": []},
        "rule",
        _index(),
    )
    assert text == "规则：空规则（RULE_X）"
    text = render_search_text({"enabled": False}, "rule", _index())
    assert text == f"规则：{MISSING_NAME}（{MISSING_NAME}）\n- 启用：否"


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
    assert text.startswith("函数：长函数（FUNC_LONG）\n- 描述：中")
    assert text.endswith("中")  # 完整中文字符收尾，无残缺编码


def test_render_search_text_unknown_type_raises() -> None:
    """未知元素类型抛 ValueError（点名类型）。

    Returns:
        None；未抛错或消息缺类型即失败。
    """
    with pytest.raises(ValueError, match="widget"):
        render_search_text({"name": "x"}, "widget", _index())


# ===========三、旧版字符串叶子渲染（A/B 对照基线）==========
def test_render_search_text_leaves_header_dedupe_and_name_resolution() -> None:
    """旧版叶子渲染：首行、字符串叶子收集、去重保序与引用码替换为名称。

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
    assert render_search_text_leaves(definition, "rule", model) == expected


def test_render_search_text_leaves_ignores_non_strings_and_blank() -> None:
    """旧版叶子渲染：嵌套字符串叶子全部收集，空白串、非字符串与跳过键不收。

    Returns:
        None；收集顺序、引用名解析或跳过口径不符即失败。
    """
    model = _index()
    definition = {
        "refCode": "ACT_A",
        "name": "通知动作",
        "enabled": True,                  # 非字符串不收集
        "orderIndex": 2,                  # 非字符串不收集
        "description": "   ",             # 空白串不收集
        "position": "x",                  # position 键不收集
        "noteEditorMode": "advanced",     # *EditorMode 键不收集
        "steps": [
            {"name": "第一步", "functionRefCode": "FUNC_A", "nested": {"memo": "说明"}},
            ["内层列表", {"actionRefCode": "ACT_A"}],
        ],
        "meta": {"owner": "PROP_AMT", "empty": "", "flag": False},
    }
    expected = (
        "动作：通知动作（ACT_A）\n"
        "通知动作 第一步 审计函数 说明 内层列表 金额"
    )
    assert render_search_text_leaves(definition, "action", model) == expected
