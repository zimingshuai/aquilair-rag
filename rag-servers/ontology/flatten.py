"""本体元素通用 JSON 扁平化渲染：把元素定义 dict 递归渲染为可读全文与编码文本。

主要 Input：元素定义 dict（工作区模型中的 rule / action / function 等元素）、
元素类型字符串与 :class:`ontology.model.ModelIndex`（引用码 -> 展示名索引）。
主要 Output：``render_content`` 产出的可读全文（首行类型与名称，之后按定义
键顺序输出全部字段，未知键原样保真）与 ``render_search_text`` 产出的编码
文本（首行类型/名称/引用码，之后收集全部字符串叶子并解析引用名、去重保序、
按 UTF-8 字节截断）。

渲染约定：
- 字段行 ``- <中文标签>：<值>``，嵌套 dict / list 缩进两个空格递归渲染；
- 值为 None / 空串 / 空 list / 空 dict 的字段不输出；``position`` 与键名以
  ``EditorMode`` 结尾的界面状态字段不输出；元素顶层 ``id`` 不输出（嵌套结构
  里的 ``id`` 是业务标识，照常输出）；
- 字符串命中模型内已知元素或属性的 refCode 时解析为展示名，未在
  ``KEY_LABELS`` 表中的键一律用原键名作标签，任何字段都不丢。
"""

import json

from ontology.model import MISSING_NAME, REF_KEY, ModelIndex

# ===========一、公共常量==========
# TYPE_LABELS：元素类型 -> 中文类型名（全文首行与检索文本首行共用）。
TYPE_LABELS = {
    "entity": "实体",
    "property": "属性",
    "relation": "关系",
    "rule": "规则",
    "action": "动作",
    "algorithm": "算法",
    "function": "函数",
}
# KEY_LABELS：英文键 -> 中文字段标签（提取自原专用渲染层全部已知键；
# 多义键取通用标签，未收录的键由渲染器退回原键名作标签以保真）。
KEY_LABELS = {
    "refCode": "引用码",
    "code": "编码",
    "name": "名称",
    "enabled": "启用",
    "description": "描述",
    "warning": "告警提示",
    "markingCodes": "标记码",
    "inheritedMarkingCodes": "继承标记码",
    "type": "类型",
    "required": "必填",
    "input": "输入",
    "inputs": "输入参数",
    "outputs": "输出",
    "valueType": "值类型",
    "dataType": "数据类型",
    "enumOptions": "枚举选项",
    "enumValues": "枚举值",
    "defaultValue": "默认值",
    "orderIndex": "排序",
    "version": "版本",
    "status": "状态",
    "content": "内容",
    "value": "值",
    "unit": "单位",
    "source": "来源",
    "target": "目标",
    "relations": "关系",
    "relation": "关联关系",
    "conditions": "条件",
    "expression": "公式",
    "expressionAst": "引用明细",
    "branches": "分支",
    "decision": "决策表",
    "then": "执行结果",
    "actions": "动作",
    "actionRefCode": "动作引用",
    "parameterMappings": "参数映射",
    "paramName": "参数名",
    "timeout": "超时",
    "outputPropertyRefCode": "输出属性",
    "outputPropertyName": "输出属性名",
    "outputEntityRefCode": "输出实体",
    "ruleType": "规则类型",
    "mode": "模式",
    "failureMessage": "失败消息",
    "initializationStrategy": "初始化策略",
    "severity": "严重级别",
    "executionCycle": "执行周期",
    "schedule": "调度",
    "cooldown": "冷却",
    "ruleConfig": "规则配置",
    "executionMode": "执行模式",
    "dataExplorable": "是否可数据探索",
    "parameters": "参数",
    "validationRuleRefCodes": "准入规则",
    "validationRules": "准入规则",
    "steps": "步骤",
    "warningStatus": "告警状态",
    "channel": "渠道",
    "recipients": "收件人",
    "targetEntityRefCode": "目标实体",
    "operation": "操作",
    "fieldAssignments": "赋值",
    "propertyRefCode": "属性引用",
    "functionRefCode": "函数",
    "functionVersion": "函数版本",
    "inputMappings": "入参",
    "inputName": "入参名",
    "algorithmRefCode": "算法",
    "packageRef": "部署包",
    "entryModule": "入口模块",
    "entryFunc": "入口函数",
    "ossBucket": "对象存储桶",
    "ossObjectKey": "对象键",
    "category": "分类",
    "webhookEndpoint": "webhook 端点",
    "connectivityStatus": "连通状态",
    "dependencies": "依赖",
    "upstream": "上游",
    "downstream": "下游",
    "relatedActions": "相关动作",
    "tableName": "表名",
    "icon": "图标",
    "attrs": "属性",
    "dataPermission": "数据权限",
    "isKey": "主键",
    "isDerived": "派生",
    "sourceRuleCode": "来源规则",
    "columnName": "列名",
    "titleKey": "标题键",
    "searchable": "可搜索",
    "valueTypeId": "值类型 id",
    "cardinality": "基数",
    "sourcePropertyRefCode": "源关联属性",
    "targetPropertyRefCode": "目标关联属性",
    "objectRefCode": "决策对象",
    "nodes": "节点",
    "rows": "数据行",
    "logic": "逻辑",
    "items": "项",
    "operator": "算子",
    "left": "左操作数",
    "right": "右操作数",
}


# ===========二、通用原语==========
def is_skipped_key(key: str) -> bool:
    """判断键是否为不输出字段：``position`` 或以 ``EditorMode`` 结尾。

    Args:
        key: 定义 dict 的键名。
    Returns:
        该键属于界面状态字段时 True（不输出）。
    """
    return key == "position" or key.endswith("EditorMode")


def name_text(item: dict) -> str:
    """取元素展示名称；name 缺失或去空白后为空时用占位符（与索引口径一致）。

    Args:
        item: 元素定义 dict（或含 name 的嵌套 dict）。
    Returns:
        展示名称文本；缺失时为 ``MISSING_NAME``。
    """
    name = item.get("name")
    return name if isinstance(name, str) and name.strip() else MISSING_NAME


def ref_or_missing(ref: object) -> str:
    """引用值文本：无效引用（缺失 / 非字符串 / 空白）显示占位符。

    Args:
        ref: 原始引用值。
    Returns:
        有效引用原样返回；无效时返回 ``MISSING_NAME``。
    """
    return ref if isinstance(ref, str) and ref.strip() else MISSING_NAME


def _is_blank(value: object) -> bool:
    """判断值是否为空：None、空串（含纯空白）、空列表、空字典。"""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, dict)):
        return not value
    return False


def _json_compact(value: object) -> str:
    """把任意值渲染为紧凑 JSON 文本；不可序列化的对象用 str 兜底。"""
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(value)


def _resolve_ref_display(text: str, model: ModelIndex | None) -> str:
    """把字符串中命中的元素 / 属性引用码解析为展示文本，未命中原样返回。"""
    if model is None:
        return text
    if text in model.property_by_ref:
        return f"{model.property_display(text)}（{text}）"
    displayed = model.display(text)  # 元素引用：名称（refCode），未命中原样返回
    return displayed if displayed != text else text


def _resolve_ref_name(text: str, model: ModelIndex | None) -> str:
    """把字符串中命中的元素 / 属性引用码解析为名称，未命中原样返回。"""
    if model is None:
        return text
    if text in model.property_by_ref:
        # property_by_ref：属性 refCode -> (所属实体 dict, 属性 dict)
        return name_text(model.property_by_ref[text][1])
    for by_ref in (
        model.entity_by_ref,
        model.relation_by_ref,
        model.rule_by_ref,
        model.action_by_ref,
        model.algorithm_by_ref,
        model.function_by_ref,
    ):
        item = by_ref.get(text)
        if item is not None:
            return name_text(item)
    return text


def _scalar_text(value: object, model: ModelIndex | None) -> str:
    """按内容约定渲染单个标量值：布尔是/否、字符串解析引用、数值原样、其余 JSON。"""
    if isinstance(value, bool):  # bool 是 int 子类，须先于数值判断
        return "是" if value else "否"
    if isinstance(value, str):
        return _resolve_ref_display(value, model)
    if isinstance(value, (int, float)):
        return str(value)
    return _json_compact(value)


# ===========三、可读全文渲染==========
def _render_list_items(items: list, indent: str, model: ModelIndex | None) -> list[str]:
    """渲染列表项：每项以 ``- `` 开头，dict 项递归展开字段、标量项直接输出值。

    Args:
        items: 待渲染的列表。
        indent: 当前行首缩进（列表项的缩进层级）。
        model: 模型索引；None 时引用码原样输出。
    Returns:
        列表项渲染行列表。
    """
    lines: list[str] = []
    for item in items:
        if _is_blank(item):
            continue
        if isinstance(item, dict):
            # dict 项递归展开：每个字段行自身带 ``- `` 前缀并保持对齐
            lines.extend(_render_fields(item, indent, model, top_level=False))
        elif isinstance(item, list):
            lines.extend(_render_list_items(item, indent, model))
        else:
            lines.append(f"{indent}- {_scalar_text(item, model)}")
    return lines


def _render_fields(
    mapping: dict, indent: str, model: ModelIndex | None, top_level: bool
) -> list[str]:
    """按出现顺序递归渲染 dict 字段行（空值跳过，未知键用原键名作标签）。

    Args:
        mapping: 待渲染的 dict（顶层元素定义或嵌套结构）。
        indent: 行首缩进（顶层为空串，嵌套每层两个空格）。
        model: 模型索引；None 时引用码原样输出。
        top_level: 是否顶层元素定义（顶层额外跳过 id / refCode / name）。
    Returns:
        字段行列表（含嵌套结构的子行）。
    """
    lines: list[str] = []
    for key, value in mapping.items():
        if is_skipped_key(key):
            continue
        if top_level and key in ("id", REF_KEY, "name"):
            continue
        if _is_blank(value):
            continue
        # label：字段中文标签；未收录的键退回原键名保真
        label = KEY_LABELS.get(key, key)
        if isinstance(value, dict):
            lines.append(f"{indent}- {label}：")
            lines.extend(_render_fields(value, f"{indent}  ", model, top_level=False))
        elif isinstance(value, list):
            lines.append(f"{indent}- {label}：")
            lines.extend(_render_list_items(value, f"{indent}  ", model))
        else:
            lines.append(f"{indent}- {label}：{_scalar_text(value, model)}")
    return lines


def render_content(definition: dict, element_type: str, model: ModelIndex) -> str:
    """渲染元素定义的可读全文（通用 JSON 扁平化）。

    Args:
        definition: 元素定义 dict（平台原始定义）。
        element_type: 元素类型（``TYPE_LABELS`` 的键之一）。
        model: 工作区模型索引（用于解析引用码为展示名）。
    Returns:
        可读全文：首行 ``# <类型>：<名称>``，之后按定义键顺序输出字段行。
    Raises:
        ValueError: element_type 不在 ``TYPE_LABELS`` 内时抛出。
    """
    if element_type not in TYPE_LABELS:
        raise ValueError(f"未知的元素类型：{element_type}")
    # header：首行类型与名称（name 缺失时由 name_text 用占位符兜底）
    header = f"# {TYPE_LABELS[element_type]}：{name_text(definition)}"
    lines = [header, *_render_fields(definition, "", model, top_level=True)]
    return "\n".join(lines)


# ===========四、编码文本渲染==========
def _collect_string_leaves(node: object, model: ModelIndex | None, top_level: bool = False) -> list[str]:
    """递归收集 dict / list 中的非空字符串叶子（解析引用名，跳过界面状态字段）。

    Args:
        node: 待遍历的定义节点（dict / list / 标量）。
        model: 模型索引；None 时引用码原样输出。
        top_level: 是否顶层元素定义（顶层额外跳过 ``id``）。
    Returns:
        按出现顺序收集的字符串叶子列表（已做引用名解析，未去重）。
    """
    leaves: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if is_skipped_key(key) or (top_level and key == "id"):
                continue
            if isinstance(value, str):
                if value.strip():
                    leaves.append(_resolve_ref_name(value, model))
            elif isinstance(value, (dict, list)):
                leaves.extend(_collect_string_leaves(value, model, top_level=False))
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, str):
                if item.strip():
                    leaves.append(_resolve_ref_name(item, model))
            elif isinstance(item, (dict, list)):
                leaves.extend(_collect_string_leaves(item, model, top_level=False))
    return leaves


def render_search_text(definition: dict, element_type: str, model: ModelIndex) -> str:
    """渲染元素的编码文本（首行类型/名称/引用码 + 全部字符串叶子去重保序）。

    Args:
        definition: 元素定义 dict（平台原始定义）。
        element_type: 元素类型（``TYPE_LABELS`` 的键之一）。
        model: 工作区模型索引（用于解析引用码为名称）。
    Returns:
        编码文本：整体按 UTF-8 字节截断到 ``SEARCH_TEXT_MAX_LENGTH``。
    Raises:
        ValueError: element_type 不在 ``TYPE_LABELS`` 内时抛出。
    """
    if element_type not in TYPE_LABELS:
        raise ValueError(f"未知的元素类型：{element_type}")
    # 延迟导入：elements 模块在顶层导入本模块，函数内导入避免循环依赖
    from ontology.elements import clip_utf8
    from ontology.schema import SEARCH_TEXT_MAX_LENGTH

    # header：首行「类型：名称（refCode）」
    header = (
        f"{TYPE_LABELS[element_type]}：{name_text(definition)}"
        f"（{ref_or_missing(definition.get(REF_KEY))}）"
    )
    # unique_leaves：去重保序后的字符串叶子（dict.fromkeys 保持首次出现顺序）
    unique_leaves = list(dict.fromkeys(_collect_string_leaves(definition, model, top_level=True)))
    text = f"{header}\n{' '.join(unique_leaves)}" if unique_leaves else header
    return clip_utf8(text, SEARCH_TEXT_MAX_LENGTH)


# ===========五、模块调试入口==========
if __name__ == "__main__":
    # demo_model：最小示例模型（含实体属性、规则、动作、函数引用）。
    demo_model = {
        "entities": [
            {
                "refCode": "OBJ_ORDER",  # 订单实体引用标识
                "name": "订单",
                "attrs": [{"refCode": "PROP_AMOUNT", "name": "金额"}],  # 订单金额属性
            }
        ],
        "relations": [],
        "rules": [
            {
                "refCode": "RULE_AUDIT",  # 示例规则引用标识
                "name": "大额订单审计",
                "ruleConfig": {"expression": "金额 > 10000"},  # 规则表达式
            }
        ],
        "actions": [
            {"refCode": "ACT_NOTIFY", "name": "发送提醒", "steps": []},  # 通知动作
        ],
        "functions": [
            {"refCode": "FUNC_AUDIT", "name": "审计函数", "inputs": []},  # 审计函数
        ],
        "workspaceRevision": 1,
    }
    # demo_index：示例模型索引（用于解析引用码展示名）。
    demo_index = ModelIndex(demo_model, "demo-model")
    # demo_rule：示例规则定义（带界面坐标与嵌套未知字段，观察跳过与保真）。
    demo_rule = {
        "refCode": "RULE_AUDIT",
        "name": "大额订单审计",
        "position": {"x": 1, "y": 2},  # 画布坐标（不输出）
        "enabled": True,
        "description": "金额超过阈值时触发提醒",
        "outputPropertyRefCode": "PROP_AMOUNT",  # 属性引用（解析为实体.属性）
        "ruleConfig": {
            "expression": "金额 > 10000",
            "then": {"actions": [{"actionRefCode": "ACT_NOTIFY"}]},  # 动作引用
        },
        "customField": "未知字段原样保真",  # 未收录键以原键名输出
    }
    print("--- 可读全文 ---")
    print(render_content(demo_rule, "rule", demo_index))
    print("--- 编码文本 ---")
    print(render_search_text(demo_rule, "rule", demo_index))
