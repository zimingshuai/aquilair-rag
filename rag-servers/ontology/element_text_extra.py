"""本体元素渲染扩展原语：嵌套节点与表达式语法树的未知键保真。

主要 Input：嵌套节点 dict（动作步骤、操作数、表达式语法树 AST 及其
relationPath 关系路径段）与对应的已知键集合。
主要 Output：未知非空键的递归收集条目列表与统一形态的保真行文本
（操作数附加字段 / 表达式附加字段），供动作、规则与决策表渲染模块调用。

规则约定：
- 节点自身未知非空键按 ``{"path": ..., "rest": {...}}`` 形态收集，路径可
  定位到根节点、子节点、列表项与 relationPath 关系路径段；
- ``position`` 与以 ``EditorMode`` 结尾的界面状态键照旧排除；
- ``relationPath`` 子值（列表）的每一段按关系路径段已知键收集，其余 dict
  子值按当前节点已知键递归，list 子值逐项递归（标量自动跳过）。
"""

from ontology.element_text import _OPERAND_KNOWN_KEYS, is_blank, is_skipped_key
from ontology.render import json_compact

# ===========一、已知键常量==========
# _AST_NODE_KNOWN_KEYS：表达式语法树（ExpressionAst）节点的已知键全集；
# 不在该集合内的非空键（含嵌套子节点上的）由本模块保真输出。
_AST_NODE_KNOWN_KEYS = (
    "type",
    "objectRefCode",
    "propertyRefCode",
    "relationPath",
    "valueType",
    "value",
    "operator",
    "left",
    "right",
    "function",
    "arguments",
    "variableCode",
    "operand",
    "target",
    "nodeId",
    "inputColumnId",
)

# _RELATION_PATH_KNOWN_KEYS：关系路径段（relationPath[i]）的已知键；
# 段上出现的其余非空键由本模块保真输出。
_RELATION_PATH_KNOWN_KEYS = (
    "relationRefCode",
    "sourceEntityRefCode",
    "targetEntityRefCode",
)

# _TARGET_KNOWN_KEYS：决策目标（AST 节点 target 对象）的已知键；
# 与 ontology.render 渲染决策目标时使用的字段一致，其余未知键保真输出。
_TARGET_KNOWN_KEYS = ("nodeId", "ruleRefCode", "outputColumnId")


# ===========二、未知键收集与保真行原语==========
def collect_node_unknown_keys(node: object, node_keys: tuple[str, ...], path: str = "root") -> list[dict]:
    """递归收集节点及其子节点里未知的非空键，返回带节点路径的条目列表。

    Args:
        node: 待收集的节点（dict 节点 / list 容器 / 标量）。
        node_keys: 节点已知键元组（*EditorMode 与 position 自动排除）。
        path: 当前节点路径标记（递归内部使用，调用方传默认值）。
    Returns:
        条目列表，每条形如 ``{"path": "root.left", "rest": {"标签": "高危"}}``；
        节点自身有未知非空键才产生条目，relationPath 段路径形如
        ``root.relationPath[0]``。
    """
    entries: list[dict] = []
    if isinstance(node, dict):
        rest = {
            key: value
            for key, value in node.items()
            if key not in node_keys and not is_skipped_key(key) and not is_blank(value)
        }
        if rest:
            entries.append({"path": path, "rest": rest})
        for key, value in node.items():
            if is_skipped_key(key):
                continue  # position 与 *EditorMode 是界面状态，不递归其子值
            child_path = f"{path}.{key}"
            # relationPath：关系路径段列表，每段用关系路径段已知键递归
            if key == "relationPath" and isinstance(value, list):
                for index, segment in enumerate(value):
                    entries.extend(
                        collect_node_unknown_keys(segment, _RELATION_PATH_KNOWN_KEYS, f"{child_path}[{index}]")
                    )
            elif key == "target" and isinstance(value, dict):
                entries.extend(collect_node_unknown_keys(value, _TARGET_KNOWN_KEYS, child_path))
            elif isinstance(value, dict):
                entries.extend(collect_node_unknown_keys(value, node_keys, child_path))
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    entries.extend(collect_node_unknown_keys(item, node_keys, f"{child_path}[{index}]"))
    elif isinstance(node, list):
        for index, item in enumerate(node):
            entries.extend(collect_node_unknown_keys(item, node_keys, f"{path}[{index}]"))
    return entries


def node_extra_line(
    node: object,
    node_keys: tuple[str, ...],
    label: str,
    prefix: str = "",
    subject: str = "",
) -> str:
    """渲染节点未知键的单行保真文本；节点不是 dict 或无未知键时为空串。

    Args:
        node: 待检查的节点。
        node_keys: 节点已知键元组。
        label: 保真行的中文字段名。
        prefix: 行首缩进。
        subject: 定位主题（如参数名 / 列名）；空串时省略括号段。
    Returns:
        保真行 ``<prefix>- <label>（<subject>）：<紧凑 JSON>``；
        无未知键或节点不是 dict 时为空串。
    """
    if not isinstance(node, dict):
        return ""
    entries = collect_node_unknown_keys(node, node_keys)
    if not entries:
        return ""
    head = f"{label}（{subject}）" if subject else label
    return f"{prefix}- {head}：{json_compact(entries)}"


def operand_extra_lines(
    operand: object, prefix: str = "", subject: str = "", label: str = "操作数附加字段"
) -> list[str]:
    """渲染操作数节点（含 relationPath 段）未知键的保真行列表。

    Args:
        operand: 操作数节点；非 dict 时返回空列表。
        prefix: 行首缩进。
        subject: 定位主题（如参数名 / 入参名）；空串时省略括号段。
        label: 保真行的中文字段名。
    Returns:
        0 或 1 行的保真行列表。
    """
    line = node_extra_line(operand, _OPERAND_KNOWN_KEYS, label, prefix, subject)
    return [line] if line else []


def ast_extra_line(ast_node: object, prefix: str = "", label: str = "表达式附加字段") -> str:
    """渲染表达式语法树整棵子树未知键的保真行（无未知键时为空串）。

    Args:
        ast_node: 表达式语法树节点；非 dict 时返回空串。
        prefix: 行首缩进。
        label: 保真行的中文字段名。
    Returns:
        保真行文本；无未知键时为空串。
    """
    return node_extra_line(ast_node, _AST_NODE_KNOWN_KEYS, label, prefix)


# ===========三、模块调试入口==========
if __name__ == "__main__":
    # demo_ast：带未知键的二元表达式语法树（左子树与关系路径段各带未知键）。
    demo_ast = {
        "operator": "gt",
        "left": {
            "objectRefCode": "OBJ_DEMO",
            "propertyRefCode": "PROP_DEMO",
            "relationPath": [{"relationRefCode": "REL_DEMO", "note": "路径备注"}],
            "tag": "左子树备注",
        },
        "right": {"value": 1},
    }
    print(ast_extra_line(demo_ast))
    # demo_operand：带未知键的操作数节点（含关系路径段未知键）。
    demo_operand = {"value": 3, "source": "manual", "relationPath": [{"relationRefCode": "REL_DEMO", "extra": 1}]}
    print(*operand_extra_lines(demo_operand, "  ", subject="$qty"), sep="\n")
