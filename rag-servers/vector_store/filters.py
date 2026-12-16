"""元数据过滤条件翻译：Dify metadata_condition → Milvus 表达式。

主要 Input：Dify 协议的结构化过滤条件（或内部平坦字典形态）、知识库 ID
与待序列化的字符串列表。
主要 Output：拼好 ``knowledge_id`` 隔离子句的 Milvus 标量过滤表达式与
Milvus 表达式使用的 JSON 数组字符串。

职责来源（设计文档 §3.2 与 volcengine-mcp-server 调研 §6.2）：过滤契约
原本散在编排层，现收敛为独立模块，供检索编排层与后续管理/MCP 门面复用。
支持两种输入形态：

1. Dify 结构化（协议本位）：
   ``{"logical_operator": "and", "conditions": [{"name", "comparison_operator", "value"}]}``
2. 平坦字典（内部兼容，历史调用方/RAGAS 评估直接传参）：``{字段: 值}``，
   逐项按相等比较展开。

否定路径（``!=`` / ``not in``）是一等公民：调研明确指出 Dify 协议隐含、
火山显式支持的 must_not 语义必须有测试覆盖。

语义约定：白名单外字段告警跳过（保持编排层既有行为）；白名单内字段的
值都是 VARCHAR，因此一切标量值都字符串化后比较——``>`` 等序数比较符
对字符串按字典序生效；不支持的操作符或非法取值形状抛 ``ValueError``
而不是静默丢弃：丢掉一个无法表达的条件会让返回范围比请求方预期更宽。
"""

import json
import logging

# ===========一、模块常量==========
# FILTERABLE_FIELDS：metadata_condition 允许过滤的标量字段白名单
# （knowledge_id 由 build_expr 单独处理，不在条件里重复出现）。
FILTERABLE_FIELDS = ("doc_id", "object_key", "source", "title")
# COMPARISON_OPERATORS：结构化条件支持的比较符全集（全部小写；调用方
# 负责先归一化）。仅保留与 Milvus VARCHAR 字段语义完全可靠的操作：
# 相等 / 不等 / 字典序比较 / 集合成员与否定成员。
COMPARISON_OPERATORS = ("=", "!=", ">", ">=", "<", "<=", "in", "not in")
# VALID_LOGICAL_OPERATORS：结构化条件的逻辑连接词合法取值。
VALID_LOGICAL_OPERATORS = ("and", "or")

# 本模块独立 logger：不依赖 base.create_logger 的全局配置，
# 方便单测与轻量导入方使用。
_logger = logging.getLogger("rag-servers.filters")


# ===========二、转义工具==========
def escape_expr(value) -> str:
    """转义将嵌入 Milvus 表达式字符串值的反斜杠与双引号。

    Args:
        value: 待嵌入表达式的任意标量值。
    Returns:
        字符串化并完成转义后的文本。
    """
    return str(value).replace("\\", "\\\\").replace('"', '\\"')


def json_list(items: list[str]) -> str:
    """将字符串列表序列化为 Milvus 表达式使用的 JSON 数组。

    Args:
        items: 待序列化的字符串列表。
    Returns:
        正确转义后的 JSON 数组字符串。
    """
    return json.dumps(items, ensure_ascii=False)


def _quote_literal(value) -> str:
    """把单个标量值渲染为带双引号的 Milvus 字面量。

    Args:
        value: 待渲染的标量值。
    Returns:
        形如 ``"value"`` 的字面量文本（已完成转义）。
    """
    return f'"{escape_expr(value)}"'


# ===========三、条件片段生成==========
def _fragment_for(field: str, operator: str, value) -> str:
    """把单个「字段 + 操作符 + 值」渲染为 Milvus 表达式片段。

    Args:
        field: 白名单内的标量字段名。
        operator: 已归一化的小写操作符。
        value: 比较目标值；集合类操作符要求列表，其余要求标量。
    Returns:
        形如 ``field == "x"`` 或 ``field in ["a", "b"]`` 的片段。
    Raises:
        ValueError: 操作符与值的形状不匹配时抛出。
    """
    if operator in ("in", "not in"):
        if not isinstance(value, (list, tuple)):
            raise ValueError(
                f"操作符 {operator!r} 要求列表取值，收到 {type(value).__name__}"
            )
        literals = ", ".join(_quote_literal(item) for item in value)
        joiner = "" if operator == "in" else " not"
        return f"{field}{joiner} in [{literals}]"

    if isinstance(value, (list, tuple, dict)):
        raise ValueError(f"操作符 {operator!r} 不接受容器取值: {value!r}")
    quoted = _quote_literal(value)
    symbol = {"=": "==", "!=": "!=", ">": ">", ">=": ">=", "<": "<", "<=": "<="}[
        operator
    ]
    return f"{field} {symbol} {quoted}"


def _structured_fragments(metadata_condition: dict) -> list[str]:
    """展开 Dify 结构化条件为表达式片段列表。

    Args:
        metadata_condition: 含 ``conditions`` 数组的结构化条件字典。
    Returns:
        各条件对应的表达式片段；非白名字段告警跳过。
    Raises:
        ValueError: conditions 结构损坏、逻辑词或比较符不支持时抛出。
    """
    logical = str(metadata_condition.get("logical_operator", "and")).strip().lower()
    if logical not in VALID_LOGICAL_OPERATORS:
        raise ValueError(
            f"logical_operator={logical!r} 非法，可选：{VALID_LOGICAL_OPERATORS}"
        )
    conditions = metadata_condition.get("conditions") or []
    if not isinstance(conditions, list):
        raise ValueError("metadata_condition.conditions 必须是数组")

    fragments = []
    for index, item in enumerate(conditions):
        if not isinstance(item, dict):
            raise ValueError(f"conditions[{index}] 必须是对象")
        name = str(item.get("name", "")).strip()
        if not name:
            raise ValueError(f"conditions[{index}] 缺少 name")
        raw_operator = item.get("comparison_operator")
        # operator：统一小写比较后再校验（大小写差异不应导致整组被拒）。
        operator = (
            str(raw_operator).strip().lower() if raw_operator is not None else None
        )
        if operator not in COMPARISON_OPERATORS:
            raise ValueError(
                f"comparison_operator={raw_operator!r} 不支持，可用：{COMPARISON_OPERATORS}"
            )
        if name not in FILTERABLE_FIELDS:
            _logger.warning("====忽略不允许过滤的字段==: %s", name)
            continue
        fragments.append(_fragment_for(name, operator, item.get("value")))
    return fragments


def _flat_fragments(metadata_condition: dict) -> list[str]:
    """把平坦字典条件展开为相等比较片段列表。

    Args:
        metadata_condition: ``{字段: 值}`` 形态的过滤字典。
    Returns:
        形如 ``field == "value"`` 的片段；非白名字段告警跳过。
    """
    fragments = []
    for field, value in metadata_condition.items():
        if field not in FILTERABLE_FIELDS:
            _logger.warning("====忽略不允许过滤的字段==: %s", field)
            continue
        fragments.append(_fragment_for(field, "=", value))
    return fragments


def condition_fragments(metadata_condition: dict | None) -> list[str]:
    """识别条件形态并把整体拆成表达式片段。

    Args:
        metadata_condition: 结构化或平坦形态的条件字典；空值视为无过滤。
    Returns:
        表达式片段列表（可能为空）。
    Raises:
        ValueError: 结构化条件携带非法参数时抛出。
    """
    if not metadata_condition:
        return []
    if "conditions" in metadata_condition or "logical_operator" in metadata_condition:
        return _structured_fragments(metadata_condition)
    return _flat_fragments(metadata_condition)


# ===========四、表达式组装==========
def logical_operator_of(metadata_condition: dict | None) -> str:
    """读取条件组的逻辑连接词，缺省 ``and``。

    Args:
        metadata_condition: 条件字典；可为空。
    Returns:
        小写的 ``and`` 或 ``or``。
    """
    if not metadata_condition:
        return "and"
    return str(metadata_condition.get("logical_operator", "and")).strip().lower()


def build_expr(knowledge_id: str, metadata_condition: dict | None = None) -> str:
    """构造知识库隔离 + 元数据过滤的完整 Milvus 表达式。

    过滤组无论逻辑词为何一律加括号，防止 ``or`` 子句越过
    ``knowledge_id`` 隔离子句改变整体结合性。

    Args:
        knowledge_id: 知识库标识（强制隔离条件，值完成转义）。
        metadata_condition: 可选过滤条件（结构化或平坦形态）。
    Returns:
        以 ``and`` 连接知识库子句与括号包裹过滤组的表达式。
    Raises:
        ValueError: 过滤条件非法时透传各解析函数异常。
    """
    clauses = [f'knowledge_id == "{escape_expr(knowledge_id)}"']
    fragments = condition_fragments(metadata_condition)
    if fragments:
        joined = f" {logical_operator_of(metadata_condition)} ".join(fragments)
        clauses.append(joined if len(fragments) == 1 else f"({joined})")
    return " and ".join(clauses)


if __name__ == "__main__":
    # 调试入口：打印几条典型条件的翻译结果。
    print(build_expr("kb-supplychain-001"))
    print(build_expr("kb-supplychain-001", {"source": "procurement"}))
    print(
        build_expr(
            "kb-supplychain-001",
            {
                "logical_operator": "or",
                "conditions": [
                    {"name": "doc_id", "comparison_operator": "=", "value": "01J8"},
                    {
                        "name": "title",
                        "comparison_operator": "not in",
                        "value": ["临时附件"],
                    },
                ],
            },
        )
    )
