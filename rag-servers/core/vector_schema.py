"""定义 Milvus 集合共享常量、分块 Schema 字段描述与表达式工具。

主要 Input：字符串列表、文档和分块编号、分块文本。
主要 Output：Milvus 字段描述列表、表达式值、分块标识和文本哈希。

文档库存储层与本体元数据存储层均使用 MilvusClient 接口：稠密向量索引
固定 ``AUTOINDEX``（度量由 config.ini 指定）、稀疏向量索引固定
``SPARSE_INVERTED_INDEX`` + IP，无索引家族调参项，本模块不提供索引
构造与调参校验。
"""

import json

from base.hashing import chunk_text_hash
from pymilvus import DataType


# ===========一、集合常量==========
# DENSE_DIM：Milvus 稠密向量字段维度；须与 config.ini ``[embedding] dimensions``
# 一致（向量客户端构造时校验）。
DENSE_DIM = 1024
# SPARSE_METRIC_TYPE：稀疏向量度量固定 IP（Milvus 稀疏仅支持内积）。
SPARSE_METRIC_TYPE = "IP"

# HYBRID_OUTPUT_FIELDS：混合检索需要返回的业务字段。
HYBRID_OUTPUT_FIELDS = [
    "text",
    "parent_id",
    "parent_content",
    "knowledge_id",
    "doc_id",
    "object_key",
    "source",
    "title",
    "content_hash",
]


# ===========二、Schema 字段描述==========
def build_chunk_fields() -> list[tuple[str, DataType, dict]]:
    """给出 RAG 分块集合的字段描述（供 MilvusClient schema 构造）。

    返回 ``(字段名, 类型, add_field 附加参数)`` 三元组列表，由
    ``core/vector_store.py`` 经 ``client.create_schema()`` 与
    ``schema.add_field(...)`` 逐个构造，字段名/类型/长度保持契约不变。

    Returns:
        字段描述列表。``id`` 为主键；``dense_vector``（dim=``DENSE_DIM``）
        与 ``sparse_vector`` 为检索向量；``text`` 为子块文本，``parent_id``
        与 ``parent_content`` 为父块信息；``knowledge_id``、``doc_id``、
        ``object_key`` 为溯源标识；``content_hash`` 为文本哈希，
        ``source`` 为业务来源，``title`` 为文档标题，``timestamp`` 为生成
        时间戳。
    """
    return [
        ("id", DataType.VARCHAR, {"is_primary": True, "max_length": 64}),
        ("dense_vector", DataType.FLOAT_VECTOR, {"dim": DENSE_DIM}),
        ("sparse_vector", DataType.SPARSE_FLOAT_VECTOR, {}),
        ("text", DataType.VARCHAR, {"max_length": 8192}),
        ("parent_id", DataType.VARCHAR, {"max_length": 64}),
        ("parent_content", DataType.VARCHAR, {"max_length": 16384}),
        ("knowledge_id", DataType.VARCHAR, {"max_length": 128}),
        ("doc_id", DataType.VARCHAR, {"max_length": 64}),
        ("object_key", DataType.VARCHAR, {"max_length": 512}),
        ("content_hash", DataType.VARCHAR, {"max_length": 64}),
        ("source", DataType.VARCHAR, {"max_length": 128}),
        ("title", DataType.VARCHAR, {"max_length": 512}),
        ("timestamp", DataType.INT64, {}),
    ]


# ===========三、表达式与标识工具==========
def json_list(items: list[str]) -> str:
    """将字符串列表序列化为 Milvus 表达式使用的 JSON 数组。

    Args:
        items: 待序列化的字符串列表。
    Returns:
        正确转义后的 JSON 数组字符串。
    """
    return json.dumps(items, ensure_ascii=False)


def gen_chunk_id(doc_id: str, parent_idx: int, child_idx: int) -> str:
    """生成稳定子块标识。

    Args:
        doc_id: 稳定文档标识。
        parent_idx: 父块顺序编号。
        child_idx: 子块在父块内的顺序编号。
    Returns:
        与设计文档父子块规则一致的子块标识。
    """
    return f"doc_{doc_id}_parent_{parent_idx}_child_{child_idx}"


def chunk_content_hash(text: str) -> str:
    """计算分块文本哈希（委托 ``base.hashing`` 单一实现）。

    Args:
        text: 分块文本。
    Returns:
        UTF-8 文本的 SHA-1 十六进制摘要。
    """
    return chunk_text_hash(text)
