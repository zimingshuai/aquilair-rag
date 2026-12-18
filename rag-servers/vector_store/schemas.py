"""文档库与本体元数据 Milvus 集合的字段定义、命名单一来源与输出白名单。

主要 Input：文档和分块编号、分块文本、集合前缀与本体项目 ID。
主要 Output：两套 Milvus 字段描述列表、输出字段白名单、分块标识、
文本哈希与按项目独立的集合名（``project_collection_name``）。

本模块是文档集合（chunks，13 字段）与本体元素集合（elements，13 字段）
的集合结构与集合命名的单一事实源：字段描述、混合检索输出字段、
定义字段清单、字段长度常量与集合命名均定义于此，供存储层、账本、
元素生成与检索编排模块共用；元素类型全集 ``ELEMENT_TYPES`` 是平台
协议常量，定义在 ``ingestion/ontology/model.py``，本模块引入后一并对外
提供。集合按本体项目物理隔离：每个项目一个独立集合（同名/同引用码
的元素绝不互相混入检索结果），集合名 = 前缀 + 项目 ID 规范化。
"""

import re

from pymilvus import DataType

from base.hashing import chunk_text_hash
from ingestion.ontology.model import ELEMENT_TYPES as ELEMENT_TYPES
from vector_store.collection import DENSE_DIM, SCALAR_INDEX_TYPE as SCALAR_INDEX_TYPE


# ===========一、文档库集合常量与输出字段==========
# HYBRID_OUTPUT_FIELDS：文档库混合检索需要返回的业务字段。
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
# SCALAR_INDEX_FIELDS：文档库标量字段的倒排索引——knowledge_id 隔离过滤与
# doc_id 文档删除是高频过滤路径。
SCALAR_INDEX_FIELDS = ("knowledge_id", "doc_id")


# ===========二、文档库字段描述与标识工具==========
def build_chunk_fields() -> list[tuple[str, DataType, dict]]:
    """给出 RAG 分块集合的字段描述（供 MilvusClient schema 构造）。

    返回 ``(字段名, 类型, add_field 附加参数)`` 三元组列表，由
    ``vector_store/collections.py`` 经 ``client.create_schema()`` 与
    ``schema.add_field(...)`` 逐个构造，字段名/类型/长度保持契约不变。

    Returns:
        字段描述列表（13 个）。``id`` 为主键；``dense_vector``（dim=``DENSE_DIM``）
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


# ===========三、本体集合字段长度常量==========
# 注意：Milvus 的 VARCHAR 长度上限按 UTF-8 字节计（中文每字 3 字节），各常量均为字节口径。
# ID_MAX_LENGTH：主键 id 与父元素 parent_id 的 VARCHAR 长度上限（UTF-8 字节）。
# id 形如 "<项目ID>:<元素类型>:<引用码>"，由三段拼接而成。
ID_MAX_LENGTH = 512
# REF_CODE_MAX_LENGTH：平台稳定引用标识 ref_code 的长度上限（UTF-8 字节）。
REF_CODE_MAX_LENGTH = 256
# NAME_MAX_LENGTH：元素名称 name 的长度上限（UTF-8 字节）。
NAME_MAX_LENGTH = 512
# ELEMENT_TYPE_MAX_LENGTH：元素类型 element_type 的长度上限（ELEMENT_TYPES 之一）。
ELEMENT_TYPE_MAX_LENGTH = 16
# MODEL_ID_MAX_LENGTH：所属本体项目 ID model_id 的长度上限。
MODEL_ID_MAX_LENGTH = 64
# SEARCH_TEXT_MAX_LENGTH：送编码检索文本 search_text 的长度上限（UTF-8 字节）。
SEARCH_TEXT_MAX_LENGTH = 32768
# HASH_MAX_LENGTH：载荷哈希 content_hash 的长度上限（十六进制摘要文本）。
HASH_MAX_LENGTH = 64


# ===========四、本体集合命名==========
def project_collection_name(prefix: str, project_id: str) -> str:
    """按前缀与项目 ID 派生该项目的元素集合名（集合命名单一来源）。

    规则：项目 ID 中所有非 ``[A-Za-z0-9_]`` 字符替换为 ``_``（UUID 的
    ``-`` → ``_``），再与前缀以下划线拼接，如
    ``elements_01a19ac6_4c5f_7000_8c2d_4cfe7158ca8f``；结果必须满足
    Milvus 集合名约束（字母/数字/下划线、不以数字开头），否则拒绝。

    Args:
        prefix: 元素集合名前缀（``[ontology] collection_prefix``）。
        project_id: 本体项目 ID（原始形态，可含 ``-`` 等字符）。
    Returns:
        该项目独立的元素集合名。
    Raises:
        ValueError: 拼接结果为空或不符合 Milvus 集合名约束时抛出
            （不硬编码任何项目 ID，前缀与项目 ID 全部来自调用方）。
    """
    # normalized：项目 ID 的集合名安全形态（非法字符统一替换为下划线）。
    normalized = re.sub(r"[^A-Za-z0-9_]", "_", project_id)
    # name：最终集合名（前缀与规范化项目 ID 以下划线连接）。
    name = f"{prefix}_{normalized}"
    if not prefix or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(
            f"本体项目集合名 {name!r} 非法（prefix={prefix!r}，"
            f"project_id={project_id!r}）：前缀不可为空，且结果须为"
            "字母/数字/下划线且不以数字开头"
        )
    return name


# ===========五、本体检索输出与校验基准==========
# SCALAR_INDEXED_FIELDS：需要建倒排索引的本体标量过滤字段全集（BOOL 字段
# enabled 不建索引）。标量索引只影响过滤性能、不影响正确性，存储层
# 按本元组对缺失字段幂等补建，不因缺失而拒绝服务。
SCALAR_INDEXED_FIELDS = ("model_id", "element_type")
# ONTOLOGY_OUTPUT_FIELDS：混合检索需要随命中返回的业务字段列表。
# 不含 search_text——它是编码用文本，命中后不需要返回；向量字段
# 由检索力学按需使用，不作为业务输出。
ONTOLOGY_OUTPUT_FIELDS = [
    "element_type",
    "ref_code",
    "name",
    "enabled",
    "model_id",
    "parent_id",
    "payload",
    "content_hash",
]
# DEFINITION_FIELDS：业务定义字段名元组（build_ontology_fields 中除
# id / dense_vector / sparse_vector / timestamp 之外的字段，顺序与
# 三、节各长度常量注释顺序一致），供存储层校验现存集合字段是否与
# 定义一致时使用。
DEFINITION_FIELDS = (
    "element_type",
    "ref_code",
    "name",
    "enabled",
    "model_id",
    "parent_id",
    "search_text",
    "payload",
    "content_hash",
)


# ===========六、本体字段描述构造==========
def build_ontology_fields() -> list[tuple[str, DataType, dict]]:
    """给出本体元数据集合的字段描述（供 MilvusClient schema 构造）。

    返回 ``(字段名, 类型, add_field 附加参数)`` 三元组列表，由
    ``vector_store/collections.py`` 经 ``client.create_schema()`` 与
    ``schema.add_field(...)`` 逐个构造，字段名/类型/长度保持契约不变。

    Returns:
        字段描述列表（13 个，顺序即建表顺序）。各字段含义：
        - ``id``：元素主键 ``<项目ID>:<元素类型>:<引用码>``；
        - ``dense_vector``：检索文本的稠密向量（维度 ``DENSE_DIM``）；
        - ``sparse_vector``：检索文本的稀疏向量；
        - ``element_type``：元素类型（``ELEMENT_TYPES`` 之一）；
        - ``ref_code``：平台稳定引用标识；
        - ``name``：元素名称；
        - ``enabled``：是否启用；
        - ``model_id``：所属本体项目 ID；
        - ``parent_id``：父元素主键（属性 → 所属实体；其余等于自身 id）；
        - ``search_text``：送编码的检索文本；
        - ``payload``：结构化载荷（元素定义 + 派生关联信息，JSON）；
        - ``content_hash``：载荷哈希（变更检测）；
        - ``timestamp``：写入时间戳（Unix 秒）。
    """
    return [
        ("id", DataType.VARCHAR, {"is_primary": True, "max_length": ID_MAX_LENGTH}),
        ("dense_vector", DataType.FLOAT_VECTOR, {"dim": DENSE_DIM}),
        ("sparse_vector", DataType.SPARSE_FLOAT_VECTOR, {}),
        ("element_type", DataType.VARCHAR, {"max_length": ELEMENT_TYPE_MAX_LENGTH}),
        ("ref_code", DataType.VARCHAR, {"max_length": REF_CODE_MAX_LENGTH}),
        ("name", DataType.VARCHAR, {"max_length": NAME_MAX_LENGTH}),
        ("enabled", DataType.BOOL, {}),
        ("model_id", DataType.VARCHAR, {"max_length": MODEL_ID_MAX_LENGTH}),
        ("parent_id", DataType.VARCHAR, {"max_length": ID_MAX_LENGTH}),
        ("search_text", DataType.VARCHAR, {"max_length": SEARCH_TEXT_MAX_LENGTH}),
        ("payload", DataType.JSON, {}),
        ("content_hash", DataType.VARCHAR, {"max_length": HASH_MAX_LENGTH}),
        ("timestamp", DataType.INT64, {}),
    ]
