"""本体元素 Milvus 集合的字段定义、命名单一来源与输出白名单。

主要 Input：集合前缀与本体项目 ID。
主要 Output：本体元素集合的字段描述列表、输出字段白名单、定义字段
清单、字段长度常量与按项目独立的集合名（``project_collection_name``）。

本模块是本体元素集合（elements，14 字段）结构与集合命名的单一事实源：
字段描述、混合检索输出字段、定义字段清单、字段长度常量、BM25 函数定义与
集合命名均定义于此，供存储层、账本、元素生成与检索编排模块共用；元素类型
全集 ``ELEMENT_TYPES`` 是平台协议常量，定义在 ``ingestion/ontology/model.py``，
本模块引入后一并对外提供。集合按本体项目物理隔离：每个项目一个独立
集合（同名/同引用码的元素绝不互相混入检索结果），集合名 = 前缀 +
项目 ID 规范化。
"""

import re

from base.dotenv_guard import block_dotenv_autoload as _block_dotenv_autoload  # noqa: F401
from pymilvus import DataType, Function, FunctionType

from ingestion.ontology.model import ELEMENT_TYPES as ELEMENT_TYPES
from vector_store.collection import (
    BM25_METRIC_TYPE,
    DENSE_DIM,
    SCALAR_INDEX_TYPE as SCALAR_INDEX_TYPE,
)


# ===========一、本体集合字段长度常量==========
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
# BM25_TEXT_FIELD：BM25 函数的输入文本字段（复用送编码的 search_text，不另存一份）。
BM25_TEXT_FIELD = "search_text"
# BM25_SPARSE_FIELD：BM25 函数的输出稀疏向量字段名（检索第三路用）。
BM25_SPARSE_FIELD = "bm25_sparse"
# BM25_ANALYZER：search_text 的分词器类型（chinese：中文分词，英文/编码按非字母数字切分）。
BM25_ANALYZER = "chinese"
# BM25_INDEX_TYPE：BM25 稀疏字段的索引类型（Milvus 事实约束）。
BM25_INDEX_TYPE = "SPARSE_INVERTED_INDEX"
# BM25_FUNCTION_NAME：BM25 函数名（建表时写入集合）。
BM25_FUNCTION_NAME = "bm25_search_text"


# ===========二、本体集合命名==========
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


# ===========三、本体检索输出与校验基准==========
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
# id / dense_vector / sparse_vector / bm25_sparse / timestamp 之外的字段，顺序与
# 一、节各长度常量注释顺序一致），供存储层校验现存集合字段是否与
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


# ===========四、本体字段描述构造==========
def build_ontology_fields(bm25: bool = True) -> list[tuple[str, DataType, dict]]:
    """给出本体元数据集合的字段描述（供 MilvusClient schema 构造）。

    返回 ``(字段名, 类型, add_field 附加参数)`` 三元组列表，由
    ``vector_store/ontology_store.py`` 经 ``client.create_schema()`` 与
    ``schema.add_field(...)`` 逐个构造，字段名/类型/长度保持契约不变。

    Args:
        bm25: 是否包含 BM25 第三路字段（search_text 开启分词器 + ``bm25_sparse``
            输出字段）；False 时返回不含 BM25 的 13 字段定义（与未迁移的旧集合兼容）。
    Returns:
        字段描述列表（bm25=True 时 14 个，否则 13 个，顺序即建表顺序）。各字段含义：
        - ``id``：元素主键 ``<项目ID>:<元素类型>:<引用码>``；
        - ``dense_vector``：检索文本的稠密向量（维度 ``DENSE_DIM``）；
        - ``sparse_vector``：检索文本的稀疏向量；
        - ``element_type``：元素类型（``ELEMENT_TYPES`` 之一）；
        - ``ref_code``：平台稳定引用标识；
        - ``name``：元素名称；
        - ``enabled``：是否启用；
        - ``model_id``：所属本体项目 ID；
        - ``parent_id``：父元素主键（入库三类元素恒等于自身 id）；
        - ``search_text``：送编码的检索文本（BM25 开启时同时开分词器，作为函数输入）；
        - ``payload``：结构化载荷（元素定义 + 派生关联信息，JSON）；
        - ``content_hash``：载荷哈希（变更检测);
        - ``timestamp``：写入时间戳（Unix 秒）；
        - ``bm25_sparse``：BM25 函数输出字段（仅 bm25=True；由 search_text 分词生成）。
    """
    # search_text_kwargs：BM25 开启时附加分词器参数（关闭时保持普通 VARCHAR）。
    search_text_kwargs: dict = {"max_length": SEARCH_TEXT_MAX_LENGTH}
    if bm25:
        search_text_kwargs["enable_analyzer"] = True
        search_text_kwargs["analyzer_params"] = {"type": BM25_ANALYZER}
    fields = [
        ("id", DataType.VARCHAR, {"is_primary": True, "max_length": ID_MAX_LENGTH}),
        ("dense_vector", DataType.FLOAT_VECTOR, {"dim": DENSE_DIM}),
        ("sparse_vector", DataType.SPARSE_FLOAT_VECTOR, {}),
        ("element_type", DataType.VARCHAR, {"max_length": ELEMENT_TYPE_MAX_LENGTH}),
        ("ref_code", DataType.VARCHAR, {"max_length": REF_CODE_MAX_LENGTH}),
        ("name", DataType.VARCHAR, {"max_length": NAME_MAX_LENGTH}),
        ("enabled", DataType.BOOL, {}),
        ("model_id", DataType.VARCHAR, {"max_length": MODEL_ID_MAX_LENGTH}),
        ("parent_id", DataType.VARCHAR, {"max_length": ID_MAX_LENGTH}),
        (BM25_TEXT_FIELD, DataType.VARCHAR, search_text_kwargs),
        ("payload", DataType.JSON, {}),
        ("content_hash", DataType.VARCHAR, {"max_length": HASH_MAX_LENGTH}),
        ("timestamp", DataType.INT64, {}),
    ]
    if bm25:
        fields.append((BM25_SPARSE_FIELD, DataType.SPARSE_FLOAT_VECTOR, {}))
    return fields


# ===========五、BM25 函数与索引==========
def build_ontology_functions() -> tuple[Function, ...]:
    """给出本体元素集合的函数定义（BM25：search_text → bm25_sparse）。

    Returns:
        函数定义元组（建表时经 ``schema.add_function`` 写入集合）。
    """
    return (
        Function(
            name=BM25_FUNCTION_NAME,
            function_type=FunctionType.BM25,
            input_field_names=[BM25_TEXT_FIELD],
            output_field_names=[BM25_SPARSE_FIELD],
        ),
    )


# ONTOLOGY_BM25_INDEXES：BM25 稀疏字段的索引三元组（字段名、索引类型、度量）。
ONTOLOGY_BM25_INDEXES = ((BM25_SPARSE_FIELD, BM25_INDEX_TYPE, BM25_METRIC_TYPE),)
