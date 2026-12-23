"""本体模型账本集合的字段 Schema 与输出字段常量（账本结构单一事实源）。

主要 Input：无（纯常量与字段定义构造）。
主要 Output：账本 VARCHAR 长度上限、同步状态常量、模型 / 元素输出字段
白名单与 ``build_ledger_fields`` 字段定义列表。

从 ``vector_store.ontology_ledger`` 拆出：账本结构常量与字段构造保持
单一事实源，原模块继续再导出以兼容既有 import 路径。
"""

from pymilvus import DataType, FieldSchema

from vector_store.ledger import build_placeholder_field


# ===========一、账本常量==========
# ONTOLOGY_STATUS_INGESTED：成功入库后写入账本的状态值。
ONTOLOGY_STATUS_INGESTED = "ingested"
# ONTOLOGY_STATUS_FAILED：同步失败后写入账本的状态值。
ONTOLOGY_STATUS_FAILED = "failed"
# ONTOLOGY_STATUS_SYNCING：同步进行中状态值（进程中途崩溃后可据此识别并重试）。
ONTOLOGY_STATUS_SYNCING = "syncing"
# ERROR_MSG_MAX_LENGTH：失败原因写入前的最大字符数（超出部分截断）；
# 中文按 UTF-8 每字 3 字节计，1000 字符最多 3000 字节，error_msg 字段留足余量。
ERROR_MSG_MAX_LENGTH = 1000
# LEDGER_VARCHAR_LIMITS：账本集合各 VARCHAR 字段的长度上限（UTF-8 字节口径）。
LEDGER_VARCHAR_LIMITS = {
    "id": 64,             # 本体项目 ID（主键）
    "name": 512,          # 项目名称（平台未返回时为空串）
    "platform_url": 512,  # 平台接口根地址
    "status": 16,         # 同步状态：ingested / failed
    "content_hash": 64,   # 快照内容哈希
    "error_msg": 4096,    # 最近一次失败原因（按 1000 字符截断后写入）
    "synced_at": 64,      # 最近一次成功同步时间（ISO 8601 UTC 字符串）
    "updated_at": 64,     # 最近一次更新时间（ISO 8601 UTC 字符串）
}
# MODEL_OUTPUT_FIELDS：模型账本行返回字段全集（不含快照与占位向量）。
MODEL_OUTPUT_FIELDS = (
    "id",
    "name",
    "platform_url",
    "revision",
    "status",
    "element_count",
    "content_hash",
    "error_msg",
    "synced_at",
    "updated_at",
)
# ELEMENT_OUTPUT_FIELDS：元素精确查询的输出字段全集（不含向量字段）。
ELEMENT_OUTPUT_FIELDS = (
    "id",
    "model_id",
    "element_type",
    "ref_code",
    "name",
    "enabled",
    "parent_id",
    "search_text",
    "payload",
    "content_hash",
    "timestamp",
)


# ===========二、账本字段定义==========
def build_ledger_fields() -> list[FieldSchema]:
    """构造本体模型账本集合字段 Schema。

    Returns:
        字段列表（11 个，顺序即建表顺序）。各字段含义：
        - ``id``：本体项目 ID（主键，VARCHAR 64 字节）；
        - ``name``：项目名称（VARCHAR 512 字节）；
        - ``platform_url``：平台接口根地址（VARCHAR 512 字节）；
        - ``revision``：已入库的工作区修订号（INT64）；
        - ``status``：同步状态 ingested / failed（VARCHAR 16 字节）；
        - ``element_count``：最近一次成功入库的元素数（INT64）；
        - ``content_hash``：快照内容哈希（VARCHAR 64 字节）；
        - ``error_msg``：最近一次失败原因（VARCHAR 4096 字节）；
        - ``synced_at``：最近一次成功同步时间 ISO 8601 UTC（VARCHAR 64 字节）；
        - ``updated_at``：最近一次更新时间 ISO 8601 UTC（VARCHAR 64 字节）；
        - ``placeholder_vector``：占位向量（FLOAT_VECTOR dim=2），仅满足
          「集合必须至少有一个向量字段」约束，永不参与检索。
    """
    # limits：VARCHAR 字段字节上限查找表（长度常量单一来源）。
    limits = LEDGER_VARCHAR_LIMITS
    return [
        FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=limits["id"]),
        FieldSchema(name="name", dtype=DataType.VARCHAR, max_length=limits["name"]),
        FieldSchema(name="platform_url", dtype=DataType.VARCHAR, max_length=limits["platform_url"]),
        FieldSchema(name="revision", dtype=DataType.INT64),
        FieldSchema(name="status", dtype=DataType.VARCHAR, max_length=limits["status"]),
        FieldSchema(name="element_count", dtype=DataType.INT64),
        FieldSchema(name="content_hash", dtype=DataType.VARCHAR, max_length=limits["content_hash"]),
        FieldSchema(name="error_msg", dtype=DataType.VARCHAR, max_length=limits["error_msg"]),
        FieldSchema(name="synced_at", dtype=DataType.VARCHAR, max_length=limits["synced_at"]),
        FieldSchema(name="updated_at", dtype=DataType.VARCHAR, max_length=limits["updated_at"]),
        # 占位向量：仅用于满足 Milvus「集合必须至少有一个向量字段」的约束，
        # 永不用于检索；写入固定 [0.0, 0.0]，建 FLAT + IP 索引。
        build_placeholder_field(),
    ]
