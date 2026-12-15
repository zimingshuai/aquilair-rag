"""Milvus 文档库账本：知识库行与文档行的读写封装（MilvusClient 接口）。

主要 Input：知识库登记信息与文档账本操作（登记、状态更新、指纹回填、删除标记）。
主要 Output：账本行查询结果与写入结果（返回字段名与原 PostgreSQL 账本契约一致）。

设计约束（Milvus 事实限制）：Milvus 集合必须至少有一个向量字段——账本集合的
``placeholder_vector`` 仅用于满足该约束，永不用于检索，写入时固定 ``[0.0, 0.0]``
并建 FLAT + IP 索引（稠密向量维度服务端要求 2~32768，1 维被拒，故取 2）。

一致性约束：所有读操作使用强一致性（``consistency_level="Strong"``）——状态
更新是「读出旧行判存在、merge 写回变更字段」，弱一致读可能读不到刚写的行。
逐查询传参对 ``get`` / ``query`` 生效；``query_iterator`` 的服务端按集合默认
一致性执行，因此创建集合时同时把默认一致性设为 Strong。

写入路径分两类：登记类（``upsert_document`` / ``upsert_knowledge_base``）
整行写入保证新行全字段；更新类（ETag 回填 / 状态更新 / 删除标记）读旧行
判存在后按 ``partial_update=True``（merge 模式）只写变更字段，其余字段
（含占位向量）由 Milvus 保留原值。
"""

from datetime import datetime, timezone
from typing import Any

from pymilvus import CollectionSchema, DataType, FieldSchema, MilvusClient
from pymilvus.milvus_client.index import IndexParams

from base.config import Config
from base.create_logger import logger
from core.filters import escape_expr


# ===========一、模块常量==========
# KIND_DOCUMENT / KIND_KNOWLEDGE：账本行类型——文档行与知识库行同集合存储，kind 区分。
KIND_DOCUMENT = "document"
KIND_KNOWLEDGE = "knowledge"
# DOCUMENT_STATUS_*：文档处理状态取值（status 字段的业务取值；知识库行留空串）。
DOCUMENT_STATUS_PENDING = "pending"
DOCUMENT_STATUS_DELETED = "deleted"
# ERROR_MSG_MAX_LENGTH：失败原因写入前的最大字符数（超出部分截断）；
# 中文按 UTF-8 每字 3 字节计，1000 字符最多 3000 字节，error_msg 字段留足余量。
ERROR_MSG_MAX_LENGTH = 1000
# LEDGER_VARCHAR_LIMITS：账本集合各 VARCHAR 字段的长度上限（UTF-8 字节口径）。
LEDGER_VARCHAR_LIMITS = {
    "id": 64,             # 文档标识 16 位十六进制 / 知识库标识（主键）
    "kind": 16,           # 行类型：document / knowledge
    "knowledge_id": 128,  # 所属知识库标识（知识库行为自身标识）
    "title": 512,         # 文档标题（知识库行留空）
    "file_name": 512,     # 原始文件名
    "object_key": 512,    # MinIO 对象键
    "file_type": 32,      # 文件扩展类型
    "content_hash": 64,   # 文档内容哈希
    "etag": 128,          # MinIO 对象 ETag 指纹（免下载变更检测）
    "status": 16,         # 处理状态：pending / ingested / failed / deleted
    "error_msg": 4096,    # 最近一次失败原因（按 1000 字符截断后写入）
    "description": 2048,  # 知识库说明（文档行留空串）
    "created_at": 64,     # 创建时间（ISO 8601 UTC 字符串）
    "updated_at": 64,     # 最近一次更新时间（ISO 8601 UTC 字符串）
}
# PLACEHOLDER_*：占位向量字段——仅用于满足 Milvus「集合必须至少有一个向量字段」
# 的约束，永不用于检索，写入固定 [0.0, 0.0]，建 FLAT + IP 索引保证集合可加载。
PLACEHOLDER_VECTOR_FIELD = "placeholder_vector"
PLACEHOLDER_VECTOR_DIM = 2
PLACEHOLDER_VECTOR_VALUE = [0.0, 0.0]
PLACEHOLDER_INDEX_TYPE = "FLAT"
PLACEHOLDER_METRIC_TYPE = "IP"
# SCALAR_INDEX_FIELDS / SCALAR_INDEX_TYPE：按知识库列举与行类型过滤的标量索引。
SCALAR_INDEX_FIELDS = ("knowledge_id", "kind")
SCALAR_INDEX_TYPE = "INVERTED"
# LEDGER_CONSISTENCY_LEVEL：读操作与集合默认的一致性级别（强一致）。
LEDGER_CONSISTENCY_LEVEL = "Strong"
# QUERY_ITERATOR_BATCH_SIZE：按知识库全量列举的查询迭代器单批条数。
QUERY_ITERATOR_BATCH_SIZE = 1000
# DOCUMENT_OUTPUT_FIELDS：文档行返回字段全集（kind/description/占位向量不外发）。
DOCUMENT_OUTPUT_FIELDS = (
    "id", "knowledge_id", "title", "file_name", "object_key",
    "file_type", "content_hash", "etag", "status", "chunk_count",
    "error_msg", "created_at", "updated_at",
)
# ALL_ROW_FIELDS：账本行读回字段全集（DOCUMENT_OUTPUT_FIELDS 加行类型与说明），
# 「读旧行、改字段、写回」按此读出整行，写回时不丢字段。
ALL_ROW_FIELDS = DOCUMENT_OUTPUT_FIELDS + ("kind", "description")
# LEDGER_COLLECTION_DESCRIPTION：账本集合的说明文本（建集合时写入）。
LEDGER_COLLECTION_DESCRIPTION = "document ledger (placeholder vector only)"


# ===========二、账本字段定义==========
def build_ledger_fields() -> list[FieldSchema]:
    """构造文档账本集合字段 Schema（16 个字段，顺序即建表顺序）。

    Returns:
        字段列表。各字段含义见 ``LEDGER_VARCHAR_LIMITS`` 行注与
        ``DOCUMENT_OUTPUT_FIELDS``；``chunk_count`` 为 INT64，
        ``placeholder_vector`` 为 FLOAT_VECTOR dim=2 占位向量。
    """
    # limits：VARCHAR 字段字节上限查找表（长度常量单一来源）。
    limits = LEDGER_VARCHAR_LIMITS

    def varchar(name: str) -> FieldSchema:
        """按上限表构造单个 VARCHAR 字段定义。

        Args:
            name: 字段名（须在 ``LEDGER_VARCHAR_LIMITS`` 中）。
        Returns:
            带字节上限的 VARCHAR 字段 Schema。
        """
        return FieldSchema(name=name, dtype=DataType.VARCHAR, max_length=limits[name])

    return [
        FieldSchema(
            name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=limits["id"]
        ),
        varchar("kind"),
        varchar("knowledge_id"),
        varchar("title"),
        varchar("file_name"),
        varchar("object_key"),
        varchar("file_type"),
        varchar("content_hash"),
        varchar("etag"),
        varchar("status"),
        FieldSchema(name="chunk_count", dtype=DataType.INT64),
        varchar("error_msg"),
        varchar("description"),
        varchar("created_at"),
        varchar("updated_at"),
        # 占位向量：仅满足「集合必须至少有一个向量字段」约束，永不参与检索。
        FieldSchema(
            name=PLACEHOLDER_VECTOR_FIELD,
            dtype=DataType.FLOAT_VECTOR,
            dim=PLACEHOLDER_VECTOR_DIM,
        ),
    ]


# ===========三、Milvus 文档账本==========
class DocumentLedger:
    """维护 Milvus 文档账本集合（知识库行与文档行同集合，kind 区分）。

    Input:
        可选配置（缺省构造全局 ``Config()``）与可选 MilvusClient 替身
        （缺省首次使用时按全局配置惰性构造真实客户端）。
    Return:
        知识库登记、文档登记 / 状态更新 / 指纹回填 / 删除标记与查询能力。
    """

    def __init__(self, config: Config | None = None, client: Any | None = None) -> None:
        """初始化文档账本（不连接 Milvus，客户端惰性创建）。

        Args:
            config: 项目配置；缺省构造全局 ``Config()``（测试注入假值配置）。
            client: 注入的 MilvusClient 替身；缺省首次使用时惰性创建。
        Returns:
            None。
        """
        self.config = config or Config()
        # collection_name：账本集合名（取自 [milvus] document_ledger_collection_name）。
        self.collection_name = self.config.DOCUMENT_LEDGER_COLLECTION_NAME
        # _client：Milvus 客户端；注入替身时直接复用，缺省惰性构造真实客户端。
        self._client: Any | None = client
        self.logger = logger

    def _get_client(self) -> Any:
        """获取 Milvus 客户端（缺省惰性创建真实客户端）。

        Returns:
            注入的客户端替身或真实 ``MilvusClient`` 实例。
        Raises:
            Exception: 客户端创建或连接失败时透传客户端异常。
        """
        if self._client is None:
            # conf：全局连接配置（Milvus 地址 / 端口 / 数据库名取自 [milvus] 段）。
            conf = self.config
            self._client = MilvusClient(
                uri=f"http://{conf.MILVUS_HOST}:{conf.MILVUS_PORT}",
                db_name=conf.MILVUS_DATABASE_NAME,
            )
        return self._client

    def ensure_collection(self) -> None:
        """确保账本集合存在且字段与定义一致，并加载集合（幂等）。

        创建集合时把默认一致性设为强一致（``consistency_level="Strong"``）：
        ``query_iterator`` 的服务端按集合默认一致性执行，逐查询传参不生效。

        Returns:
            None。
        Raises:
            RuntimeError: 现存集合字段名集合或字段 dtype 与定义不一致时抛出
                （提示删除集合重建）。
            Exception: Milvus 查询、建集合、建索引或加载失败时透传。
        """
        client = self._get_client()
        if not client.has_collection(self.collection_name):
            # index_params：占位向量索引（FLAT + IP）与 knowledge_id/kind 标量
            # 索引（INVERTED），与 schema 一并交给 create_collection 创建。
            index_params = IndexParams()
            index_params.add_index(
                field_name=PLACEHOLDER_VECTOR_FIELD,
                index_type=PLACEHOLDER_INDEX_TYPE,
                metric_type=PLACEHOLDER_METRIC_TYPE,
            )
            for field_name in SCALAR_INDEX_FIELDS:
                index_params.add_index(field_name=field_name, index_type=SCALAR_INDEX_TYPE)
            schema = CollectionSchema(
                build_ledger_fields(), description=LEDGER_COLLECTION_DESCRIPTION
            )
            client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=index_params,
                consistency_level=LEDGER_CONSISTENCY_LEVEL,
            )
            self.logger.info("====文档账本集合创建完成==: %s", self.collection_name)
        else:
            # info：describe_collection 返回的现存集合描述（fields 为字段描述列表）。
            info = client.describe_collection(self.collection_name)
            self._check_schema_fields(self.collection_name, info.get("fields", []))
        client.load_collection(self.collection_name)

    @staticmethod
    def _check_schema_fields(collection_name: str, existing_fields: list[dict]) -> None:
        """校验现存账本集合字段名集合与各字段 dtype 与定义一致。

        Args:
            collection_name: 账本集合名（用于错误消息定位）。
            existing_fields: ``describe_collection`` 返回的字段描述列表。
        Returns:
            None。
        Raises:
            RuntimeError: 缺少字段、多出字段或字段 dtype 漂移时抛出。
        """
        # existing_types：现存字段名 → dtype 映射。
        existing_types = {field["name"]: field["type"] for field in existing_fields}
        # expected_fields：账本集合定义字段列表（校验基准）。
        expected_fields = build_ledger_fields()
        expected_names = [field.name for field in expected_fields]
        missing = sorted(set(expected_names) - set(existing_types))
        extra = sorted(set(existing_types) - set(expected_names))
        if missing or extra:
            raise RuntimeError(
                f"文档账本集合 {collection_name} 字段与定义不一致："
                f"缺少的字段={missing}，多出的字段={extra}；请删除集合重建"
            )
        for definition in expected_fields:
            existing_type = existing_types[definition.name]
            if existing_type != definition.dtype:
                raise RuntimeError(
                    f"文档账本集合 {collection_name} 字段 {definition.name} "
                    f"类型不一致（现存 {getattr(existing_type, 'name', existing_type)}，"
                    f"定义 {definition.dtype.name}）；请删除集合重建"
                )

    def _get_raw_row(self, row_id: str) -> dict | None:
        """按主键读出账本整行（含 kind 与说明；强一致读）。

        「读旧行、改字段、写回」的读出步骤，输出字段为 ``ALL_ROW_FIELDS``。

        Args:
            row_id: 账本行主键（文档标识或知识库标识）。
        Returns:
            账本行字典；不存在时返回 ``None``。
        Raises:
            Exception: 集合准备或 Milvus 查询失败时透传客户端异常。
        """
        rows = self._get_client().get(
            collection_name=self.collection_name,
            ids=[row_id],
            output_fields=list(ALL_ROW_FIELDS),
            consistency_level=LEDGER_CONSISTENCY_LEVEL,
        )
        return rows[0] if rows else None

    def _write_row(self, row: dict) -> None:
        """整行写入账本（补占位向量后按主键 upsert，失败透传异常）。

        登记类操作（``upsert_document`` / ``upsert_knowledge_base``）专用：
        新行必须带全部声明字段，整行替换语义。

        Args:
            row: 待写入的账本行（须含全部声明字段，占位向量在此补齐）。
        Returns:
            None。
        Raises:
            Exception: Milvus 写入失败时透传客户端异常。
        """
        # 占位向量：每次写入固定 [0.0, 0.0]，满足集合向量字段约束。
        row[PLACEHOLDER_VECTOR_FIELD] = list(PLACEHOLDER_VECTOR_VALUE)
        self._get_client().upsert(collection_name=self.collection_name, data=[row])

    def _patch_row(self, patch: dict) -> None:
        """按 merge 模式只更新账本行的给定字段（partial upsert）。

        ``partial_update=True`` 的 merge 语义：只改给定字段、其余字段（含
        占位向量）保留原值；不存在的主键在 merge 模式下会被 Milvus 拒绝，
        因此调用前必须先经 ``_get_raw_row`` 确认行存在。

        Args:
            patch: 待更新字段子集（须含主键 ``id``；不含占位向量）。
        Returns:
            None。
        Raises:
            Exception: Milvus 写入失败时透传客户端异常。
        """
        self._get_client().upsert(
            collection_name=self.collection_name, data=[patch], partial_update=True
        )

    @staticmethod
    def _project_document(row: dict) -> dict:
        """把账本行裁剪到文档行输出字段全集（不含 kind/description/占位向量）。

        Args:
            row: Milvus 读回的账本行字典。
        Returns:
            仅含 ``DOCUMENT_OUTPUT_FIELDS`` 的新字典。
        """
        return {field: row.get(field) for field in DOCUMENT_OUTPUT_FIELDS}

    def _now(self) -> str:
        """返回当前 UTC 时间的 ISO 8601 字符串（账本时间戳统一口径）。"""
        return datetime.now(timezone.utc).isoformat()

    # ===========四、知识库登记==========
    def upsert_knowledge_base(
        self, kb_id: str, name: str, description: str | None = None
    ) -> None:
        """新增或更新知识库行（upsert 语义；行已存在时保留创建时间）。

        Args:
            kb_id: 知识库唯一标识（同时作为账本行主键）。
            name: 知识库名称（账本行不落名称字段，仅保留方法签名兼容）。
            description: 可选知识库说明；None 写空串。
        Returns:
            None。
        Raises:
            Exception: 集合准备、查询或 Milvus 写入失败时透传客户端异常。
        """
        self.ensure_collection()
        # now：本次登记时间（行已存在时 created_at 改取原登记时间）。
        now = self._now()
        row = {
            "id": kb_id,
            "kind": KIND_KNOWLEDGE,
            "knowledge_id": kb_id,
            "title": "",
            "file_name": "",
            "object_key": "",
            "file_type": "",
            "content_hash": "",
            "etag": "",
            "status": "",
            "chunk_count": 0,
            "error_msg": "",
            "description": description or "",
            "created_at": now,
            "updated_at": now,
        }
        existing = self._get_raw_row(kb_id)
        if existing is not None:
            row["created_at"] = existing.get("created_at", now)
        self._write_row(row)
        self.logger.info("====知识库账本登记完成==: %s", kb_id)

    # ===========五、文档账本==========
    def get_documents_by_kb(self, knowledge_id: str) -> list[dict]:
        """列举知识库下全部文档行（含 deleted，保留审计可见性；强一致读）。

        Args:
            knowledge_id: 知识库标识。
        Returns:
            文档字段字典列表（见 ``DOCUMENT_OUTPUT_FIELDS``），按 ``id`` 升序。
        Raises:
            Exception: 集合准备或 Milvus 查询失败时透传客户端异常。
        """
        self.ensure_collection()
        # expression：行类型 + 知识库隔离过滤（字符串值写入前完成转义）。
        expression = (
            f'kind == "{KIND_DOCUMENT}" and '
            f'knowledge_id == "{escape_expr(knowledge_id)}"'
        )
        rows: list[dict] = []
        iterator = self._get_client().query_iterator(
            collection_name=self.collection_name,
            batch_size=QUERY_ITERATOR_BATCH_SIZE,
            filter=expression,
            output_fields=list(DOCUMENT_OUTPUT_FIELDS),
            consistency_level=LEDGER_CONSISTENCY_LEVEL,
        )  # 迭代器按批拉取，避免单次查询结果过大
        try:
            while True:
                batch = iterator.next()
                if not batch:
                    break
                rows.extend(batch)
        finally:
            iterator.close()
        rows.sort(key=lambda row: row["id"])
        return rows

    def get_document_by_id(self, doc_id: str) -> dict | None:
        """按主键查询文档行（仅 ``kind == "document"``；强一致读）。

        Args:
            doc_id: 稳定文档标识。
        Returns:
            文档字段字典（见 ``DOCUMENT_OUTPUT_FIELDS``）；不存在或该标识
            是知识库行时返回 ``None``。
        Raises:
            Exception: 集合准备或 Milvus 查询失败时透传客户端异常。
        """
        self.ensure_collection()
        row = self._get_raw_row(doc_id)
        if row is None or row.get("kind") != KIND_DOCUMENT:
            return None
        return self._project_document(row)

    def upsert_document(
        self,
        doc_id: str,
        knowledge_id: str,
        title: str,
        object_key: str,
        file_type: str | None = None,
        content_hash: str | None = None,
        file_name: str | None = None,
        etag: str | None = None,
    ) -> None:
        """登记或更新文档账本行（已存在时不重置状态与创建时间）。

        Args:
            doc_id: 稳定文档标识。
            knowledge_id: 所属知识库标识。
            title: 文档标题。
            object_key: MinIO 对象键。
            file_type: 可选文件扩展类型；None 写空串。
            content_hash: 可选文档内容哈希；None 写空串。
            file_name: 可选原始文件名；None 写空串。
            etag: 可选 MinIO 对象 ETag 指纹（免下载变更检测）；None 写空串。
        Returns:
            None。
        Raises:
            Exception: 集合准备、查询或 Milvus 写入失败时透传客户端异常。
        """
        self.ensure_collection()
        # overrides：本次登记覆盖的身份与指纹字段（可空参数 None 写空串）。
        overrides = {
            "knowledge_id": knowledge_id,
            "title": title,
            "file_name": file_name or "",
            "object_key": object_key,
            "file_type": file_type or "",
            "content_hash": content_hash or "",
            "etag": etag or "",
        }
        existing = self._get_raw_row(doc_id)
        now = self._now()
        if existing is None:
            # row：新建行——初始 pending、零分块、无错误，创建即登记时间。
            row = {
                "id": doc_id, "kind": KIND_DOCUMENT, **overrides,
                "status": DOCUMENT_STATUS_PENDING, "chunk_count": 0,
                "error_msg": "", "description": "", "created_at": now, "updated_at": now,
            }
        else:
            # row：已存在——身份与指纹按本次覆盖，status/chunk_count/error_msg/
            # description/created_at 保留旧行原值（重复登记不丢处理进度）。
            row = {**existing, **overrides, "updated_at": now}
        self._write_row(row)
        self.logger.info("====文档账本登记完成==: %s", doc_id)

    def update_document_etag(self, doc_id: str, etag: str) -> None:
        """回填存量文档记录的 ETag 指纹（行不存在时静默返回）。

        merge 模式只写 ``etag`` 与 ``updated_at``，其余字段（含占位向量）
        保留原值。

        Args:
            doc_id: 稳定文档标识。
            etag: MinIO 对象 ETag 指纹。
        Returns:
            None。
        Raises:
            Exception: 集合准备、查询或 Milvus 写入失败时透传客户端异常。
        """
        self.ensure_collection()
        existing = self._get_raw_row(doc_id)
        if existing is None:
            return
        self._patch_row({"id": doc_id, "etag": etag, "updated_at": self._now()})
        self.logger.info("====文档 ETag 回填完成==: %s", doc_id)

    def mark_document_status(
        self,
        doc_id: str,
        status: str,
        chunk_count: int | None = None,
        error_msg: str | None = None,
    ) -> None:
        """更新文档处理状态（行不存在时静默返回，与原账本 UPDATE 语义一致）。

        merge 模式只写变更字段：``chunk_count`` 为 None 时不带该字段（保留
        原值）；``error_msg`` 为 None 时写空串（保持原清空语义）。

        Args:
            doc_id: 稳定文档标识。
            status: 目标处理状态。
            chunk_count: 可选分块数量；None 时保留原值。
            error_msg: 可选错误摘要；None 时清空，写入前截断到
                ``ERROR_MSG_MAX_LENGTH`` 字符。
        Returns:
            None。
        Raises:
            Exception: 集合准备、查询或 Milvus 写入失败时透传客户端异常。
        """
        self.ensure_collection()
        existing = self._get_raw_row(doc_id)
        if existing is None:
            return
        # truncated_msg：截断后的失败原因，避免超长异常文本超出字段上限。
        truncated_msg = "" if error_msg is None else error_msg[:ERROR_MSG_MAX_LENGTH]
        # patch：merge 模式只写变更字段；chunk_count 为 None 时不带该字段，
        # 由 merge 保留旧行原值（等价原实现的 carried_count 语义）。
        patch: dict = {
            "id": doc_id,
            "status": status,
            "error_msg": truncated_msg,
            "updated_at": self._now(),
        }
        if chunk_count is not None:
            patch["chunk_count"] = chunk_count
        self._patch_row(patch)
        self.logger.info("====文档状态更新==: %s -> %s", doc_id, status)

    def delete_document_rows(self, doc_id: str) -> str | None:
        """把文档标记为已删除（保留审计线索），返回其对象键。

        merge 模式只写 ``status`` 与 ``updated_at``，其余字段（含占位向量）
        保留原值。

        Args:
            doc_id: 稳定文档标识。
        Returns:
            文档对应的 MinIO 对象键；文档不存在时返回 ``None``。
        Raises:
            Exception: 集合准备、查询或 Milvus 写入失败时透传客户端异常。
        """
        self.ensure_collection()
        existing = self._get_raw_row(doc_id)
        if existing is None:
            return None
        # object_key：删除前取对象键（供 MinIO 侧后续清理或审计）。
        object_key = existing.get("object_key", "")
        self._patch_row(
            {
                "id": doc_id,
                "status": DOCUMENT_STATUS_DELETED,
                "updated_at": self._now(),
            }
        )
        self.logger.info("====文档账本删除标记完成==: %s", doc_id)
        return object_key


# ===========六、模块导出==========
# 包级单例
document_ledger = DocumentLedger()
