"""本体模型账本与元素精确查询的 Milvus 读写封装（MilvusClient 接口）。

主要 Input：本体项目模型行（项目 ID、名称、平台地址、修订号、元素数、
快照哈希）与元素精确查询条件（项目 ID、元素类型、启用开关、引用码）。
主要 Output：模型账本行、失败标记结果、账本行删除与元素列举 / 单元素
详情（元素精确查询面向按项目独立的元素集合）。

集合布局：模型账本集合共享（每项目一行）；元素集合按项目物理隔离，
集合名 = ``[ontology] collection_prefix`` 前缀 + 项目 ID 规范化（命名
单一来源 ``vector_store.schemas.project_collection_name``）——同名/同引用码的
元素绝不超过项目边界互相混入。跨项目精确查询按配置项目逐集合查询后
合并。模型账本集合生命周期（惰性客户端、建集合、字段一致性校验、加载）
继承 ``vector_store.ledger.MilvusLedgerBase``。设计约束（两条 Milvus 事实限制）：
1. Milvus 集合必须至少有一个向量字段——账本集合的 ``placeholder_vector``
   仅用于满足该约束，永不用于检索，写入时固定 ``[0.0, 0.0]`` 并建 FLAT + IP 索引；
2. 工作区模型快照约 370 KB，超过 JSON 字段单行大小上限——账本不保存快照。
"""

from datetime import datetime, timezone
from typing import Any

from base.dotenv_guard import block_dotenv_autoload as _block_dotenv_autoload  # noqa: F401
from pymilvus import DataType, FieldSchema

from base.config import OntologyConfig, shared_config, shared_ontology_config
from base.create_logger import logger
from vector_store.filters import escape_expr
from vector_store.ledger import (
    LEDGER_READ_CONSISTENCY_LEVEL,
    PLACEHOLDER_INDEX_TYPE as PLACEHOLDER_INDEX_TYPE,
    PLACEHOLDER_METRIC_TYPE as PLACEHOLDER_METRIC_TYPE,
    PLACEHOLDER_VECTOR_DIM as PLACEHOLDER_VECTOR_DIM,
    PLACEHOLDER_VECTOR_FIELD,
    MilvusLedgerBase,
    build_placeholder_field,
)
from vector_store.schemas import project_collection_name


# ===========一、模块常量==========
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
# PLACEHOLDER_*：占位向量字段常量复用 vector_store.ledger（在此保留别名兼容既有
# import 路径），永不用于检索，写入固定 [0.0, 0.0]。
PLACEHOLDER_VECTOR_VALUE = [0.0, 0.0]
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


# ===========三、Milvus 账本==========
class OntologyLedger(MilvusLedgerBase):
    """维护本体模型账本集合（Milvus）并提供按项目元素集合的精确查询委托。

    Input:
        可选的 ``OntologyConfig``（缺省构造读取 config.ini）与可选的
        MilvusClient 替身（缺省首次使用时惰性构造真实客户端）。
    Return:
        模型行查询、账本替换、失败标记、账本行删除与元素列举 / 单元素
        查询能力（元素精确查询面向按项目独立的元素集合）。
    """

    def __init__(
        self,
        config: OntologyConfig | None = None,
        client: Any | None = None,
    ) -> None:
        """初始化本体账本（不连接 Milvus，客户端惰性创建）。

        Args:
            config: 本体配置；缺省取进程内共享配置（读取 config.ini）。
            client: 注入的 MilvusClient 替身；缺省首次使用时惰性创建。
        Returns:
            None。
        """
        self.config = config or shared_ontology_config()
        # conf：共享连接配置（仅取 Milvus 主机与端口；database / 超时取本体段值）。
        conf = shared_config()
        super().__init__(
            collection_name=self.config.LEDGER_COLLECTION_NAME,
            database=self.config.DATABASE_NAME,
            host=conf.MILVUS_HOST,
            port=int(conf.MILVUS_PORT),
            client=client,
            timeout=self.config.TIMEOUT_SECONDS,
            logger=logger,
        )

    def _fields_definition(self) -> list[FieldSchema]:
        """返回本体模型账本集合完整字段定义（11 字段，含占位向量字段）。"""
        return build_ledger_fields()

    def get_model(self, model_id: str) -> dict | None:
        """按项目 ID 查询本体模型账本行。

        Args:
            model_id: 本体项目 ID（账本集合主键）。
        Returns:
            模型字段字典（键为 ``id``/``name``/``platform_url``/``revision``/
            ``status``/``element_count``/``content_hash``/``error_msg``/
            ``synced_at``/``updated_at``，不含快照与占位向量）；不存在时返回
            ``None``。
        Raises:
            Exception: 集合准备或 Milvus 查询失败时透传客户端异常。
        """
        self.ensure_collection()
        rows = self._get_client().get(
            collection_name=self.config.LEDGER_COLLECTION_NAME,
            ids=[model_id],
            output_fields=list(MODEL_OUTPUT_FIELDS),
            consistency_level=LEDGER_READ_CONSISTENCY_LEVEL,
        )
        if not rows:
            return None
        return self._project_row(rows[0], MODEL_OUTPUT_FIELDS)

    def replace_model(self, model: dict) -> None:
        """按主键整行写入模型账本行（成功入库状态，元素行已由同步编排写入）。

        Args:
            model: 模型数据，键为 ``id``（本体项目 ID）、``name``（项目名称）、
                ``platform_url``（平台接口根地址）、``revision``（工作区修订号）、
                ``element_count``（元素数量）、``content_hash``（快照内容哈希）。
        Returns:
            None。
        Raises:
            KeyError: 模型缺少必需键时原样抛出（调用方契约，不做兜底默认值）。
            Exception: 集合准备或 Milvus 写入失败时透传客户端异常。
        """
        # now：本次写入时间（同步时间与更新时间共用同一 UTC 时间戳）。
        now = datetime.now(timezone.utc).isoformat()
        # row：整行写入的账本行（含固定占位向量以满足集合向量字段约束）。
        row = {
            "id": model["id"],
            "name": model["name"],
            "platform_url": model["platform_url"],
            "revision": model["revision"],
            "status": ONTOLOGY_STATUS_INGESTED,
            "element_count": model["element_count"],
            "content_hash": model["content_hash"],
            "error_msg": "",
            "synced_at": now,
            "updated_at": now,
            PLACEHOLDER_VECTOR_FIELD: list(PLACEHOLDER_VECTOR_VALUE),
        }
        self.ensure_collection()
        self._get_client().upsert(
            collection_name=self.config.LEDGER_COLLECTION_NAME, data=[row]
        )
        self.logger.info(
            "====本体模型账本替换完成==: 项目 %s，修订号 %s，元素 %s 个",
            model["id"],
            model["revision"],
            model["element_count"],
        )

    def mark_failed(self, model_id: str, platform_url: str, error_msg: str) -> None:
        """把本体模型账本行标记为失败态（不覆盖已有修订号与快照哈希）。

        Args:
            model_id: 本体项目 ID。
            platform_url: 平台接口根地址（行不存在时写入；已存在时保留原值）。
            error_msg: 失败原因；写入前截断到 ``ERROR_MSG_MAX_LENGTH`` 字符。
        Returns:
            None。
        Raises:
            Exception: 集合准备、查询现有行或 Milvus 写入失败时透传客户端异常。
        """
        self._write_status(
            model_id, platform_url, ONTOLOGY_STATUS_FAILED, error_msg
        )

    def mark_syncing(self, model_id: str, platform_url: str) -> None:
        """把本体模型账本行标记为同步中（保留旧修订号/哈希/计数，用于崩溃恢复）。

        Args:
            model_id: 本体项目 ID。
            platform_url: 平台接口根地址（行不存在时写入）。
        Returns:
            None。
        Raises:
            Exception: 集合准备、查询现有行或 Milvus 写入失败时透传客户端异常。
        """
        self._write_status(model_id, platform_url, ONTOLOGY_STATUS_SYNCING, "")

    def _write_status(
        self, model_id: str, platform_url: str, status: str, error_msg: str
    ) -> None:
        """保留式写入账本状态行（刷新状态、错误信息与更新时间）。

        Args:
            model_id: 本体项目 ID。
            platform_url: 平台接口根地址（行不存在时写入）。
            status: 目标状态（syncing / failed）。
            error_msg: 错误信息（成功态为空串；按 ``ERROR_MSG_MAX_LENGTH`` 截断）。
        Returns:
            None。
        Raises:
            Exception: 集合准备、查询现有行或 Milvus 写入失败时透传客户端异常。
        """
        truncated_msg = error_msg[:ERROR_MSG_MAX_LENGTH]
        existing = self.get_model(model_id) or {
            "name": "",
            "platform_url": platform_url,
            "revision": 0,
            "element_count": 0,
            "content_hash": "",
            "synced_at": "",
        }
        now = datetime.now(timezone.utc).isoformat()
        row = {
            "id": model_id,
            "name": existing.get("name", ""),
            "platform_url": existing.get("platform_url", platform_url),
            "revision": existing.get("revision", 0),
            "status": status,
            "element_count": existing.get("element_count", 0),
            "content_hash": existing.get("content_hash", ""),
            "error_msg": truncated_msg,
            "synced_at": existing.get("synced_at", ""),
            "updated_at": now,
            PLACEHOLDER_VECTOR_FIELD: list(PLACEHOLDER_VECTOR_VALUE),
        }
        self._get_client().upsert(
            collection_name=self.config.LEDGER_COLLECTION_NAME, data=[row]
        )
        if status == ONTOLOGY_STATUS_FAILED:
            self.logger.info("====本体模型账本标记失败==: 项目 %s", model_id)
        else:
            self.logger.info(
                "====本体模型账本标记同步中==: 项目 %s", model_id
            )

    def _ensure_element_collection(self, client: Any, collection_name: str) -> None:
        """确保指定项目的元素集合存在并已完成加载（账本不创建元素集合）。

        Args:
            client: 当前使用的 Milvus 客户端。
            collection_name: 目标项目的元素集合名。
        Returns:
            None。
        Raises:
            RuntimeError: 元素集合不存在时抛出（创建由 ``vector_store/ontology_store.py`` 负责）。
            Exception: Milvus 查询存在性或加载失败时透传客户端异常。
        """
        if not client.has_collection(collection_name):
            raise RuntimeError(
                f"本体元素集合 {collection_name} 不存在；请先执行本体元数据同步创建集合"
            )
        client.load_collection(collection_name)

    def _resolve_project_collections(self, project_id: str | None) -> list[tuple[str, str]]:
        """解析精确查询的目标集合：指定项目查该项目集合，None 遍历全部配置项目。

        Args:
            project_id: 本体项目 ID；None 表示全部配置项目（管理/运维面的
                聚合查询）。
        Returns:
            ``(项目 ID, 元素集合名)`` 二元组列表，按配置项目顺序排列。
        """
        # target_ids：目标项目列表（指定时单项目；None 时全部配置项目）。
        target_ids = [project_id] if project_id is not None else list(self.config.PROJECT_IDS)
        return [
            (pid, project_collection_name(self.config.COLLECTION_PREFIX, pid))
            for pid in target_ids
        ]

    def list_models(self) -> list[dict]:
        """列举账本集合中的全部本体项目模型行（多项目状态聚合视图）。

        Returns:
            模型字段字典列表（键同 ``get_model`` 返回），按项目 ID（主键）
            升序；集合为空时返回空列表。
        Raises:
            Exception: 集合准备或 Milvus 查询失败时透传客户端异常。
        """
        self.ensure_collection()
        # rows：账本集合全量行（每项目一行，规模 = 项目数，单次查询足够）。
        rows = self._get_client().query(
            collection_name=self.config.LEDGER_COLLECTION_NAME,
            filter="",
            output_fields=list(MODEL_OUTPUT_FIELDS),
            limit=1000,
            consistency_level=LEDGER_READ_CONSISTENCY_LEVEL,
        )
        return sorted(
            (self._project_row(row, MODEL_OUTPUT_FIELDS) for row in rows),
            key=lambda row: row["id"],
        )

    def list_elements(
        self,
        project_id: str | None = None,
        element_type: str | None = None,
        include_disabled: bool = False,
        keyword: str | None = None,
        limit: int | None = None,
        output_fields: tuple[str, ...] | None = None,
    ) -> list[dict]:
        """对按项目独立的元素集合做标量查询，列举本体元素。

        Args:
            project_id: 本体项目 ID；指定时查该项目集合，None 时遍历全部
                配置项目的集合后合并（管理/运维面的聚合列举）。
            element_type: 可选元素类型过滤；为 None 时不过滤类型。
            include_disabled: 是否包含停用元素；默认仅返回启用元素。
            keyword: 可选关键字；按名称或引用码不区分大小写包含过滤。
            limit: 可选返回条数上限（先排序再截断）。
            output_fields: 可选返回字段白名单；None 时取 ``ELEMENT_OUTPUT_FIELDS``
                （管理列表可传精简字段避免拉取大 payload）。
        Returns:
            元素字段字典列表，按 ``id`` 升序。
        Raises:
            RuntimeError: 任一目标元素集合不存在时抛出。
            Exception: Milvus 加载或查询失败时透传客户端异常。
        """
        fields = tuple(output_fields) if output_fields else ELEMENT_OUTPUT_FIELDS
        # query_fields：所需输出字段；关键字过滤需要 name/ref_code 参与查询。
        query_fields = list(fields)
        needle = keyword.strip().lower() if keyword else ""
        if needle:
            for required in ("name", "ref_code"):
                if required not in query_fields:
                    query_fields.append(required)
        client = self._get_client()
        # rows：全部目标集合的命中合并（逐集合查询后统一排序）。
        rows: list[dict] = []
        for pid, collection_name in self._resolve_project_collections(project_id):
            self._ensure_element_collection(client, collection_name)
            # clauses：按条件依次拼接的过滤子句（字符串值写进表达式前完成转义）。
            clauses = [f'model_id == "{escape_expr(pid)}"']
            if element_type is not None:
                clauses.append(f'element_type == "{escape_expr(element_type)}"')
            if not include_disabled:
                clauses.append("enabled == true")
            iterator = client.query_iterator(
                collection_name=collection_name,
                batch_size=self.config.LEDGER_QUERY_BATCH_SIZE,
                filter=" and ".join(clauses),
                output_fields=query_fields,
                consistency_level=LEDGER_READ_CONSISTENCY_LEVEL,
            )
            try:
                while True:
                    batch = iterator.next()
                    if not batch:
                        break
                    for row in batch:
                        if needle and not (
                            needle in str(row.get("name") or "").lower()
                            or needle in str(row.get("ref_code") or "").lower()
                        ):
                            continue
                        rows.append(row)
            finally:
                iterator.close()
        projected = [self._project_row(row, fields) for row in rows]
        projected.sort(key=lambda row: row["id"])
        if limit is not None:
            projected = projected[: max(0, int(limit))]
        return projected

    def get_element(self, project_id: str | None, ref_code: str) -> dict | None:
        """按引用码精确查询单个元素（面向按项目独立的元素集合）。

        Args:
            project_id: 本体项目 ID；指定时查该项目集合，None 时遍历全部
                配置项目集合（命中 0 返回 None，命中多个项目抛歧义错误）。
            ref_code: 平台稳定引用标识。
        Returns:
            元素字段字典（见 ``ELEMENT_OUTPUT_FIELDS``）；不存在时返回 ``None``。
        Raises:
            ValueError: 引用码在多个项目命中且未指定项目时抛出（消息列出
                命中的 ``model_id``，提示需指定 project_id）。
            RuntimeError: 任一目标元素集合不存在时抛出。
            Exception: Milvus 加载或查询失败时透传客户端异常。
        """
        client = self._get_client()
        # matches：各目标集合的命中（每集合 limit=2 用于集合内歧义判定）。
        matches: list[dict] = []
        for pid, collection_name in self._resolve_project_collections(project_id):
            self._ensure_element_collection(client, collection_name)
            # clauses：项目子句 + 引用码子句（值转义后嵌入表达式）。
            clauses = [
                f'model_id == "{escape_expr(pid)}"',
                f'ref_code == "{escape_expr(ref_code)}"',
            ]
            rows = client.query(
                collection_name=collection_name,
                filter=" and ".join(clauses),
                output_fields=list(ELEMENT_OUTPUT_FIELDS),
                limit=2,
                consistency_level=LEDGER_READ_CONSISTENCY_LEVEL,
            )
            if len(rows) > 1:
                # model_ids：命中行来源项目（同集合多行同引用码属数据异常，
                # 与跨项目歧义共用同一文案点名来源）。
                model_ids = sorted({row.get("model_id", "") for row in rows})
                raise ValueError(
                    f"引用码 {ref_code!r} 在多个项目存在（model_id={model_ids}），"
                    "请指定 project_id 后查询"
                )
            if rows:
                matches.append(self._project_row(rows[0], ELEMENT_OUTPUT_FIELDS))
        if len(matches) > 1:
            # model_ids：命中元素来源项目去重列表（跨项目歧义时点名来源）。
            model_ids = sorted({row.get("model_id", "") for row in matches})
            raise ValueError(
                f"引用码 {ref_code!r} 在多个项目存在（model_id={model_ids}），"
                "请指定 project_id 后查询"
            )
        return matches[0] if matches else None

    def delete_model(self, model_id: str) -> None:
        """从账本集合删除指定项目的模型行（项目下线清理用，幂等）。

        Args:
            model_id: 本体项目 ID（账本集合主键；行不存在时删除无效果）。
        Returns:
            None。
        Raises:
            Exception: 集合准备或 Milvus 删除失败时透传客户端异常。
        """
        self.ensure_collection()
        # expression：主键等值过滤（值转义后嵌入表达式）。
        expression = f'id == "{escape_expr(model_id)}"'
        self._get_client().delete(
            collection_name=self.config.LEDGER_COLLECTION_NAME, filter=expression
        )
        self.logger.info("====本体模型账本行删除==: 项目 %s", model_id)
