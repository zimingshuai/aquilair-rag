"""本体模型账本与元素精确查询的 Milvus 读写封装（MilvusClient 接口）。

主要 Input：本体项目模型行（项目 ID、名称、平台地址、修订号、元素数、
快照哈希）与元素精确查询条件（项目 ID、元素类型、启用开关、引用码）。
主要 Output：模型账本行、失败标记结果、账本行删除与元素列举 / 单元素
详情（元素精确查询面向按项目独立的元素集合）。

集合布局：模型账本集合共享（每项目一行）；元素集合按项目物理隔离，
集合名 = ``[ontology] collection_prefix`` 前缀 + 项目 ID 规范化（命名
单一来源 ``ontology.schema.project_collection_name``）——同名/同引用码的
元素绝不超过项目边界互相混入。跨项目精确查询按配置项目逐集合查询后
合并。设计约束（两条 Milvus 事实限制）：
1. Milvus 集合必须至少有一个向量字段——账本集合的 ``placeholder_vector``
   仅用于满足该约束，永不用于检索，写入时固定 ``[0.0, 0.0]`` 并建 FLAT + IP 索引；
2. 工作区模型快照约 370 KB，超过 JSON 字段单行大小上限——账本不保存快照。
"""

from datetime import datetime, timezone
from typing import Any

from pymilvus import CollectionSchema, DataType, FieldSchema, MilvusClient
from pymilvus.milvus_client.index import IndexParams

from base.config import Config
from base.create_logger import logger
from core.filters import escape_expr
from ontology.config import OntologyConfig
from ontology.schema import project_collection_name


# ===========一、模块常量==========
# ONTOLOGY_STATUS_INGESTED：成功入库后写入账本的状态值。
ONTOLOGY_STATUS_INGESTED = "ingested"
# ONTOLOGY_STATUS_FAILED：同步失败后写入账本的状态值。
ONTOLOGY_STATUS_FAILED = "failed"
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
# PLACEHOLDER_VECTOR_FIELD：占位向量字段名——仅用于满足 Milvus
# 「集合必须至少有一个向量字段」的约束，永不用于检索，写入固定 [0.0, 0.0]。
PLACEHOLDER_VECTOR_FIELD = "placeholder_vector"
# PLACEHOLDER_VECTOR_DIM：占位向量的维度（固定 2 维）。Milvus 服务端要求稠密
# 向量维度落在 2~32768 之间，1 维会被拒绝（create_collection 报 invalid dimension）。
PLACEHOLDER_VECTOR_DIM = 2
# PLACEHOLDER_VECTOR_VALUE：每次写入占位向量字段的固定取值。
PLACEHOLDER_VECTOR_VALUE = [0.0, 0.0]
# PLACEHOLDER_INDEX_TYPE / PLACEHOLDER_METRIC_TYPE：占位向量的索引类型与度量
# （FLAT + IP，仅保证集合可加载，不参与任何相似度检索）。
PLACEHOLDER_INDEX_TYPE = "FLAT"
PLACEHOLDER_METRIC_TYPE = "IP"
# LEDGER_COLLECTION_DESCRIPTION：账本集合的说明文本（建集合时写入）。
LEDGER_COLLECTION_DESCRIPTION = "ontology model ledger (placeholder vector only)"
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
    "content",
    "payload",
    "content_hash",
    "timestamp",
)
# QUERY_ITERATOR_BATCH_SIZE：元素全量列举的查询迭代器单批条数。
QUERY_ITERATOR_BATCH_SIZE = 1000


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
        FieldSchema(
            name=PLACEHOLDER_VECTOR_FIELD, dtype=DataType.FLOAT_VECTOR, dim=PLACEHOLDER_VECTOR_DIM
        ),
    ]


# ===========三、Milvus 账本==========
class OntologyLedger:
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
            config: 本体配置；缺省按 ``OntologyConfig()`` 从 config.ini 读取。
            client: 注入的 MilvusClient 替身；缺省首次使用时惰性创建。
        Returns:
            None。
        """
        self.config = config or OntologyConfig()
        # _client：Milvus 客户端；注入替身时直接复用，缺省惰性构造真实客户端。
        self._client: Any | None = client
        self.logger = logger

    def _get_client(self) -> Any:
        """获取 Milvus 客户端（缺省惰性创建真实客户端）。

        Returns:
            注入的客户端替身或真实 ``MilvusClient`` 实例。
        Raises:
            Exception: 真实客户端创建或连接失败时透传客户端异常。
        """
        if self._client is None:
            # conf：全局连接配置（仅取 Milvus 地址与端口；database 用本体段值）。
            conf = Config()
            self._client = MilvusClient(
                uri=f"http://{conf.MILVUS_HOST}:{conf.MILVUS_PORT}",
                db_name=self.config.DATABASE_NAME,
                timeout=self.config.TIMEOUT_SECONDS,
            )
        return self._client

    def ensure_collection(self) -> None:
        """确保账本集合存在且字段与定义一致，并加载集合（幂等）。

        Returns:
            None。
        Raises:
            RuntimeError: 现存集合字段名集合或字段 dtype 与定义不一致时抛出
                （提示删除集合重建）。
            Exception: Milvus 查询、建集合、建索引或加载失败时透传。
        """
        client = self._get_client()
        # collection_name：账本集合名（取自 [ontology] ledger_collection_name）。
        collection_name = self.config.LEDGER_COLLECTION_NAME
        if not client.has_collection(collection_name):
            # index_params：占位向量索引（FLAT + IP），与 schema 一并交给
            # create_collection 创建，避免额外建索引调用。
            index_params = IndexParams()
            index_params.add_index(
                field_name=PLACEHOLDER_VECTOR_FIELD,
                index_type=PLACEHOLDER_INDEX_TYPE,
                metric_type=PLACEHOLDER_METRIC_TYPE,
            )
            schema = CollectionSchema(
                build_ledger_fields(), description=LEDGER_COLLECTION_DESCRIPTION
            )
            client.create_collection(
                collection_name=collection_name, schema=schema, index_params=index_params
            )
            self.logger.info("====本体账本集合创建完成==: %s", collection_name)
        else:
            # info：describe_collection 返回的现存集合描述（fields 为字段描述列表）。
            info = client.describe_collection(collection_name)
            self._check_schema_fields(collection_name, info.get("fields", []))
        client.load_collection(collection_name)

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
                f"本体账本集合 {collection_name} 字段与定义不一致："
                f"缺少的字段={missing}，多出的字段={extra}；请删除集合重建"
            )
        for definition in expected_fields:
            existing_type = existing_types[definition.name]
            if existing_type != definition.dtype:
                raise RuntimeError(
                    f"本体账本集合 {collection_name} 字段 {definition.name} "
                    f"类型与定义不一致：现存 {getattr(existing_type, 'name', existing_type)}，"
                    f"定义 {definition.dtype.name}；请删除集合重建"
                )

    @staticmethod
    def _project_row(row: dict, fields: tuple[str, ...]) -> dict:
        """按输出字段白名单裁剪一行结果（只保留契约字段）。

        Args:
            row: Milvus 查询返回的原始行字典。
            fields: 需要保留的输出字段元组。
        Returns:
            仅含白名单字段的新字典。
        """
        return {field: row.get(field) for field in fields}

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
        # truncated_msg：截断后的失败原因，避免超长异常文本超出字段上限。
        truncated_msg = error_msg[:ERROR_MSG_MAX_LENGTH]
        # existing：现有账本行（None 时按「行不存在」的默认值补齐，统一走
        # 保留式写入：状态改失败、原因与更新时间刷新，其余字段取现值）。
        existing = self.get_model(model_id) or {
            "name": "",
            "platform_url": platform_url,
            "revision": 0,
            "element_count": 0,
            "content_hash": "",
            "synced_at": "",
        }
        # now：本次失败标记的更新时间（ISO 8601 UTC 字符串）。
        now = datetime.now(timezone.utc).isoformat()
        # row：失败态账本行（行已存在时保留原修订号 / 哈希 / 计数 / 名称 / 同步时间）。
        row = {
            "id": model_id,
            "name": existing.get("name", ""),
            "platform_url": existing.get("platform_url", platform_url),
            "revision": existing.get("revision", 0),
            "status": ONTOLOGY_STATUS_FAILED,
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
        self.logger.info("====本体模型账本标记失败==: 项目 %s", model_id)

    def _ensure_element_collection(self, client: Any, collection_name: str) -> None:
        """确保指定项目的元素集合存在并已完成加载（账本不创建元素集合）。

        Args:
            client: 当前使用的 Milvus 客户端。
            collection_name: 目标项目的元素集合名。
        Returns:
            None。
        Raises:
            RuntimeError: 元素集合不存在时抛出（创建由 ``ontology/store.py`` 负责）。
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
    ) -> list[dict]:
        """对按项目独立的元素集合做标量查询，列举本体元素。

        Args:
            project_id: 本体项目 ID；指定时查该项目集合，None 时遍历全部
                配置项目的集合后合并（管理/运维面的聚合列举）。
            element_type: 可选元素类型过滤；为 None 时不过滤类型。
            include_disabled: 是否包含停用元素；默认仅返回启用元素。
        Returns:
            元素字段字典列表（见 ``ELEMENT_OUTPUT_FIELDS``），按 ``id`` 升序。
        Raises:
            RuntimeError: 任一目标元素集合不存在时抛出。
            Exception: Milvus 加载或查询失败时透传客户端异常。
        """
        client = self._get_client()
        # rows：全部目标集合的命中合并（逐集合查询后统一排序）。
        rows: list[dict] = []
        for pid, collection_name in self._resolve_project_collections(project_id):
            self._ensure_element_collection(client, collection_name)
            # clauses：按条件依次拼接的过滤子句（字符串值写进表达式前完成
            # 转义；项目子句恒携带——单集合语义上的隔离冗余但无害）。
            clauses = [f'model_id == "{escape_expr(pid)}"']
            if element_type is not None:
                clauses.append(f'element_type == "{escape_expr(element_type)}"')
            if not include_disabled:
                clauses.append("enabled == true")
            iterator = client.query_iterator(
                collection_name=collection_name,
                batch_size=QUERY_ITERATOR_BATCH_SIZE,
                filter=" and ".join(clauses),
                output_fields=list(ELEMENT_OUTPUT_FIELDS),
            )  # 迭代器按批拉取，避免单次查询结果过大
            try:
                while True:
                    batch = iterator.next()
                    if not batch:
                        break
                    rows.extend(batch)
            finally:
                iterator.close()
        projected = [self._project_row(row, ELEMENT_OUTPUT_FIELDS) for row in rows]
        projected.sort(key=lambda row: row["id"])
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
