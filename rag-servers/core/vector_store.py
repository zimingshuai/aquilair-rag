"""RAG 分块在 Milvus 中的存储层：连接、建表、索引维护与写入删除。

主要 Input：分块数据、Milvus 连接参数与索引配置。
主要 Output：已加载的集合句柄、写入/删除结果或实体数量统计。

职责边界（重要）：本模块只负责「存」——集合生命周期（连接/建表/
加载）、稠密+稀疏索引的建立与重建、分块写入与按 doc_id 删除；检索侧
（混合检索、查询期 IVF 参数、重排打分）已移交 ``core/searcher.py``，
本模块不再出现 AnnSearchRequest / WeightedRanker 等查询概念。涉及配置
项及修改位置见 README「配置速查表」（[milvus] 连接段、[retrieval]
索引段）；度量方式与索引类型均来自 config.ini ``[retrieval]``。

索引一致性两道防线（2026-08-27 加固）：
1. 启动即以 ``validate_dense_params`` 全量校验配置，并在存量索引类型/
   度量与配置不一致时按 ``index_mismatch_action`` 处置——``fail_fast``
   抛 ``DenseIndexMismatchError`` 拒绝提供服务（避免把新配置的查询参数
   发给旧索引触发 Milvus metric/param mismatch），``use_existing`` 则由
   searcher 读 ``effective_dense_index()`` 走存量索引真实参数；
2. ``rebuild_dense_index`` 先本地校验、再删旧索引，创建失败自动用旧参数
   回滚重建并重新加载，保证不会出现新旧索引皆不可用的空窗。
"""

from pymilvus import (
    Collection,
    CollectionSchema,
    FieldSchema,
    connections,
    utility,
)

from base.config import Config
from base.create_logger import logger
from core.vector_schema import (
    SPARSE_INDEX,
    build_chunk_fields,
    build_dense_index,
    compute_ivf_params,
    json_list,
    validate_dense_params,
)


# ===========一、模块异常==========
class DenseIndexMismatchError(RuntimeError):
    """存量稠密索引与当前配置不一致且策略为 fail_fast 时抛出。

    Input:
        标准异常消息（含存量与配置的类型/度量对比及修复指引）。
    Return:
        无额外行为，仅用于让调用方区分「配置漂移」与其它 Milvus 故障。
    """


# ===========二、存储层==========
class VectorStore:
    """管理 RAG 分块集合的存储与索引。

    Input:
        ``Config`` 中的 Milvus 连接参数、集合名和建索引参数。
    Return:
        提供连接管理、集合初始化、索引建立重建、写入删除与统计能力；
        集合句柄经 ``get_collection()`` 供 searcher 执行混合检索。
    """

    def __init__(self) -> None:
        """从配置初始化 Milvus 客户端参数。

        Returns:
            None。
        """
        config = Config()
        # 连接属性：主机、端口、数据库、集合和连接别名（[milvus] 段）。
        self.host = config.MILVUS_HOST
        self.port = config.MILVUS_PORT
        self.db_name = config.MILVUS_DATABASE_NAME
        self.collection_name = config.MILVUS_COLLECTION_NAME
        self.logger = logger
        self._alias = "rag_default"
        # 建索引属性（config.ini [retrieval] 调参项）：
        # 度量方式与索引类型；IVF 在 ivf_auto=true 时按实体规模动态计算，
        # NLIST/NPROBE 仅作为手动模式（ivf_auto=false）的取值来源；
        # PQ/HNSW 专属参数仅对应索引类型生效。
        self.metric_type = config.METRIC_TYPE
        self.index_type = config.DENSE_INDEX_TYPE
        self.pq_m = config.PQ_M
        self.pq_bits = config.PQ_BITS
        self.hnsw_m = config.HNSW_M
        self.ef_construction = config.HNSW_EF_CONSTRUCTION
        self.ivf_auto = config.IVF_AUTO
        self.nlist = config.NLIST
        self.nprobe = config.NPROBE
        # IVF 动态规则系数与索引新鲜度/错配处置策略（[retrieval] 段）。
        self.ivf_rule = (
            config.IVF_LIST_SCALE,
            config.IVF_POINTS_PER_LIST,
            config.IVF_MAX_NLIST,
            config.NPROBE_RATIO,
        )
        self.stale_factor = config.IVF_STALE_FACTOR
        self.mismatch_action = config.INDEX_MISMATCH_ACTION
        # 启动即全量校验索引参数：非法配置在触碰 Milvus 之前就报错。
        validate_dense_params(
            self.index_type,
            self.metric_type,
            nlist=None if self.ivf_auto else self.nlist,
            nprobe=None if self.ivf_auto else self.nprobe,
            pq_m=self.pq_m,
            pq_bits=self.pq_bits,
            hnsw_m=self.hnsw_m,
            ef_construction=self.ef_construction,
        )

    def _ivf_params(self, collection: Collection) -> tuple[int, int]:
        """按实体规模与配置系数计算 ``(nlist, nprobe)``。

        Args:
            collection: 目标集合对象（用于读实体规模）。
        Returns:
            动态规则算出的 ``(nlist, nprobe)`` 二元组。
        """
        return compute_ivf_params(self._entity_count(collection), *self.ivf_rule)

    @staticmethod
    def _entity_count(collection: Collection) -> int:
        """读取集合实体数（不强制 flush，容忍轻微滞后）。"""
        try:
            return collection.num_entities
        except Exception as exc:
            logger.warning("====读取实体数失败，按 0 处理==: %s", exc)
            return 0

    # ===========二 A、动态 IVF 索引参数==========
    def _build_nlist(self, collection: Collection) -> int:
        """按模式取建索引用 nlist（动态计算或手动配置值）。

        Args:
            collection: 目标集合对象（动态模式下用于读实体规模）。
        Returns:
            建索引 nlist 数值。
        """
        if not self.ivf_auto:
            return self.nlist
        return self._ivf_params(collection)[0]

    @staticmethod
    def _existing_dense_info(collection: Collection) -> dict | None:
        """读取集合上已建稠密索引的关键信息；未建索引返回 None。

        Args:
            collection: 目标集合对象。
        Returns:
            含 ``index_type``/``metric_type``/``nlist``/``index_name`` 与
            原始参数 ``raw``（回滚重建时按原样复用）的字典。
        """
        for index_obj in getattr(collection, "indexes", []):
            if getattr(index_obj, "field_name", "") != "dense_vector":
                continue
            params = index_obj.params or {}
            params = params if isinstance(params, dict) else {}
            inner = params.get("params")
            inner = inner if isinstance(inner, dict) else {}
            try:
                nlist = int(inner.get("nlist"))
            except (TypeError, ValueError):
                nlist = None
            return {
                "index_type": params.get("index_type"),
                "metric_type": params.get("metric_type"),
                "nlist": nlist,
                "index_name": getattr(index_obj, "index_name", "") or "dense_vector",
                "raw": dict(params),
            }
        return None

    def effective_dense_index(self) -> tuple[str, str]:
        """返回检索侧实际应使用的 ``(索引类型, 度量方式)``。

        存量索引存在时以其真实值为准（配置改动尚未重建时避免把新参数
        发给旧索引）；无索引或读取失败时回退当前配置值。

        Returns:
            ``(index_type, metric_type)`` 二元组。
        """
        try:
            existing = self._existing_dense_info(self.get_collection())
        except Exception as exc:
            self.logger.warning("====读取存量索引失败，按配置取值==: %s", exc)
            existing = None
        if not existing:
            return self.index_type, self.metric_type
        return (
            existing.get("index_type") or self.index_type,
            existing.get("metric_type") or self.metric_type,
        )

    def _dense_index_config(self, collection: Collection) -> dict:
        """按当前配置构造稠密索引参数（供建表与重建共用）。

        Args:
            collection: 目标集合对象（动态 nlist 依赖其实体规模）。
        Returns:
            ``build_dense_index`` 产出的索引配置字典。
        """
        return build_dense_index(
            self.index_type,
            self.metric_type,
            nlist=self._build_nlist(collection),
            pq_m=self.pq_m,
            pq_bits=self.pq_bits,
            hnsw_m=self.hnsw_m,
            ef_construction=self.ef_construction,
        )

    def check_index_freshness(self, collection: Collection) -> tuple[int, int] | None:
        """对比现存稠密索引与配置，不一致时按策略阻断或告警。

        Args:
            collection: 目标集合对象。
        Returns:
            推荐的 ``(nlist, nprobe)``；手动模式下返回 ``None``。
        Raises:
            DenseIndexMismatchError: 索引类型/度量与配置不一致且
                ``index_mismatch_action=fail_fast`` 时抛出。
        """
        existing = self._existing_dense_info(collection)
        if existing is not None and (
            existing.get("index_type") != self.index_type
            or existing.get("metric_type") != self.metric_type
        ):
            self._handle_mismatch(existing)

        if not self.ivf_auto:
            return None
        recommended = self._ivf_params(collection)
        existing_nlist = (existing or {}).get("nlist")
        if existing_nlist is None:
            return recommended
        if existing_nlist > 0 and (
            recommended[0] >= existing_nlist * self.stale_factor
            or existing_nlist >= recommended[0] * self.stale_factor
        ):
            self.logger.warning(
                "====IVF 索引参数过期==: 现存 nlist=%s，按当前规模推荐 %s，"
                "建议调用 rebuild_dense_index() 重建索引",
                existing_nlist,
                recommended[0],
            )
        return recommended

    def _handle_mismatch(self, existing: dict) -> None:
        """按 ``index_mismatch_action`` 处置索引与配置不一致。

        Args:
            existing: ``_existing_dense_info`` 读出的存量索引信息。
        Returns:
            None（``use_existing`` 策略仅告警）。
        Raises:
            DenseIndexMismatchError: ``fail_fast`` 策略下抛出。
        """
        detail = (
            f"存量稠密索引 {existing.get('index_type')}/"
            f"{existing.get('metric_type')} 与配置 {self.index_type}/"
            f"{self.metric_type} 不一致"
        )
        if self.mismatch_action == "fail_fast":
            raise DenseIndexMismatchError(
                f"{detail}：请先执行 vector_store.rebuild_dense_index() 重建索引，"
                "或将 config.ini [retrieval] index_mismatch_action 改为 "
                "use_existing 以存量索引参数继续提供检索"
            )
        self.logger.warning(
            "====%s==: 按 use_existing 策略走存量索引真实参数，"
            "新配置需 rebuild_dense_index() 后生效",
            detail,
        )

    def rebuild_dense_index(self) -> tuple[int, int]:
        """按当前配置重建稠密向量索引（稀疏索引不动）。

        metric_type / dense_index_type / 各家族专属参数改动后，
        调用本方法使其在现存集合上生效。

        Returns:
            重建后生效的 ``(nlist, nprobe)``；nprobe 与查询期口径一致
            （ivf_auto=true 取动态值，false 取配置手动值），
            非 IVF 家族的 nprobe 仅作日志参考。
        Raises:
            ValueError: 新参数本地校验不通过（此时未触碰任何索引）。
            Exception: 索引创建失败时透传 Milvus 客户端异常（已先用旧参数
                回滚重建，存量检索能力不受影响）。
        """
        collection = self.get_collection()
        #   1. 先本地全量校验并构造新参数：非法配置在删旧索引前就报错
        dense_config = self._dense_index_config(collection)
        query_nprobe = self._effective_nprobe(collection)
        previous = self._existing_dense_info(collection)

        #   2. 释放加载态后删除旧稠密索引
        try:
            collection.release()
        except Exception as exc:
            self.logger.warning("====释放集合失败（继续重建）==: %s", exc)
        if previous is not None:
            collection.drop_index(index_name=previous["index_name"])
            self.logger.info("====旧稠密索引已删除==: %s", previous["index_name"])

        #   3. 以新参数重建并重新加载；失败则用旧参数回滚
        try:
            collection.create_index("dense_vector", dense_config)
            collection.load()
        except Exception as exc:
            self.logger.error("====新稠密索引创建失败，开始回滚==: %s", exc)
            self._rollback_dense_index(collection, previous)
            raise
        self.logger.info(
            "====稠密索引重建完成==: %s（%s），实体 %s 条，nlist=%s，查询期 nprobe=%s",
            dense_config["index_type"],
            dense_config["metric_type"],
            self._entity_count(collection),
            dense_config["params"].get("nlist", "-"),
            query_nprobe,
        )
        return dense_config["params"].get("nlist", 0), query_nprobe

    def _effective_nprobe(self, collection: Collection) -> int:
        """取与查询期一致的 nprobe（动态模式算、手动模式用配置值）。

        Args:
            collection: 目标集合对象。
        Returns:
            查询期实际生效的 nprobe；非 IVF 家族返回配置值仅作参考。
        """
        if self.ivf_auto and self.index_type.startswith("IVF"):
            return self._ivf_params(collection)[1]
        return self.nprobe

    def _rollback_dense_index(
        self, collection: Collection, previous: dict | None
    ) -> None:
        """新索引创建失败后按旧参数回滚重建并重新加载。

        Args:
            collection: 目标集合对象。
            previous: 旧索引信息；``None`` 表示原本就无索引，无需回滚。
        Returns:
            None（回滚本身失败只告警，原始异常由调用方抛出）。
        """
        if previous is None:
            self.logger.warning("====原集合无稠密索引，无可回滚参数==")
            return
        try:
            collection.create_index("dense_vector", previous["raw"])
            collection.load()
            self.logger.info(
                "====已回滚至旧稠密索引==: %s（%s）",
                previous.get("index_type"),
                previous.get("metric_type"),
            )
        except Exception as exc:
            self.logger.error(
                "====回滚旧稠密索引失败，集合当前无稠密索引，需人工重建==: %s", exc
            )

    # ===========三、连接与集合管理==========
    def connect(self) -> str:
        """连接 Milvus 数据库。

        Returns:
            本客户端使用的 Milvus 连接别名。
        Raises:
            Exception: Milvus 连接失败时透传客户端异常。
        """
        connections.connect(
            alias=self.alias,
            host=self.host,
            port=self.port,
            db_name=self.db_name,
        )
        return self.alias

    @property
    def alias(self) -> str:
        """返回 Milvus 连接别名。

        Returns:
            当前客户端的连接别名。
        """
        return self._alias

    def disconnect(self) -> None:
        """断开 Milvus 连接。

        Returns:
            None。
        """
        try:
            connections.disconnect(self.alias)
        except Exception as exc:
            self.logger.warning("====断开 Milvus 连接失败==: %s", exc)

    def _fields(self) -> list[FieldSchema]:
        """获取 RAG 分块集合字段 Schema。

        Returns:
            由 ``vector_schema`` 定义的字段列表。
        """
        return build_chunk_fields()

    def create_collection_if_not_exists(self) -> Collection:
        """获取现有集合或创建并加载新集合。

        新建集合按当前规模动态计算 nlist；已存在的集合做参数新鲜度
        检查并在偏差过大时告警（不自动重建）。

        Returns:
            已加载的 RAG 分块集合。
        Raises:
            Exception: 集合或索引创建失败时透传 Milvus 客户端异常。
        """
        if utility.has_collection(self.collection_name, using=self.alias):
            collection = Collection(self.collection_name, using=self.alias)
            if not collection.indexes:
                # 存量集合无索引（如中途删除过）：补建稠密+稀疏索引
                self._ensure_indexes(collection)
            else:
                self.check_index_freshness(collection)
            return collection

        schema = CollectionSchema(
            self._fields(), description="rag chunks (dense+sparse hybrid)"
        )
        collection = Collection(self.collection_name, schema=schema, using=self.alias)
        self._ensure_indexes(collection)
        self.logger.info("====Milvus 集合准备完成==: %s", self.collection_name)
        return collection

    def _ensure_indexes(self, collection: Collection) -> None:
        """为集合创建稠密与稀疏索引并加载。

        稠密索引的 nlist 在 ivf_auto 模式下按实体规模动态计算
        （空集合走保守默认）。

        Args:
            collection: 目标集合对象。
        Returns:
            None。
        """
        nlist = self._build_nlist(collection)
        dense_index = self._dense_index_config(collection)
        collection.create_index("dense_vector", dense_index)
        collection.create_index("sparse_vector", SPARSE_INDEX)
        collection.load()
        self.logger.info(
            "====Milvus 集合索引准备完成==: %s（nlist=%s）",
            self.collection_name,
            nlist,
        )

    def get_collection(self) -> Collection:
        """获取当前配置的 RAG 分块集合。

        Returns:
            绑定当前连接别名的集合对象（供 searcher 执行混合检索）。
        """
        return Collection(self.collection_name, using=self.alias)

    def flush(self) -> None:
        """将集合待处理数据持久化。

        Returns:
            None。
        Raises:
            Exception: Milvus 刷新失败时透传客户端异常。
        """
        self.get_collection().flush()

    # ===========四、分块写入与删除==========
    def insert_chunks(self, rows: list[dict]) -> list:
        """批量写入分块。

        Args:
            rows: 分块字典列表。``id`` 为主键；``dense_vector`` 和
                ``sparse_vector`` 为检索向量；``text``、``parent_id``、
                ``parent_content`` 为文本结构；``knowledge_id``、``doc_id``、
                ``object_key``、``content_hash`` 为溯源字段；``source``、
                ``title``、``timestamp`` 为业务元数据。
        Returns:
            Milvus 返回的主键列表；输入为空时返回空列表。
        Raises:
            Exception: Milvus 写入失败时透传客户端异常。
        """
        if not rows:
            return []
        collection = self.get_collection()
        insert_result = collection.insert(rows)
        self.logger.info("====Milvus 分块写入完成==: %s 条", len(rows))
        return insert_result.primary_keys

    def delete_by_doc_id(self, doc_id: str):
        """删除指定文档的全部分块。

        Args:
            doc_id: 稳定文档标识。
        Returns:
            Milvus 删除结果。
        Raises:
            Exception: Milvus 删除失败时透传客户端异常。
        """
        collection = self.get_collection()
        expression = f'doc_id == "{doc_id}"'
        delete_result = collection.delete(expression)
        self.logger.info("====Milvus 文档向量删除完成==: %s", doc_id)
        return delete_result

    def delete_by_ids(self, chunk_ids: list[str]):
        """按主键列表删除分块。

        Args:
            chunk_ids: 待删除的分块主键列表。
        Returns:
            Milvus 删除结果；输入为空时返回 ``None``。
        Raises:
            Exception: Milvus 删除失败时透传客户端异常。
        """
        if not chunk_ids:
            return
        collection = self.get_collection()
        expression = f"id in {json_list(chunk_ids)}"
        delete_result = collection.delete(expression)
        self.logger.info("====Milvus 分块删除完成==: %s 条", len(chunk_ids))
        return delete_result

    def count(self) -> int:
        """统计集合实体数量。

        Returns:
            刷新集合后的实体总数。
        """
        collection = self.get_collection()
        collection.flush()
        return collection.num_entities


# ===========五、模块导出==========
# 包级单例
vector_store = VectorStore()
