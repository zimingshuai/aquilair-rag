"""本体元数据元素在 Milvus 中的存储层：集合生命周期、索引一致性与写入删除检索。

主要 Input：本体元素行（双向量 + 结构化载荷）、索引/检索参数与标量过滤表达式。
主要 Output：已加载的集合句柄、写入/删除结果与混合检索命中列表。

职责边界：本模块只负责「存与取」——复用 ``core/vector_store`` 的连接，
集合初始化（含字段与索引一致性的 fail-fast 校验）、元素写入、按项目
删除、混合检索委托（``core.hybrid_search``）与计数；元素生成、同步
编排、检索编排不在本模块。全部配置（集合名、索引与融合参数）由调用方
注入，构造函数不设业务默认值；集合结构或索引与定义/配置不一致时抛错
拒绝服务，不做任何「沿用现状继续跑」的降级路径。
"""

from pymilvus import Collection, CollectionSchema, DataType, utility

from base.config import Config
from base.create_logger import logger
from core.filters import escape_expr
from core.hybrid_search import execute_hybrid_search
from core.vector_schema import (
    DENSE_DIM,
    SPARSE_INDEX,
    build_dense_index,
    build_dense_search_param,
    validate_dense_params,
)
from core.vector_store import vector_store
from ontology.config import OntologyConfig
from ontology.schema import (
    DEFINITION_FIELDS,
    ONTOLOGY_OUTPUT_FIELDS,
    SCALAR_INDEXED_FIELDS,
    SCALAR_INDEX_TYPE,
    build_ontology_fields,
)


# ===========一、模块异常==========
class OntologySchemaMismatchError(RuntimeError):
    """本体元数据集合现存字段与定义不一致时抛出，调用方需删除集合重建。"""


class OntologyIndexMismatchError(RuntimeError):
    """本体元数据集合现存索引与配置不一致时抛出，调用方需删除集合重建。"""


# ===========二、存储层==========
class OntologyStore:
    """管理本体元数据集合的存储、索引一致性校验与混合检索。

    Input:
        集合名与索引/融合检索参数（全部必填、无默认值，值由调用方从
        config.ini 取出注入）。
    Return:
        提供集合初始化（字段/索引一致性 fail-fast 校验）、元素写入、
        按项目删除、双向量混合检索委托与实体计数能力。
    """

    def __init__(
        self,
        collection_name: str,
        index_type: str,
        metric_type: str,
        nlist: int | None,
        nprobe: int | None,
        hnsw_m: int | None,
        hnsw_ef_construction: int | None,
        hnsw_ef: int | None,
        fusion_strategy: str,
        dense_weight: float,
        sparse_weight: float,
        rrf_k: int,
    ) -> None:
        """校验并保存索引与检索配置（fail-fast，不触碰 Milvus）。

        Args:
            collection_name: 本体元数据集合名。
            index_type: 稠密索引类型（IVF_FLAT / HNSW 等，FLAT 时家族参数传 None）。
            metric_type: 稠密向量度量方式（IP / COSINE / L2）。
            nlist: IVF 族聚类中心数；FLAT/HNSW 传 None。
            nprobe: IVF 族查询簇数（须 ≤ nlist）；FLAT/HNSW 传 None。
            hnsw_m: HNSW 每节点连接数；非 HNSW 传 None。
            hnsw_ef_construction: HNSW 建图候选队列长度；非 HNSW 传 None。
            hnsw_ef: HNSW 查询候选队列长度；非 HNSW 传 None。
            fusion_strategy: 融合策略名（rrf / weighted）。
            dense_weight: 稠密向量召回分数的融合权重。
            sparse_weight: 稀疏向量召回分数的融合权重。
            rrf_k: RRF 倒数排名融合的平滑常数 k。
        Returns:
            None。
        Raises:
            ValueError: 索引类型、度量方式或家族专属参数非法时抛出。
        """
        #   1. 启动即全量校验：仅校验与索引类型相关的参数族，非法配置在
        #      触碰 Milvus 之前就报错（对齐 vector_store 的做法）。
        # is_ivf / is_hnsw：按索引家族决定是否携带专属参数参与校验。
        is_ivf = index_type.startswith("IVF")
        is_hnsw = index_type == "HNSW"
        validate_dense_params(
            index_type,
            metric_type,
            nlist=nlist if is_ivf else None,
            nprobe=nprobe if is_ivf else None,
            hnsw_m=hnsw_m if is_hnsw else None,
            ef_construction=hnsw_ef_construction if is_hnsw else None,
        )
        #   2. 保存配置为同名大写属性（全部来自调用方注入，无业务默认值）。
        self.COLLECTION_NAME = collection_name
        self.INDEX_TYPE = index_type
        self.METRIC_TYPE = metric_type
        self.NLIST = nlist
        self.NPROBE = nprobe
        self.HNSW_M = hnsw_m
        self.HNSW_EF_CONSTRUCTION = hnsw_ef_construction
        self.HNSW_EF = hnsw_ef
        self.FUSION_STRATEGY = fusion_strategy
        self.DENSE_WEIGHT = dense_weight
        self.SPARSE_WEIGHT = sparse_weight
        self.RRF_K = rrf_k
        self.logger = logger

    @classmethod
    def from_config(cls, config: OntologyConfig) -> "OntologyStore":
        """按本体配置与全局 ``[retrieval]`` 融合参数构造存储层（统一构造入口）。

        集合名与索引参数取自 ``[ontology]`` 段，融合四参数（策略 / 权重 /
        k）取自全局 ``Config()`` 的 ``[retrieval]`` 段；同步编排
        （``ontology/indexer.py``）与检索编排（``ontology/retriever.py``）
        共用本入口，保证两侧构造出的存储层参数口径一致。

        Args:
            config: 本体配置实例（集合名与索引参数来源）。
        Returns:
            注入全部参数的 ``OntologyStore`` 实例。
        Raises:
            ValueError: 索引类型、度量方式或家族专属参数非法时抛出。
        """
        # conf：全局配置实例（方法内实例化，融合参数取自 [retrieval] 段）。
        conf = Config()
        return cls(
            collection_name=config.COLLECTION_NAME,
            index_type=config.DENSE_INDEX_TYPE,
            metric_type=config.METRIC_TYPE,
            nlist=config.NLIST,
            nprobe=config.NPROBE,
            hnsw_m=config.HNSW_M,
            hnsw_ef_construction=config.HNSW_EF_CONSTRUCTION,
            hnsw_ef=config.HNSW_EF,
            fusion_strategy=conf.FUSION_STRATEGY,
            dense_weight=conf.DENSE_WEIGHT,
            sparse_weight=conf.SPARSE_WEIGHT,
            rrf_k=conf.RRF_K,
        )

    def ensure_collection(self) -> Collection:
        """获取已加载的本体元数据集合；不存在则按定义创建并建索引。

        复用 ``core/vector_store`` 的连接别名（连接幂等）。集合已存在时
        先做字段一致性校验（名称/类型/维度漂移抛
        ``OntologySchemaMismatchError``）；无索引则补建，有索引则做向量
        索引一致性检查（不一致抛 ``OntologyIndexMismatchError``），随后
        幂等补建缺失的标量过滤索引（半建状态自愈，不触发 load）。

        Returns:
            已加载的本体元数据集合对象。
        Raises:
            OntologySchemaMismatchError: 现存集合字段与定义不一致。
            OntologyIndexMismatchError: 现存向量索引与配置不一致。
            Exception: Milvus 连接、集合或索引创建失败时透传客户端异常。
        """
        #   1. 复用现有连接（幂等），后续调用全部携带该别名。
        vector_store.connect()
        alias = vector_store.alias
        if utility.has_collection(self.COLLECTION_NAME, using=alias):
            #   2. 集合已存在：先字段一致性校验，再按索引状态走校验或补建。
            collection = Collection(self.COLLECTION_NAME, using=alias)
            self._check_schema(collection)
            if not collection.indexes:
                self._ensure_indexes(collection)
            else:
                self._check_indexes(collection)
                # 向量索引一致时标量索引仍可能缺失（建索引中断的半建
                # 状态）：幂等补建，不重复加载集合。
                self._ensure_scalar_indexes(collection)
            return collection
        #   3. 集合不存在：按定义字段创建，随后建立全部索引并加载。
        schema = CollectionSchema(
            build_ontology_fields(),
            description="ontology metadata elements (dense+sparse hybrid)",
        )
        collection = Collection(self.COLLECTION_NAME, schema=schema, using=alias)
        self._ensure_indexes(collection)
        self.logger.info("====本体元数据集合准备完成==: %s", self.COLLECTION_NAME)
        return collection

    def _check_schema(self, collection: Collection) -> None:
        """校验现存集合字段与定义完全一致（缺一、多一、类型或维度漂移都不一致）。

        字段名集合一致后按定义顺序逐字段比较 dtype，``dense_vector``
        额外比较 dim 等于 ``DENSE_DIM``；VARCHAR 的 max_length 不比较
        ——放宽长度上限属兼容变更，不应因此拒绝服务。

        Args:
            collection: 现存集合对象。
        Returns:
            None。
        Raises:
            OntologySchemaMismatchError: 缺少定义字段、存在未定义字段、
                字段类型漂移或稠密维度漂移时抛出。
        """
        # existing_fields：现存集合字段名 → FieldSchema 映射。
        existing_fields = {field.name: field for field in collection.schema.fields}
        # required_names：期望字段全集（结构字段 + 业务定义字段）。
        required_names = {
            "id",
            "dense_vector",
            "sparse_vector",
            "timestamp",
            *DEFINITION_FIELDS,
        }
        missing = sorted(required_names - existing_fields.keys())
        extra = sorted(existing_fields.keys() - required_names)
        if missing or extra:
            raise OntologySchemaMismatchError(
                f"本体元数据集合 {self.COLLECTION_NAME} 字段与定义不一致："
                f"缺少的字段={missing}，多出的字段={extra}；请删除集合重建"
            )
        #   1. 字段名一致：按定义逐字段比较类型；消息中类型名取枚举 name。
        for definition_field in build_ontology_fields():
            existing_field = existing_fields[definition_field.name]
            if existing_field.dtype != definition_field.dtype:
                raise OntologySchemaMismatchError(
                    f"本体元数据集合 {self.COLLECTION_NAME} 字段 "
                    f"{definition_field.name} 类型与定义不一致：现存 "
                    f"{DataType(existing_field.dtype).name}，定义 "
                    f"{DataType(definition_field.dtype).name}；请删除集合重建"
                )
            if definition_field.name != "dense_vector":
                continue
            #   2. 稠密向量额外校验 dim 必须等于 DENSE_DIM。
            existing_dim = existing_field.params.get("dim")
            if existing_dim != DENSE_DIM:
                raise OntologySchemaMismatchError(
                    f"本体元数据集合 {self.COLLECTION_NAME} 字段 dense_vector "
                    f"维度与定义不一致：现存 dim={existing_dim}，"
                    f"定义 dim={DENSE_DIM}；请删除集合重建"
                )

    def _ensure_indexes(self, collection: Collection) -> None:
        """为集合建立稠密、稀疏与标量过滤索引并加载。

        Args:
            collection: 目标集合对象。
        Returns:
            None。
        Raises:
            ValueError: 索引参数非法时透传 ``build_dense_index`` 校验异常。
            Exception: Milvus 建索引或加载失败时透传客户端异常。
        """
        # dense_index：稠密向量索引配置（内部会再走一次参数全量校验）。
        dense_index = build_dense_index(
            self.INDEX_TYPE,
            self.METRIC_TYPE,
            nlist=self.NLIST,
            hnsw_m=self.HNSW_M,
            ef_construction=self.HNSW_EF_CONSTRUCTION,
        )
        collection.create_index("dense_vector", dense_index)
        collection.create_index("sparse_vector", SPARSE_INDEX)
        # 标量过滤字段按定义全集建倒排索引（BOOL 字段 enabled 不建索引）。
        self._ensure_scalar_indexes(collection)
        collection.load()
        self.logger.info(
            "====本体元数据集合索引准备完成==: %s（%s/%s）",
            self.COLLECTION_NAME,
            self.INDEX_TYPE,
            self.METRIC_TYPE,
        )

    def _ensure_scalar_indexes(self, collection: Collection) -> None:
        """对 ``SCALAR_INDEXED_FIELDS`` 中缺失的标量字段幂等补建倒排索引。

        标量索引只影响过滤性能、不影响正确性，因此缺失时补建而不是
        抛错；已建的字段跳过，保证重复调用幂等。

        Args:
            collection: 目标集合对象。
        Returns:
            None。
        Raises:
            Exception: Milvus 建索引失败时透传客户端异常。
        """
        # indexed_fields：集合上已建索引的字段名集合。
        indexed_fields = {
            getattr(index_obj, "field_name", "") for index_obj in collection.indexes
        }
        for field_name in SCALAR_INDEXED_FIELDS:
            if field_name in indexed_fields:
                continue
            collection.create_index(field_name, {"index_type": SCALAR_INDEX_TYPE})
            self.logger.info("====本体元数据标量索引建立==: %s", field_name)

    def _check_indexes(self, collection: Collection) -> None:
        """校验现存索引与配置一致（不一致 fail-fast，不降级继续跑）。

        读取方式对齐 ``vector_store._existing_dense_info``：从索引对象的
        ``params`` 顶层取 index_type / metric_type，从嵌套 ``params``
        取 nlist。

        Args:
            collection: 现存集合对象。
        Returns:
            None。
        Raises:
            OntologyIndexMismatchError: 稠密索引缺失、类型/度量/nlist 与
                配置不一致或稀疏索引缺失时抛出。
        """
        # dense_info：现存稠密索引关键信息；has_sparse：稀疏索引是否在。
        dense_info: dict | None = None
        has_sparse = False
        for index_obj in collection.indexes:
            field_name = getattr(index_obj, "field_name", "")
            if field_name == "dense_vector":
                params = index_obj.params or {}
                params = params if isinstance(params, dict) else {}
                inner = params.get("params")
                inner = inner if isinstance(inner, dict) else {}
                try:
                    existing_nlist = int(inner.get("nlist"))
                except (TypeError, ValueError):
                    existing_nlist = None
                dense_info = {
                    "index_type": params.get("index_type"),
                    "metric_type": params.get("metric_type"),
                    "nlist": existing_nlist,
                }
            elif field_name == "sparse_vector":
                has_sparse = True

        if dense_info is None:
            raise OntologyIndexMismatchError(
                f"本体元数据集合 {self.COLLECTION_NAME} 缺少 dense_vector 索引；"
                "请删除集合重建"
            )
        if (
            dense_info["index_type"] != self.INDEX_TYPE
            or dense_info["metric_type"] != self.METRIC_TYPE
        ):
            raise OntologyIndexMismatchError(
                f"本体元数据集合 {self.COLLECTION_NAME} 稠密索引与配置不一致："
                f"现存 {dense_info['index_type']}/{dense_info['metric_type']}，"
                f"配置 {self.INDEX_TYPE}/{self.METRIC_TYPE}；请删除集合重建"
            )
        if self.INDEX_TYPE.startswith("IVF") and dense_info["nlist"] != self.NLIST:
            raise OntologyIndexMismatchError(
                f"本体元数据集合 {self.COLLECTION_NAME} 稠密索引 nlist 与配置不一致："
                f"现存 nlist={dense_info['nlist']}，配置 nlist={self.NLIST}；"
                "请删除集合重建"
            )
        if not has_sparse:
            raise OntologyIndexMismatchError(
                f"本体元数据集合 {self.COLLECTION_NAME} 缺少 sparse_vector 索引；"
                "请删除集合重建"
            )

    # ===========三、写入删除与检索==========
    def get_collection(self) -> Collection:
        """获取当前配置的本体元数据集合。

        Returns:
            绑定共享连接别名的集合对象。
        """
        return Collection(self.COLLECTION_NAME, using=vector_store.alias)

    def insert(self, rows: list[dict]) -> int:
        """批量写入本体元素行。

        Args:
            rows: 元素字典列表；``id`` 为主键，含双向量与全部定义字段。
        Returns:
            实际写入条数；空列表直接返回 0 且不触碰集合。
        Raises:
            Exception: Milvus 写入或刷新失败时透传客户端异常。
        """
        if not rows:
            return 0
        collection = self.get_collection()
        collection.insert(rows)
        collection.flush()
        self.logger.info("====本体元数据写入完成==: %s 条", len(rows))
        return len(rows)

    def delete_by_model(self, model_id: str) -> None:
        """删除指定本体项目的全部元素行。

        Args:
            model_id: 本体项目 ID（嵌入表达式前完成转义）。
        Returns:
            None。
        Raises:
            Exception: Milvus 删除失败时透传客户端异常。
        """
        collection = self.get_collection()
        expression = f'model_id == "{escape_expr(model_id)}"'
        collection.delete(expression)
        self.logger.info("====本体元数据按项目清理完成==: %s", model_id)

    def search(
        self,
        dense_vec: list[float],
        sparse_vec: dict[int, float],
        limit: int,
        expr: str | None = None,
    ) -> list[dict]:
        """按双向量混合检索本体元素（委托共享检索力学）。

        Args:
            dense_vec: 查询稠密向量。
            sparse_vec: ``{词元索引: 权重}`` 格式的查询稀疏向量。
            limit: 单路召回数量上限。
            expr: 可选的 Milvus 标量过滤表达式，两路请求共用。
        Returns:
            命中列表，每项为 ``{"id", "score", "entity"}``，原样透传
            ``core.hybrid_search.execute_hybrid_search`` 的结果。
        Raises:
            Exception: Milvus 检索失败时透传客户端异常。
        """
        # dense_param：查询期稠密参数（IVF 取 nprobe / HNSW 取 ef / FLAT 为空）。
        dense_param = build_dense_search_param(
            self.INDEX_TYPE, limit, nprobe=self.NPROBE, hnsw_ef=self.HNSW_EF
        )
        return execute_hybrid_search(
            self.get_collection(),
            dense_vec,
            sparse_vec,
            limit,
            expr,
            ONTOLOGY_OUTPUT_FIELDS,
            self.METRIC_TYPE,
            dense_param,
            self.FUSION_STRATEGY,
            self.DENSE_WEIGHT,
            self.SPARSE_WEIGHT,
            self.RRF_K,
        )

    def count(self) -> int:
        """统计集合实体数量。

        Returns:
            刷新集合后的实体总数。
        """
        collection = self.get_collection()
        collection.flush()
        return collection.num_entities
