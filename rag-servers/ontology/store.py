"""本体元数据元素在 Milvus 中的存储层：按项目集合生命周期、索引一致性与写入删除检索。

主要 Input：本体项目 ID（定位该项目独立集合）、本体元素行（双向量 +
结构化载荷）、度量/融合检索参数与标量过滤表达式。
主要 Output：写入/删除结果、项目集合删除回执与混合检索命中列表。

职责边界：本模块只负责「存与取」——持有本体知识库独立的 Milvus
database 连接（``[ontology] database_name``，与文档库 database 隔离），
按项目独立的元素集合初始化（含字段与索引一致性的 fail-fast 校验）、
元素写入、按项目删除、混合检索委托（``core.hybrid_search``）、计数与
项目集合删除；元素生成、同步编排、检索编排不在本模块。集合按本体项目
物理隔离：集合名 = ``[ontology] collection_prefix`` 前缀 + 项目 ID 规范化
（命名单一来源 ``ontology.schema.project_collection_name``），同名/同引用
码的元素绝不互相混入检索结果。全部配置（database 名、集合前缀、度量与
融合参数）由调用方注入，构造函数不设业务默认值；索引固定为：稠密
``AUTOINDEX``（度量由调用方注入）、稀疏 ``SPARSE_INVERTED_INDEX`` + IP
与 ``model_id``/``element_type`` 标量 INVERTED。集合结构或索引与定义/
配置不一致时抛错拒绝服务，不做任何「沿用现状继续跑」的降级路径。
"""

from pymilvus import DataType, MilvusClient
from pymilvus.milvus_client.index import IndexParams

# VALID_METRIC_TYPES：度量枚举，与全局 [retrieval] 及 [ontology] 段共用同一份取值。
from base.config import VALID_METRIC_TYPES, Config
from base.create_logger import logger
from core.filters import escape_expr
from core.hybrid_search import execute_hybrid_search
from core.vector_schema import DENSE_DIM, SPARSE_METRIC_TYPE
from ontology.config import OntologyConfig
from ontology.schema import (
    DEFINITION_FIELDS,
    ONTOLOGY_OUTPUT_FIELDS,
    SCALAR_INDEXED_FIELDS,
    SCALAR_INDEX_TYPE,
    build_ontology_fields,
    project_collection_name,
)


# ===========一、模块常量与异常==========
# DENSE_INDEX_TYPE / SPARSE_INDEX_TYPE：固定索引类型（无调参机制）。
DENSE_INDEX_TYPE = "AUTOINDEX"
SPARSE_INDEX_TYPE = "SPARSE_INVERTED_INDEX"
# COLLECTION_DESCRIPTION：集合说明文本（建集合时写入）。
COLLECTION_DESCRIPTION = "ontology metadata elements (dense+sparse hybrid)"


class OntologySchemaMismatchError(RuntimeError):
    """本体元数据集合现存字段与定义不一致时抛出，调用方需删除集合重建。"""


class OntologyIndexMismatchError(RuntimeError):
    """本体元数据集合现存索引与配置不一致时抛出，调用方需删除集合重建。"""


# ===========二、客户端获取与集合生命周期==========
class OntologyStore:
    """管理本体元数据按项目集合的存储、索引一致性校验与混合检索。

    Input:
        database 名、元素集合名前缀与度量/融合检索参数（全部必填、无
        默认值，值由调用方从 config.ini 取出注入），及可选的
        ``MilvusClient``（测试替身注入用）。
    Return:
        提供按项目集合初始化（字段/索引一致性 fail-fast 校验）、元素写入、
        按项目删除、双向量混合检索委托、实体计数与项目集合删除能力；
        集合名经 ``collection_name_for`` 由前缀 + 项目 ID 派生；客户端连接
        本体知识库独立的 Milvus database（与文档库 database 隔离）。
    """

    def __init__(
        self,
        collection_prefix: str,
        database_name: str,
        metric_type: str,
        fusion_strategy: str,
        dense_weight: float,
        sparse_weight: float,
        rrf_k: int,
        client: MilvusClient | None = None,
    ) -> None:
        """校验并保存 database、集合前缀与度量/检索配置（fail-fast，不触碰 Milvus）。

        Args:
            collection_prefix: 本体元素集合名前缀（集合按项目独立，实际
                集合名经 ``collection_name_for`` 派生）。
            database_name: 本体知识库独立的 Milvus database 名（``[ontology]
                database_name``；文档库 database 由 ``core.vector_store`` 持有，
                两者互不复用）。
            metric_type: 稠密向量度量方式（IP / COSINE / L2）。
            fusion_strategy: 融合策略名（rrf / weighted）。
            dense_weight: 稠密向量召回分数的融合权重。
            sparse_weight: 稀疏向量召回分数的融合权重。
            rrf_k: RRF 倒数排名融合的平滑常数 k。
            client: 可选注入的 ``MilvusClient``（测试替身用）；缺省首次
                使用时按注入的 database 名惰性创建真实客户端。
        Returns:
            None。
        Raises:
            ValueError: 度量方式非法时抛出。
        """
        #   1. 启动即校验度量枚举：非法配置在触碰 Milvus 之前就报错（对齐
        #      vector_store 的做法）。
        if metric_type not in VALID_METRIC_TYPES:
            raise ValueError(
                f"metric_type={metric_type!r} 非法，可选：{VALID_METRIC_TYPES}"
            )
        #   2. 保存配置为同名大写属性（全部来自调用方注入，无业务默认值）。
        self.COLLECTION_PREFIX = collection_prefix
        self.DATABASE_NAME = database_name
        self.METRIC_TYPE = metric_type
        self.FUSION_STRATEGY = fusion_strategy
        self.DENSE_WEIGHT = dense_weight
        self.SPARSE_WEIGHT = sparse_weight
        self.RRF_K = rrf_k
        # _client：注入的 MilvusClient（测试替身或显式客户端）；None 表示
        # 未注入，首次使用时按 DATABASE_NAME 惰性创建。
        self._client = client
        self.logger = logger

    @classmethod
    def from_config(cls, config: OntologyConfig) -> "OntologyStore":
        """按本体配置与全局 ``[retrieval]`` 融合参数构造存储层（统一构造入口）。

        database 名、集合前缀与度量取自 ``[ontology]`` 段，融合四参数
        （策略 / 权重 / k）取自全局 ``Config()`` 的 ``[retrieval]`` 段；
        同步编排（``ontology/indexer.py``）、检索编排（
        ``ontology/retriever.py``）与管理端点共用本入口，保证各侧构造出的
        存储层参数口径一致。

        Args:
            config: 本体配置实例（database 名、集合前缀与度量来源）。
        Returns:
            注入全部参数的 ``OntologyStore`` 实例。
        Raises:
            ValueError: 度量方式非法时抛出。
        """
        # conf：全局配置实例（方法内实例化，融合参数取自 [retrieval] 段）。
        conf = Config()
        return cls(
            collection_prefix=config.COLLECTION_PREFIX,
            database_name=config.DATABASE_NAME,
            metric_type=config.METRIC_TYPE,
            fusion_strategy=conf.FUSION_STRATEGY,
            dense_weight=conf.DENSE_WEIGHT,
            sparse_weight=conf.SPARSE_WEIGHT,
            rrf_k=conf.RRF_K,
        )

    def collection_name_for(self, project_id: str) -> str:
        """按前缀与项目 ID 派生该项目独立的元素集合名（委托命名单一来源）。

        Args:
            project_id: 本体项目 ID（原始形态，可含 ``-`` 等字符）。
        Returns:
            该项目独立的元素集合名（如 ``elements_01a19ac6_...``）。
        Raises:
            ValueError: 派生结果不满足 Milvus 集合名约束时透传。
        """
        return project_collection_name(self.COLLECTION_PREFIX, project_id)

    def _get_client(self) -> MilvusClient:
        """获取本体 database 的 Milvus 客户端（注入优先，缺省惰性创建）。

        客户端连接 ``[ontology] database_name`` 指定的本体知识库独立
        database，地址端口取全局 ``[milvus]`` 段；不复用文档库
        ``core.vector_store`` 的客户端（那是文档库 database 的连接）。

        Returns:
            构造时注入的 ``MilvusClient``（测试替身）或按本体 database 名
            惰性创建的真实 ``MilvusClient``。
        """
        if self._client is None:
            # conf：全局连接配置（仅取 Milvus 地址与端口；database 用本体段值）。
            conf = Config()
            self._client = MilvusClient(
                uri=f"http://{conf.MILVUS_HOST}:{conf.MILVUS_PORT}",
                db_name=self.DATABASE_NAME,
            )
        return self._client

    def ensure_collection(self, project_id: str) -> None:
        """确保指定项目的元素集合存在、索引一致并已加载（幂等）。

        集合不存在时按定义建表并按固定索引建索引；已存在时先做字段
        一致性校验（名称/类型/维度漂移抛 ``OntologySchemaMismatchError``），
        再做索引一致性校验（稠密非 ``AUTOINDEX`` 或度量不符、稀疏索引
        缺失抛 ``OntologyIndexMismatchError``），完全无索引的极端半建状态
        补建全部索引，缺失的标量过滤索引幂等补建（半建状态自愈）；最后
        加载集合（load 幂等）。

        Args:
            project_id: 本体项目 ID（定位该项目独立的元素集合）。
        Returns:
            None。
        Raises:
            OntologySchemaMismatchError: 现存集合字段与定义不一致。
            OntologyIndexMismatchError: 现存向量索引与固定配置不一致。
            Exception: Milvus 连接、集合或索引创建失败时透传客户端异常。
        """
        client = self._get_client()
        # collection_name：该项目独立的元素集合名（前缀 + 项目 ID 规范化）。
        collection_name = self.collection_name_for(project_id)
        if not client.has_collection(collection_name):
            #   1. 集合不存在：按定义字段建表，随后按固定类型建全部索引。
            client.create_collection(
                collection_name=collection_name,
                schema=self._build_schema(client),
                index_params=self._build_index_params(),
            )
            self.logger.info(
                "====本体元素集合创建完成==: %s（项目 %s，稠密 %s/%s，稀疏 %s/%s）",
                collection_name,
                project_id,
                DENSE_INDEX_TYPE,
                self.METRIC_TYPE,
                SPARSE_INDEX_TYPE,
                SPARSE_METRIC_TYPE,
            )
        else:
            #   2. 集合已存在：先字段一致性校验，再索引一致性校验与标量补建。
            self._check_schema(client, collection_name)
            self._check_indexes(client, collection_name)
        #   3. 加载集合（幂等：已加载时服务端直接返回）。
        client.load_collection(collection_name)
        self.logger.info(
            "====本体元素集合准备完成==: %s（项目 %s）", collection_name, project_id
        )

    def drop_collection(self, project_id: str) -> bool:
        """删除指定项目的元素集合（项目下线清理用，幂等）。

        Args:
            project_id: 本体项目 ID（定位该项目独立的元素集合）。
        Returns:
            集合存在并已删除时 True；集合不存在时 False（幂等跳过）。
        Raises:
            Exception: Milvus 删除失败时透传客户端异常。
        """
        client = self._get_client()
        # collection_name：该项目独立的元素集合名。
        collection_name = self.collection_name_for(project_id)
        if not client.has_collection(collection_name):
            self.logger.info(
                "====本体元素集合不存在跳过删除==: %s（项目 %s）",
                collection_name,
                project_id,
            )
            return False
        client.drop_collection(collection_name)
        self.logger.info(
            "====本体元素集合删除完成==: %s（项目 %s）", collection_name, project_id
        )
        return True

    def _build_schema(self, client: MilvusClient):
        """按 ``ontology.schema`` 的字段描述构造集合 Schema。

        Args:
            client: Milvus 客户端（提供 ``create_schema`` 工厂）。
        Returns:
            已填齐全部字段的 ``CollectionSchema``。
        """
        # schema：固定主键非自增、关闭动态字段（字段白名单契约）。
        schema = client.create_schema(
            auto_id=False,
            enable_dynamic_field=False,
            description=COLLECTION_DESCRIPTION,
        )
        # 逐字段构造：name/dtype/kwargs 来自 ontology.schema.build_ontology_fields。
        for field_name, dtype, field_kwargs in build_ontology_fields():
            schema.add_field(field_name=field_name, datatype=dtype, **field_kwargs)
        return schema

    def _build_index_params(self) -> IndexParams:
        """构造集合全部索引参数（稠密 + 稀疏 + 标量，固定类型）。

        Returns:
            可交给 ``create_collection`` / ``create_index`` 的 ``IndexParams``。
        """
        # index_params：稠密 AUTOINDEX + 稀疏倒排 + 两个标量字段的 INVERTED。
        index_params = IndexParams()
        index_params.add_index(
            field_name="dense_vector",
            index_type=DENSE_INDEX_TYPE,
            metric_type=self.METRIC_TYPE,
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_type=SPARSE_INDEX_TYPE,
            metric_type=SPARSE_METRIC_TYPE,
        )
        for field_name in SCALAR_INDEXED_FIELDS:
            index_params.add_index(field_name=field_name, index_type=SCALAR_INDEX_TYPE)
        return index_params

    def _check_schema(self, client: MilvusClient, collection_name: str) -> None:
        """校验现存集合字段与定义完全一致（缺一、多一、类型或维度漂移都不一致）。

        以 ``client.describe_collection`` 返回的字段描述为基准（每项含
        ``name`` / ``type``（DataType 枚举）/ ``params``）：字段名集合一致
        后按定义顺序逐字段比较 dtype，``dense_vector`` 额外比较 dim 等于
        ``DENSE_DIM``；VARCHAR 的 max_length 不比较——放宽长度上限属兼容
        变更，不应因此拒绝服务。

        Args:
            client: Milvus 客户端。
            collection_name: 目标项目元素集合名（错误消息定位用）。
        Returns:
            None。
        Raises:
            OntologySchemaMismatchError: 缺少定义字段、存在未定义字段、
                字段类型漂移或稠密维度漂移时抛出。
        """
        # info：describe_collection 返回的集合描述（fields 为字段描述列表）。
        info = client.describe_collection(collection_name)
        # existing_fields：现存字段名 → 字段描述 dict。
        existing_fields = {field["name"]: field for field in info.get("fields", [])}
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
                f"本体元素集合 {collection_name} 字段与定义不一致："
                f"缺少的字段={missing}，多出的字段={extra}；请删除集合重建"
            )
        #   1. 字段名一致：按定义逐字段比较类型；消息中类型名取枚举 name。
        for field_name, dtype, _ in build_ontology_fields():
            existing_field = existing_fields[field_name]
            if existing_field["type"] != dtype:
                raise OntologySchemaMismatchError(
                    f"本体元素集合 {collection_name} 字段 "
                    f"{field_name} 类型与定义不一致：现存 "
                    f"{DataType(existing_field['type']).name}，定义 "
                    f"{dtype.name}；请删除集合重建"
                )
            if field_name != "dense_vector":
                continue
            #   2. 稠密向量额外校验 dim 必须等于 DENSE_DIM。
            existing_dim = (existing_field.get("params") or {}).get("dim")
            if existing_dim != DENSE_DIM:
                raise OntologySchemaMismatchError(
                    f"本体元素集合 {collection_name} 字段 dense_vector "
                    f"维度与定义不一致：现存 dim={existing_dim}，"
                    f"定义 dim={DENSE_DIM}；请删除集合重建"
                )

    def _check_indexes(self, client: MilvusClient, collection_name: str) -> None:
        """校验现存向量索引与固定配置一致，缺失标量索引幂等补建（fail-fast）。

        读取方式：``client.list_indexes`` 按期望字段过滤取索引名，再经
        ``client.describe_index`` 取索引详情（顶层含 field_name /
        index_type / metric_type）。完全无索引时补建全部索引自愈。

        Args:
            client: Milvus 客户端。
            collection_name: 目标项目元素集合名。
        Returns:
            None。
        Raises:
            OntologyIndexMismatchError: 稠密索引缺失、类型/度量与固定配置
                不一致或稀疏索引缺失时抛出。
        """
        #   1. 全无索引（建索引中断的极端半建状态）：补建全部索引自愈。
        if not client.list_indexes(collection_name):
            client.create_index(collection_name, self._build_index_params())
            self.logger.info(
                "====本体元素集合索引建立==: %s（%s/%s）",
                collection_name,
                DENSE_INDEX_TYPE,
                self.METRIC_TYPE,
            )
            return
        #   2. 稠密索引：必须存在且类型/度量与固定配置一致，否则拒绝服务。
        dense_info = self._describe_field_index(client, collection_name, "dense_vector")
        if dense_info is None:
            raise OntologyIndexMismatchError(
                f"本体元素集合 {collection_name} 缺少 dense_vector 索引；"
                "请删除集合重建"
            )
        if (
            dense_info.get("index_type") != DENSE_INDEX_TYPE
            or dense_info.get("metric_type") != self.METRIC_TYPE
        ):
            raise OntologyIndexMismatchError(
                f"本体元素集合 {collection_name} 稠密索引与配置不一致："
                f"现存 {dense_info.get('index_type')}/{dense_info.get('metric_type')}，"
                f"配置 {DENSE_INDEX_TYPE}/{self.METRIC_TYPE}；请删除集合重建"
            )
        #   3. 稀疏索引：必须存在（Milvus 稀疏度量固定 IP）。
        if self._describe_field_index(client, collection_name, "sparse_vector") is None:
            raise OntologyIndexMismatchError(
                f"本体元素集合 {collection_name} 缺少 sparse_vector 索引；"
                "请删除集合重建"
            )
        #   4. 向量索引一致时标量索引仍可能缺失（建索引中断的半建状态）：
        #      幂等补建，不重复加载集合。
        self._ensure_scalar_indexes(client, collection_name)

    def _describe_field_index(
        self, client: MilvusClient, collection_name: str, field_name: str
    ) -> dict | None:
        """取指定集合中指定字段的索引详情（该字段无索引时返回 ``None``）。

        Args:
            client: Milvus 客户端。
            collection_name: 目标项目元素集合名。
            field_name: 目标字段名。
        Returns:
            ``describe_index`` 的索引详情 dict（含 field_name /
            index_type / metric_type）；该字段无索引时 ``None``。
        """
        # index_names：该字段的索引名列表（同一字段至多一个索引）。
        index_names = client.list_indexes(collection_name, field_name=field_name)
        if not index_names:
            return None
        return client.describe_index(collection_name, index_names[0])

    def _ensure_scalar_indexes(self, client: MilvusClient, collection_name: str) -> None:
        """对 ``SCALAR_INDEXED_FIELDS`` 中缺失的标量字段幂等补建倒排索引。

        标量索引只影响过滤性能、不影响正确性，因此缺失时补建而不是
        抛错；已建的字段跳过，保证重复调用幂等。

        Args:
            client: Milvus 客户端。
            collection_name: 目标项目元素集合名。
        Returns:
            None。
        Raises:
            Exception: Milvus 建索引失败时透传客户端异常。
        """
        for field_name in SCALAR_INDEXED_FIELDS:
            if self._describe_field_index(client, collection_name, field_name) is not None:
                continue
            # field_params：单字段标量倒排索引参数（每次补建一个字段）。
            field_params = IndexParams()
            field_params.add_index(field_name=field_name, index_type=SCALAR_INDEX_TYPE)
            client.create_index(collection_name, field_params)
            self.logger.info(
                "====本体元素集合标量索引建立==: %s（%s）", collection_name, field_name
            )

    # ===========三、写入删除与检索==========
    def insert(self, project_id: str, rows: list[dict]) -> int:
        """批量写入本体元素行到指定项目的集合。

        Args:
            project_id: 本体项目 ID（定位该项目独立的元素集合）。
            rows: 元素字典列表；``id`` 为主键，含双向量与全部定义字段。
        Returns:
            实际写入条数；空列表直接返回 0 且不触碰集合。
        Raises:
            Exception: Milvus 写入失败时透传客户端异常。
        """
        if not rows:
            return 0
        # collection_name：该项目独立的元素集合名。
        collection_name = self.collection_name_for(project_id)
        self._get_client().insert(collection_name=collection_name, data=rows)
        self.logger.info(
            "====本体元素写入完成==: %s 条（集合 %s）", len(rows), collection_name
        )
        return len(rows)

    def delete_by_model(self, project_id: str) -> None:
        """删除指定本体项目在其集合内的全部元素行（全量替换前的清空步骤）。

        Args:
            project_id: 本体项目 ID（集合与过滤表达式都按它定位；
                嵌入表达式前完成转义）。
        Returns:
            None。
        Raises:
            Exception: Milvus 删除失败时透传客户端异常。
        """
        # collection_name：该项目独立的元素集合名。
        collection_name = self.collection_name_for(project_id)
        # expression：model_id 值做表达式转义，防注入破坏过滤语义。
        expression = f'model_id == "{escape_expr(project_id)}"'
        self._get_client().delete(collection_name=collection_name, filter=expression)
        self.logger.info(
            "====本体元素按项目清理完成==: 项目 %s（集合 %s）", project_id, collection_name
        )

    def search(
        self,
        project_id: str,
        dense_vec: list[float],
        sparse_vec: dict[int, float],
        limit: int,
        expr: str | None = None,
        group_by_field: str | None = None,
    ) -> list[dict]:
        """在指定项目的集合内按双向量混合检索本体元素（委托共享检索力学）。

        Args:
            project_id: 本体项目 ID（定位该项目独立的元素集合）。
            dense_vec: 查询稠密向量。
            sparse_vec: ``{词元索引: 权重}`` 格式的查询稀疏向量。
            limit: 单路召回数量上限。
            expr: 可选的 Milvus 标量过滤表达式，两路请求共用。
            group_by_field: 可选的服务端分组字段名（如 ``parent_id``）；
                提供时由 Milvus 按该字段分组、每组取分值最佳的 1 条。
        Returns:
            命中列表，每项为 ``{"id", "score", "entity"}``，原样透传
            ``core.hybrid_search.execute_hybrid_search`` 的结果。
        Raises:
            Exception: Milvus 检索失败时透传客户端异常。
        """
        # 请求构造、hybrid_search 调用与命中解析委托共享函数：
        # 文档库集合与本体元素集合复用同一套检索力学。
        return execute_hybrid_search(
            client=self._get_client(),
            collection_name=self.collection_name_for(project_id),
            dense_vec=dense_vec,
            sparse_vec=sparse_vec,
            limit=limit,
            expr=expr,
            output_fields=ONTOLOGY_OUTPUT_FIELDS,
            metric_type=self.METRIC_TYPE,
            fusion_strategy=self.FUSION_STRATEGY,
            dense_weight=self.DENSE_WEIGHT,
            sparse_weight=self.SPARSE_WEIGHT,
            rrf_k=self.RRF_K,
            group_by_field=group_by_field,
        )

    def count(self, project_id: str) -> int:
        """统计指定项目集合的实体数量（服务端 count(*)，容忍轻微滞后）。

        Args:
            project_id: 本体项目 ID（定位该项目独立的元素集合）。
        Returns:
            该项目集合的实体总数。
        Raises:
            Exception: Milvus 查询失败时透传客户端异常。
        """
        rows = self._get_client().query(
            collection_name=self.collection_name_for(project_id),
            filter="",
            output_fields=["count(*)"],
        )
        return int(rows[0].get("count(*)") or 0) if rows else 0
