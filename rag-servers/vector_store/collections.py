"""文档库与本体元素集合的薄适配入口：按数据源注入规格并委托通用集合类。

主要 Input：文档库连接配置、本体配置（database 名、集合前缀与度量）、
分块行与本体元素行、标量过滤表达式与项目 ID。
主要 Output：``VectorStore``（文档库集合单例）与 ``OntologyStore``（本体按
项目独立集合）两个存储入口；行级操作全部委托 ``VectorCollection``。

职责边界：本模块只保留数据源差异（集合名、字段规格、标量索引字段与
结果/日志契约）；``vector_store/collection.py`` 的 ``VectorCollection`` 是
insert/delete/count/drop 的唯一实现。文档库连接 ``[milvus]`` database，
本体连接 ``[ontology]`` 独立 database，两者互不复用客户端。
"""

from pymilvus import MilvusClient

from base.config import VALID_METRIC_TYPES, Config
from base.create_logger import logger
from base.config import OntologyConfig
from vector_store.collection import (
    DENSE_INDEX_TYPE as DENSE_INDEX_TYPE,
    SCALAR_INDEX_TYPE as SCALAR_INDEX_TYPE,
    SPARSE_INDEX_TYPE as SPARSE_INDEX_TYPE,
    CollectionIndexMismatchError,
    CollectionSchemaMismatchError,
    CollectionSpec,
    VectorCollection,
)
from vector_store.filters import escape_expr, json_list
from vector_store.schemas import (
    HYBRID_OUTPUT_FIELDS,
    SCALAR_INDEX_FIELDS,
    SCALAR_INDEXED_FIELDS,
    build_chunk_fields,
    build_ontology_fields,
    project_collection_name,
)


# ===========一、模块常量与异常==========
# DENSE_INDEX_TYPE / SCALAR_INDEX_TYPE / SPARSE_INDEX_TYPE：索引类型常量
# 由 vector_store.collection 统一提供并在此保留别名（兼容既有 import 路径）。
# COLLECTION_DESCRIPTION：文档库集合说明文本（建集合时写入）。
COLLECTION_DESCRIPTION = "rag chunks (dense+sparse hybrid)"
# ONTOLOGY_COLLECTION_DESCRIPTION：本体元素集合说明文本（建集合时写入）。
ONTOLOGY_COLLECTION_DESCRIPTION = "ontology metadata elements (dense+sparse hybrid)"


class OntologySchemaMismatchError(CollectionSchemaMismatchError):
    """本体元数据集合现存字段与定义不一致时抛出，调用方需删除集合重建。"""


class OntologyIndexMismatchError(CollectionIndexMismatchError):
    """本体元数据集合现存索引与配置不一致时抛出，调用方需删除集合重建。"""


# ===========二、文档库集合适配入口==========
class VectorStore:
    """管理 RAG 分块集合的存储与索引（MilvusClient 接口）。

    Input:
        ``Config`` 中的 Milvus 连接参数、集合名与稠密度量方式。
    Return:
        提供连接管理、集合初始化、写入删除与计数能力；客户端经
        ``get_client()`` 供统一检索服务执行混合检索。
    """

    def __init__(self) -> None:
        """从配置初始化 Milvus 客户端参数（不连接，客户端惰性创建）。

        Returns:
            None。
        """
        config = Config()
        # 连接属性：主机、端口、数据库与集合名（[milvus] 段）。
        self.host = config.MILVUS_HOST
        self.port = config.MILVUS_PORT
        self.db_name = config.MILVUS_DATABASE_NAME
        self.collection_name = config.MILVUS_COLLECTION_NAME
        self.logger = logger
        # metric_type：稠密向量度量方式（[retrieval] metric_type；AUTOINDEX 直接使用）。
        self.metric_type = config.METRIC_TYPE
        # spec：共享存储底座的集合规格（字段来自 vector_store.schemas）。
        self.spec = CollectionSpec(
            fields=tuple(build_chunk_fields()),
            description=COLLECTION_DESCRIPTION,
            metric_type=self.metric_type,
            scalar_index_fields=SCALAR_INDEX_FIELDS,
        )
        # _client：MilvusClient 实例；注入式替身测试可直接覆盖。
        self._client: MilvusClient | None = None

    def connect(self) -> MilvusClient:
        """连接 Milvus 数据库（幂等：已创建客户端时直接复用）。

        Returns:
            本存储层使用的 ``MilvusClient`` 实例。
        Raises:
            Exception: Milvus 连接失败时透传客户端异常。
        """
        if self._client is None:
            self._client = MilvusClient(
                uri=f"http://{self.host}:{self.port}",
                db_name=self.db_name,
            )
        return self._client

    def get_client(self) -> MilvusClient:
        """获取当前 Milvus 客户端（供检索层执行混合检索）。

        Returns:
            已连接的 ``MilvusClient`` 实例（未连接时自动建立连接）。
        """
        return self.connect()

    def disconnect(self) -> None:
        """断开 Milvus 连接（下次 connect 重新建立）。

        Returns:
            None。
        """
        if self._client is not None:
            try:
                self._client.close()
            except Exception as exc:
                self.logger.warning("====断开 Milvus 连接失败==: %s", exc)
            self._client = None

    def _collection(self) -> VectorCollection:
        """按当前客户端、集合名与规格构造通用集合对象。

        Returns:
            绑定当前客户端的 ``VectorCollection`` 实例。
        """
        return VectorCollection(
            self.connect(),
            self.collection_name,
            self.spec,
            logger=self.logger,
        )

    def create_collection_if_not_exists(self) -> None:
        """确保集合存在、结构与索引一致并加载（幂等）。

        Returns:
            None。
        Raises:
            CollectionSchemaMismatchError: 现存集合字段与定义不一致。
            CollectionIndexMismatchError: 现存向量索引与配置不一致。
            Exception: 集合、索引创建或加载失败时透传客户端异常。
        """
        self._collection().ensure()

    def insert_chunks(self, rows: list[dict]) -> list:
        """批量写入分块并返回主键列表。

        Args:
            rows: 分块字典列表。``id`` 为主键；``dense_vector`` 和
                ``sparse_vector`` 为检索向量；其余为文本结构与溯源字段。
        Returns:
            Milvus 返回的主键列表；输入为空时返回空列表。
        Raises:
            Exception: Milvus 写入失败时透传客户端异常。
        """
        ids = self._collection().insert_with_ids(rows)
        if rows:
            self.logger.info("====Milvus 分块写入完成==: %s 条", len(rows))
        return ids

    def delete_by_doc_id(self, doc_id: str) -> None:
        """删除指定文档的全部分块。

        Args:
            doc_id: 稳定文档标识。
        Returns:
            None。
        Raises:
            Exception: Milvus 删除失败时透传客户端异常。
        """
        # expression：doc_id 值做表达式转义，防注入破坏过滤语义。
        expression = f'doc_id == "{escape_expr(doc_id)}"'
        self._collection().delete(expression)
        self.logger.info("====Milvus 文档向量删除完成==: %s", doc_id)

    def delete_by_ids(self, chunk_ids: list[str]) -> None:
        """按主键列表删除分块（空列表跳过）。

        Args:
            chunk_ids: 待删除的分块主键列表。
        Returns:
            None。
        Raises:
            Exception: Milvus 删除失败时透传客户端异常。
        """
        if not chunk_ids:
            return
        self._collection().delete_by_ids(chunk_ids)
        self.logger.info("====Milvus 分块删除完成==: %s 条", len(chunk_ids))

    def delete_stale_by_doc(self, doc_id: str, keep_ids: list[str]) -> None:
        """删除文档内不在新主键集合内的旧分块（先写新后清旧，避免重建空窗）。

        Args:
            doc_id: 稳定文档标识。
            keep_ids: 本轮已写入的新分块主键；为空时删除该文档全部分块。
        Returns:
            None。
        Raises:
            Exception: Milvus 删除失败时透传客户端异常。
        """
        # expression：doc_id 值做表达式转义，防注入破坏过滤语义。
        expression = f'doc_id == "{escape_expr(doc_id)}"'
        if keep_ids:
            expression += f" and id not in {json_list(keep_ids)}"
        self._collection().delete(expression)
        self.logger.info(
            "====Milvus 文档旧分块清理完成==: %s（保留 %s 个新主键）",
            doc_id,
            len(keep_ids),
        )

    def get_chunk(self, chunk_id: str) -> dict | None:
        """按主键读取单个分块行（v1 详情接口用；强一致读）。

        Args:
            chunk_id: 分块主键（chunk_id）。
        Returns:
            分块行字典（含 id 与输出字段白名单字段）；不存在时返回 None。
        Raises:
            Exception: Milvus 查询失败时透传客户端异常。
        """
        # expression：主键等值过滤，值转义防注入。
        expression = f'id == "{escape_expr(chunk_id)}"'
        rows = self._collection().get_client().query(
            collection_name=self.collection_name,
            filter=expression,
            output_fields=["id", *HYBRID_OUTPUT_FIELDS],
            limit=1,
            consistency_level="Strong",
        )
        return rows[0] if rows else None

    def count(self) -> int:
        """统计集合实体数量（服务端 count(*)，容忍轻微滞后）。

        Returns:
            集合实体总数。
        Raises:
            Exception: Milvus 查询失败时透传客户端异常。
        """
        return self._collection().count()


# ===========三、本体按项目集合适配入口==========
class OntologyStore:
    """管理本体元数据按项目集合的存储、索引一致性校验与写入删除计数。

    Input:
        database 名、元素集合名前缀与度量参数（全部必填、无默认值，值由
        调用方从 config.ini 取出注入），及可选的 ``MilvusClient``（测试
        替身注入用）。
    Return:
        提供按项目集合初始化、元素写入、按项目删除、实体计数、项目集合
        删除与客户端获取能力；集合名经 ``collection_name_for`` 由前缀 +
        项目 ID 派生。
    """

    def __init__(
        self,
        collection_prefix: str,
        database_name: str,
        metric_type: str,
        client: MilvusClient | None = None,
    ) -> None:
        """校验并保存 database、集合前缀与度量配置（fail-fast，不触碰 Milvus）。

        Args:
            collection_prefix: 本体元素集合名前缀。
            database_name: 本体知识库独立的 Milvus database 名。
            metric_type: 稠密向量度量方式（IP / COSINE / L2）。
            client: 可选注入的 ``MilvusClient``（测试替身用）。
        Returns:
            None。
        Raises:
            ValueError: 度量方式非法时抛出。
        """
        #   1. 启动即校验度量枚举：非法配置在触碰 Milvus 之前就报错。
        if metric_type not in VALID_METRIC_TYPES:
            raise ValueError(
                f"metric_type={metric_type!r} 非法，可选：{VALID_METRIC_TYPES}"
            )
        #   2. 保存配置为同名大写属性（全部来自调用方注入，无业务默认值）。
        self.COLLECTION_PREFIX = collection_prefix
        self.DATABASE_NAME = database_name
        self.METRIC_TYPE = metric_type
        # _client：注入的 MilvusClient（测试替身或显式客户端）；None 表示惰性创建。
        self._client = client
        self.logger = logger
        # _collections：项目 ID → 复用的 VectorCollection 实例缓存。
        self._collections: dict[str, VectorCollection] = {}

    @classmethod
    def from_config(cls, config: OntologyConfig) -> "OntologyStore":
        """按本体配置构造存储层（统一构造入口）。

        Args:
            config: 本体配置实例（database 名、集合前缀与度量来源）。
        Returns:
            注入全部参数的 ``OntologyStore`` 实例。
        Raises:
            ValueError: 度量方式非法时抛出。
        """
        return cls(
            collection_prefix=config.COLLECTION_PREFIX,
            database_name=config.DATABASE_NAME,
            metric_type=config.METRIC_TYPE,
        )

    def collection_name_for(self, project_id: str) -> str:
        """按前缀与项目 ID 派生该项目独立的元素集合名。

        Args:
            project_id: 本体项目 ID（原始形态，可含 ``-`` 等字符）。
        Returns:
            该项目独立的元素集合名。
        Raises:
            ValueError: 派生结果不满足 Milvus 集合名约束时透传。
        """
        return project_collection_name(self.COLLECTION_PREFIX, project_id)

    def get_client(self) -> MilvusClient:
        """获取本体 database 的 Milvus 客户端（供检索层构造检索目标）。

        Returns:
            构造时注入的 ``MilvusClient``（测试替身）或按本体 database 名
            惰性创建的真实 ``MilvusClient``。
        """
        return self._get_client()

    def _get_client(self) -> MilvusClient:
        """获取本体 database 的 Milvus 客户端（注入优先，缺省惰性创建）。

        Returns:
            构造时注入的 ``MilvusClient`` 或按本体 database 名惰性创建的客户端。
        """
        if self._client is None:
            # conf：全局连接配置（仅取 Milvus 地址与端口；database 用本体段值）。
            conf = Config()
            self._client = MilvusClient(
                uri=f"http://{conf.MILVUS_HOST}:{conf.MILVUS_PORT}",
                db_name=self.DATABASE_NAME,
            )
        return self._client

    def _spec(self) -> CollectionSpec:
        """构造本体元素集合规格（字段来自 schemas，度量与标量索引取本层配置）。

        Returns:
            本体元素集合的 ``CollectionSpec``。
        """
        return CollectionSpec(
            fields=tuple(build_ontology_fields()),
            description=ONTOLOGY_COLLECTION_DESCRIPTION,
            metric_type=self.METRIC_TYPE,
            scalar_index_fields=SCALAR_INDEXED_FIELDS,
        )

    def _collection_for(self, project_id: str) -> VectorCollection:
        """取指定项目的通用集合对象（按项目复用）。

        Args:
            project_id: 本体项目 ID。
        Returns:
            绑定该项目集合名的 ``VectorCollection`` 实例。
        """
        collection = self._collections.get(project_id)
        if collection is None:
            collection = VectorCollection(
                self._get_client(),
                self.collection_name_for(project_id),
                self._spec(),
                logger=self.logger,
            )
            self._collections[project_id] = collection
        return collection

    def ensure_collection(self, project_id: str) -> None:
        """确保指定项目的元素集合存在、索引一致并已加载（幂等）。

        Args:
            project_id: 本体项目 ID（定位该项目独立的元素集合）。
        Returns:
            None。
        Raises:
            OntologySchemaMismatchError: 现存集合字段与定义不一致。
            OntologyIndexMismatchError: 现存向量索引与固定配置不一致。
            Exception: Milvus 连接、集合或索引创建失败时透传客户端异常。
        """
        try:
            self._collection_for(project_id).ensure()
        except CollectionSchemaMismatchError as exc:
            raise OntologySchemaMismatchError(str(exc)) from exc
        except CollectionIndexMismatchError as exc:
            raise OntologyIndexMismatchError(str(exc)) from exc

    def drop_collection(self, project_id: str) -> bool:
        """删除指定项目的元素集合（项目下线清理用，幂等）。

        Args:
            project_id: 本体项目 ID（定位该项目独立的元素集合）。
        Returns:
            集合存在并已删除时 True；集合不存在时 False（幂等跳过）。
        Raises:
            Exception: Milvus 删除失败时透传客户端异常。
        """
        collection = self._collection_for(project_id)
        collection_name = collection.collection_name
        if not collection.drop():
            self.logger.info(
                "====本体元素集合不存在跳过删除==: %s（项目 %s）",
                collection_name,
                project_id,
            )
            return False
        self._collections.pop(project_id, None)
        self.logger.info(
            "====本体元素集合删除完成==: %s（项目 %s）", collection_name, project_id
        )
        return True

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
        collection = self._collection_for(project_id)
        written = collection.insert(rows)
        self.logger.info(
            "====本体元素写入完成==: %s 条（集合 %s）",
            len(rows),
            collection.collection_name,
        )
        return written

    def delete_by_model(self, project_id: str) -> None:
        """删除指定本体项目在其集合内的全部元素行（全量替换前的清空步骤）。

        Args:
            project_id: 本体项目 ID（集合与过滤表达式都按它定位）。
        Returns:
            None。
        Raises:
            Exception: Milvus 删除失败时透传客户端异常。
        """
        collection = self._collection_for(project_id)
        # expression：model_id 值做表达式转义，防注入破坏过滤语义。
        expression = f'model_id == "{escape_expr(project_id)}"'
        collection.delete(expression)
        self.logger.info(
            "====本体元素按项目清理完成==: 项目 %s（集合 %s）",
            project_id,
            collection.collection_name,
        )

    def delete_stale(self, project_id: str, keep_ids: list[str]) -> None:
        """删除项目中不在新主键集合内的旧元素（先写新后清旧，避免重建空窗）。

        Args:
            project_id: 本体项目 ID（集合与过滤表达式都按它定位）。
            keep_ids: 本轮已写入的新元素主键；为空时删除项目全部旧元素。
        Returns:
            None。
        Raises:
            Exception: Milvus 删除失败时透传客户端异常。
        Notes:
            以 ``id not in [...]`` 表达式一次性删除旧行，适用于当前数百
            元素规模；元素规模上万时表达式长度会增大，需改用分批查询主键
            后按 id in 删除。
        """
        collection = self._collection_for(project_id)
        # expression：model_id 值做表达式转义，防注入破坏过滤语义。
        expression = f'model_id == "{escape_expr(project_id)}"'
        if keep_ids:
            expression += f" and id not in {json_list(keep_ids)}"
        collection.delete(expression)
        self.logger.info(
            "====本体元素清理旧行完成==: 项目 %s（集合 %s，保留 %s 个新主键）",
            project_id,
            collection.collection_name,
            len(keep_ids),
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
        return self._collection_for(project_id).count()


# ===========四、模块导出==========
# 包级单例
vector_store = VectorStore()
