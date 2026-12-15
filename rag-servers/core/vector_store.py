"""RAG 分块在 Milvus 中的存储层：连接、建表、索引与写入删除（MilvusClient 接口）。

主要 Input：分块数据、Milvus 连接参数与度量方式配置。
主要 Output：可用的 MilvusClient、写入/删除结果或实体数量统计。

职责边界（重要）：本模块只负责「存」——集合生命周期（连接/建表/加载/
索引）、分块写入与删除；检索侧（混合检索与命中解析）已移交
``core/searcher.py`` 与 ``core/hybrid_search.py``。集合结构单一事实源是
``core/vector_schema.py``；索引固定为：稠密 ``AUTOINDEX``（度量由
config.ini ``[retrieval] metric_type`` 指定）+ 稀疏
``SPARSE_INVERTED_INDEX`` + IP + ``knowledge_id``/``doc_id`` 标量 INVERTED。

说明：``alias`` 属性保留返回连接别名字符串（本体元数据存储层
``ontology/store.py`` 仍引用该属性），MilvusClient 接口本身不使用连接
别名；本体侧迁移由后续工作令处理。
"""

from pymilvus import MilvusClient
from pymilvus.milvus_client.index import IndexParams

from base.config import Config
from base.create_logger import logger
from core.filters import escape_expr
from core.vector_schema import (
    DENSE_DIM,
    SPARSE_METRIC_TYPE,
    build_chunk_fields,
    json_list,
)


# ===========一、模块常量==========
# DENSE_INDEX_TYPE / SPARSE_INDEX_TYPE：固定索引类型（无调参机制）。
DENSE_INDEX_TYPE = "AUTOINDEX"
SPARSE_INDEX_TYPE = "SPARSE_INVERTED_INDEX"
# SCALAR_INDEX_FIELDS / SCALAR_INDEX_TYPE：标量字段的倒排索引——
# knowledge_id 隔离过滤与 doc_id 文档删除是高频过滤路径。
SCALAR_INDEX_FIELDS = ("knowledge_id", "doc_id")
SCALAR_INDEX_TYPE = "INVERTED"
# COLLECTION_DESCRIPTION：集合说明文本（建集合时写入）。
COLLECTION_DESCRIPTION = "rag chunks (dense+sparse hybrid)"


# ===========二、存储层==========
class VectorStore:
    """管理 RAG 分块集合的存储与索引（MilvusClient 接口）。

    Input:
        ``Config`` 中的 Milvus 连接参数、集合名与稠密度量方式。
    Return:
        提供连接管理、集合初始化、写入删除与计数能力；客户端经
        ``get_client()`` 供 searcher 执行混合检索。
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
        # _client：MilvusClient 实例；注入式替身测试可直接覆盖。
        self._client: MilvusClient | None = None
        # _alias：连接别名字符串（保留给 ontology/store.py 引用，客户端自身不使用）。
        self._alias = "rag_default"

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

    @property
    def alias(self) -> str:
        """返回连接别名字符串（兼容 ontology/store.py 既有引用）。

        Returns:
            固定别名 ``rag_default``；MilvusClient 接口不使用连接别名。
        """
        return self._alias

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

    # ===========二 A、集合生命周期==========
    def create_collection_if_not_exists(self) -> None:
        """确保集合存在且索引就绪并加载（幂等）。

        新建集合按固定索引建表：稠密 ``AUTOINDEX``（度量 ``metric_type``）、
        稀疏 ``SPARSE_INVERTED_INDEX`` + IP、``knowledge_id`` 与 ``doc_id``
        标量 ``INVERTED``；已存在的集合只确保加载（load 幂等）。

        Returns:
            None。
        Raises:
            Exception: 集合、索引创建或加载失败时透传客户端异常。
        """
        client = self.connect()
        if not client.has_collection(self.collection_name):
            client.create_collection(
                collection_name=self.collection_name,
                schema=self._build_schema(client),
                index_params=self._build_index_params(),
            )
            self.logger.info(
                "====Milvus 集合创建完成==: %s（稠密 %s/%s，稀疏 %s/%s）",
                self.collection_name,
                DENSE_INDEX_TYPE,
                self.metric_type,
                SPARSE_INDEX_TYPE,
                SPARSE_METRIC_TYPE,
            )
        # load_collection 幂等：集合已加载时服务端直接返回。
        client.load_collection(self.collection_name)
        self.logger.info("====Milvus 集合准备完成==: %s", self.collection_name)

    def _build_schema(self, client: MilvusClient):
        """按 ``vector_schema`` 的字段描述构造集合 Schema。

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
        # 逐字段构造：name/dtype/kwargs 来自 vector_schema.build_chunk_fields。
        for field_name, dtype, field_kwargs in build_chunk_fields():
            schema.add_field(field_name=field_name, datatype=dtype, **field_kwargs)
        return schema

    def _build_index_params(self) -> IndexParams:
        """构造集合全部索引参数（稠密 + 稀疏 + 标量，固定类型）。

        Returns:
            可交给 ``create_collection`` 的 ``IndexParams``。
        """
        # index_params：稠密 AUTOINDEX + 稀疏倒排 + 两个标量字段的 INVERTED。
        index_params = IndexParams()
        index_params.add_index(
            field_name="dense_vector",
            index_type=DENSE_INDEX_TYPE,
            metric_type=self.metric_type,
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_type=SPARSE_INDEX_TYPE,
            metric_type=SPARSE_METRIC_TYPE,
        )
        for field_name in SCALAR_INDEX_FIELDS:
            index_params.add_index(field_name=field_name, index_type=SCALAR_INDEX_TYPE)
        return index_params

    # ===========三、分块写入与删除==========
    def insert_chunks(self, rows: list[dict]) -> list:
        """批量写入分块。

        Args:
            rows: 分块字典列表。``id`` 为主键；``dense_vector`` 和
                ``sparse_vector`` 为检索向量；其余为文本结构与溯源/业务
                字段（见 ``vector_schema.build_chunk_fields``）。
        Returns:
            Milvus 返回的主键列表；输入为空时返回空列表。
        Raises:
            Exception: Milvus 写入失败时透传客户端异常。
        """
        if not rows:
            return []
        result = self.connect().insert(
            collection_name=self.collection_name, data=rows
        )
        self.logger.info("====Milvus 分块写入完成==: %s 条", len(rows))
        return list(result.get("ids") or [])

    def delete_by_doc_id(self, doc_id: str):
        """删除指定文档的全部分块。

        Args:
            doc_id: 稳定文档标识。
        Returns:
            Milvus 删除结果。
        Raises:
            Exception: Milvus 删除失败时透传客户端异常。
        """
        # expression：doc_id 值做表达式转义，防注入破坏过滤语义。
        expression = f'doc_id == "{escape_expr(doc_id)}"'
        delete_result = self.connect().delete(
            collection_name=self.collection_name, filter=expression
        )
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
        expression = f"id in {json_list(chunk_ids)}"
        delete_result = self.connect().delete(
            collection_name=self.collection_name, filter=expression
        )
        self.logger.info("====Milvus 分块删除完成==: %s 条", len(chunk_ids))
        return delete_result

    def count(self) -> int:
        """统计集合实体数量（服务端 count(*)，容忍轻微滞后）。

        Returns:
            集合实体总数。
        Raises:
            Exception: Milvus 查询失败时透传客户端异常。
        """
        rows = self.connect().query(
            collection_name=self.collection_name,
            filter="",
            output_fields=["count(*)"],
        )
        return int(rows[0].get("count(*)") or 0) if rows else 0


# ===========四、模块导出==========
# 包级单例
vector_store = VectorStore()
