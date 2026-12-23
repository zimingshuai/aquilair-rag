"""本体元素集合的薄适配入口：按项目注入集合规格并委托通用集合类。

主要 Input：本体配置（database 名、集合前缀与度量）、本体元素行、
标量过滤表达式与项目 ID。
主要 Output：``OntologyStore``（本体按项目独立集合）存储入口；行级操作
全部委托 ``VectorCollection``。

职责边界：本模块只保留数据源差异（集合名、字段规格、标量索引字段与
日志契约）；``vector_store/collection.py`` 的 ``VectorCollection`` 是
upsert/delete/count/drop 的唯一实现。本体连接 ``[ontology]`` 独立
database，不与其它库复用客户端。
"""

import threading

from base.dotenv_guard import block_dotenv_autoload as _block_dotenv_autoload  # noqa: F401
from pymilvus import MilvusClient

from base.config import VALID_METRIC_TYPES, OntologyConfig, shared_config
from base.create_logger import logger
from vector_store.collection import (
    CollectionIndexMismatchError,
    CollectionSchemaMismatchError,
    CollectionSpec,
    VectorCollection,
)
from vector_store.filters import escape_expr, json_list
from vector_store.schemas import (
    ONTOLOGY_BM25_INDEXES,
    SCALAR_INDEXED_FIELDS,
    build_ontology_fields,
    build_ontology_functions,
    project_collection_name,
)


# ===========一、模块常量与异常==========
# ONTOLOGY_COLLECTION_DESCRIPTION：本体元素集合说明文本（建集合时写入）。
ONTOLOGY_COLLECTION_DESCRIPTION = "ontology metadata elements (dense+sparse hybrid)"


class OntologySchemaMismatchError(CollectionSchemaMismatchError):
    """本体元数据集合现存字段与定义不一致时抛出，调用方需删除集合重建。"""


class OntologyIndexMismatchError(CollectionIndexMismatchError):
    """本体元数据集合现存索引与配置不一致时抛出，调用方需删除集合重建。"""


class OntologyStore:
    """管理本体元数据按项目集合的存储、索引一致性校验与写入删除计数。

    Input:
        database 名、元素集合名前缀与度量参数（全部必填、无默认值，值由
        调用方从 config.ini 取出注入），及可选的 ``MilvusClient``（测试
        替身注入用）与 ``bm25_enabled``（是否按含 BM25 第三路的 14 字段规格
        建集合；缺省读全局 ``[retrieval] bm25_enabled``）。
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
        bm25_enabled: bool | None = None,
        delete_batch_size: int = 500,
    ) -> None:
        """校验并保存 database、集合前缀与度量配置（fail-fast，不触碰 Milvus）。

        Args:
            collection_prefix: 本体元素集合名前缀。
            database_name: 本体知识库独立的 Milvus database 名。
            metric_type: 稠密向量度量方式（IP / COSINE / L2）。
            client: 可选注入的 ``MilvusClient``（测试替身用）。
            bm25_enabled: 是否按含 BM25 的规格建集合；None 时取全局配置
                ``[retrieval] bm25_enabled``（未迁移的旧集合须保持 False）。
            delete_batch_size: 清理旧元素时单次 ``id in [...]`` 删除批大小。
        Returns:
            None。
        Raises:
            ValueError: 度量方式非法或删除批大小非正时抛出。
        """
        #   1. 启动即校验度量枚举：非法配置在触碰 Milvus 之前就报错。
        if metric_type not in VALID_METRIC_TYPES:
            raise ValueError(
                f"metric_type={metric_type!r} 非法，可选：{VALID_METRIC_TYPES}"
            )
        if delete_batch_size <= 0:
            raise ValueError(f"delete_batch_size={delete_batch_size} 必须为正数")
        #   2. 保存配置为同名大写属性（全部来自调用方注入，无业务默认值）。
        self.COLLECTION_PREFIX = collection_prefix
        self.DATABASE_NAME = database_name
        self.METRIC_TYPE = metric_type
        self.DELETE_BATCH_SIZE = delete_batch_size
        # BM25_ENABLED：集合规格是否含 BM25 字段/函数/索引（与检索侧开关同源）。
        self.BM25_ENABLED = (
            bm25_enabled if bm25_enabled is not None else shared_config().BM25_ENABLED
        )
        # _client：注入的 MilvusClient（测试替身或显式客户端）；None 表示惰性创建。
        self._client = client
        self.logger = logger
        # _client_lock / _collections_lock：惰性客户端与集合缓存构造的互斥锁。
        self._client_lock = threading.Lock()
        self._collections_lock = threading.Lock()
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
            delete_batch_size=getattr(config, "DELETE_BATCH_SIZE", 500),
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
            with self._client_lock:
                if self._client is None:
                    # conf：共享连接配置（仅取 Milvus 地址与端口；database 用本体段值）。
                    conf = shared_config()
                    self._client = MilvusClient(
                        uri=f"http://{conf.MILVUS_HOST}:{conf.MILVUS_PORT}",
                        db_name=self.DATABASE_NAME,
                    )
        return self._client

    def _spec(self) -> CollectionSpec:
        """构造本体元素集合规格（字段来自 schemas，度量与标量索引取本层配置）。

        Returns:
            本体元素集合的 ``CollectionSpec``；``BM25_ENABLED`` 为真时含
            BM25 函数与稀疏索引，否则为与旧集合兼容的 13 字段规格。
        """
        bm25 = self.BM25_ENABLED
        return CollectionSpec(
            fields=tuple(build_ontology_fields(bm25=bm25)),
            description=ONTOLOGY_COLLECTION_DESCRIPTION,
            metric_type=self.METRIC_TYPE,
            scalar_index_fields=SCALAR_INDEXED_FIELDS,
            functions=build_ontology_functions() if bm25 else (),
            extra_vector_indexes=ONTOLOGY_BM25_INDEXES if bm25 else (),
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
            with self._collections_lock:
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
        with self._collections_lock:
            self._collections.pop(project_id, None)
        self.logger.info(
            "====本体元素集合删除完成==: %s（项目 %s）", collection_name, project_id
        )
        return True

    def upsert(self, project_id: str, rows: list[dict]) -> int:
        """批量 upsert 本体元素行到指定项目的集合（同主键覆盖，不堆积物理重复版本）。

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
        written = collection.upsert(rows)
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
            Exception: Milvus 查询或删除失败时透传客户端异常。
        """
        collection = self._collection_for(project_id)
        # project_expr：model_id 值做表达式转义，防注入破坏过滤语义。
        project_expr = f'model_id == "{escape_expr(project_id)}"'
        if not keep_ids:
            collection.delete(project_expr)
            self.logger.info(
                "====本体元素清理旧行完成==: 项目 %s（集合 %s，删除全部旧行）",
                project_id,
                collection.collection_name,
            )
            return
        #   1. 强一致读取现有主键并计算差集（避免超长 not in 表达式）。
        existing_ids = collection.query_ids(
            project_expr, batch_size=self.DELETE_BATCH_SIZE
        )
        keep_set = set(keep_ids)
        stale_ids = [row_id for row_id in existing_ids if row_id not in keep_set]
        #   2. 按批执行 id in [...] 删除，控制单条表达式长度。
        batch_size = self.DELETE_BATCH_SIZE
        for start in range(0, len(stale_ids), batch_size):
            batch = stale_ids[start:start + batch_size]
            collection.delete(f"{project_expr} and id in {json_list(batch)}")
        self.logger.info(
            "====本体元素清理旧行完成==: 项目 %s（集合 %s，保留 %s 个，清理 %s 个）",
            project_id,
            collection.collection_name,
            len(keep_ids),
            len(stale_ids),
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
