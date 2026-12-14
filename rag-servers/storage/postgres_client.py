"""PostgreSQL 元数据账本封装。

主要 Input：知识库、文档和分块映射元数据。
主要 Output：账本查询结果、状态更新结果和稳定文档标识。
"""

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg2
import psycopg2.extras
from psycopg2.extras import execute_values
from psycopg2.pool import ThreadedConnectionPool

from base.config import Config
from base.create_logger import logger
from storage import postgres_schema
from storage.postgres_admin import ensure_database_exists
from storage.postgres_utils import stable_doc_id as stable_doc_id


# POSTGRES_POOL_MIN_CONNECTIONS：进程内常驻的最小账本连接数。
POSTGRES_POOL_MIN_CONNECTIONS = 1
# POSTGRES_POOL_MAX_CONNECTIONS：并发 API 与同步任务共用的最大账本连接数。
POSTGRES_POOL_MAX_CONNECTIONS = 10
# CHUNK_MAP_BATCH_SIZE：单次批量回填的最大映射行数。
CHUNK_MAP_BATCH_SIZE = 1000


# ===========一、客户端配置==========
class PostgresClient:
    """管理 RAG 知识库、文档和分块映射账本。

    Input: 可选 PostgreSQL 连接字符串。
    Return: 数据库初始化及账本增删改查能力。
    """

    def __init__(self, dsn: str | None = None) -> None:
        """初始化 PostgreSQL 连接参数。

        Args:
            dsn: PostgreSQL 连接字符串；为空时根据项目配置生成。
        Returns:
            None。
        """
        config = Config()
        # dsn：账本数据库连接字符串，不写入日志。
        self.dsn = dsn or (
            f"host={config.PG_HOST} port={config.PG_PORT} "
            f"dbname={config.PG_DATABASE} user={config.PG_USER} "
            f"password={config.PG_PASSWORD}"
        )
        self.logger = logger
        # _pool：首次数据库操作时创建的线程安全连接池。
        self._pool: ThreadedConnectionPool | None = None
        # _pool_lock：避免并发首个请求重复创建连接池。
        self._pool_lock = threading.Lock()

    # ===========二、数据库初始化==========
    def _get_pool(self) -> ThreadedConnectionPool:
        """懒初始化并返回账本连接池。

        Returns:
            线程安全的 psycopg2 连接池。
        Raises:
            psycopg2.Error: 连接池初始化失败时抛出。
        """
        if self._pool is None:
            with self._pool_lock:
                if self._pool is None:
                    self._pool = ThreadedConnectionPool(
                        POSTGRES_POOL_MIN_CONNECTIONS,
                        POSTGRES_POOL_MAX_CONNECTIONS,
                        self.dsn,
                    )
                    self.logger.info(
                        "====PostgreSQL 连接池初始化完成==: 最小 %s，最大 %s",
                        POSTGRES_POOL_MIN_CONNECTIONS,
                        POSTGRES_POOL_MAX_CONNECTIONS,
                    )
        return self._pool

    @contextmanager
    def _connection(self, autocommit: bool = False) -> Iterator:
        """从连接池借出连接，并在操作结束后归还。

        Args:
            autocommit: 是否为本次操作启用自动提交。
        Yields:
            可供当前账本操作使用的 psycopg2 连接。
        Raises:
            psycopg2.Error: 借出连接或 SQL 操作失败时抛出。
        """
        pool = self._get_pool()
        connection = pool.getconn()
        try:
            connection.autocommit = autocommit
            yield connection
        finally:
            pool.putconn(connection, close=bool(connection.closed))

    @contextmanager
    def connection(self, autocommit: bool = False) -> Iterator:
        """借出账本连接的公开上下文管理器，供其他账本模块复用同一连接池。

        Args:
            autocommit: 是否为本次操作启用自动提交。
        Yields:
            可供调用方使用的 psycopg2 连接。
        Raises:
            psycopg2.Error: 借出连接或 SQL 操作失败时抛出。
        """
        # 委托私有实现，保持连接借出与归还逻辑单一来源
        yield from self._connection(autocommit)

    def ensure_database(self) -> None:
        """确保配置的账本数据库存在。

        Returns:
            None。
        Raises:
            psycopg2.Error: 数据库查询或创建失败时抛出。
        """
        ensure_database_exists(Config(), self.logger)

    def ensure_tables(self) -> None:
        """幂等创建账本表和索引（含本体模型与本体元素两张本体账本表）。

        Returns:
            None。
        Raises:
            psycopg2.Error: Schema 初始化失败时抛出。
        """
        with self._connection(autocommit=True) as connection:
            with connection.cursor() as cursor:
                cursor.execute(postgres_schema.CREATE_TABLES_SQL)
                cursor.execute(postgres_schema.MIGRATE_DOCUMENT_ETAG_SQL)
                # 本体模型与本体元素表随账本初始化一并建好
                cursor.execute(postgres_schema.CREATE_ONTOLOGY_TABLES_SQL)
        self.logger.info("====PostgreSQL 账本表准备完成==")

    # ===========三、知识库账本==========
    def upsert_knowledge_base(
        self,
        kb_id: str,
        name: str,
        description: str | None = None,
        config: dict | None = None,
    ) -> None:
        """新增或更新知识库记录。

        Args:
            kb_id: 知识库唯一标识。
            name: 知识库名称。
            description: 可选知识库说明。
            config: 可选知识库扩展配置。
        Returns:
            None。
        Raises:
            psycopg2.Error: 写入失败时抛出。
        """
        config_json = json.dumps(config) if config is not None else None
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    postgres_schema.UPSERT_KNOWLEDGE_BASE_SQL,
                    (kb_id, name, description, config_json),
                )
            connection.commit()
        self.logger.info("====知识库账本保存成功==: %s", kb_id)

    # ===========四、文档账本==========
    def get_document_by_object_key(self, object_key: str) -> dict | None:
        """按 MinIO 对象键查询文档。

        Args:
            object_key: MinIO 对象键。
        Returns:
            文档字段字典；不存在时返回 ``None``。
        """
        with self._connection() as connection:
            with connection.cursor(
                cursor_factory=psycopg2.extras.RealDictCursor
            ) as cursor:
                cursor.execute(
                    postgres_schema.GET_DOCUMENT_BY_OBJECT_KEY_SQL,
                    (object_key,),
                )
                row = cursor.fetchone()
        return dict(row) if row else None

    def get_document_by_id(self, doc_id: str) -> dict | None:
        """按文档 ID 查询文档（MCP/管理接口状态查询用）。

        Args:
            doc_id: 稳定文档标识。
        Returns:
            文档字段字典；不存在时返回 ``None``。
        """
        with self._connection() as connection:
            with connection.cursor(
                cursor_factory=psycopg2.extras.RealDictCursor
            ) as cursor:
                cursor.execute(
                    postgres_schema.GET_DOCUMENT_BY_ID_SQL,
                    (doc_id,),
                )
                row = cursor.fetchone()
        return dict(row) if row else None

    def get_documents_by_kb(self, knowledge_id: str) -> list[dict]:
        """查询知识库下的全部文档。

        Args:
            knowledge_id: 知识库标识。
        Returns:
            文档字段字典列表。
        """
        with self._connection() as connection:
            with connection.cursor(
                cursor_factory=psycopg2.extras.RealDictCursor
            ) as cursor:
                cursor.execute(
                    postgres_schema.GET_DOCUMENTS_BY_KB_SQL,
                    (knowledge_id,),
                )
                rows = cursor.fetchall()
        return [dict(row) for row in rows]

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
        """新增或更新文档账本记录。

        Args:
            doc_id: 稳定文档标识。
            knowledge_id: 所属知识库标识。
            title: 文档标题。
            object_key: MinIO 对象键。
            file_type: 可选文件扩展类型。
            content_hash: 可选文档内容哈希。
            file_name: 可选原始文件名。
            etag: 可选 MinIO 对象 ETag 指纹，用于免下载变更检测。
        Returns:
            None。
        """
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    postgres_schema.UPSERT_DOCUMENT_SQL,
                    (
                        doc_id,
                        knowledge_id,
                        title,
                        file_name,
                        object_key,
                        file_type,
                        content_hash,
                        etag,
                    ),
                )
            connection.commit()
        self.logger.info("====文档账本保存成功==: %s", doc_id)

    def update_document_etag(self, doc_id: str, etag: str) -> None:
        """回填存量文档记录的 ETag 指纹。

        Args:
            doc_id: 稳定文档标识。
            etag: MinIO 对象 ETag 指纹。
        Returns:
            None。
        """
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    postgres_schema.UPDATE_DOCUMENT_ETAG_SQL,
                    (etag, doc_id),
                )
            connection.commit()
        self.logger.info("====文档 ETag 回填成功==: %s", doc_id)

    def mark_document_status(
        self,
        doc_id: str,
        status: str,
        chunk_count: int | None = None,
        error_msg: str | None = None,
    ) -> None:
        """更新文档处理状态。

        Args:
            doc_id: 稳定文档标识。
            status: 目标处理状态。
            chunk_count: 可选分块数量。
            error_msg: 可选错误摘要。
        Returns:
            None。
        """
        with self._connection() as connection:
            with connection.cursor() as cursor:
                if chunk_count is not None:
                    cursor.execute(
                        postgres_schema.UPDATE_DOCUMENT_STATUS_WITH_COUNT_SQL,
                        (status, chunk_count, error_msg, doc_id),
                    )
                else:
                    cursor.execute(
                        postgres_schema.UPDATE_DOCUMENT_STATUS_SQL,
                        (status, error_msg, doc_id),
                    )
            connection.commit()
        self.logger.info("====文档状态更新成功==: %s -> %s", doc_id, status)

    def delete_document_rows(self, doc_id: str) -> str | None:
        """清除分块映射并将文档标记为已删除。

        Args:
            doc_id: 稳定文档标识。
        Returns:
            文档对应的 MinIO 对象键；文档不存在时返回 ``None``。
        """
        with self._connection() as connection:
            with connection.cursor() as cursor:
                #   1. 事务内：取对象键（供 MinIO 侧后续清理）、清分块映射、
                #      标记文档删除——三步同事务，避免留下半清理状态
                cursor.execute(
                    postgres_schema.GET_DOCUMENT_OBJECT_KEY_SQL,
                    (doc_id,),
                )
                row = cursor.fetchone()
                object_key = row[0] if row else None
                cursor.execute(postgres_schema.DELETE_CHUNK_MAP_BY_DOC_SQL, (doc_id,))
                cursor.execute(postgres_schema.MARK_DOCUMENT_DELETED_SQL, (doc_id,))
            #   2. 事务提交后调用方才可安全删除 Milvus 向量（顺序敏感）
            connection.commit()
        self.logger.info("====文档账本删除标记完成==: %s", doc_id)
        return object_key

    def delete_chunk_map_by_doc(self, doc_id: str) -> int:
        """物理删除指定文档的全部分块映射行。

        用于重新入库前的幂等清理（设计文档 §5.4），
        与 ``delete_document_rows`` 的「标记删除」不同，本方法不改动
        document 行本身。

        Args:
            doc_id: 稳定文档标识。
        Returns:
            实际删除的映射行数。
        """
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(postgres_schema.DELETE_CHUNK_MAP_BY_DOC_SQL, (doc_id,))
                deleted = cursor.rowcount
            connection.commit()
        if deleted:
            self.logger.info("====分块映射清理完成==: %s -> %s 行", doc_id, deleted)
        return deleted

    # ===========五、分块映射==========
    def insert_chunk_maps(
        self, chunk_maps: list[tuple[str, str, str, str, int | None]]
    ) -> None:
        """批量幂等写入分块与文档的映射。

        Args:
            chunk_maps: 映射行列表；每项依次为 ``chunk_id``（分块标识）、
                ``parent_id``（父块标识）、``doc_id``（文档标识）、
                ``knowledge_id``（知识库标识）、``entity_id``（可选 Milvus 标识）。
        Returns:
            None。
        """
        if not chunk_maps:
            return
        with self._connection() as connection:
            with connection.cursor() as cursor:
                execute_values(
                    cursor,
                    postgres_schema.INSERT_CHUNK_MAPS_SQL,
                    chunk_maps,
                    page_size=CHUNK_MAP_BATCH_SIZE,
                )
            connection.commit()
        self.logger.info("====分块映射批量回填成功==: %s 行", len(chunk_maps))

    def get_chunk_ids_by_doc(self, doc_id: str) -> list[str]:
        """查询文档的全部分块标识。

        Args:
            doc_id: 稳定文档标识。
        Returns:
            分块标识列表。
        """
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(postgres_schema.GET_CHUNK_IDS_BY_DOC_SQL, (doc_id,))
                rows = cursor.fetchall()
        return [row[0] for row in rows]


# ===========六、模块导出==========
# 包级单例
postgres_client = PostgresClient()
