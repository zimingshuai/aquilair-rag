"""MinIO -> Milvus 轮询同步服务。

主要 Input：知识库标识、MinIO 对象和 PostgreSQL 文档账本。
主要 Output：Milvus 分块向量、更新后的文档账本和单轮同步统计。

对象键规范：{knowledge_id}/{doc_id}/{原始文件名}
变更检测：优先比对 MinIO 列举返回的 ETag 指纹（零下载），
仅在指纹缺失的存量记录上做一次性下载回填。
临时文件在单文档处理结束（成功或失败）后立即删除，
本地磁盘占用只与并发处理中的单个文件相关，与知识库总量无关。
"""

import hashlib
import os
import tempfile
import threading
import time

from base.config import Config
from base.create_logger import logger
from core.document_processor import document_processor
from core.embedding_client import embedding_client
from core.sync_helpers import build_vector_rows, extract_name_from_key
from core.vector_store import vector_store
from storage.minio_client import minio_client
from storage.postgres_client import postgres_client, stable_doc_id


# ===========一、同步服务配置==========
class SyncService:
    """协调 MinIO、PostgreSQL 与 Milvus 的文档同步。

    Input:
        知识库标识和可选轮询间隔。
    Return:
        提供单轮同步、后台轮询启动与停止能力。
    """

    def __init__(self) -> None:
        """初始化同步状态和临时目录引用。

        Returns:
            None。
        """
        # conf：同步轮询与默认知识库配置。
        self.conf = Config()
        self.logger = logger
        # running：后台同步线程是否已启动。
        self.running = False
        # _thread、_stop_event：后台线程及其停止信号。
        self._thread = None
        self._stop_event = threading.Event()
        # tmp_dir：当前进程用于下载待处理文档的临时目录。
        self.tmp_dir = None

    def _ensure_tmp(self) -> str:
        """确保同步临时目录存在。

        Returns:
            当前同步服务使用的临时目录路径。
        """
        if not self.tmp_dir:
            self.tmp_dir = tempfile.mkdtemp(prefix="rag_sync_")
        return self.tmp_dir

    # ===========二、对象入库==========
    @staticmethod
    def _hash_file(local_path: str) -> str:
        """流式计算本地文件的内容哈希。

        Args:
            local_path: 本地文件路径。
        Returns:
            SHA-1 十六进制摘要。
        """
        digest = hashlib.sha1()
        with open(local_path, "rb") as source_file:
            for block in iter(lambda: source_file.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _remove_local(self, local_path: str) -> None:
        """删除单个本地临时文件，失败仅记录告警。

        Args:
            local_path: 待删除的本地临时文件路径。
        Returns:
            None。
        """
        try:
            os.remove(local_path)
        except FileNotFoundError:
            return
        except OSError as exc:
            self.logger.warning("====临时文件清理失败==: %s，原因: %s", local_path, exc)

    def _ingest_object(
        self,
        object_key: str,
        knowledge_id: str,
        fingerprint: str = "",
    ) -> None:
        """下载、解析并向量化单个对象，随后更新元数据账本。

        Args:
            object_key: 待入库的 MinIO 对象键。
            knowledge_id: 对象所属知识库标识。
            fingerprint: MinIO 对象 ETag 指纹，用于免下载变更检测。
        Returns:
            None。
        Raises:
            Exception: 下载、解析、编码或存储失败时透传对应异常。
        """
        file_name = extract_name_from_key(object_key)
        doc_id = stable_doc_id(knowledge_id, file_name)
        extension = os.path.splitext(file_name)[1].lower()
        title = file_name
        local_path = os.path.join(self._ensure_tmp(), doc_id + extension)

        #   0. 幂等清理（设计文档 §5.4）：重入库前清掉该文档已有的
        #      Milvus 分块与 chunk_map，防止并发/重复入库产生重复分块
        try:
            vector_store.delete_by_doc_id(doc_id)
            postgres_client.delete_chunk_map_by_doc(doc_id)
        except Exception as exc:
            self.logger.warning("====入库前清理跳过==: %s，原因: %s", doc_id, exc)

        try:
            #   1. 下载并流式计算源文件哈希
            minio_client.download_to(object_key, local_path)
            content_hash = self._hash_file(local_path)

            #   2. 登记文档并生成父子分块
            postgres_client.upsert_document(
                doc_id,
                knowledge_id,
                title,
                object_key,
                file_type=extension.lstrip(".") or None,
                content_hash=content_hash,
                file_name=file_name,
                etag=fingerprint or None,
            )
            chunks = document_processor.process(
                local_path,
                knowledge_id,
                doc_id,
                object_key,
                title,
                source=knowledge_id,
            )

            if not chunks:
                postgres_client.mark_document_status(doc_id, "failed", 0, "无文本内容")
                self.logger.warning("====文档未生成分块==: %s", object_key)
                return

            #   3. 生成向量并写入 Milvus
            texts = [chunk["text"] for chunk in chunks]
            dense_vectors, sparse_vectors = embedding_client.encode(texts)
            rows = build_vector_rows(chunks, dense_vectors, sparse_vectors)
            vector_store.insert_chunks(rows)
            vector_store.flush()

            #   4. 回填分块映射和文档状态
            chunk_maps = [
                (chunk["id"], chunk["parent_id"], doc_id, knowledge_id, None)
                for chunk in chunks
            ]
            postgres_client.insert_chunk_maps(chunk_maps)

            postgres_client.mark_document_status(doc_id, "ingested", len(chunks))
            self.logger.info(
                "====文档入库完成==: %s -> %s 个分块，文档标识 %s",
                object_key,
                len(chunks),
                doc_id,
            )
        finally:
            # 无论成功或失败都释放本地磁盘占用
            self._remove_local(local_path)

    # ===========三、对象删除与变更==========
    def _delete_document(self, doc: dict) -> None:
        """根据账本记录删除文档元数据和 Milvus 向量。

        Args:
            doc: 至少包含 ``id`` 与 ``object_key`` 的文档账本记录。
        Returns:
            None。
        """
        doc_id = doc["id"]
        self.logger.info("====开始删除文档==: %s -> %s", doc_id, doc["object_key"])
        #   1. 先清理可幂等重试的 Milvus 向量，成功后再提交账本终态。
        #      向量删除失败时保留活动账本，下一轮仍能发现并重试该文档。
        vector_store.delete_by_doc_id(doc_id)
        postgres_client.delete_document_rows(doc_id)
        self.logger.info("====文档及向量删除完成==: %s", doc_id)

    @staticmethod
    def _object_fingerprint(stored_object: dict) -> str:
        """从 MinIO 对象元数据生成变更检测指纹。

        Args:
            stored_object: 包含 ``etag``、``size``、``last_modified`` 的元数据。
        Returns:
            ETag 优先；ETag 缺失时退化为 ``size:last_modified`` 组合指纹。
        """
        etag = (stored_object.get("etag") or "").strip()
        if etag:
            return etag
        last_modified = stored_object.get("last_modified")
        return f"{stored_object.get('size')}:{last_modified}"

    def _backfill_document_etag(
        self,
        object_key: str,
        pg_doc: dict,
        fingerprint: str,
    ) -> None:
        """为缺少指纹的存量文档做一次性回填，内容已变时触发重建。

        Args:
            object_key: MinIO 对象键。
            pg_doc: 不含 ``etag`` 的文档账本记录。
            fingerprint: 当前对象的变更检测指纹。
        Returns:
            None。
        """
        doc_id = pg_doc["id"]
        file_name = extract_name_from_key(object_key)
        extension = os.path.splitext(file_name)[1].lower()
        local_path = os.path.join(self._ensure_tmp(), doc_id + extension)
        self.logger.info("====存量文档回填指纹==: %s", object_key)
        try:
            minio_client.download_to(object_key, local_path)
            current_hash = self._hash_file(local_path)
        finally:
            self._remove_local(local_path)

        if current_hash != pg_doc.get("content_hash"):
            # 内容确实变过：走完整重建（会再下载一次，仅存量迁移发生一次）
            self._reingest_object(
                object_key, pg_doc["knowledge_id"], pg_doc, fingerprint
            )
            return
        # 内容未变化：只补齐指纹，之后各轮不再产生任何下载
        postgres_client.update_document_etag(doc_id, fingerprint)

    def _reingest_object(
        self,
        object_key: str,
        knowledge_id: str,
        pg_doc: dict,
        fingerprint: str = "",
    ) -> None:
        """清除旧数据后重新入库已变更对象。

        Args:
            object_key: 已变更的 MinIO 对象键。
            knowledge_id: 对象所属知识库标识。
            pg_doc: 对象对应的文档账本记录。
            fingerprint: 变更后对象的 ETag 指纹。
        Returns:
            None。
        """
        doc_id = pg_doc["id"]
        postgres_client.delete_document_rows(doc_id)
        vector_store.delete_by_doc_id(doc_id)
        self._ingest_object(object_key, knowledge_id, fingerprint)

    # ===========四、单轮同步==========
    def _mark_object_failed(
        self, object_key: str, knowledge_id: str, exc: Exception
    ) -> None:
        """把单个对象的入库失败写回文档账本，便于排查与重试。

        Args:
            object_key: 处理失败的 MinIO 对象键。
            knowledge_id: 对象所属知识库标识。
            exc: 触发失败的异常。
        Returns:
            None。
        """
        doc_id = stable_doc_id(knowledge_id, extract_name_from_key(object_key))
        try:
            postgres_client.mark_document_status(doc_id, "failed", None, str(exc)[:500])
        except Exception as mark_exc:
            self.logger.error("====失败状态回写异常==: %s，原因: %s", doc_id, mark_exc)

    def sync_once(self, knowledge_id: str | None = None) -> dict[str, int]:
        """对指定知识库执行一轮增量同步。

        同步前确保知识库已在账本登记（document 外键约束）。
        单个文档处理失败只回写账本状态并跳过，不中断整轮同步；
        下一轮会自动重试 ``pending`` 和 ``failed`` 状态的文档；其中
        ``pending`` 用于恢复进程硬退出留下的未完成入库（设计文档 §5.4）。

        Args:
            knowledge_id: 目标知识库标识；为空时使用默认知识库。
        Returns:
            ``added``、``changed``、``retried``、``deleted`` 四项同步数量。
        Raises:
            Exception: 对象列举或账本查询等整体性失败时透传对应异常。
        """
        target_knowledge_id = knowledge_id or self.conf.DEFAULT_KNOWLEDGE_ID

        #   0. 确保知识库已在账本登记（document.knowledge_id 有外键约束，
        #      新知识库首个文档入库前必须先有 knowledge_base 行）
        postgres_client.upsert_knowledge_base(
            target_knowledge_id,
            target_knowledge_id,
            description="由同步服务自动登记",
        )

        #   1. 建立 MinIO 对象与 PostgreSQL 文档索引
        minio_objects = minio_client.list_objects(target_knowledge_id)
        minio_by_key = {item["object_key"]: item for item in minio_objects}

        pg_documents = postgres_client.get_documents_by_kb(target_knowledge_id)
        pg_by_key = {
            document["object_key"]: document
            for document in pg_documents
            if document["status"] != "deleted"
        }

        # counters：本轮新增、变更、重试和删除数量（仅统计成功项）。
        counters = {"added": 0, "changed": 0, "retried": 0, "deleted": 0}

        #   2. 基于指纹增量同步：新增入库、未完成/失败重试、变更重建、
        #      存量补指纹（指纹比对零下载）
        for object_key, stored_object in minio_by_key.items():
            fingerprint = self._object_fingerprint(stored_object)
            pg_document = pg_by_key.get(object_key)
            try:
                if pg_document is None:
                    self._ingest_object(object_key, target_knowledge_id, fingerprint)
                    counters["added"] += 1
                elif pg_document.get("status") in {"pending", "failed"}:
                    # pending 可能由硬退出遗留；统一清旧数据后重新入库。
                    self._reingest_object(
                        object_key,
                        target_knowledge_id,
                        pg_document,
                        fingerprint,
                    )
                    counters["retried"] += 1
                elif not pg_document.get("etag"):
                    self._backfill_document_etag(object_key, pg_document, fingerprint)
                elif pg_document["etag"] != fingerprint:
                    self._reingest_object(
                        object_key,
                        target_knowledge_id,
                        pg_document,
                        fingerprint,
                    )
                    counters["changed"] += 1
            except Exception as exc:
                # 单文档失败不阻断整轮：记录日志并标记账本状态。
                self.logger.error(
                    "====文档入库失败==: %s，原因: %s", object_key, exc, exc_info=True
                )
                self._mark_object_failed(object_key, target_knowledge_id, exc)

        #   3. 删除 MinIO 中已不存在的账本文档
        for object_key, pg_document in pg_by_key.items():
            if object_key not in minio_by_key:
                try:
                    self._delete_document(pg_document)
                    counters["deleted"] += 1
                except Exception as exc:
                    self.logger.error(
                        "====文档删除失败==: %s，原因: %s",
                        object_key,
                        exc,
                        exc_info=True,
                    )

        return counters

    # ===========五、后台轮询==========
    def start(
        self,
        knowledge_id: str | None = None,
        poll_interval: int | None = None,
    ) -> None:
        """启动后台轮询同步线程。

        Args:
            knowledge_id: 目标知识库标识；为空时使用默认知识库。
            poll_interval: 轮询间隔秒数；为空时读取项目配置。
        Returns:
            None；服务已运行时直接返回。
        """
        if self.running:
            return
        interval = poll_interval or self.conf.SYNC_POLL_INTERVAL
        self.tmp_dir = tempfile.mkdtemp(prefix="rag_sync_")
        self.running = True
        self._stop_event.clear()

        def loop() -> None:
            """持续执行同步，直至收到停止信号。"""
            while not self._stop_event.is_set():
                try:
                    result = self.sync_once(knowledge_id)
                    self.logger.info("====单轮同步完成==: %s", result)
                except Exception as exc:
                    self.logger.error("====同步异常==: %s", exc, exc_info=True)
                self._stop_event.wait(interval)

        self._thread = threading.Thread(target=loop, daemon=True, name="rag-sync")
        self._thread.start()
        self.logger.info("====同步服务启动==: 轮询间隔 %s 秒", interval)

    def stop(self) -> None:
        """停止后台同步线程。

        Returns:
            None。
        """
        self.running = False
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        self.logger.info("====同步服务已停止==")


# ===========六、模块导出与运行入口==========
# 包级单例
sync_service = SyncService()


if __name__ == "__main__":
    import sys

    # target_knowledge_id：命令行指定的知识库；run_forever：是否持续轮询。
    target_knowledge_id = sys.argv[1] if len(sys.argv) > 1 else None
    run_forever = "--forever" in sys.argv
    if run_forever:
        sync_service.start(knowledge_id=target_knowledge_id)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            sync_service.stop()
    else:
        vector_store.connect()
        vector_store.create_collection_if_not_exists()
        sync_result = sync_service.sync_once(knowledge_id=target_knowledge_id)
        print("同步结果:", sync_result)
        print("Milvus 实体总数:", vector_store.count())
