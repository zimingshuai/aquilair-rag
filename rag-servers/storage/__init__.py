"""提供 MinIO 对象存储与 PostgreSQL 元数据账本访问能力。

主要 Input：对象键、文件内容、知识库和文档元数据。
主要 Output：按需加载的存储客户端、包级客户端单例和文档标识函数。
"""

from typing import Any

__all__ = [
    "MinioClient",
    "minio_client",
    "PostgresClient",
    "postgres_client",
    "stable_doc_id",
]


# ===========一、延迟导出==========
def __getattr__(name: str) -> Any:
    """按名称延迟加载存储对象，避免包导入时连接外部服务。

    Args:
        name: 调用方请求的包级公开名称。
    Returns:
        对应客户端类、客户端单例或稳定文档标识函数。
    Raises:
        AttributeError: 请求名称不属于公开导出时抛出。
    """
    if name in {"MinioClient", "minio_client"}:
        from storage.minio_client import MinioClient, minio_client

        return {"MinioClient": MinioClient, "minio_client": minio_client}[name]
    if name in {"PostgresClient", "postgres_client"}:
        from storage.postgres_client import PostgresClient, postgres_client

        return {
            "PostgresClient": PostgresClient,
            "postgres_client": postgres_client,
        }[name]
    if name == "stable_doc_id":
        from storage.postgres_utils import stable_doc_id

        return stable_doc_id
    raise AttributeError(f"storage 包没有属性 {name!r}")
