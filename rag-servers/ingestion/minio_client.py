"""MinIO 客户端封装。

主要 Input：对象键、本地文件路径和二进制内容。
主要 Output：对象元数据、本地文件、对象键或内容哈希。
"""

import os

from minio import Minio

from base import hashing
from base.config import Config
from base.create_logger import logger


# ===========一、客户端配置==========
class MinioClient:
    """封装 MinIO 对象存储访问。

    Input:
        endpoint: MinIO 服务地址。
        access_key: 访问密钥标识。
        secret_key: 访问密钥内容。
        secure: 是否使用 HTTPS。
        bucket: 默认对象桶名称。
    Return:
        提供对象列举、查询、上传、下载、删除和哈希计算能力。
    """

    def __init__(
        self,
        endpoint: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        secure: bool | None = None,
        bucket: str | None = None,
    ) -> None:
        """初始化 MinIO 客户端连接参数。

        Args:
            endpoint: MinIO 服务地址；为空时读取项目配置。
            access_key: 访问密钥标识；为空时读取项目配置。
            secret_key: 访问密钥内容；为空时读取项目配置。
            secure: 是否使用 HTTPS；为空时读取项目配置。
            bucket: 默认对象桶名称；为空时读取项目配置。
        Returns:
            None。
        Raises:
            ValueError: MinIO 客户端参数无效时抛出。
        """
        config = Config()
        # 连接属性：服务地址、访问凭据、协议开关和默认桶。
        self.endpoint = endpoint or config.MINIO_ENDPOINT
        self.access_key = access_key or config.MINIO_ACCESS_KEY
        self.secret_key = secret_key or config.MINIO_SECRET_KEY
        self.secure = config.MINIO_SECURE if secure is None else secure
        self.bucket = bucket or config.MINIO_BUCKET
        self.logger = logger

        self.client = Minio(
            self.endpoint,
            access_key=self.access_key,
            secret_key=self.secret_key,
            secure=self.secure,
        )

    def _ensure_bucket(self) -> None:
        """确保默认对象桶存在，不存在时创建。

        Returns:
            None。
        Raises:
            Exception: 桶查询或创建失败时透传客户端异常。
        """
        if not self.client.bucket_exists(self.bucket):
            self.client.make_bucket(self.bucket)
            self.logger.info("====创建 MinIO 桶成功==: %s", self.bucket)

    # ===========二、对象查询==========
    def list_objects(self, knowledge_id: str | None = None) -> list[dict]:
        """列出桶内对象，可按知识库前缀过滤。

        Args:
            knowledge_id: 可选知识库标识。
        Returns:
            对象元数据列表。``object_key`` 为对象键，``size`` 为字节数，
            ``etag`` 为对象摘要，``last_modified`` 为最后修改时间。
        Raises:
            Exception: MinIO 查询失败时透传客户端异常。
        """
        self._ensure_bucket()
        prefix = f"{knowledge_id}/" if knowledge_id else ""
        objects = []
        for stored_object in self.client.list_objects(
            self.bucket, prefix=prefix, recursive=True
        ):
            objects.append(
                {
                    "object_key": stored_object.object_name,
                    "size": stored_object.size,
                    "etag": (
                        stored_object.etag.strip('"') if stored_object.etag else ""
                    ),
                    "last_modified": stored_object.last_modified,
                }
            )
        return objects

    def stat_object(self, object_key: str) -> dict | None:
        """获取单个对象的元数据。

        Args:
            object_key: MinIO 对象键。
        Returns:
            包含 ``size``、``etag``、``last_modified`` 的字典；查询失败时
            返回 ``None``。
        """
        try:
            self._ensure_bucket()
            object_stat = self.client.stat_object(self.bucket, object_key)
            return {
                "size": object_stat.size,
                "etag": object_stat.etag.strip('"') if object_stat.etag else "",
                "last_modified": object_stat.last_modified,
            }
        except Exception as exc:
            self.logger.warning(
                "====获取 MinIO 对象元数据失败==: %s，原因: %s",
                object_key,
                exc,
            )
            return None

    # ===========三、对象读写==========
    def download_to(self, object_key: str, target_path: str) -> str:
        """下载对象到本地路径。

        Args:
            object_key: MinIO 对象键。
            target_path: 本地目标路径，父目录不存在时自动创建。
        Returns:
            已写入的本地目标路径。
        Raises:
            Exception: 目录创建或对象下载失败时透传对应异常。
        """
        self._ensure_bucket()
        os.makedirs(os.path.dirname(target_path) or ".", exist_ok=True)
        self.client.fget_object(self.bucket, object_key, target_path)
        self.logger.info("====下载文件成功==: %s -> %s", object_key, target_path)
        return target_path

    def put_object(self, local_path: str, object_key: str) -> str:
        """上传本地文件。

        Args:
            local_path: 本地源文件路径。
            object_key: MinIO 目标对象键。
        Returns:
            上传成功后的对象键。
        Raises:
            Exception: 对象上传失败时透传 MinIO 客户端异常。
        """
        self._ensure_bucket()
        self.client.fput_object(self.bucket, object_key, local_path)
        self.logger.info("====上传文件成功==: %s -> %s", local_path, object_key)
        return object_key

    def remove_object(self, object_key: str) -> None:
        """删除对象。

        Args:
            object_key: 待删除的 MinIO 对象键。
        Returns:
            None。
        Raises:
            Exception: 对象删除失败时透传 MinIO 客户端异常。
        """
        self._ensure_bucket()
        self.client.remove_object(self.bucket, object_key)
        self.logger.info("====删除 MinIO 对象成功==: %s", object_key)

    def get_object_bytes(self, object_key: str) -> bytes:
        """读取对象的完整二进制内容。

        Args:
            object_key: MinIO 对象键。
        Returns:
            对象的完整字节内容。
        Raises:
            Exception: 对象读取失败时透传 MinIO 客户端异常。
        """
        self._ensure_bucket()
        response = self.client.get_object(self.bucket, object_key)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    # ===========四、内容哈希==========
    @staticmethod
    def sha1_hex(data: bytes) -> str:
        """计算二进制内容的 SHA-1 摘要（委托 ``base.hashing`` 单一实现）。

        Args:
            data: 待计算的二进制内容。
        Returns:
            SHA-1 十六进制摘要。
        """
        return hashing.sha1_hex(data)

    @staticmethod
    def content_hash(data: bytes) -> str:
        """计算用于文档变更检测的内容哈希（SHA-1，口径同 ``base.hashing``）。

        Args:
            data: 文档二进制内容。
        Returns:
            完整 SHA-1 十六进制摘要。
        """
        return MinioClient.sha1_hex(data)


# ===========五、模块导出==========
# 包级单例
minio_client = MinioClient()
