"""真实 Milvus / MinIO 集成测试（默认跳过，需 RAG_RUN_INTEGRATION=1）。

主要 Input：``RAG_INTEGRATION_CONFIG`` 指向的测试配置（缺省项目 config.ini）
与真实 Milvus/MinIO 服务。
主要 Output：临时集合创建/加载/计数/删除与临时桶对象读写删除的验证结果。

运行方式：先启动 ``docker-compose.integration.yml``，再设置环境变量执行
``uv run pytest -q -m integration``。测试使用随机名称的临时集合与临时桶，
结束时清理，不触碰生产集合与桶。
"""

import io
import os
import uuid

import pytest
from minio import Minio
from pymilvus import MilvusClient

from base.config import Config
from vector_store.collection import CollectionSpec, VectorCollection
from vector_store.schemas import SCALAR_INDEX_FIELDS, build_chunk_fields


RUN_INTEGRATION = os.getenv("RAG_RUN_INTEGRATION") == "1"
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not RUN_INTEGRATION,
        reason="需要真实 Milvus/MinIO：设置 RAG_RUN_INTEGRATION=1 后执行",
    ),
]


@pytest.fixture()
def live_config() -> Config:
    """加载集成测试配置（环境变量指定路径时优先）。"""
    config_path = os.getenv("RAG_INTEGRATION_CONFIG")
    if config_path:
        return Config(config_file=config_path)
    return Config()


def test_milvus_temporary_collection_lifecycle(live_config: Config) -> None:
    """真实 Milvus 上临时集合：建表/索引/加载/计数/删除全链路。"""
    client = MilvusClient(
        uri=f"http://{live_config.MILVUS_HOST}:{live_config.MILVUS_PORT}",
        db_name=live_config.MILVUS_DATABASE_NAME,
    )
    name = f"rag_it_{uuid.uuid4().hex[:8]}"
    spec = CollectionSpec(
        fields=tuple(build_chunk_fields()),
        description="rag-servers integration probe",
        metric_type=live_config.METRIC_TYPE,
        scalar_index_fields=SCALAR_INDEX_FIELDS,
    )
    collection = VectorCollection(client, name, spec)
    try:
        collection.ensure()
        assert collection.has_collection() is True
        assert collection.count() == 0
    finally:
        collection.drop()
        client.close()


def test_minio_temporary_bucket_roundtrip(live_config: Config) -> None:
    """真实 MinIO：临时桶内对象写入、读取、删除与桶清理。"""
    client = Minio(
        live_config.MINIO_ENDPOINT,
        access_key=live_config.MINIO_ACCESS_KEY,
        secret_key=live_config.MINIO_SECRET_KEY,
        secure=live_config.MINIO_SECURE,
    )
    bucket = f"rag-it-{uuid.uuid4().hex[:8]}"
    object_key = "probe.txt"
    payload = b"rag-servers integration probe"
    try:
        client.make_bucket(bucket)
        client.put_object(bucket, object_key, io.BytesIO(payload), len(payload))
        response = client.get_object(bucket, object_key)
        try:
            assert response.read() == payload
        finally:
            response.close()
            response.release_conn()
        assert client.bucket_exists(bucket) is True
    finally:
        try:
            client.remove_object(bucket, object_key)
        except Exception:
            pass
        if client.bucket_exists(bucket):
            client.remove_bucket(bucket)
