"""真实 Milvus 集成冒烟测试（默认跳过，需显式开启且不触碰生产集合）。

主要 Input：真实 config.ini 中的 Milvus 连接参数与 ``RAG_RUN_MILVUS_INTEGRATION=1``。
主要 Output：临时集合创建、upsert、强一致计数、query_ids、删除与清理的冒烟断言。

开启方式（PowerShell）：
``$env:RAG_RUN_MILVUS_INTEGRATION="1"; $env:RAG_CONFIG_FILE="<真实 config.ini>"``
测试只创建随机前缀 ``zz_it_*`` 临时集合并确保 finally 中 drop。
"""

import os
import uuid

import pytest
from pymilvus import DataType, MilvusClient

from base.config import Config, OntologyConfig
from vector_store.collection import CollectionSpec, VectorCollection, ensure_collection


pytestmark = pytest.mark.skipif(
    os.getenv("RAG_RUN_MILVUS_INTEGRATION") != "1",
    reason="需要 RAG_RUN_MILVUS_INTEGRATION=1 且可通过 RAG_CONFIG_FILE 访问真实 Milvus",
)


def test_real_milvus_collection_roundtrip() -> None:
    """在真实 Milvus 上验证集合底座的关键写入/强一致读取/清理路径。"""
    app_config = Config()
    ontology_config = OntologyConfig()
    client = MilvusClient(
        uri=f"http://{app_config.MILVUS_HOST}:{app_config.MILVUS_PORT}",
        db_name=ontology_config.DATABASE_NAME,
        timeout=10,
    )
    collection_name = f"zz_it_{uuid.uuid4().hex[:12]}"
    spec = CollectionSpec(
        fields=(
            ("id", DataType.VARCHAR, {"is_primary": True, "max_length": 64}),
            ("dense_vector", DataType.FLOAT_VECTOR, {"dim": 4}),
            ("sparse_vector", DataType.SPARSE_FLOAT_VECTOR, {}),
            ("tag", DataType.VARCHAR, {"max_length": 32}),
        ),
        description="integration smoke",
        metric_type="IP",
        scalar_index_fields=("tag",),
    )
    collection = VectorCollection(client, collection_name, spec)
    try:
        ensure_collection(client, collection_name, spec)
        collection.upsert(
            [
                {
                    "id": "row-1",
                    "dense_vector": [1.0, 0.0, 0.0, 0.0],
                    "sparse_vector": {1: 0.5},
                    "tag": "a",
                },
                {
                    "id": "row-2",
                    "dense_vector": [0.0, 1.0, 0.0, 0.0],
                    "sparse_vector": {2: 0.5},
                    "tag": "b",
                },
            ]
        )
        assert collection.count() == 2
        assert collection.query_ids('tag == "a"', batch_size=10) == ["row-1"]
        collection.delete('id == "row-2"')
        assert collection.count() == 1
    finally:
        try:
            collection.drop()
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()
