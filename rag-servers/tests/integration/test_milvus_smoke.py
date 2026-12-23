"""真实 Milvus 集成冒烟测试（默认跳过，需显式开启且不触碰生产集合）。

主要 Input：真实 config.ini 中的 Milvus 连接参数与 ``RAG_RUN_MILVUS_INTEGRATION=1``。
主要 Output：临时集合创建、upsert、强一致计数、query_ids、删除与清理的冒烟断言。

开启方式（PowerShell）：
``$env:RAG_RUN_MILVUS_INTEGRATION="1"; $env:RAG_CONFIG_FILE="<真实 config.ini>"``
测试只创建随机前缀 ``zz_it_*`` 临时集合并确保 finally 中 drop。
"""

import pytest
from pymilvus import DataType

from milvus_it_support import (
    INTEGRATION_SKIP_REASON,
    close_quietly,
    connect_milvus,
    integration_enabled,
    load_configs,
    temp_collection_name,
)
from vector_store.collection import CollectionSpec, VectorCollection, ensure_collection


pytestmark = pytest.mark.skipif(
    not integration_enabled(),
    reason=INTEGRATION_SKIP_REASON,
)


def test_real_milvus_collection_roundtrip() -> None:
    """在真实 Milvus 上验证集合底座的关键写入/强一致读取/清理路径。"""
    app_config, ontology_config = load_configs()
    client = connect_milvus(app_config, ontology_config)
    collection_name = temp_collection_name()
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
            close_quietly(client)
