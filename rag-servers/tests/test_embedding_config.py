"""验证向量客户端配置热加载：字段刷新、缓存重建与非法值拒绝。

主要 Input：共享配置形态的假配置对象与默认构造的 EmbeddingClient。
主要 Output：字段/缓存更新与异常保留旧值的断言结果。
"""

from types import SimpleNamespace

import pytest

from vector_store.collection import DENSE_DIM
from vector_store.embedding_client import EmbeddingClient
from vector_store.embedding_config import apply_embedding_config


def _conf(**overrides) -> SimpleNamespace:
    """构造向量配置字段齐全的假配置对象。"""
    values = {
        "EMBEDDING_MODEL": "model-a",
        "EMBEDDING_BASE_URL": "http://embedding.test/api/v3",
        "EMBEDDING_API_KEY": "fake-key",
        "EMBEDDING_DIMENSIONS": DENSE_DIM,
        "EMBEDDING_TIMEOUT_SECONDS": 5,
        "EMBEDDING_MAX_WORKERS": 3,
        "EMBEDDING_QUERY_CACHE_SIZE": 4,
        "EMBEDDING_MAX_RETRIES": 1,
        "EMBEDDING_RETRY_BACKOFF_SECONDS": 0.5,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_apply_embedding_config_refreshes_fields_and_rebuilds_cache() -> None:
    """配置变化后字段更新、缓存按新大小重建、信号量按新并发数重建。"""
    client = EmbeddingClient()
    old_cache = client._embed_cached
    apply_embedding_config(
        client,
        _conf(
            EMBEDDING_MODEL="model-b",
            EMBEDDING_MAX_WORKERS=5,
            EMBEDDING_QUERY_CACHE_SIZE=2,
            EMBEDDING_MAX_RETRIES=3,
        ),
    )
    assert client.model == "model-b"
    assert client.max_workers == 5
    assert client.max_retries == 3
    assert client._embed_cached is not old_cache
    assert client._embed_cached.cache_parameters()["maxsize"] == 2


def test_apply_embedding_config_rejects_invalid_dimensions_and_keeps_old() -> None:
    """热加载维度与集合不一致时抛错且旧字段保持不变。"""
    client = EmbeddingClient()
    old_model = client.model
    with pytest.raises(ValueError, match="dimensions"):
        apply_embedding_config(
            client, _conf(EMBEDDING_MODEL="bad", EMBEDDING_DIMENSIONS=DENSE_DIM + 1)
        )
    assert client.model == old_model
