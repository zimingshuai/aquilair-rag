"""验证向量客户端配置热加载：字段刷新、缓存重建与非法值拒绝。

主要 Input：共享配置形态的假配置对象与默认构造的 EmbeddingClient。
主要 Output：字段/缓存更新与异常保留旧值的断言结果。
"""

from types import SimpleNamespace

import pytest

from base import config as base_config
from embedding_client_fakes import FakeArk
from test_config_reload_atomic import _full_config_content, _prime_shared
import vector_store.embedding_client as embedding_module
from vector_store.collection import DENSE_DIM
from vector_store.embedding_client import EmbeddingClient
from vector_store.embedding_config import apply_embedding_config, validate_embedding_conf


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


def _unit_vector() -> list[float]:
    """构造 DENSE_DIM 长度的 one-hot 向量。"""
    return [1.0] + [0.0] * (DENSE_DIM - 1)


def _test_conf(**overrides) -> SimpleNamespace:
    """构造与测试配置一致的配置对象。"""
    values = {
        "EMBEDDING_MODEL": "test-embedding-model",
        "EMBEDDING_BASE_URL": "http://embedding.invalid/api/v3",
        "EMBEDDING_API_KEY": "",
        "EMBEDDING_DIMENSIONS": DENSE_DIM,
        "EMBEDDING_TIMEOUT_SECONDS": 5,
        "EMBEDDING_MAX_WORKERS": 2,
        "EMBEDDING_QUERY_CACHE_SIZE": 8,
        "EMBEDDING_MAX_RETRIES": 2,
        "EMBEDDING_RETRY_BACKOFF_SECONDS": 1.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"EMBEDDING_MODEL": ""}, "model"),
        ({"EMBEDDING_BASE_URL": ""}, "base_url"),
        ({"EMBEDDING_DIMENSIONS": DENSE_DIM + 1}, "dimensions"),
        ({"EMBEDDING_MAX_WORKERS": 0}, "max_workers"),
        ({"EMBEDDING_TIMEOUT_SECONDS": 0}, "timeout"),
        ({"EMBEDDING_QUERY_CACHE_SIZE": -1}, "query_cache_size"),
        ({"EMBEDDING_MAX_RETRIES": -1}, "max_retries"),
        ({"EMBEDDING_RETRY_BACKOFF_SECONDS": -0.5}, "retry_backoff"),
    ],
)
def test_validate_embedding_conf_rejects_invalid_values(overrides, match) -> None:
    """向量预校验函数对非法字段抛 ValueError 并点名字段。"""
    with pytest.raises(ValueError, match=match):
        validate_embedding_conf(_test_conf(**overrides))


def test_validate_embedding_conf_skips_unconfigured_embedding() -> None:
    """模型/地址/维度均未配置时跳过校验，兼容仅含其他段的配置。"""
    validate_embedding_conf(
        _test_conf(
            EMBEDDING_MODEL="",
            EMBEDDING_BASE_URL="",
            EMBEDDING_DIMENSIONS=0,
        )
    )


def test_hot_reload_validator_rejects_invalid_embedding_config() -> None:
    """已注册的 embedding 预校验对非法向量配置抛 ValueError。"""
    with pytest.raises(ValueError, match="max_workers"):
        embedding_module._validate_embedding_reload(
            _test_conf(EMBEDDING_MAX_WORKERS=0), None
        )


def test_apply_embedding_config_replaces_executor_for_new_max_workers() -> None:
    """max_workers 变更后旧线程池关闭，后续批量编码按新并发数创建线程池。"""
    texts = ["w1", "w2", "w3", "w4"]
    vector = _unit_vector()
    fake = FakeArk(
        vectors={text: vector for text in texts},
        sparse={text: [(1, 0.5)] for text in texts},
        delays={text: 0.02 for text in texts},
    )
    client = EmbeddingClient(client=fake)
    try:
        client.encode(texts)
        old_executor = client._executor
        old_semaphore = client._semaphore
        assert old_executor is not None
        apply_embedding_config(client, _test_conf(EMBEDDING_MAX_WORKERS=5))
        assert client.max_workers == 5
        assert old_executor._shutdown is True
        assert client._executor is None
        assert client._semaphore is not old_semaphore

        client.encode(texts)
        new_executor = client._executor
        assert new_executor is not None
        assert new_executor is not old_executor
        assert new_executor._max_workers == 5
        assert fake.max_active <= 5
    finally:
        client.close()


def test_reload_validator_failure_preserves_embedding_state(
    tmp_path, monkeypatch
) -> None:
    """热加载预校验失败时 embedding 字段/缓存/信号量/执行器/客户端均不变。"""
    path, shared, _ = _prime_shared(tmp_path, monkeypatch)
    assert shared.EMBEDDING_MAX_WORKERS == 2
    vector = _unit_vector()
    fake = FakeArk(
        vectors={"q": vector, "batch-a": vector, "batch-b": vector},
        sparse={"q": [(1, 0.5)], "batch-a": [(1, 0.5)], "batch-b": [(1, 0.5)]},
    )
    client = EmbeddingClient(client=fake)
    monkeypatch.setattr(embedding_module, "embedding_client", client)
    monkeypatch.setattr(embedding_module._pending_reload_snapshot, "snapshot", None)
    client.encode(["q"])
    client.encode(["batch-a", "batch-b"])
    old_cache = client._embed_cached
    old_semaphore = client._semaphore
    old_executor = client._executor
    old_requests = len(fake.requests)
    apply_cb = embedding_module._apply_embedding_config
    monkeypatch.setattr(base_config, "_RELOAD_CALLBACKS", [apply_cb])
    monkeypatch.setattr(
        base_config, "_RELOAD_VALIDATORS", [embedding_module._validate_embedding_reload]
    )
    monkeypatch.setattr(base_config, "_RELOAD_ROLLBACKS", {})

    path.write_text(
        _full_config_content({("embedding", "model"): ""}), encoding="utf-8"
    )
    assert base_config.reload_shared_config_if_changed() is False

    assert client.model == "test-embedding-model"
    assert client.max_workers == 2
    assert client._embed_cached is old_cache
    assert client._semaphore is old_semaphore
    assert client._executor is old_executor
    assert old_executor._shutdown is False
    assert len(fake.requests) == old_requests
    client.close()


def test_reload_callback_failure_rolls_back_embedding_state(
    tmp_path, monkeypatch
) -> None:
    """后续回调失败时恢复仍可用的旧 transport/executor/缓存/信号量，不关闭旧资源。"""
    path, shared, _ = _prime_shared(tmp_path, monkeypatch)
    vector = _unit_vector()
    texts = ["rollback-query", "batch-a", "batch-b"]
    created: list = []

    class _UnusableAfterCloseArk(FakeArk):
        """close 后不可用的假传输客户端（模拟真实已关闭 transport）。"""

        def __init__(self, **kwargs) -> None:
            super().__init__(**kwargs)
            self.closed = False
            self.close_count = 0

        def _create(self, **kwargs):
            if self.closed:
                raise RuntimeError("传输客户端已关闭")
            return super()._create(**kwargs)

        def close(self) -> None:
            self.close_count += 1
            self.closed = True

    def _factory(**kwargs):
        """每次延迟创建新的假传输客户端并记录。"""
        fake = _UnusableAfterCloseArk(
            vectors={text: vector for text in texts},
            sparse={text: [(1, 0.5)] for text in texts},
        )
        created.append(fake)
        return fake

    monkeypatch.setattr(embedding_module, "_ArkHttpClient", _factory)
    monkeypatch.setattr(embedding_module._pending_reload_snapshot, "snapshot", None)
    client = EmbeddingClient(api_key="fake-key")
    monkeypatch.setattr(embedding_module, "embedding_client", client)
    client.encode(["rollback-query"])
    old_transport = created[0]
    client.encode(["batch-a", "batch-b"])
    old_cache = client._embed_cached
    old_semaphore = client._semaphore
    old_executor = client._executor
    old_requests = len(old_transport.requests)
    assert old_cache.cache_info().currsize == 1

    def _boom(conf) -> None:
        """模拟后续回调失败。"""
        raise RuntimeError("callback boom")

    apply_cb = embedding_module._apply_embedding_config
    monkeypatch.setattr(base_config, "_RELOAD_CALLBACKS", [apply_cb, _boom])
    monkeypatch.setattr(
        base_config, "_RELOAD_VALIDATORS", [embedding_module._validate_embedding_reload]
    )
    monkeypatch.setattr(
        base_config,
        "_RELOAD_ROLLBACKS",
        {id(apply_cb): embedding_module._rollback_embedding_config},
    )
    monkeypatch.setattr(
        base_config,
        "_RELOAD_COMMITS",
        {id(apply_cb): embedding_module._commit_embedding_config},
    )
    path.write_text(
        _full_config_content(
            {
                ("embedding", "max_workers"): "5",
                ("embedding", "query_cache_size"): "2",
                ("embedding", "base_url"): "http://embedding2.invalid/api/v3",
            }
        ),
        encoding="utf-8",
    )
    assert base_config.reload_shared_config_if_changed() is False

    assert shared.EMBEDDING_MAX_WORKERS == 2
    assert client.model == "test-embedding-model"
    assert client.base_url == "http://embedding.invalid/api/v3"
    assert client.max_workers == 2
    assert client.query_cache_size == 8
    assert client._client is old_transport
    assert old_transport.close_count == 0
    assert client._semaphore is old_semaphore
    assert client._embed_cached is old_cache
    assert old_cache.cache_info().currsize == 1
    assert client._executor is old_executor
    assert old_executor._shutdown is False
    assert embedding_module._pending_reload_snapshot.snapshot is None

    # 回滚恢复的旧缓存/旧 transport/旧 executor 仍可继续编码。
    client.encode(["rollback-query"])
    assert len(old_transport.requests) == old_requests
    client.encode(["batch-a", "batch-b"])
    assert client._executor is old_executor
    assert old_transport.closed is False
    assert len(old_transport.requests) == old_requests + 2
    client.close()
    assert old_executor._shutdown is True
    assert old_transport.close_count == 1
