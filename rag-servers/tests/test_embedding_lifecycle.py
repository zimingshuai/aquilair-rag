"""验证向量客户端共享线程池、配置置换资源清理与关闭语义。

主要 Input：注入的向量 SDK/传输替身、构造参数、临时配置与并发编码线程。
主要 Output：执行器复用、commit 后关闭旧资源、pending 关闭与并发编码一致性断言。
"""

import threading
from types import SimpleNamespace

import pytest

import vector_store.embedding_client as embedding_module
from base import config as base_config
from embedding_client_fakes import FakeArk
from test_config_reload_atomic import _full_config_content, _prime_shared
from vector_store.collection import DENSE_DIM
from vector_store.embedding_client import EmbeddingClient
from vector_store.embedding_config import (
    apply_embedding_config_state,
    release_embedding_pending,
    restore_embedding_state,
)


# ===========一、测试辅助==========
FAKE_MODEL = "fake-embedding-model"  # 测试用假模型 ID
FAKE_BASE_URL = "https://fake-ark.example/api/v3"  # 测试用假接口地址
FAKE_API_KEY = "fake-key"  # 测试用假密钥


def _one_hot(position: int) -> list[float]:
    """构造指定位置为 1、其余为 0 的稠密向量。"""
    vector = [0.0] * DENSE_DIM
    vector[position] = 1.0
    return vector


def _fakes_for(texts: list[str]) -> FakeArk:
    """为文本列表构造预置响应的假 SDK 客户端。"""
    vectors = {text: _one_hot(index) for index, text in enumerate(texts)}
    sparse = {text: [(index + 1, 0.5)] for index, text in enumerate(texts)}
    return FakeArk(vectors=vectors, sparse=sparse)


def _client(ark, **overrides) -> EmbeddingClient:
    """构造注入假 SDK 客户端的向量客户端。"""
    params = {
        "model": FAKE_MODEL,
        "base_url": FAKE_BASE_URL,
        "api_key": FAKE_API_KEY,
        "dimensions": DENSE_DIM,
        "timeout": 5,
        "max_workers": 2,
        "client": ark,
    }
    params.update(overrides)
    return EmbeddingClient(**params)


# ===========二、共享线程池与关闭==========
def test_batch_encode_reuses_shared_executor_across_calls() -> None:
    """连续批量 encode 复用同一共享线程池，不重复创建执行器。"""
    texts = ["a", "b"]
    fake = _fakes_for(texts)
    client = _client(fake)
    try:
        client.encode(texts)
        executor = client._executor
        assert executor is not None
        client.encode(texts)
        assert client._executor is executor
        assert executor._shutdown is False
    finally:
        client.close()
    assert executor._shutdown is True
    assert client._executor is None


def test_close_closes_executor_and_transport_and_rejects_later_encode() -> None:
    """close 关闭线程池与传输客户端，之后 encode 明确抛 RuntimeError。"""
    texts = ["a", "b"]
    fake = _fakes_for(texts)
    closed: list[bool] = []
    fake.close = lambda: closed.append(True)
    client = _client(fake)
    client.encode(texts)
    executor = client._executor
    requests_before = len(fake.requests)

    client.close()

    assert executor._shutdown is True
    assert client._executor is None
    assert client._client is None
    assert closed == [True]
    with pytest.raises(RuntimeError, match="已关闭"):
        client.encode(texts)
    with pytest.raises(RuntimeError, match="已关闭"):
        client.encode([])
    assert len(fake.requests) == requests_before
    client.close()  # 幂等：重复关闭不再触发传输层关闭
    assert closed == [True]


def _unit_vector() -> list[float]:
    """构造 DENSE_DIM 长度的 one-hot 向量。"""
    return [1.0] + [0.0] * (DENSE_DIM - 1)


class _UnusableAfterCloseArk(FakeArk):
    """close 后不可用的假传输客户端（close_count 记录关闭次数）。"""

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


def test_reload_commit_closes_replaced_transport_and_executor(
    tmp_path, monkeypatch
) -> None:
    """提交前旧 transport/executor 保持可用，commit hook 才关闭并清理 pending。"""
    path, shared, _ = _prime_shared(tmp_path, monkeypatch)
    vector = _unit_vector()
    texts = ["q", "batch-a", "batch-b"]
    created: list = []

    def _factory(**kwargs):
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
    client.encode(["q"])
    old_transport = created[0]
    client.encode(["batch-a", "batch-b"])
    old_executor = client._executor
    pre_commit_seen: list[tuple[int, bool]] = []

    def probe_commit(conf) -> None:
        pre_commit_seen.append((old_transport.close_count, old_executor._shutdown))

    apply_cb = embedding_module._apply_embedding_config
    monkeypatch.setattr(base_config, "_RELOAD_CALLBACKS", [apply_cb, probe_commit])
    monkeypatch.setattr(
        base_config,
        "_RELOAD_VALIDATORS",
        [embedding_module._validate_embedding_reload],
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
    assert base_config.reload_shared_config_if_changed() is True
    assert pre_commit_seen == [(0, False)]
    assert shared.EMBEDDING_MAX_WORKERS == 5
    assert old_transport.close_count == 1
    assert old_transport.closed is True
    assert old_executor._shutdown is True
    assert client._client is None and client._executor is None
    assert embedding_module._pending_reload_snapshot.snapshot is None

    # 新配置下按需创建新 transport/executor，旧 transport 不再被使用。
    old_requests = len(old_transport.requests)
    client.encode(["batch-a", "batch-b"])
    assert len(created) == 2
    new_transport = created[1]
    assert new_transport is not old_transport
    assert client._client is new_transport
    assert len(old_transport.requests) == old_requests
    assert len(new_transport.requests) == 2
    client.close()


def test_close_embedding_runtime_closes_pending_resources_and_client(
    monkeypatch,
) -> None:
    """lifespan 关闭入口同时释放 pending 旧资源并关闭共享客户端。"""
    transport = _UnusableAfterCloseArk()
    pending_transport = _UnusableAfterCloseArk()
    client = EmbeddingClient(
        model="m",
        base_url="http://embedding.invalid/api/v3",
        api_key="k",
        dimensions=DENSE_DIM,
        timeout=5,
        max_workers=2,
        client=transport,
    )
    closed_executors: list[bool] = []

    class _PendingExecutor:
        def shutdown(self, wait=False) -> None:
            closed_executors.append(wait)

    monkeypatch.setattr(embedding_module, "embedding_client", client)
    monkeypatch.setattr(
        embedding_module._pending_reload_snapshot,
        "snapshot",
        {
            "pending_cleanup": [
                ("transport", pending_transport),
                ("executor", _PendingExecutor()),
            ]
        },
    )
    embedding_module.close_embedding_runtime()
    assert transport.closed is True
    assert pending_transport.closed is True
    assert client._closed is True
    assert closed_executors == [False]
    assert embedding_module._pending_reload_snapshot.snapshot is None


@pytest.mark.parametrize("swap", ["apply", "rollback"])
def test_concurrent_encode_never_observes_partial_runtime_snapshot(swap) -> None:
    """并发编码与 apply/rollback 交错时每次请求均使用完整一致的运行态配置。"""
    texts = ["batch-a", "batch-b"]
    vector = _unit_vector()
    fake = FakeArk(
        vectors={text: vector for text in texts},
        sparse={text: [(1, 0.5)] for text in texts},
    )
    client = EmbeddingClient(client=fake)
    initial_model = client.model
    conf_a = SimpleNamespace(
        EMBEDDING_MODEL="model-a",
        EMBEDDING_BASE_URL="http://embedding.invalid/api/v3",
        EMBEDDING_API_KEY="",
        EMBEDDING_DIMENSIONS=DENSE_DIM,
        EMBEDDING_TIMEOUT_SECONDS=5,
        EMBEDDING_MAX_WORKERS=2,
        EMBEDDING_QUERY_CACHE_SIZE=8,
        EMBEDDING_MAX_RETRIES=2,
        EMBEDDING_RETRY_BACKOFF_SECONDS=1.0,
    )
    conf_b = SimpleNamespace(
        **{**vars(conf_a), "EMBEDDING_MODEL": "model-b", "EMBEDDING_MAX_WORKERS": 3}
    )
    allowed = {initial_model, "model-a", "model-b"}
    errors: list[str] = []
    stop = threading.Event()

    def encoder() -> None:
        while not stop.is_set():
            try:
                client.encode(texts)
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                return

    workers = [threading.Thread(target=encoder) for _ in range(2)]
    for worker in workers:
        worker.start()
    try:
        for index in range(40):
            snapshot = apply_embedding_config_state(
                client, conf_a if index % 2 == 0 else conf_b
            )
            if snapshot is None:
                continue
            if swap == "rollback":
                restore_embedding_state(client, snapshot)
            else:
                release_embedding_pending(snapshot.pop("pending_cleanup", []))
    finally:
        stop.set()
        for worker in workers:
            worker.join()
        client.close()
    assert errors == []
    assert len(fake.requests) > 0
    assert {item["model"] for item in fake.requests} <= allowed
    assert all(item["dimensions"] == DENSE_DIM for item in fake.requests)
