"""验证火山方舟向量客户端：参数校验、并发编码、归一化、失败与缓存语义。

主要 Input：注入的客户端替身与假配置参数。
主要 Output：编码结果、请求参数、服务失败/响应异常校验与查询缓存命中
（客户端调用计数）的验证结果。

隔离策略：全部使用进程内替身，不连接火山方舟或其他外部服务；
模型 ID、接口地址与密钥均为假值。
"""

import math

import pytest

import vector_store.embedding_client as embedding_module
from vector_store.embedding_client import EmbeddingClient
from vector_store.collection import DENSE_DIM
from embedding_client_fakes import FakeArk, FakeSparseValue

# ===========一、测试辅助==========
FAKE_MODEL = "fake-embedding-model"  # 测试用假模型 ID
FAKE_BASE_URL = "https://fake-ark.example/api/v3"  # 测试用假接口地址
FAKE_API_KEY = "fake-key"  # 测试用假密钥


def _client(ark, **overrides) -> EmbeddingClient:
    """构造注入假 SDK 客户端的向量客户端。

    Args:
        ark: 假 SDK 客户端实例。
        **overrides: 覆盖默认测试参数的关键字参数。
    Returns:
        使用假值与假客户端构造的 ``EmbeddingClient``。
    """
    params = {
        "model": FAKE_MODEL,
        "base_url": FAKE_BASE_URL,
        "api_key": FAKE_API_KEY,
        "dimensions": DENSE_DIM,
        "timeout": 5,
        "max_workers": 3,
        "client": ark,
    }
    params.update(overrides)
    return EmbeddingClient(**params)


def _one_hot(position: int, scale: float = 1.0) -> list[float]:
    """构造指定位置为 scale、其余为 0 的稠密向量。

    Args:
        position: 非零分量下标。
        scale: 非零分量取值。
    Returns:
        长度为 ``DENSE_DIM`` 的稠密向量。
    """
    vector = [0.0] * DENSE_DIM
    vector[position] = scale
    return vector


def _fakes_for(texts: list[str]) -> FakeArk:
    """为三条文本构造可区分且非零的预置响应。

    Args:
        texts: 待编码文本列表（最多 3 条）。
    Returns:
        按文本预置 one-hot 向量与单稀疏项的 ``FakeArk``。
    """
    vectors = {text: _one_hot(index) for index, text in enumerate(texts)}
    sparse = {text: [(index + 1, 0.5)] for index, text in enumerate(texts)}
    return FakeArk(vectors=vectors, sparse=sparse)


# ===========二、正常编码==========
def test_encode_preserves_input_order_when_later_finishes_first() -> None:
    """验证后提交先完成时结果仍与输入逐条对应。

    Returns:
        None；断言失败说明并发乱序破坏了结果顺序。
    """
    texts = ["first", "second", "third"]
    fake = _fakes_for(texts)
    fake.delays = {"first": 0.1, "second": 0.05, "third": 0.0}
    client = _client(fake, max_workers=3)

    dense_vectors, sparse_vectors = client.encode(texts)

    assert fake.completion_order.index("third") < fake.completion_order.index("first")
    assert dense_vectors == [_one_hot(0), _one_hot(1), _one_hot(2)]
    assert sparse_vectors == [{1: 0.5}, {2: 0.5}, {3: 0.5}]


def test_dense_vector_is_l2_normalized() -> None:
    """验证替身返回范数为 3 的向量时输出范数为 1。

    Returns:
        None；断言失败说明客户端未做 L2 归一化。
    """
    text = "normalize-me"
    fake = FakeArk(
        vectors={text: _one_hot(0, scale=3.0)},
        sparse={text: [(1, 1.0)]},
    )
    client = _client(fake)

    dense_vectors, _ = client.encode([text])

    assert dense_vectors[0][0] == pytest.approx(1.0)
    assert math.sqrt(sum(value * value for value in dense_vectors[0])) == pytest.approx(1.0)


def test_sparse_vector_converted_to_int_float_dict() -> None:
    """验证稀疏项转成 ``{int: float}`` 字典且类型正确。

    Returns:
        None；断言失败说明稀疏向量形态不符合契约。
    """
    text = "sparse-me"
    fake = FakeArk(
        vectors={text: _one_hot(0)},
        sparse={
            text: [
                FakeSparseValue(4, 2),
                FakeSparseValue(9, 0.25),
            ]
        },
    )
    client = _client(fake)

    _, sparse_vectors = client.encode([text])

    assert sparse_vectors == [{4: 2.0, 9: 0.25}]
    assert all(isinstance(key, int) for key in sparse_vectors[0])
    assert all(isinstance(value, float) for value in sparse_vectors[0].values())


def test_request_parameters_match_multimodal_contract() -> None:
    """验证多模态向量请求的模型、输入、维度与稀疏开关参数。

    Returns:
        None；断言失败说明请求协议与方舟接口约定不一致。
    """
    text = "hello"
    fake = FakeArk(vectors={text: _one_hot(0)}, sparse={text: [(1, 0.5)]})
    client = _client(fake)

    client.encode([text])

    assert fake.requests == [
        {
            "model": FAKE_MODEL,
            "input": [{"type": "text", "text": text}],
            "dimensions": DENSE_DIM,
            "sparse_embedding": {"type": "enabled"},
        }
    ]


def test_single_string_input_is_wrapped_as_list() -> None:
    """验证单条字符串输入按其打包为列表编码。

    Returns:
        None；断言失败说明单条文本未正确包装。
    """
    text = "single"
    fake = FakeArk(vectors={text: _one_hot(0)}, sparse={text: [(1, 0.5)]})
    client = _client(fake)

    dense_vectors, sparse_vectors = client.encode(text)

    assert len(dense_vectors) == 1
    assert len(sparse_vectors) == 1
    assert fake.requests[0]["input"] == [{"type": "text", "text": text}]


def test_empty_list_returns_empty_without_request() -> None:
    """验证空列表直接返回空结果且不创建客户端或发请求。

    Returns:
        None；断言失败说明空输入仍触发了请求。
    """
    fake = FakeArk()
    client = _client(fake, api_key="")

    assert client.encode([]) == ([], [])
    assert fake.requests == []


def test_encode_dense_returns_only_dense_vectors() -> None:
    """验证 ``encode_dense`` 仅返回稠密向量列表。

    Returns:
        None；断言失败说明返回形态不符合调用方契约。
    """
    texts = ["a", "b"]
    fake = _fakes_for(texts)
    client = _client(fake)

    dense_vectors = client.encode_dense(texts)

    assert dense_vectors == [_one_hot(0), _one_hot(1)]
    assert all(len(vector) == DENSE_DIM for vector in dense_vectors)


def test_max_workers_bounds_in_flight_requests() -> None:
    """验证 ``max_workers=2`` 时同时在途请求不超过 2。

    Returns:
        None；断言失败说明并发上限失效。
    """
    texts = ["a", "b", "c", "d"]
    fake = FakeArk(
        vectors={text: _one_hot(0) for text in texts},
        sparse={text: [(1, 0.5)] for text in texts},
        delays={text: 0.08 for text in texts},
    )
    client = _client(fake, max_workers=2)

    dense_vectors, _ = client.encode(texts)

    assert len(dense_vectors) == 4
    assert fake.max_active <= 2


# ===========三、失败语义==========
def test_client_exception_raises_runtime_error_without_key() -> None:
    """验证客户端异常转成 ``RuntimeError`` 且消息不含密钥。

    Returns:
        None；断言失败说明异常未被包装或泄露了密钥。
    """
    fake = FakeArk(error=RuntimeError("fake failure"))
    client = _client(fake)

    with pytest.raises(RuntimeError, match="向量服务调用失败") as exc_info:
        client.encode(["boom"])

    assert FAKE_API_KEY not in str(exc_info.value)


def test_dense_dimension_mismatch_raises() -> None:
    """验证返回稠密维度与配置不符时抛 ``RuntimeError``。

    Returns:
        None；断言失败说明错误维度被静默写入向量库。
    """
    text = "bad-dim"
    fake = FakeArk(
        vectors={text: [1.0] * (DENSE_DIM - 1)},
        sparse={text: [(1, 0.5)]},
    )
    client = _client(fake)

    with pytest.raises(RuntimeError, match="维度"):
        client.encode([text])


@pytest.mark.parametrize("sparse_items", [[], None])
def test_missing_sparse_vector_raises(sparse_items) -> None:
    """验证服务端未返回稀疏向量时抛 ``RuntimeError``。

    Args:
        sparse_items: 注入的空稀疏列表或 None。
    Returns:
        None；断言失败说明稀疏缺失时被静默降级。
    """
    text = "missing-sparse"
    fake = FakeArk(
        vectors={text: _one_hot(0)},
        sparse={text: sparse_items},
    )
    client = _client(fake)

    with pytest.raises(RuntimeError, match="稀疏向量"):
        client.encode([text])


def test_zero_vector_raises() -> None:
    """验证零向量无法归一化时抛 ``RuntimeError``。

    Returns:
        None；断言失败说明零向量进入了检索链路。
    """
    text = "zero"
    fake = FakeArk(
        vectors={text: [0.0] * DENSE_DIM},
        sparse={text: [(1, 0.5)]},
    )
    client = _client(fake)

    with pytest.raises(RuntimeError, match="零向量"):
        client.encode([text])


# ===========四、查询编码缓存==========
def test_query_cache_hits_sdk_once_for_same_text() -> None:
    """验证同一文本两次单条编码只调用一次 SDK（缓存命中不重复请求）。

    Returns:
        None；断言失败说明查询缓存未生效或重复请求了 SDK。
    """
    text = "cached-query"
    fake = FakeArk(vectors={text: _one_hot(0)}, sparse={text: [(1, 0.5)]})
    client = _client(fake, query_cache_size=8)

    first = client.encode([text])
    second = client.encode([text])

    assert first == second
    assert len(fake.requests) == 1


def test_query_cache_separates_distinct_texts() -> None:
    """验证不同文本各自调用 SDK，互不命中缓存。

    Returns:
        None；断言失败说明不同文本被错误地共用缓存项。
    """
    fake = FakeArk(
        vectors={"query-a": _one_hot(0), "query-b": _one_hot(1)},
        sparse={"query-a": [(1, 0.5)], "query-b": [(2, 0.5)]},
    )
    client = _client(fake, query_cache_size=8)

    dense_a, sparse_a = client.encode(["query-a"])
    dense_b, sparse_b = client.encode(["query-b"])

    assert dense_a == [_one_hot(0)]
    assert dense_b == [_one_hot(1)]
    assert len(fake.requests) == 2


def test_batch_encode_bypasses_cache() -> None:
    """验证批量 2 条编码不查不写缓存（每次都真实调用 SDK）。

    Returns:
        None；断言失败说明批量路径误用或写入了缓存。
    """
    texts = ["batch-1", "batch-2"]
    fake = FakeArk(
        vectors={text: _one_hot(index) for index, text in enumerate(texts)},
        sparse={text: [(index + 1, 0.5)] for index, text in enumerate(texts)},
    )
    client = _client(fake, query_cache_size=8)

    client.encode(texts)
    client.encode(texts)

    # 批量不走缓存：两次批量各 2 条 → 共 4 次 SDK 调用。
    assert len(fake.requests) == 4


def test_returned_vectors_are_isolated_from_cache() -> None:
    """验证修改 encode 返回值后再读取，缓存内容不被污染。

    Returns:
        None；断言失败说明返回结构与缓存共享了可变对象。
    """
    text = "mutation-check"
    fake = FakeArk(vectors={text: _one_hot(0)}, sparse={text: [(1, 0.5)]})
    client = _client(fake, query_cache_size=8)

    dense_first, sparse_first = client.encode([text])
    # 调用方修改返回的稠密向量与稀疏字典。
    dense_first[0][0] = 999.0
    sparse_first[0][1] = 999.0

    dense_second, sparse_second = client.encode([text])

    assert dense_second[0][0] == 1.0
    assert sparse_second[0] == {1: 0.5}
    assert len(fake.requests) == 1


def test_query_cache_disabled_zero_size() -> None:
    """验证 ``query_cache_size=0`` 时禁用缓存，每次编码都调用 SDK。

    Returns:
        None；断言失败说明禁用配置未生效。
    """
    text = "no-cache"
    fake = FakeArk(vectors={text: _one_hot(0)}, sparse={text: [(1, 0.5)]})
    client = _client(fake, query_cache_size=0)

    first = client.encode([text])
    second = client.encode([text])

    assert first == second
    assert len(fake.requests) == 2


def test_negative_query_cache_size_raises_value_error() -> None:
    """验证缓存条数为负时构造即抛 ``ValueError``。

    Returns:
        None；断言失败说明负数缓存配置被接受。
    """
    with pytest.raises(ValueError, match="query_cache_size"):
        _client(FakeArk(), query_cache_size=-1)


# ===========五、构造校验与惰性客户端==========
def test_dimensions_mismatch_raises_value_error() -> None:
    """验证构造时维度与 Milvus 集合维度不一致即抛 ``ValueError``。

    Returns:
        None；断言失败说明错误维度配置被接受。
    """
    with pytest.raises(ValueError, match="重建"):
        _client(FakeArk(), dimensions=DENSE_DIM + 1)


def test_missing_model_or_base_url_raises_value_error() -> None:
    """验证模型 ID 或接口地址缺失时构造即抛 ``ValueError``。

    Returns:
        None；断言失败说明必填配置缺失未被拦截。
    """
    with pytest.raises(ValueError, match="model"):
        _client(FakeArk(), model="")
    with pytest.raises(ValueError, match="base_url"):
        _client(FakeArk(), base_url="")


def test_non_positive_workers_or_timeout_raises_value_error() -> None:
    """验证并发数或超时非正时构造即抛 ``ValueError``。

    Returns:
        None；断言失败说明非法数值配置被接受。
    """
    with pytest.raises(ValueError, match="max_workers"):
        _client(FakeArk(), max_workers=0)
    with pytest.raises(ValueError, match="timeout"):
        _client(FakeArk(), timeout=0)


def test_empty_api_key_raises_value_error_on_encode(monkeypatch) -> None:
    """验证未注入客户端且密钥为空时首次编码抛 ``ValueError`` 且不发请求。

    Args:
        monkeypatch: pytest 提供的属性替换夹具。
    Returns:
        None；断言失败说明空密钥被带进客户端或未惰性校验。
    """
    created = []

    def _forbidden_factory(**kwargs):
        """禁止创建 HTTP 客户端的替身工厂。"""
        created.append(kwargs)
        raise AssertionError("密钥为空时不应创建 HTTP 客户端")

    monkeypatch.setattr(embedding_module, "_ArkHttpClient", _forbidden_factory)
    client = EmbeddingClient(
        model=FAKE_MODEL,
        base_url=FAKE_BASE_URL,
        api_key="",
        dimensions=DENSE_DIM,
        timeout=5,
        max_workers=2,
    )

    with pytest.raises(ValueError, match="RAG_EMBEDDING_API_KEY"):
        client.encode(["hello"])
    assert created == []


def test_lazy_http_client_created_once_with_expected_params(monkeypatch) -> None:
    """验证未注入客户端时首次编码惰性创建 HTTP 客户端且后续复用。

    Args:
        monkeypatch: pytest 提供的属性替换夹具。
    Returns:
        None；断言失败说明客户端构造参数不符或发生重复创建。
    """
    fake = FakeArk(vectors={"hello": _one_hot(0)}, sparse={"hello": [(1, 0.5)]})
    created = []

    def _factory(**kwargs):
        """记录构造参数并返回假客户端。"""
        created.append(kwargs)
        return fake

    monkeypatch.setattr(embedding_module, "_ArkHttpClient", _factory)
    client = EmbeddingClient(
        model=FAKE_MODEL,
        base_url=FAKE_BASE_URL,
        api_key=FAKE_API_KEY,
        dimensions=DENSE_DIM,
        timeout=7,
        max_workers=2,
    )

    client.encode(["hello"])
    client.encode(["hello"])

    assert created == [
        {
            "base_url": FAKE_BASE_URL,
            "api_key": FAKE_API_KEY,
            "timeout": 7,
            "max_retries": 2,
            "retry_backoff_seconds": 1.0,
        }
    ]


# ===========六、并发单飞==========
def test_concurrent_same_query_is_single_flight() -> None:
    """多个线程并发编码同一文本时只调用一次上游 SDK，且结果各自隔离。"""
    import threading

    text = "same-concurrent-query"
    fake = FakeArk(
        vectors={text: _one_hot(0)},
        sparse={text: [(1, 0.5)]},
        delays={text: 0.1},
    )
    client = _client(fake, max_workers=4)
    barrier = threading.Barrier(4)
    results: list = []
    errors: list = []

    def _worker() -> None:
        try:
            barrier.wait(timeout=2)
            results.append(client.encode([text]))
        except Exception as exc:  # pragma: no cover - 失败时由断言暴露
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert not errors
    assert len(results) == 4
    assert len(fake.requests) == 1
    assert all(dense == results[0][0] and sparse == results[0][1] for dense, sparse in results)
