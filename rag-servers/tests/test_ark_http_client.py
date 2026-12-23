"""验证方舟向量 HTTP 客户端的重试、连接复用与响应解析（不连真实服务）。

主要 Input：注入的伪 Session 与伪响应序列。
主要 Output：可重试状态码/网络错误的重试次数、退避耗时与解析结果断言。
"""


import pytest
import requests

from vector_store import ark_http_client


class _FakeResponse:
    """伪 requests.Response：提供状态码、JSON 体与 raise_for_status。"""

    def __init__(self, status_code: int, payload: dict | None = None) -> None:
        self.status_code = status_code
        self._payload = payload or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._payload


class _FakeSession:
    """按序返回响应或抛出异常的 Session 替身。"""

    def __init__(self, outcomes: list) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append(
            {"url": url, "headers": headers, "json": json, "timeout": timeout}
        )
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _success_payload() -> dict:
    return {
        "data": {
            "embedding": [1.0, 0.0],
            "sparse_embedding": [{"index": 3, "value": 0.5}],
        }
    }


def test_create_retries_retryable_status_and_returns_sdk_shape(monkeypatch) -> None:
    """503 后重试成功，返回 SDK 同形对象；退避按指数增长。"""
    sleeps: list[float] = []
    monkeypatch.setattr(ark_http_client.time, "sleep", lambda value: sleeps.append(value))
    session = _FakeSession(
        [
            _FakeResponse(503),
            _FakeResponse(200, _success_payload()),
        ]
    )
    client = ark_http_client.ArkHttpClient(
        "https://ark.example/api/v3",
        "fake-key",
        timeout=5,
        max_retries=2,
        retry_backoff_seconds=0.25,
    )
    client._get_session = lambda: session  # type: ignore[method-assign]
    result = client.create(
        model="fake-model",
        input=[{"type": "text", "text": "hello"}],
        dimensions=2,
        sparse_embedding={"type": "enabled"},
    )
    assert len(session.calls) == 2
    assert sleeps == [0.25]
    assert result.data.embedding == [1.0, 0.0]
    assert result.data.sparse_embedding[0].index == 3


def test_create_retries_request_exception_then_raises(monkeypatch) -> None:
    """网络异常按配置重试，重试耗尽后原样抛出。"""
    sleeps: list[float] = []
    monkeypatch.setattr(ark_http_client.time, "sleep", lambda value: sleeps.append(value))
    session = _FakeSession([requests.Timeout("timeout"), requests.Timeout("timeout")])
    client = ark_http_client.ArkHttpClient(
        "https://ark.example/api/v3",
        "fake-key",
        timeout=5,
        max_retries=1,
        retry_backoff_seconds=0.5,
    )
    client._get_session = lambda: session  # type: ignore[method-assign]
    with pytest.raises(requests.Timeout):
        client.create(model="fake-model", input=[{"type": "text", "text": "x"}])
    assert len(session.calls) == 2
    assert sleeps == [0.5]


def test_sessions_are_thread_local_and_close_closes_all_created(monkeypatch) -> None:
    """线程本地复用 Session；close 关闭全部已创建 Session 并清空登记。"""
    import threading

    created: list = []

    class _ClosingSession:
        """记录关闭状态的 Session 替身。"""

        def __init__(self) -> None:
            self.closed = False
            created.append(self)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(ark_http_client.requests, "Session", _ClosingSession)
    client = ark_http_client.ArkHttpClient(
        "https://ark.example/api/v3", "fake-key", timeout=5
    )
    main_session = client._get_session()
    assert client._get_session() is main_session
    barrier = threading.Barrier(3)
    worker_sessions: list = []

    def _worker() -> None:
        barrier.wait(timeout=2)
        worker_sessions.append(client._get_session())

    threads = [threading.Thread(target=_worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    barrier.wait(timeout=2)
    for thread in threads:
        thread.join(timeout=5)
    assert len(created) == 3
    assert len({id(session) for session in worker_sessions}) == 2
    assert all(session is not main_session for session in worker_sessions)

    client.close()
    assert client._sessions == set()
    assert all(session.closed for session in created)
    # close 后再次使用按需新建 Session，不复用已关闭对象。
    rebuilt = client._get_session()
    assert rebuilt is not main_session
    assert rebuilt.closed is False
    client.close()
    assert rebuilt.closed is True


def test_close_failure_raises_after_attempting_all_sessions(monkeypatch) -> None:
    """Session 关闭失败不吞错：全部尝试后汇总抛 RuntimeError。"""
    closed_attempts: list = []

    class _FailingSession:
        """close 抛错的 Session 替身。"""

        def close(self) -> None:
            closed_attempts.append(True)
            raise OSError("session close boom")

    monkeypatch.setattr(ark_http_client.requests, "Session", _FailingSession)
    client = ark_http_client.ArkHttpClient(
        "https://ark.example/api/v3", "fake-key", timeout=5
    )
    client._get_session()
    with pytest.raises(RuntimeError, match="关闭失败"):
        client.close()
    assert closed_attempts == [True]
    assert client._sessions == set()
