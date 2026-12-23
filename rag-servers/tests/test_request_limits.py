"""验证请求体大小限制中间件：Content-Length 与 chunked/无长度请求均生效。

主要 Input：直接 ASGI 调用与 TestClient 构造的 HTTP 请求、共享配置上限。
主要 Output：413 统一信封、X-Request-ID 保留、下游未调用与上限内请求体重放断言。
"""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from api.admin import create_admin_app
from api.middleware import RequestContextMiddleware
from base.config import shared_config
from tests.v1_test_support import build_v1_env, install_admin_key


def _scope(headers=None) -> dict:
    """构造最小 ASGI HTTP 作用域。"""
    return {
        "type": "http",
        "method": "POST",
        "path": "/api/ontology/sync",
        "headers": list(headers or []),
        "client": ("127.0.0.1", 12345),
        "state": {},
    }


async def _run(app, scope, messages) -> tuple[list[dict], list[int]]:
    """驱动一次 ASGI 调用，返回发送事件与 receive 调用记录。"""
    sent: list[dict] = []
    receive_calls: list[int] = []
    iterator = iter(messages)

    async def receive():
        receive_calls.append(1)
        try:
            return next(iterator)
        except StopIteration:
            return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)
    return sent, receive_calls


def _parse_response(sent: list[dict]) -> tuple[int, dict, dict]:
    """从 ASGI 发送事件解析状态码、响应头与 JSON 响应体。"""
    start = next(item for item in sent if item["type"] == "http.response.start")
    headers = {
        key.decode("latin-1").lower(): value.decode("latin-1")
        for key, value in start.get("headers") or []
    }
    body = b"".join(
        item.get("body", b"")
        for item in sent
        if item["type"] == "http.response.body"
    )
    return start["status"], headers, json.loads(body)


def _downstream(calls: list[bytes]):
    """构造记录调用并回显请求体的下游 ASGI 应用。"""

    async def app(scope, receive, send):
        body = b""
        while True:
            message = await receive()
            if message["type"] == "http.request":
                body += message.get("body", b"")
                if not message.get("more_body", False):
                    break
            elif message["type"] == "http.disconnect":
                break
        calls.append(body)
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": json.dumps({"body": body.decode("utf-8")}).encode("utf-8"),
            }
        )

    return app


def test_content_length_over_limit_returns_413_without_calling_downstream(
    monkeypatch,
) -> None:
    """Content-Length 超过上限时直接返回 413 信封且不读取请求体、不调用下游。"""
    monkeypatch.setattr(shared_config(), "MAX_REQUEST_BODY_BYTES", 8)
    calls: list[bytes] = []
    app = RequestContextMiddleware(_downstream(calls))
    scope = _scope(
        headers=[
            (b"content-length", b"20"),
            (b"x-request-id", b"req-limit-1"),
        ]
    )
    sent, receive_calls = asyncio.run(
        _run(
            app,
            scope,
            [{"type": "http.request", "body": b"x" * 20, "more_body": False}],
        )
    )
    status, headers, payload = _parse_response(sent)
    assert status == 413
    assert payload == {"code": 413, "message": "请求体过大", "data": None}
    assert headers["x-request-id"] == "req-limit-1"
    assert calls == []
    assert receive_calls == []


@pytest.mark.parametrize(
    "headers",
    [[], [(b"transfer-encoding", b"chunked")]],
    ids=["no-content-length", "chunked"],
)
def test_chunked_or_unknown_length_body_over_limit_rejects_and_stops_reading(
    monkeypatch, headers
) -> None:
    """无 Content-Length / chunked 请求按实际字节计数，超限立即停止读取并返回 413。"""
    monkeypatch.setattr(shared_config(), "MAX_REQUEST_BODY_BYTES", 8)
    calls: list[bytes] = []
    app = RequestContextMiddleware(_downstream(calls))
    scope = _scope(headers=headers)
    messages = [
        {"type": "http.request", "body": b"123456", "more_body": True},
        {"type": "http.request", "body": b"7890", "more_body": True},
        {"type": "http.request", "body": b"never-read", "more_body": False},
    ]
    sent, receive_calls = asyncio.run(_run(app, scope, messages))
    status, _, payload = _parse_response(sent)
    assert status == 413
    assert payload == {"code": 413, "message": "请求体过大", "data": None}
    assert calls == []
    assert len(receive_calls) == 2


def test_body_within_limit_is_cached_and_replayed_to_downstream(monkeypatch) -> None:
    """上限内分块请求体被缓存重放，下游收到完整请求体。"""
    monkeypatch.setattr(shared_config(), "MAX_REQUEST_BODY_BYTES", 64)
    calls: list[bytes] = []
    app = RequestContextMiddleware(_downstream(calls))
    messages = [
        {"type": "http.request", "body": b"hello ", "more_body": True},
        {"type": "http.request", "body": b"world", "more_body": False},
    ]
    sent, _ = asyncio.run(_run(app, _scope(), messages))
    status, headers, payload = _parse_response(sent)
    assert status == 200
    assert payload == {"body": "hello world"}
    assert calls == [b"hello world"]
    assert "x-request-id" in headers


def test_testclient_returns_413_envelope_for_oversized_body(monkeypatch) -> None:
    """经真实管理应用的 TestClient 请求体超限返回 413 信封与 X-Request-ID。"""
    env = build_v1_env(monkeypatch)
    monkeypatch.setattr(shared_config(), "MAX_REQUEST_BODY_BYTES", 64)
    headers = install_admin_key(monkeypatch)
    response = env.client.post(
        "/v1/retrieval/fetch",
        headers=headers,
        json={"knowledge_id": "ontology:proj-a", "item_id": "x" * 200},
    )
    assert response.status_code == 413
    assert response.json() == {"code": 413, "message": "请求体过大", "data": None}
    assert response.headers.get("X-Request-ID")


def test_trace_flush_failure_returns_response_and_warns(monkeypatch, caplog) -> None:
    """响应前 trace 落盘失败只记录中文警告，不改变响应与 request_id。"""
    import retrieval.trace as trace_mod

    def _fail_flush() -> None:
        """模拟 trace 落盘异常。"""
        raise OSError("模拟落盘失败")

    monkeypatch.setattr(trace_mod, "flush_trace", _fail_flush)
    caplog.set_level("WARNING", logger="rag-servers")
    response = TestClient(create_admin_app()).get(
        "/healthz", headers={"X-Request-ID": "req-trace-fail"}
    )
    assert response.status_code == 200
    assert response.headers["x-request-id"] == "req-trace-fail"
    assert "====检索 trace 落盘失败==" in caplog.text
    assert "模拟落盘失败" in caplog.text
