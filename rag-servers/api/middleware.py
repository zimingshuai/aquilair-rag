"""ASGI 中间件：请求标识、访问/审计日志与 HTTP 指标。

主要 Input：进入管理应用的 ASGI HTTP 请求。
主要 Output：响应头 ``X-Request-ID``、访问与审计日志行（按分类分别写入
访问/审计日志文件）、Prometheus HTTP 指标、响应头发出前落盘的检索 trace
缓冲；请求体超过配置上限时返回 413 统一信封且不调用下游应用，客户端在
完整请求体到达前断开时返回 400 信封且不调用下游应用。
"""

import re
import time
import uuid

from api.envelope import error
from base.config import reload_shared_config_if_changed, shared_config
from base.create_logger import (
    LOG_CATEGORY_ACCESS,
    LOG_CATEGORY_AUDIT,
    bind_request_id,
    logger,
    reset_request_id,
)
from base.metrics import observe_http_request


# REQUEST_ID_PATTERN：接受调用方传入的 X-Request-ID 的合法形态（防日志注入）。
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
# MUTATING_METHODS：需要记录审计日志的写操作 HTTP 方法。
MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
# _BODY_OK / _BODY_TOO_LARGE / _BODY_DISCONNECTED：请求体读取结果状态。
_BODY_OK = "ok"
_BODY_TOO_LARGE = "too_large"
_BODY_DISCONNECTED = "disconnected"


def _flush_trace_before_response() -> None:
    """在响应头发出前显式把检索 trace 缓冲落盘（失败只告警不影响响应）。

    Returns:
        None。
    """
    try:
        # 延迟导入：避免 api 包导入期与 retrieval 模块形成循环依赖。
        from retrieval.trace import flush_trace

        flush_trace()
    except Exception as exc:
        logger.warning("====检索 trace 落盘失败==: %s", exc)


def _headers_dict(scope: dict) -> dict[str, str]:
    """把 ASGI headers 转为小写键字典（重复头后者覆盖）。"""
    return {
        key.decode("latin-1").lower(): value.decode("latin-1")
        for key, value in scope.get("headers") or []
    }


async def _read_limited_body(receive, max_bytes: int) -> tuple[bytes | None, str]:
    """在上限内读取完整请求体；累计超过上限立即停止读取。

    Args:
        receive: ASGI 接收请求事件的协程。
        max_bytes: 请求体允许的最大字节数（来自共享配置）。
    Returns:
        ``(请求体字节, 状态)``；状态为 ``ok`` / ``too_large`` / ``disconnected``。
        超限或客户端在完整请求体到达前断开时请求体为 None，且不再缓存后续数据。
    """
    chunks: list[bytes] = []
    total = 0
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            return None, _BODY_DISCONNECTED
        if message["type"] != "http.request":
            continue
        chunk = message.get("body", b"") or b""
        total += len(chunk)
        if total > max_bytes:
            return None, _BODY_TOO_LARGE
        chunks.append(chunk)
        if not message.get("more_body", False):
            break
    return b"".join(chunks), _BODY_OK


class RequestContextMiddleware:
    """为每个请求绑定 request_id，输出访问/审计日志并上报 HTTP 指标。

    Input:
        app: 下游 ASGI 应用。
    Return:
        通过 ``__call__`` 处理一次 ASGI 调用；请求标识同时写入响应头与日志上下文。
    """

    def __init__(self, app) -> None:
        """保存下游 ASGI 应用。

        Args:
            app: 下游 ASGI 应用。
        Returns:
            None。
        """
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        """处理一次 ASGI 调用：绑定请求标识、转发请求并在结束时记录日志与指标。

        Args:
            scope: ASGI 请求作用域。
            receive: 接收请求事件的协程。
            send: 发送响应事件的协程。
        Returns:
            None。
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        # 热加载配置：配置文件变化时在每个请求入口刷新共享运行期配置。
        reload_shared_config_if_changed()
        headers = _headers_dict(scope)
        incoming = headers.get("x-request-id", "")
        # request_id：调用方传入的合法请求标识；缺失或非法时生成 32 位新标识。
        request_id = (
            incoming if REQUEST_ID_PATTERN.match(incoming) else uuid.uuid4().hex
        )
        token = bind_request_id(request_id)
        started = time.perf_counter()
        # status_holder：实际响应状态码（下游未正常写出响应时按 500 记）。
        status_holder = {"status": 500}

        async def send_with_request_id(message):
            """在响应起始消息上附加 X-Request-ID 并记录状态码。"""
            if message["type"] == "http.response.start":
                # 响应头发出前落盘 trace：独立进程消费者收到 HTTP 响应后即可读取 JSONL。
                _flush_trace_before_response()
                status_holder["status"] = message["status"]
                raw_headers = list(message.get("headers") or [])
                raw_headers.append((b"x-request-id", request_id.encode("ascii")))
                message = {**message, "headers": raw_headers}
            await send(message)

        try:
            #   1. 请求体大小限制：Content-Length 预检 + 实际接收字节计数（含 chunked）。
            max_body_bytes = shared_config().MAX_REQUEST_BODY_BYTES
            content_length = headers.get("content-length", "").strip()
            try:
                declared_length = int(content_length) if content_length else 0
            except ValueError:
                declared_length = 0
            if declared_length > max_body_bytes:
                body, body_state = None, _BODY_TOO_LARGE
            else:
                body, body_state = await _read_limited_body(receive, max_body_bytes)
            #   2. 超限返回 413、中途断开返回 400，均不调用下游；否则缓存重放。
            if body_state == _BODY_TOO_LARGE:
                response = error(413, "请求体过大")
                await response(scope, receive, send_with_request_id)
            elif body_state == _BODY_DISCONNECTED:
                status_holder["status"] = 400
                logger.warning(
                    "====请求体读取中断==: 客户端在完整请求体到达前断开 method=%s path=%s",
                    scope.get("method", "-"),
                    scope.get("path", "-"),
                )
                try:
                    response = error(400, "客户端在请求体发送完成前断开")
                    await response(scope, receive, send_with_request_id)
                except Exception as exc:
                    logger.warning("====断开请求响应发送失败==: %s", exc)
            else:
                replayed = False

                async def replay_receive():
                    """首次调用返回已缓存的完整请求体，之后透传原始 receive。"""
                    nonlocal replayed
                    if not replayed:
                        replayed = True
                        return {
                            "type": "http.request",
                            "body": body,
                            "more_body": False,
                        }
                    return await receive()

                await self.app(scope, replay_receive, send_with_request_id)
        finally:
            duration = time.perf_counter() - started
            method = scope.get("method", "-")
            # route_path：命中的路由模板；未匹配到路由时记为 unmatched。
            route_path = getattr(scope.get("route"), "path", None) or "unmatched"
            status = status_holder["status"]
            client = scope.get("client")
            client_host = client[0] if client else "-"
            request_path = str(scope.get("path", "-"))
            # caller：调用方身份（v1 由鉴权依赖写入；管理接口成功鉴权后记为 admin）。
            state = scope.get("state") or {}
            caller = state.get("caller")
            if not caller and request_path.startswith("/api/") and status not in (401, 403):
                caller = "admin"
            caller = caller or "-"
            observe_http_request(method, route_path, status, duration)
            logger.info(
                "access method=%s path=%s route=%s status=%s duration_ms=%.2f "
                "client=%s caller=%s",
                method,
                request_path,
                route_path,
                status,
                duration * 1000,
                client_host,
                caller,
                extra={"log_category": LOG_CATEGORY_ACCESS},
            )
            # 写操作审计日志：只记录管理接口的写请求，不记录请求体与密钥。
            if method in MUTATING_METHODS and request_path.startswith("/api/"):
                logger.info(
                    "audit method=%s path=%s status=%s duration_ms=%.2f client=%s caller=%s",
                    method,
                    request_path,
                    status,
                    duration * 1000,
                    client_host,
                    caller,
                    extra={"log_category": LOG_CATEGORY_AUDIT},
                )
            reset_request_id(token)
