"""ASGI 中间件：请求标识、访问/审计日志、HTTP 指标与检索端点限流。

主要 Input：进入管理应用的 ASGI HTTP 请求。
主要 Output：响应头 ``X-Request-ID``、访问与审计日志行、Prometheus HTTP
指标；检索端点在限流开启且超限时直接返回 429 统一信封。
"""

import hashlib
import re
import time
import uuid

from starlette.responses import JSONResponse

from api.rate_limit import SlidingWindowLimiter
from base.create_logger import (
    bind_request_id,
    logger,
    reset_request_id,
)
from base.metrics import observe_http_request


# REQUEST_ID_PATTERN：接受调用方传入的 X-Request-ID 的合法形态（防日志注入）。
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
# MUTATING_METHODS：需要记录审计日志的写操作 HTTP 方法。
MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _headers_dict(scope: dict) -> dict[str, str]:
    """把 ASGI headers 转为小写键字典（重复头后者覆盖）。"""
    return {
        key.decode("latin-1").lower(): value.decode("latin-1")
        for key, value in scope.get("headers") or []
    }


# ===========一、请求上下文与访问日志==========
class RequestContextMiddleware:
    """为每个请求绑定 request_id，输出访问/审计日志并上报 HTTP 指标。"""

    def __init__(self, app) -> None:
        """保存下游 ASGI 应用。"""
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        """处理一次 ASGI 调用。"""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = _headers_dict(scope)
        incoming = headers.get("x-request-id", "")
        request_id = (
            incoming if REQUEST_ID_PATTERN.match(incoming) else uuid.uuid4().hex
        )
        token = bind_request_id(request_id)
        started = time.perf_counter()
        status_holder = {"status": 500}

        async def send_with_request_id(message):
            """在响应起始消息上附加 X-Request-ID 并记录状态码。"""
            if message["type"] == "http.response.start":
                status_holder["status"] = message["status"]
                raw_headers = list(message.get("headers") or [])
                raw_headers.append((b"x-request-id", request_id.encode("ascii")))
                message = {**message, "headers": raw_headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            duration = time.perf_counter() - started
            method = scope.get("method", "-")
            route = scope.get("route")
            route_path = getattr(route, "path", None) or "unmatched"
            status = status_holder["status"]
            client = scope.get("client")
            client_host = client[0] if client else "-"
            observe_http_request(method, route_path, status, duration)
            logger.info(
                "access method=%s path=%s route=%s status=%s duration_ms=%.2f client=%s",
                method,
                scope.get("path", "-"),
                route_path,
                status,
                duration * 1000,
                client_host,
            )
            if method in MUTATING_METHODS and str(scope.get("path", "")).startswith(
                "/api/"
            ):
                logger.info(
                    "audit method=%s path=%s status=%s duration_ms=%.2f client=%s",
                    method,
                    scope.get("path", "-"),
                    status,
                    duration * 1000,
                    client_host,
                )
            reset_request_id(token)


# ===========二、检索端点限流==========
class SearchRateLimitMiddleware:
    """按调用方做进程内滑动窗口限流（仅 /api/search/*）。

    调用方键 = 来源 IP + Authorization 头 SHA-256 前 16 位；不保存明文密钥。
    限流状态为单进程内存态：多副本部署需在网关或共享存储层实现全局限流。
    """

    def __init__(
        self, app, limit_per_minute: int = 0, window_seconds: float = 60.0
    ) -> None:
        """保存下游应用与限流参数。"""
        self.app = app
        self.limit = limit_per_minute
        self.window = window_seconds
        self._limiter = SlidingWindowLimiter(window_seconds)

    async def __call__(self, scope, receive, send) -> None:
        """处理一次 ASGI 调用；仅对检索路径生效。"""
        if (
            scope["type"] != "http"
            or self.limit <= 0
            or not str(scope.get("path", "")).startswith("/api/search/")
        ):
            await self.app(scope, receive, send)
            return
        headers = _headers_dict(scope)
        authorization = headers.get("authorization", "")
        token_hash = (
            hashlib.sha256(authorization.encode("utf-8")).hexdigest()[:16]
            if authorization
            else "-"
        )
        client = scope.get("client")
        client_host = client[0] if client else "-"
        allowed, retry_after = self._limiter.allow(
            f"{client_host}:{token_hash}", self.limit
        )
        if not allowed:
            response = JSONResponse(
                status_code=429,
                content={
                    "code": 429,
                    "message": "检索请求过于频繁，请稍后重试",
                    "data": None,
                },
                headers={"Retry-After": str(retry_after)},
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)
