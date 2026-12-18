"""v1 知识库引擎 API Key 鉴权与按 Key 滑动窗口限流。

主要 Input：请求的 ``Authorization: Bearer <token>`` 头、环境变量
``RAG_API_KEYS`` 解析出的多 Key 记录，以及历史兼容的检索/管理静态密钥。
主要 Output：``ApiKeyContext``（调用方名称、scope、knowledge_ids allowlist），
或在失败时通过 ``AdminAuthError`` 返回 401/403/429 统一信封。

限流状态是单进程内存态：多副本部署需在网关或共享存储层实现全局限流。
"""

from fastapi import Depends
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from api.envelope import AdminAuthError
from api.rate_limit import SlidingWindowLimiter
from base.api_keys import ApiKeyContext, resolve_api_key
from base.config import Config


config = Config()
API_KEYS = config.API_KEYS
LEGACY_SEARCH_KEY = config.SEARCH_API_KEY
LEGACY_ADMIN_KEY = config.ADMIN_API_KEY

_bearer = HTTPBearer(auto_error=False)
_limiter = SlidingWindowLimiter()
_WWW_AUTHENTICATE = {"WWW-Authenticate": "Bearer"}


def _reject(
    status_code: int, message: str, headers: dict[str, str] | None = None
) -> None:
    """抛出携带统一信封的拒绝响应。"""
    raise AdminAuthError(
        JSONResponse(
            status_code=status_code,
            content={"code": status_code, "message": message, "data": None},
            headers=headers,
        )
    )


def require_api_key(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> ApiKeyContext:
    """FastAPI 依赖：校验 Bearer API Key、权限范围与按 Key 限流。

    Args:
        credentials: HTTPBearer 解析出的凭据（缺失或 scheme 非 Bearer 时为 None）。
    Returns:
        通过鉴权的调用方上下文。
    Raises:
        AdminAuthError: 401（未认证）、403（无检索权限）、429（超过限流）时抛出。
    """
    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not credentials.credentials.strip()
    ):
        _reject(401, "缺少或非法 Authorization: Bearer <API_KEY> 头", _WWW_AUTHENTICATE)
    token = credentials.credentials.strip()
    context = resolve_api_key(
        token, API_KEYS, LEGACY_SEARCH_KEY, LEGACY_ADMIN_KEY
    )
    if context is None:
        _reject(401, "鉴权失败", _WWW_AUTHENTICATE)
    if not context.can_retrieve:
        _reject(403, "当前 API Key 不具备 retrieval 权限")
    limit = (
        context.rate_limit_per_minute
        if context.rate_limit_per_minute is not None
        else config.SEARCH_RATE_LIMIT_PER_MINUTE
    )
    if limit > 0:
        allowed, retry_after = _limiter.allow(context.name, limit)
        if not allowed:
            _reject(
                429,
                "请求过于频繁，请稍后重试",
                {"Retry-After": str(retry_after)},
            )
    return context
