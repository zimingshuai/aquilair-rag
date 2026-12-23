"""v1 查询接口鉴权：按调用方 API Key 校验并做每 Key 滑动窗口限流。

主要 Input：请求的 ``Authorization: Bearer <Key>`` 头、``config.ini [app]
api_keys``（或环境变量 ``RAG_API_KEYS``）解析出的 API Key 记录，以及兼容
放行用的管理密钥。
主要 Output：``ApiKeyContext``（调用方名称、知识库访问范围、限流值），或在
失败时通过 ``AdminAuthError`` 返回 401/429 统一信封。

限流状态是单进程内存态：多副本部署需在网关或共享存储层实现全局限流。
"""

from fastapi import Depends, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from api.envelope import AdminAuthError
from api.rate_limit import SlidingWindowLimiter
from base.api_keys import ApiKeyContext, resolve_api_key
from base.config import register_reload_callback, shared_config
from base.create_logger import logger


# config：进程内共享配置（热加载后原地刷新，鉴权与限流参数随之生效）。
config = shared_config()
# API_KEYS：按调用方 API Key 记录快照（config.ini [app] api_keys 或环境变量 RAG_API_KEYS）。
API_KEYS = config.API_KEYS
# ADMIN_API_KEY：管理密钥快照；请求 Key 与之相同时以运维身份放行。
ADMIN_API_KEY = config.ADMIN_API_KEY

_bearer = HTTPBearer(auto_error=False)
# _limiter：单进程滑动窗口限流器（窗口与桶上限读取 config.ini [app] 配置）。
_limiter = SlidingWindowLimiter(
    window_seconds=config.RATE_LIMIT_WINDOW_SECONDS,
    max_keys=config.RATE_LIMIT_MAX_KEYS,
)


def _apply_v1_auth_config(conf) -> None:
    """配置热加载后刷新 API Key 快照、管理密钥与限流参数。

    Args:
        conf: 刷新后的共享配置实例。
    Returns:
        None。
    """
    global API_KEYS, ADMIN_API_KEY, _limiter
    API_KEYS = conf.API_KEYS
    ADMIN_API_KEY = conf.ADMIN_API_KEY
    if (
        _limiter.window != conf.RATE_LIMIT_WINDOW_SECONDS
        or _limiter._max_keys != conf.RATE_LIMIT_MAX_KEYS
    ):
        _limiter = SlidingWindowLimiter(
            window_seconds=conf.RATE_LIMIT_WINDOW_SECONDS,
            max_keys=conf.RATE_LIMIT_MAX_KEYS,
        )


register_reload_callback(_apply_v1_auth_config)
_WWW_AUTHENTICATE = {"WWW-Authenticate": "Bearer"}


def _reject(status_code: int, message: str, headers: dict[str, str] | None = None) -> None:
    """抛出携带统一信封的拒绝响应。

    Args:
        status_code: HTTP 状态码，同时作为信封 code。
        message: 返回给调用方的说明。
        headers: 附加响应头（如 WWW-Authenticate、Retry-After）。
    Returns:
        None（总是抛出）。
    Raises:
        AdminAuthError: 携带信封响应的鉴权拒绝信号。
    """
    raise AdminAuthError(
        JSONResponse(
            status_code=status_code,
            content={"code": status_code, "message": message, "data": None},
            headers=headers,
        )
    )


def require_api_key(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> ApiKeyContext:
    """FastAPI 依赖：校验 Bearer Key 并按调用方限流。

    Args:
        request: 当前请求（用于把调用方名称写入日志上下文）。
        credentials: HTTPBearer 解析出的凭据；缺失或 scheme 非 Bearer 时为 None。
    Returns:
        通过鉴权的调用方上下文。
    Raises:
        AdminAuthError: 401（Key 缺失或无效）、429（超过限流）时抛出。
    """
    if credentials is None or not credentials.credentials.strip():
        _reject(401, "缺少或非法 Authorization: Bearer <API_KEY> 头", _WWW_AUTHENTICATE)
    # context：与请求 Key 匹配的调用方上下文；None 表示 Key 无效。
    context = resolve_api_key(credentials.credentials.strip(), API_KEYS, ADMIN_API_KEY)
    if context is None:
        _reject(401, "鉴权失败", _WWW_AUTHENTICATE)
    # 调用方名称写入请求状态，供访问日志/审计日志标记 caller。
    request.state.caller = context.name
    # limit：该调用方每分钟请求上限；单 Key 未配置时取全局缺省值。
    limit = (
        context.rate_limit_per_minute
        if context.rate_limit_per_minute is not None
        else config.SEARCH_RATE_LIMIT_PER_MINUTE
    )
    if limit > 0:
        allowed, retry_after = _limiter.allow(context.name, limit)
        if not allowed:
            logger.warning("====v1 请求限流==: caller=%s limit=%s", context.name, limit)
            _reject(429, "请求过于频繁，请稍后重试", {"Retry-After": str(retry_after)})
    return context
