"""接口层共用信封与鉴权辅助。

主要 Input：各路由模块的业务数据 / HTTP 状态码，以及请求的 Authorization
头原文与调用方传入的管理密钥。
主要 Output：统一信封 ``{"code", "message", "data"}`` 字典或 JSONResponse
（成功 ``code=0``；失败 ``code`` 取 HTTP 状态码）与鉴权失败信号。

职责边界：本模块只做信封组装与 Bearer 鉴权判定，不读取任何配置、不持有
密钥副本——管理密钥由调用方（``api.admin``）以参数传入，调用方读取其
模块级密钥变量后传参，测试替换该变量即可改变鉴权行为。admin 与 ontology
两个路由模块统一从本模块取用信封辅助，避免互相导入成环。
"""

import hmac

from fastapi import Request
from fastapi.responses import JSONResponse

from base.create_logger import logger


# ===========一、信封构造==========
def ok(data: object = None, message: str = "ok") -> dict:
    """构造成功信封。

    Args:
        data: 业务数据（FastAPI 自动完成 datetime 等类型的 JSON 编码）。
        message: 面向调用方的结果说明。
    Returns:
        ``{"code": 0, "message", "data"}`` 字典。
    """
    return {"code": 0, "message": message, "data": data}


def error(status_code: int, message: str) -> JSONResponse:
    """构造失败信封（code 取 HTTP 状态码，便于脚本统一判断）。

    Args:
        status_code: HTTP 状态码，同时作为业务错误码。
        message: 面向调用方的错误说明（内部细节只进日志）。
    Returns:
        已写入信封结构的 JSONResponse。
    """
    return JSONResponse(
        status_code=status_code,
        content={"code": status_code, "message": message, "data": None},
    )


# ===========二、Bearer 鉴权==========
def auth_failure(
    authorization: str | None, admin_api_key: str
) -> JSONResponse | None:
    """校验管理 Bearer 密钥；通过返回 ``None``，否则返回错误响应。

    服务端密钥为空时 fail-closed：全部请求 401，并在日志提示补配。密钥
    比较走 ``hmac.compare_digest`` 恒时路径。

    Args:
        authorization: 请求的 Authorization 头原文。
        admin_api_key: 调用方模块持有的管理密钥（空串表示未配置）。
    Returns:
        放行 ``None``；头格式非法或密钥不符/未配置返回 401 信封。
    """
    if not authorization:
        return error(401, "缺少 Authorization 头")
    scheme, _, token = authorization.strip().partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        return error(401, 'Authorization 头必须为 "Bearer <ADMIN_API_KEY>" 格式')
    if not admin_api_key:
        logger.warning(
            "====管理鉴权拒绝==: 服务端未配置管理密钥（fail-closed，"
            "请配置 config.ini [app] admin_api_key 或 RAG_ADMIN_API_KEY）"
        )
        return error(
            401,
            "服务端未配置管理密钥，请在 config.ini [app] admin_api_key 补配"
            "（支持热加载生效；或设置环境变量 RAG_ADMIN_API_KEY 覆盖，"
            "环境变量覆盖需重启进程）",
        )
    if not hmac.compare_digest(token.encode("utf-8"), admin_api_key.encode("utf-8")):
        return error(401, "鉴权失败")
    return None


class AdminAuthError(Exception):
    """管理鉴权失败信号：携带已构造好的信封响应。"""

    def __init__(self, response: JSONResponse) -> None:
        """记录待返回的信封响应。

        Args:
            response: ``auth_failure`` 构造的 401 信封。
        Returns:
            None。
        """
        self.response = response


def admin_auth_error_handler(request: Request, exc: AdminAuthError) -> JSONResponse:
    """把鉴权失败信号还原为信封响应（应用级异常处理器）。

    Args:
        request: 触发鉴权失败的请求（未使用，签名占位）。
        exc: 携带信封响应的鉴权失败异常。
    Returns:
        已构造的 401 信封 JSONResponse。
    """
    return exc.response
