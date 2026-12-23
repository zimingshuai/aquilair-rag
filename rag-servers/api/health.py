"""健康检查与指标端点：存活、依赖就绪与 Prometheus 抓取。

主要 Input：``GET /healthz``、``GET /readyz``、``GET /metrics`` 请求与当前
配置的 Milvus 地址。
主要 Output：统一信封的存活/就绪响应；``/readyz`` 报告 Milvus 端口可达性
与 Embedding 密钥配置；``/metrics`` 输出 Prometheus 文本指标。

职责边界：就绪检查只做有界 TCP 连通性与配置存在性判断，不调用需要计费
的向量接口，也不验证存储鉴权；重量级依赖检查由外部拨测补充。
"""

import socket

from base.dotenv_guard import block_dotenv_autoload as _block_dotenv_autoload  # noqa: F401
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse, Response
from pymilvus import MilvusClient

from api.envelope import ok
from base.config import register_reload_callback, shared_config
from base.create_logger import logger
from base.metrics import render_metrics


# config：应用共享配置实例（就绪检查读取 Milvus 地址、Embedding 密钥与探测超时）。
config = shared_config()
# READINESS_TIMEOUT_SECONDS：TCP 连通性探测超时（秒，读取 config.ini
# [app] readiness_timeout_seconds；热加载时同步刷新）。
READINESS_TIMEOUT_SECONDS = config.READINESS_TIMEOUT_SECONDS


def _apply_health_config(conf) -> None:
    """配置热加载后刷新就绪检查超时快照。

    Args:
        conf: 刷新后的共享配置实例。
    Returns:
        None。
    """
    global READINESS_TIMEOUT_SECONDS
    READINESS_TIMEOUT_SECONDS = conf.READINESS_TIMEOUT_SECONDS


register_reload_callback(_apply_health_config)


# ===========一、依赖检查==========
def _tcp_reachable(host: str, port: int) -> bool:
    """判断 TCP 端口在限定时间内是否可连接。

    Args:
        host: 目标主机。
        port: 目标端口。
    Returns:
        可连接为 True，异常或超时为 False。
    """
    try:
        with socket.create_connection(
            (host, port), timeout=config.READINESS_TIMEOUT_SECONDS
        ):
            return True
    except OSError:
        return False


def _milvus_rpc_reachable() -> bool:
    """在 TCP 可达基础上做一次轻量 Milvus RPC（list_collections）探测。

    Returns:
        RPC 正常返回 True；连接、鉴权或超时失败返回 False。
    """
    client = None
    try:
        client = MilvusClient(
            uri=f"http://{config.MILVUS_HOST}:{config.MILVUS_PORT}",
            timeout=config.READINESS_TIMEOUT_SECONDS,
        )
        client.list_collections()
        return True
    except Exception:
        return False
    finally:
        if client is not None:
            close = getattr(client, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass


def _check_milvus() -> str:
    """检查 Milvus 端口可达性与轻量 RPC 是否正常。

    Returns:
        ``ok`` 或 ``error``。
    """
    reachable = _tcp_reachable(config.MILVUS_HOST, int(config.MILVUS_PORT))
    if not reachable:
        logger.warning(
            "====就绪检查失败==: Milvus %s:%s 不可达", config.MILVUS_HOST, config.MILVUS_PORT
        )
        return "error"
    if not _milvus_rpc_reachable():
        logger.warning(
            "====就绪检查失败==: Milvus %s:%s RPC 探测失败",
            config.MILVUS_HOST,
            config.MILVUS_PORT,
        )
        return "error"
    return "ok"


def _check_embedding() -> str:
    """检查 Embedding 鉴权配置是否已提供。

    Returns:
        ``ok`` 或 ``missing``。
    """
    return "ok" if config.EMBEDDING_API_KEY else "missing"


def run_readiness_checks() -> dict[str, str]:
    """执行全部依赖检查。

    Returns:
        各依赖状态字典（ok / error / missing）。
    """
    return {
        "milvus": _check_milvus(),
        "embedding": _check_embedding(),
    }


# ===========二、路由装配==========
def create_health_router(require_admin) -> APIRouter:
    """构建健康检查与指标路由。

    Args:
        require_admin: 管理鉴权依赖（仅 /metrics 挂载）。
    Returns:
        已装配路由的 APIRouter。
    """
    router = APIRouter()

    @router.get("/healthz")
    def healthz() -> dict:
        """进程存活检查（公开）：进程存活即 200。"""
        return ok({"status": "ok"})

    @router.get("/readyz", response_model=None)
    def readyz() -> dict | JSONResponse:
        """依赖就绪检查（公开）：全部依赖 ok 返回 200，否则 503 信封。"""
        checks = run_readiness_checks()
        if all(status == "ok" for status in checks.values()):
            return ok({"status": "ready", "checks": checks})
        return JSONResponse(
            status_code=503,
            content={
                "code": 503,
                "message": "服务依赖未就绪",
                "data": {"status": "not_ready", "checks": checks},
            },
        )

    @router.get("/metrics", dependencies=[Depends(require_admin)])
    def metrics() -> Response:
        """Prometheus 指标抓取端点（挂管理鉴权）。"""
        body, content_type = render_metrics()
        return Response(content=body, headers={"Content-Type": content_type})

    return router
