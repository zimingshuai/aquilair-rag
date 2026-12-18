"""健康检查与指标端点：存活、依赖就绪与 Prometheus 抓取。

主要 Input：``GET /healthz``、``GET /readyz``、``GET /metrics`` 请求与当前
配置的存储地址。
主要 Output：统一信封的存活/就绪响应；``/readyz`` 报告 Milvus/MinIO 端口
可达性与 Embedding 密钥配置；``/metrics`` 输出 Prometheus 文本指标。

职责边界：就绪检查只做有界 TCP 连通性与配置存在性判断，不调用需要计费
的向量接口，也不验证存储鉴权；重量级依赖检查由外部拨测补充。
"""

import socket

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse, Response

from api.envelope import ok
from base.config import Config
from base.create_logger import logger
from base.metrics import render_metrics
from ingestion.minio_client import minio_client
from vector_store.collections import vector_store


# config：应用配置单例（就绪检查读取 Embedding 密钥是否已配置）。
config = Config()
# READINESS_TIMEOUT_SECONDS：TCP 连通性探测超时（秒）。
READINESS_TIMEOUT_SECONDS = 1.5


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
            (host, port), timeout=READINESS_TIMEOUT_SECONDS
        ):
            return True
    except OSError:
        return False


def _minio_host_port() -> tuple[str, int]:
    """解析 MinIO endpoint 为 (host, port)。

    Returns:
        主机与端口二元组；未显式给出端口时使用 443（HTTPS）或 80。
    """
    endpoint = minio_client.endpoint
    default_port = 443 if minio_client.secure else 80
    if ":" in endpoint:
        host, port = endpoint.rsplit(":", 1)
        try:
            return host, int(port)
        except ValueError:
            return endpoint, default_port
    return endpoint, default_port


def _check_milvus() -> str:
    """检查 Milvus 端口可达性。

    Returns:
        ``ok`` 或 ``error``。
    """
    reachable = _tcp_reachable(vector_store.host, int(vector_store.port))
    if not reachable:
        logger.warning("====就绪检查失败==: Milvus %s:%s 不可达", vector_store.host, vector_store.port)
    return "ok" if reachable else "error"


def _check_minio() -> str:
    """检查 MinIO 端口可达性。

    Returns:
        ``ok`` 或 ``error``。
    """
    host, port = _minio_host_port()
    reachable = _tcp_reachable(host, port)
    if not reachable:
        logger.warning("====就绪检查失败==: MinIO %s:%s 不可达", host, port)
    return "ok" if reachable else "error"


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
        "minio": _check_minio(),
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
