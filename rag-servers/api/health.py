"""健康检查与指标端点：存活、依赖就绪与 Prometheus 抓取。

主要 Input：``GET /healthz``、``GET /readyz``、``GET /metrics`` 请求与当前
配置的 Milvus 地址、本体 database 与账本集合名。
主要 Output：统一信封的存活/就绪响应；``/readyz`` 报告 Milvus 端口可达性、
目标本体 database 的账本集合可加载性与 Embedding 密钥配置；``/metrics`` 输出
Prometheus 文本指标。

职责边界：就绪检查只做有界 TCP 连通性、目标本体 database 账本集合存在性
与加载探测及配置存在性判断，不调用需要计费的向量接口，也不验证存储鉴权；
重量级依赖检查由外部拨测补充。
"""

import socket

from base.dotenv_guard import block_dotenv_autoload as _block_dotenv_autoload  # noqa: F401
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse, Response
from pymilvus import MilvusClient

from api.envelope import ok
from base.config import (
    register_reload_callback,
    shared_config,
    shared_ontology_config,
)
from base.create_logger import logger
from base.metrics import render_metrics
from vector_store.schemas import project_collection_name


# config / ontology_config：共享配置实例（就绪检查读取 Milvus 地址、Embedding
# 密钥、探测超时以及目标本体 database 与账本集合名）。
config = shared_config()
ontology_config = shared_ontology_config()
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
            (host, port), timeout=READINESS_TIMEOUT_SECONDS
        ):
            return True
    except OSError:
        return False


def _milvus_rpc_reachable() -> bool:
    """探测目标本体 database 的账本与全部项目元素集合存在且可加载。

    Returns:
        目标 database 连接成功、账本及每个配置项目元素集合均存在且
        加载成功返回 True；连接、鉴权、超时、任一集合缺失或加载异常
        返回 False。
    """
    # database_name / ledger_collection：目标本体 database 与共享账本集合名
    # （均来自共享本体配置，不查默认库、不硬编码集合名）。
    database_name = ontology_config.DATABASE_NAME
    ledger_collection = ontology_config.LEDGER_COLLECTION_NAME
    # collections：账本集合 + 各配置项目经单一事实源派生的元素集合。
    collections = [ledger_collection] + [
        project_collection_name(ontology_config.COLLECTION_PREFIX, project_id)
        for project_id in ontology_config.PROJECT_IDS
    ]
    # collection_name：当前探测集合名（异常日志用；初始化为账本集合）。
    collection_name = ledger_collection
    client = None
    try:
        client = MilvusClient(
            uri=f"http://{config.MILVUS_HOST}:{config.MILVUS_PORT}",
            db_name=database_name,
            timeout=READINESS_TIMEOUT_SECONDS,
        )
        for collection_name in collections:
            if not client.has_collection(collection_name):
                logger.warning(
                    "====就绪检查失败==: Milvus 目标库 %s 缺少集合 %s",
                    database_name,
                    collection_name,
                )
                return False
            client.load_collection(collection_name)
        return True
    except Exception as exc:
        logger.warning(
            "====就绪检查失败==: Milvus 目标库 %s 集合 %s 探测异常（%s: %s）",
            database_name,
            collection_name,
            type(exc).__name__,
            str(exc)[:200],
        )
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
    """检查 Milvus 端口可达性与目标本体 database 账本集合是否正常。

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
            "====就绪检查失败==: Milvus %s:%s 目标库账本探测失败",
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
