"""本体知识库服务的应用装配与管理鉴权。

主要 Input：HTTP 请求（``/v1`` 查询接口按调用方 API Key 鉴权；``/api``
管理接口按管理密钥鉴权）与统一配置文件 ``config.ini``（含密钥字段）。
主要 Output：FastAPI 应用 ``admin_app``（uvicorn 启动目标）与统一信封
``{"code", "message", "data"}``。

职责边界：本模块只负责装配路由、鉴权依赖、信封化错误与启动期就绪检查；
检索能力由 ``retrieval/ontology.py`` 提供（对外只经 ``/v1/retrieval/*``
暴露），本体同步的写入链路是 ``ingestion/ontology/indexer.py``。

端点一览：
- ``POST /api/ontology/sync``                       触发本体元数据同步（后台执行）
- ``GET  /api/ontology/model``                      查询本体模型同步状态
- ``GET  /api/ontology/elements``                   列举本体元素（类型/关键字过滤）
- ``GET  /api/ontology/elements/{ref_code}``        查询单个本体元素全量账本行
- ``POST /api/ontology/projects``                   注册新本体项目（写配置+后台同步）
- ``DELETE /api/ontology/projects/{project_id}``    清理已移出配置的项目
- ``GET  /api/system/overview``                     Milvus 本体库集合摘要与账本统计
- ``GET  /healthz``                                 存活检查（公开，免鉴权）
- ``GET  /readyz``                                  就绪检查：Milvus 可达性与向量密钥是否已配置（公开）
- ``GET  /metrics``                                 Prometheus 指标（管理鉴权）
- ``GET  /v1/knowledge-bases``                      列出当前 API Key 可访问的本体项目
- ``GET  /v1/knowledge-bases/{knowledge_id}``       读取单个知识库目录条目
- ``POST /v1/retrieval/search``                     按项目检索本体知识库
- ``POST /v1/retrieval/fetch``                      按知识库与条目 ID 读取完整定义

鉴权与安全：``/api/*`` 管理端点挂 ``_require_admin``，密钥读 ``config.ini
[app] admin_api_key``（环境变量 ``RAG_ADMIN_API_KEY`` 可覆盖），为空时
fail-closed 全拒并日志提示。``/v1/*`` 查询端点挂
``api.v1_auth.require_api_key``：按调用方 API Key（``config.ini [app]
api_keys`` 或环境变量 ``RAG_API_KEYS``，只存哈希）限定可访问的知识库与每分钟
请求数，管理密钥兼容放行。
"""

import asyncio
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Header, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from api.envelope import AdminAuthError, admin_auth_error_handler, auth_failure
from api.health import create_health_router
from api.middleware import RequestContextMiddleware
from api.ontology import create_ontology_router
from api.system import create_system_router
from api.v1 import create_v1_router
from base.config import register_reload_callback, shared_config, shared_ontology_config
from base.create_logger import logger
from base.token_expiry import check_token_expiry
from vector_store.ontology_ledger import OntologyLedger
from vector_store.ontology_store import OntologyStore


# ===========一、模块常量==========
# config：应用共享配置实例（导入期即 fail-fast 校验 config.ini 合法性）。
config = shared_config()
# ontology_config：进程内共享本体配置（提供项目 ID 列表，供启动期集合就绪检查使用）。
ontology_config = shared_ontology_config()
# ADMIN_API_KEY：管理 Bearer 密钥快照（热加载刷新）；为空时进入 fail-closed 状态。
ADMIN_API_KEY = config.ADMIN_API_KEY


def _apply_admin_config(conf) -> None:
    """配置热加载后刷新管理密钥快照并复查平台令牌有效期。

    Args:
        conf: 刷新后的共享配置实例。
    Returns:
        None。
    """
    global ADMIN_API_KEY
    ADMIN_API_KEY = conf.ADMIN_API_KEY
    check_token_expiry(
        getattr(ontology_config, "API_TOKEN", ""),
        int(getattr(ontology_config, "TOKEN_EXPIRY_WARN_SECONDS", 0)),
        logger=logger,
    )


register_reload_callback(_apply_admin_config)


# ===========二、鉴权依赖==========
def _require_admin(
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    """FastAPI 依赖：校验管理 Bearer 密钥，失败抛 ``AdminAuthError``。

    判定逻辑委托 ``api.envelope.auth_failure``（信封与鉴权辅助已抽到共用
    模块供本体路由复用）；密钥在调用时读取本模块全局 ``ADMIN_API_KEY``
    ——测试替换该变量即改变鉴权行为。

    Args:
        authorization: 请求的 Authorization 头原文。
    Returns:
        None（放行）。
    Raises:
        AdminAuthError: 头格式非法或密钥不符/未配置时抛出。
    """
    failure = auth_failure(authorization, ADMIN_API_KEY)
    if failure is not None:
        raise AdminAuthError(failure)


# ===========三、应用装配==========
def _validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """把 pydantic 校验错误转成统一信封（默认 detail 结构不统一）。

    Args:
        request: 触发校验失败的请求（未使用，签名占位）。
        exc: FastAPI 捕获的请求校验异常。
    Returns:
        422 信封，data.errors 为逐字段错误明细。
    """
    return JSONResponse(
        status_code=422,
        content={
            "code": 422,
            "message": "请求参数非法",
            "data": {"errors": jsonable_encoder(exc.errors())},
        },
    )


def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """把未预期异常统一转为 500 信封（避免 FastAPI 默认纯文本响应）。

    Args:
        request: 触发异常的请求。
        exc: 未捕获异常。
    Returns:
        500 统一信封 JSONResponse。
    """
    logger.exception(
        "====服务未处理异常==: %s %s", request.method, request.url.path
    )
    return JSONResponse(
        status_code=500,
        content={"code": 500, "message": "服务内部错误", "data": None},
    )


def _prepare_runtime() -> None:
    """启动期准备：确保账本与全部配置项目的本体元素集合就绪（fail-fast）。

    同时检查本体平台令牌是否即将过期/已过期并更新指标（只告警，不阻断启动）。
    连接或建表失败让进程带着明确堆栈退出，避免管理端口开着却处处 500。

    Returns:
        None。
    Raises:
        Exception: Milvus 连接或集合准备失败时透传对应异常。
    """
    # ledger：确保共享账本集合存在（项目元素集合逐项目就绪）。
    OntologyLedger().ensure_collection()
    # store：本体存储层（按本体配置连接本体 database，缺失的项目集合自动创建）。
    store = OntologyStore.from_config(ontology_config)
    for project_id in ontology_config.PROJECT_IDS:
        store.ensure_collection(project_id)
    check_token_expiry(
        getattr(ontology_config, "API_TOKEN", ""),
        int(getattr(ontology_config, "TOKEN_EXPIRY_WARN_SECONDS", 0)),
        logger=logger,
    )
    logger.info("====管理接口运行时就绪==: 本体项目 %s", ontology_config.PROJECT_IDS)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """FastAPI lifespan：线程池执行运行时准备，退出不做清理。

    Args:
        app: 正在启动的应用实例（未使用，签名占位）。
    Yields:
        None（服务就绪信号）。
    """
    await asyncio.to_thread(_prepare_runtime)
    yield


def create_admin_app() -> FastAPI:
    """构建服务应用：挂载路由、信封化错误并绑定生命周期。

    Returns:
        可交给 uvicorn 或 TestClient 的 FastAPI 应用。
    """
    # docs_enabled 控制 /docs、/redoc、/openapi.json 是否公开（生产可关闭）。
    docs_enabled = config.DOCS_ENABLED
    application = FastAPI(
        title="rag-servers knowledge engine",
        version="0.1.0",
        description=(
            "本体知识库检索服务：/v1 为调用方提供按项目检索的统一 API；"
            "/api 为内部管理 API（本体同步、元素运维与系统总览）"
        ),
        lifespan=_lifespan,
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
    )
    application.add_middleware(RequestContextMiddleware)
    application.add_middleware(GZipMiddleware, minimum_size=config.GZIP_MIN_SIZE)
    application.include_router(create_health_router(_require_admin))
    # 本体路由：依赖方向 admin → ontology → envelope（无环），共用鉴权依赖。
    application.include_router(create_ontology_router(_require_admin))
    # 系统总览路由：与本体路由并列，共用同一管理鉴权依赖。
    application.include_router(create_system_router(_require_admin))
    # v1 查询路由：按调用方 API Key 鉴权（见 api/v1_auth.py），与管理鉴权分开。
    application.include_router(create_v1_router())
    application.add_exception_handler(AdminAuthError, admin_auth_error_handler)
    application.add_exception_handler(RequestValidationError, _validation_error_handler)
    application.add_exception_handler(Exception, _unhandled_exception_handler)
    return application


# admin_app：uvicorn 启动目标（``uvicorn api.admin:admin_app``）。
admin_app = create_admin_app()


if __name__ == "__main__":
    # 调试入口：uvicorn 启动；监听地址来自 config.ini [app] host，
    # 管理端口来自 [app] admin_port（默认 9601）。
    import uvicorn

    uvicorn.run("api.admin:admin_app", host=config.APP_HOST, port=config.ADMIN_PORT)
