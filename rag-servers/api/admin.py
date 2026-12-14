"""内部管理接口：知识库/文档生命周期运维（设计文档 §8.2/§8.3）。

主要 Input：管理后台或运维脚本的 HTTP 请求——Bearer 管理密钥、知识库
标识、待入库的文档文件。
主要 Output：统一信封 ``{"code", "message", "data"}``（§8.3：成功
``code=0``；失败 ``code`` 取 HTTP 状态码）以及账本/对象存储/向量库的
实际变更。

职责边界：本模块只做鉴权、参数校验、信封组装与编排委托——入库与重建
的唯一写入链路仍是 ``core/sync_service``（含 §5.4 入库前幂等清理与单
文档失败隔离），账本读写归 ``storage/postgres_client``，对象存储归
``storage/minio_client``，向量清理归 ``core/vector_store``。管理接口不
复制任何入库逻辑，只把变更意图投递到既有链路。

端点一览（§8.2 + 运维补充）：
- ``POST /api/kb``                            登记知识库（upsert 语义）
- ``POST /api/kb/{kb_id}/documents``          上传文档：落 MinIO、登记 pending、触发同步
- ``GET  /api/kb/{kb_id}/documents``          列出知识库全部文档及入库状态
- ``GET  /api/kb/{kb_id}/documents/{doc_id}`` 查询单文档入库状态
- ``DELETE /api/kb/{kb_id}/documents/{doc_id}`` 删除文档：MinIO + 账本 + Milvus 向量
- ``POST /api/kb/{kb_id}/reindex``            整库强制重建（切分/模型升级后）
- ``POST /api/kb/{kb_id}/sync``               手动触发一轮增量同步
- ``POST /api/eval``                          触发 RAGAS 评估（后台执行，返回 report_id）
- ``GET  /api/eval/{report_id}``              轮询评估作业状态 / 获取报告
- ``GET  /healthz``                           管理服务健康检查（公开，免鉴权）

鉴权与安全：``/api/*`` 统一挂 ``_require_admin`` 依赖，密钥读
``.env RAG_ADMIN_API_KEY``；为空时 fail-closed 全拒并日志提示。
创建新知识库本身就是管理操作，跨库隔离由检索表达式兜底
（检索侧已无独立鉴权白名单：对外能力收敛于 MCP 门面，
2026-08-27 撤除 Dify /retrieval 协议层时一并移除）。

并发模型：全部端点为同步 ``def``（FastAPI 自动放入线程池）。入库与整库
重建是 OCR 秒级/页的分钟级任务，``_trigger_sync`` 把 ``sync_once`` 放进
后台线程后立即返回，进度经状态查询端点轮询；``_SYNC_LOCK`` 保证本进程
同一时刻至多一轮触发式同步（与独立轮询进程并发时由 §5.4 幂等清理兜底）。
"""

import asyncio
import hmac
import os
import shutil
import tempfile
import threading
from contextlib import asynccontextmanager

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Header,
    Request,
    UploadFile,
)
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from typing import Annotated

from base.config import Config
from base.create_logger import logger
from core.sync_service import sync_service
from core.vector_store import vector_store
from rag_evaluate import EvalRequest, get_evaluation, start_evaluation
from storage.minio_client import minio_client
from storage.postgres_client import postgres_client, stable_doc_id


# ===========一、模块常量==========
# config：应用配置单例（导入期即 fail-fast 校验 config.ini 合法性）。
config = Config()
# ADMIN_API_KEY：管理 Bearer 密钥快照；为空时进入 fail-closed 状态。
ADMIN_API_KEY = config.ADMIN_API_KEY
# REINDEX_ETAG：reindex 端点写入 document.etag 的哨兵值。真实指纹是
# MinIO ETag（md5 十六进制）或 "size:last_modified" 组合，不会与它相同；
# 同步链路发现「指纹不符」即对该文档走清库重建（§5.4），从而以零改动
# 复用既有同步管线完成整库重建。
REINDEX_ETAG = "__reindex__"
# _SYNC_LOCK：本进程触发式同步互斥锁（非阻塞获取，防重复触发双跑）。
_SYNC_LOCK = threading.Lock()


# ===========二、请求模型==========
class KnowledgeBaseCreate(BaseModel):
    """POST /api/kb 请求体：登记（或更新）一个知识库。"""

    # kb_id：知识库唯一标识；禁止路径分隔符与首尾空白（要进对象键）。
    kb_id: str = Field(min_length=1)
    # name：知识库名称（账本 knowledge_base.name 非空约束）。
    name: str = Field(min_length=1)
    # description：可选说明；缺省登记为默认描述。
    description: str | None = None

    @field_validator("kb_id")
    @classmethod
    def _check_kb_id(cls, raw: str) -> str:
        """拦截会破坏对象键规范的 kb_id。

        Args:
            raw: 请求中的知识库标识。
        Returns:
            校验通过的原值。
        Raises:
            ValueError: 含路径分隔符或首尾空白时抛出（FastAPI 转 422）。
        """
        if raw != raw.strip() or "/" in raw or "\\" in raw:
            raise ValueError("kb_id 不可包含路径分隔符或首尾空白")
        return raw


# ===========三、信封与鉴权辅助==========
def _ok(data: object = None, message: str = "ok") -> dict:
    """构造 §8.3 成功信封。

    Args:
        data: 业务数据（FastAPI 自动完成 datetime 等类型的 JSON 编码）。
        message: 面向调用方的结果说明。
    Returns:
        ``{"code": 0, "message", "data"}`` 字典。
    """
    return {"code": 0, "message": message, "data": data}


def _error(status_code: int, message: str) -> JSONResponse:
    """构造 §8.3 失败信封（code 取 HTTP 状态码，便于脚本统一判断）。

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


def _auth_failure(authorization: str | None) -> JSONResponse | None:
    """校验管理 Bearer 密钥；通过返回 ``None``，否则返回错误响应。

    服务端未配置 ``RAG_ADMIN_API_KEY`` 时 fail-closed：全部请求 401，
    并在日志提示补配。密钥比较走 ``hmac.compare_digest`` 恒时路径。

    Args:
        authorization: 请求的 Authorization 头原文。
    Returns:
        放行 ``None``；头格式非法或密钥不符/未配置返回 401 信封。
    """
    if not authorization:
        return _error(401, "缺少 Authorization 头")
    scheme, _, token = authorization.strip().partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        return _error(401, 'Authorization 头必须为 "Bearer <ADMIN_API_KEY>" 格式')
    if not ADMIN_API_KEY:
        logger.warning(
            "====管理鉴权拒绝==: 服务端未配置 RAG_ADMIN_API_KEY（fail-closed）"
        )
        return _error(401, "服务端未配置 RAG_ADMIN_API_KEY，请在 .env 补配后重启")
    if not hmac.compare_digest(token.encode("utf-8"), ADMIN_API_KEY.encode("utf-8")):
        return _error(401, "鉴权失败")
    return None


class _AdminAuthError(Exception):
    """管理鉴权失败信号：携带已构造好的 §8.3 信封响应。"""

    def __init__(self, response: JSONResponse) -> None:
        """记录待返回的信封响应。

        Args:
            response: ``_auth_failure`` 构造的 401 信封。
        Returns:
            None。
        """
        self.response = response


def _require_admin(
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    """FastAPI 依赖：校验管理 Bearer 密钥，失败抛 ``_AdminAuthError``。

    由 ``secure_router`` 统一挂载，``/api/*`` 各端点无需重复鉴权样板。

    Args:
        authorization: 请求的 Authorization 头原文。
    Returns:
        None（放行）。
    Raises:
        _AdminAuthError: 头格式非法或密钥不符/未配置时抛出。
    """
    failure = _auth_failure(authorization)
    if failure is not None:
        raise _AdminAuthError(failure)


def _admin_auth_error_handler(request: Request, exc: _AdminAuthError) -> JSONResponse:
    """把鉴权失败信号还原为信封响应（应用级异常处理器）。

    Args:
        request: 触发鉴权失败的请求（未使用，签名占位）。
        exc: 携带信封响应的鉴权失败异常。
    Returns:
        已构造的 401 信封 JSONResponse。
    """
    return exc.response


def _find_document(kb_id: str, doc_id: str) -> dict | None:
    """按知识库定位单个文档账本记录。

    Args:
        kb_id: 知识库标识。
        doc_id: 稳定文档标识。
    Returns:
        文档字段字典；不存在时返回 ``None``。
    """
    for row in postgres_client.get_documents_by_kb(kb_id):
        if row.get("id") == doc_id:
            return row
    return None


def _trigger_sync(knowledge_id: str) -> bool:
    """在后台线程执行一轮 ``sync_once``；已有同步在跑时返回 False。

    返回 True 仅代表触发成功而非完成——OCR 入库是分钟级任务，结果经
    文档状态端点轮询；同步链路自带单文档失败隔离，整体性失败记日志。

    Args:
        knowledge_id: 目标知识库标识。
    Returns:
        是否成功触发（False = 已有一轮触发式同步在执行）。
    """
    if not _SYNC_LOCK.acquire(blocking=False):
        return False

    def _run() -> None:
        """执行同步并在结束时释放互斥锁。"""
        try:
            counters = sync_service.sync_once(knowledge_id)
            logger.info("====触发式同步完成==: %s -> %s", knowledge_id, counters)
        except Exception:
            logger.exception("====触发式同步失败==: %s", knowledge_id)
        finally:
            _SYNC_LOCK.release()

    threading.Thread(target=_run, daemon=True, name="admin-sync").start()
    return True


# ===========四、路由定义==========
# router：公开路由（健康检查）；secure_router：/api/* 管理路由，统一鉴权。
router = APIRouter()
secure_router = APIRouter(dependencies=[Depends(_require_admin)])


@secure_router.post("/api/kb", response_model=None)
def create_knowledge_base(payload: KnowledgeBaseCreate) -> dict | JSONResponse:
    """登记知识库（upsert 语义，设计文档 §8.2）。

    重复调用会覆盖名称与描述；文档上传端点对未登记的知识库也会自动
    登记默认行，本端点用于显式命名与说明。

    Args:
        payload: 已校验的 ``kb_id/name/description``。
    Returns:
        成功信封携带知识库字段；账本写入失败 500。
    """
    try:
        postgres_client.upsert_knowledge_base(
            payload.kb_id,
            payload.name,
            description=payload.description or "由管理接口登记",
        )
    except Exception:
        logger.exception("====知识库登记失败==: %s", payload.kb_id)
        return _error(500, "知识库登记失败，请检查 PostgreSQL 可用性")
    return _ok(
        {
            "kb_id": payload.kb_id,
            "name": payload.name,
            "description": payload.description,
        }
    )


@secure_router.post("/api/kb/{kb_id}/documents", response_model=None)
def upload_document(
    kb_id: str, file: Annotated[UploadFile, File()]
) -> dict | JSONResponse:
    """上传文档并触发入库（设计文档 §8.2）。

    流程：按知识库与文件名生成稳定 ID → 落 MinIO → 账本登记 pending →
    触发一轮后台同步。实际解析/向量化由
    sync_service 完成（OCR 分钟级），本端点不等待；同文件名重复上传即
    覆盖更新，同步链路按指纹判定重建。

    Args:
        kb_id: 目标知识库标识。
        file: multipart 文件部分。
    Returns:
        成功信封携带 doc_id/object_key/status/sync_triggered；文件名
        缺失 422，对象上传或账本登记失败 500。
    """
    if "/" in kb_id or "\\" in kb_id:
        return _error(400, "kb_id 不可包含路径分隔符")
    # filename：归一化文件名（剥目录、统一分隔符），作为标题与对象键尾段。
    filename = os.path.basename((file.filename or "").replace("\\", "/")).strip()
    if not filename:
        return _error(400, "缺少有效的文件名")
    doc_id = stable_doc_id(kb_id, filename)
    object_key = f"{kb_id}/{doc_id}/{filename}"
    # suffix：保留扩展名——临时文件与账本 file_type 都依赖它选加载器。
    suffix = os.path.splitext(filename)[1]

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        file.file.seek(0)
        shutil.copyfileobj(file.file, tmp)
    finally:
        tmp.close()
    try:
        #   1. 先落对象存储（源头事实）；失败则账本不产生任何痕迹
        minio_client.put_object(tmp.name, object_key)
    except Exception:
        logger.exception("====文档对象上传失败==: %s", object_key)
        return _error(500, "对象上传失败，请检查 MinIO 可用性")
    finally:
        try:
            os.remove(tmp.name)
        except OSError as cleanup_exc:
            logger.warning(
                "====上传临时文件清理失败==: %s，原因: %s", tmp.name, cleanup_exc
            )

    try:
        #   2. 确保知识库已登记（document 外键约束），登记文档为 pending
        postgres_client.upsert_knowledge_base(
            kb_id, kb_id, description="由管理接口自动登记"
        )
        postgres_client.upsert_document(
            doc_id,
            kb_id,
            filename,
            object_key,
            file_type=suffix.lstrip(".") or None,
            file_name=filename,
        )
        postgres_client.mark_document_status(doc_id, "pending")
    except Exception:
        logger.exception("====文档账本登记失败==: %s", object_key)
        return _error(500, "对象已上传但账本登记失败，请检查 PostgreSQL 后重试上传")

    sync_triggered = _trigger_sync(kb_id)
    return _ok(
        {
            "doc_id": doc_id,
            "file_name": filename,
            "object_key": object_key,
            "status": "pending",
            "sync_triggered": sync_triggered,
        },
        message="上传完成，入库由同步链路异步执行，可轮询状态端点获取进度",
    )


@secure_router.get("/api/kb/{kb_id}/documents", response_model=None)
def list_documents(kb_id: str) -> dict | JSONResponse:
    """列出知识库全部文档及入库状态（含 deleted，保留审计可见性）。

    Args:
        kb_id: 知识库标识。
    Returns:
        成功信封携带 ``{kb_id, total, documents}``。
    """
    try:
        documents = postgres_client.get_documents_by_kb(kb_id)
    except Exception:
        logger.exception("====文档列表查询失败==: %s", kb_id)
        return _error(500, "文档列表查询失败，请检查 PostgreSQL 可用性")
    return _ok({"kb_id": kb_id, "total": len(documents), "documents": documents})


@secure_router.get("/api/kb/{kb_id}/documents/{doc_id}", response_model=None)
def get_document(kb_id: str, doc_id: str) -> dict | JSONResponse:
    """查询单文档入库状态（设计文档 §8.2）。

    Args:
        kb_id: 知识库标识。
        doc_id: 稳定文档标识。
    Returns:
        成功信封携带完整账本行；不存在返回 404。
    """
    try:
        document = _find_document(kb_id, doc_id)
    except Exception:
        logger.exception("====文档状态查询失败==: %s/%s", kb_id, doc_id)
        return _error(500, "文档状态查询失败，请检查 PostgreSQL 可用性")
    if document is None:
        return _error(404, f"文档不存在: {doc_id}")
    return _ok(document)


@secure_router.delete("/api/kb/{kb_id}/documents/{doc_id}", response_model=None)
def delete_document(kb_id: str, doc_id: str) -> dict | JSONResponse:
    """删除文档及其向量（设计文档 §8.2）。

    顺序沿用同步链路口径并前置源头清理：先删 MinIO 对象（失败即中止，
    账本未动，不存在「源头还在却被清账」的复活窗口），再删 Milvus
    向量，最后清账本（含 chunk_map）。任一步失败可整接口重试（各步幂等）。

    Args:
        kb_id: 知识库标识。
        doc_id: 稳定文档标识。
    Returns:
        成功信封携带 doc_id/object_key；文档不存在或已删除 404。
    """
    try:
        document = _find_document(kb_id, doc_id)
    except Exception:
        logger.exception("====删除前文档定位失败==: %s/%s", kb_id, doc_id)
        return _error(500, "删除失败，请检查 PostgreSQL 可用性")
    if document is None or document.get("status") == "deleted":
        return _error(404, f"文档不存在或已删除: {doc_id}")
    object_key = document["object_key"]
    try:
        minio_client.remove_object(object_key)
        vector_store.delete_by_doc_id(doc_id)
        postgres_client.delete_document_rows(doc_id)
    except Exception:
        logger.exception("====文档删除未完全执行==: %s/%s（可幂等重试）", kb_id, doc_id)
        return _error(500, "删除未完全执行，请检查服务日志后重试")
    return _ok({"doc_id": doc_id, "object_key": object_key, "deleted": True})


@secure_router.post("/api/kb/{kb_id}/reindex", response_model=None)
def reindex_knowledge_base(kb_id: str) -> dict | JSONResponse:
    """整库强制重建：切分参数或 Embedding 模型升级后全量重入库。

    实现方式：对仍有变更检测指纹的未删除文档把 ``etag`` 改写为哨兵
    ``REINDEX_ETAG``——同步链路下一轮指纹比对必然不符，逐文档走 §5.4
    「清库 + 重切分 + 重编码 + 重入账」。无指纹的文档本就处于待入库/
    待重试路径，无需处理。重建经后台同步执行，本端点立即返回。

    Args:
        kb_id: 知识库标识。
    Returns:
        成功信封携带 ``{kb_id, scheduled, total, sync_triggered}``；
        scheduled 为本轮改写指纹、将被强制重建的文档数。
    """
    try:
        documents = postgres_client.get_documents_by_kb(kb_id)
        scheduled = 0
        for document in documents:
            if document.get("status") == "deleted" or not document.get("etag"):
                continue
            postgres_client.update_document_etag(document["id"], REINDEX_ETAG)
            scheduled += 1
    except Exception:
        logger.exception("====重建计划生成失败==: %s", kb_id)
        return _error(500, "重建计划生成失败，请检查 PostgreSQL 可用性")
    sync_triggered = _trigger_sync(kb_id)
    return _ok(
        {
            "kb_id": kb_id,
            "scheduled": scheduled,
            "total": len(documents),
            "sync_triggered": sync_triggered,
        },
        message="重建计划已写入，重建由同步链路异步执行",
    )


@secure_router.post("/api/kb/{kb_id}/sync", response_model=None)
def trigger_sync(kb_id: str) -> dict | JSONResponse:
    """手动触发一轮增量同步（不等轮询间隔）。

    Args:
        kb_id: 知识库标识。
    Returns:
        触发成功信封；已有一轮触发式同步在执行返回 409。
    """
    if not _trigger_sync(kb_id):
        return _error(409, "已有一轮同步在执行，请稍后再触发")
    return _ok({"kb_id": kb_id, "triggered": True}, message="同步已在后台启动")


@secure_router.post("/api/eval", response_model=None)
def trigger_evaluation(payload: EvalRequest) -> dict | JSONResponse:
    """触发 RAGAS 评估（设计文档 §8.2/§9.4，后台执行）。

    评估集按 §9.2 格式随请求提交；``rag_evaluate`` 作业层在后台线程跑
    ragas 四指标（记录 × 指标次数的 LLM 裁判调用，分钟级），本端点立即
    返回 ``report_id``，结果经 ``GET /api/eval/{report_id}`` 轮询并落盘
    报告目录。缺 ``contexts`` 的记录可由 ``autofill_contexts`` 走检索
    链路自动补全（回归评估用）；本服务只检索，回答需随评估集提供。

    Args:
        payload: 已校验的评估请求（记录、指标白名单与可选自动补全）。
    Returns:
        成功信封携带 ``{report_id, status}``；已有一轮评估在执行返回 409。
    """
    job = start_evaluation(payload)
    if job is None:
        return _error(409, "已有一轮评估在执行，请稍后再触发")
    return _ok(job, message="评估已在后台启动，可用 report_id 轮询状态端点获取报告")


@secure_router.get("/api/eval/{report_id}", response_model=None)
def get_evaluation_status(report_id: str) -> dict | JSONResponse:
    """查询评估作业状态；完成时随信封返回完整报告。

    Args:
        report_id: 触发评估时返回的报告标识。
    Returns:
        成功信封携带作业视图（running 含进度说明 / completed 含 report /
        failed 含 reason）；标识非法或不存在返回 404。
    """
    job = get_evaluation(report_id)
    if job is None:
        return _error(404, f"评估作业不存在: {report_id}")
    return _ok(job)


@router.get("/healthz")
def healthz() -> dict:
    """管理服务健康检查：进程存活即 200（公开，免鉴权）。"""
    return _ok({"status": "ok"})


# ===========五、应用装配==========
def _validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """把 pydantic 校验错误转成 §8.3 信封（默认 detail 结构不统一）。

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


def _prepare_runtime() -> None:
    """启动期准备：账本库/表与 Milvus 集合就绪（fail-fast）。

    连接失败让进程带着明确堆栈退出，避免管理端口开着却处处 500。

    Returns:
        None。
    Raises:
        Exception: 账本初始化或 Milvus 连接失败时透传对应异常。
    """
    postgres_client.ensure_database()
    postgres_client.ensure_tables()
    vector_store.connect()
    vector_store.create_collection_if_not_exists()
    logger.info(
        "====管理接口运行时就绪==: 账本 %s@%s:%s，集合 %s",
        config.PG_DATABASE,
        config.PG_HOST,
        config.PG_PORT,
        config.MILVUS_COLLECTION_NAME,
    )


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
    """构建内部管理应用：挂载路由、信封化错误并绑定生命周期。

    Returns:
        可交给 uvicorn 或 TestClient 的 FastAPI 应用。
    """
    application = FastAPI(
        title="rag-servers-admin",
        version="0.1.0",
        description="供应链知识库内部管理接口（设计文档 §8.2/§8.3）",
        lifespan=_lifespan,
    )
    application.include_router(router)
    application.include_router(secure_router)
    application.add_exception_handler(_AdminAuthError, _admin_auth_error_handler)
    application.add_exception_handler(RequestValidationError, _validation_error_handler)
    return application


# admin_app：uvicorn 启动目标（``uvicorn api.admin:admin_app``）。
admin_app = create_admin_app()


if __name__ == "__main__":
    # 调试入口：uvicorn 启动；监听地址来自 config.ini [app] host，
    # 管理端口来自 [app] admin_port（默认 8001，与检索服务分开暴露）。
    import uvicorn

    uvicorn.run("api.admin:admin_app", host=config.APP_HOST, port=config.ADMIN_PORT)
