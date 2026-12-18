"""知识库引擎 /v1 HTTP API 路由（供 MCP 封装同事对接）。

主要 Input：``/v1/knowledge-bases``、``/v1/retrieval/search``、
``/v1/retrieval/fetch`` 的请求；鉴权由 ``api.v1_auth.require_api_key`` 完成。
主要 Output：OpenAPI 3 契约（/openapi.json 自动生成）与统一信封响应；
所有响应带 ``X-Request-ID``（由 RequestContextMiddleware 写入）。

职责边界：本服务只提供 HTTP API，不实现 MCP Server 或 Agent 提示词；
MCP 工具由下游同事封装，直接消费本模块定义的接口。
"""

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from api import v1_catalog, v1_retrieval
from api.envelope import error, ok
from api.v1_auth import require_api_key
from api.v1_models import (
    Envelope,
    ErrorEnvelope,
    KnowledgeBaseItem,
    KnowledgeBaseListData,
    RetrievalFetchData,
    RetrievalFetchRequest,
    RetrievalSearchData,
    RetrievalSearchRequest,
    V1Error,
)
from base.api_keys import ApiKeyContext
from base.create_logger import logger


_AUTH_RESPONSES = {
    401: {"model": ErrorEnvelope, "description": "未认证或 API Key 无效"},
    403: {"model": ErrorEnvelope, "description": "API Key 无权限或越权访问知识库"},
    429: {"model": ErrorEnvelope, "description": "超过该 API Key 的限流"},
}
_ERROR_RESPONSES = {
    400: {"model": ErrorEnvelope, "description": "请求参数非法"},
    **_AUTH_RESPONSES,
    404: {"model": ErrorEnvelope, "description": "知识库或条目不存在"},
    500: {"model": ErrorEnvelope, "description": "服务内部错误"},
    502: {"model": ErrorEnvelope, "description": "所有知识库检索失败"},
}


def create_v1_router() -> APIRouter:
    """构造 /v1 知识库引擎路由。

    Returns:
        可直接 include_router 到管理应用的 APIRouter。
    """
    router = APIRouter(prefix="/v1", tags=["knowledge-engine"])

    @router.get(
        "/knowledge-bases",
        operation_id="listKnowledgeBases",
        response_model=Envelope[KnowledgeBaseListData],
        responses=_AUTH_RESPONSES,
        summary="列出当前 API Key 可访问的知识库",
    )
    def list_knowledge_bases(
        context: ApiKeyContext = Depends(require_api_key),
    ) -> dict | JSONResponse:
        """列出 API Key allowlist 范围内的全部知识库目录条目。"""
        try:
            entries = v1_catalog.list_catalog_entries()
        except Exception:
            logger.exception("====v1 知识库目录查询失败==")
            return error(500, "知识库目录查询失败，请查看服务日志")
        entries = v1_catalog.filter_entries_for_context(entries, context)
        data = KnowledgeBaseListData(count=len(entries), knowledge_bases=entries)
        return ok(data.model_dump())

    @router.get(
        "/knowledge-bases/{knowledge_id}",
        operation_id="getKnowledgeBase",
        response_model=Envelope[KnowledgeBaseItem],
        responses=_ERROR_RESPONSES,
        summary="读取单个知识库目录条目",
    )
    def get_knowledge_base(
        knowledge_id: str,
        context: ApiKeyContext = Depends(require_api_key),
    ) -> dict | JSONResponse:
        """读取一个规范知识库 ID 的详情（越权/不存在均返回 404）。"""
        try:
            entries = v1_catalog.list_catalog_entries()
        except Exception:
            logger.exception("====v1 知识库详情查询失败==")
            return error(500, "知识库查询失败，请查看服务日志")
        if (
            context.knowledge_ids is not None
            and knowledge_id not in context.knowledge_ids
        ):
            return error(404, f"知识库不存在或无权访问: {knowledge_id}")
        for entry in entries:
            if entry.knowledge_id == knowledge_id:
                return ok(entry.model_dump())
        return error(404, f"知识库不存在: {knowledge_id}")

    @router.post(
        "/retrieval/search",
        operation_id="searchKnowledge",
        response_model=Envelope[RetrievalSearchData],
        responses=_ERROR_RESPONSES,
        summary="统一检索文档库与本体知识库",
    )
    def retrieval_search(
        payload: RetrievalSearchRequest,
        context: ApiKeyContext = Depends(require_api_key),
    ) -> dict | JSONResponse:
        """跨知识库统一检索：返回统一命中的结果、引用、trace 与部分错误。"""
        try:
            data = v1_retrieval.search_unified(payload, context)
        except V1Error as exc:
            return error(exc.status_code, exc.message)
        except Exception:
            logger.exception("====v1 统一检索失败==")
            return error(500, "检索失败，请查看服务日志")
        return ok(data.model_dump())

    @router.post(
        "/retrieval/fetch",
        operation_id="fetchKnowledgeItem",
        response_model=Envelope[RetrievalFetchData],
        responses=_ERROR_RESPONSES,
        summary="按规范知识库 ID 与 item_id 读取完整条目",
    )
    def retrieval_fetch(
        payload: RetrievalFetchRequest,
        context: ApiKeyContext = Depends(require_api_key),
    ) -> dict | JSONResponse:
        """读取文档分块详情或本体元素完整结构化定义。"""
        try:
            data = v1_retrieval.fetch_item(payload, context)
        except V1Error as exc:
            return error(exc.status_code, exc.message)
        except Exception:
            logger.exception("====v1 条目详情读取失败==")
            return error(500, "条目详情读取失败，请查看服务日志")
        return ok(data.model_dump())

    return router
