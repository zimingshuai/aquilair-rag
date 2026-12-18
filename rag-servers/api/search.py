"""检索服务 HTTP 入口：文档库与本体语义检索（委托共享查询服务）。

主要 Input：``POST /api/search/knowledge`` 与 ``POST /api/search/ontology``
的 JSON 请求体（经统一管理 Bearer 鉴权；query 必填，其余为可选检索参数）。
主要 Output：§8.3 成功信封包装的检索结果——文档库 ``{knowledge_id, query,
count, records}`` 与本体 ``{model_id, query, count, elements}``；参数非法
400 错误信封，未预期异常 500 错误信封。

职责边界：本模块只做请求体建模、鉴权依赖挂载、信封组装与异常转换；参数
校验、值域钳制与检索调用全部委托共享检索服务（``retrieval/knowledge.py``
与 ``retrieval/ontology.py``），不复制任何校验或检索逻辑。
"""

from collections.abc import Callable

from fastapi import APIRouter, Depends, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from api.envelope import error, ok
from base.create_logger import logger
from retrieval import knowledge as knowledge_query_service
from retrieval import ontology as ontology_query_service
from retrieval.trace import get_last_trace_id


# ===========一、请求模型==========
class KnowledgeSearchRequest(BaseModel):
    """POST /api/search/knowledge 请求体：文档库检索参数。"""

    # query：检索查询文本（必填；去空白后为空由共享服务报错转 400）。
    query: str = Field(description="检索查询文本（必填）")
    # knowledge_id：可选知识库标识；缺省取配置默认知识库。
    knowledge_id: str | None = Field(
        default=None,
        description="知识库标识；缺省取配置 [minio] default_knowledge_id",
    )
    # top_k：返回条数（共享服务钳制 1~MAX_TOP_K）。
    top_k: int = Field(default=3, description="返回条数，默认 3，最大 20")
    # score_threshold：相关度阈值（共享服务钳制 0~1；0 视为不过滤）。
    score_threshold: float = Field(
        default=0.0, description="相关度阈值 0~1，默认 0（不过滤）"
    )
    # doc_id：可选文档过滤，仅返回该文档的片段。
    doc_id: str | None = Field(
        default=None, description="可选文档 ID，命中后仅检索该文档片段"
    )


class OntologySearchRequest(BaseModel):
    """POST /api/search/ontology 请求体：本体语义检索参数。"""

    # query：检索查询文本（必填；去空白后为空由共享服务报错转 400）。
    query: str = Field(description="检索查询文本（必填）")
    # top_k：可选返回条数；缺省取配置 [ontology] retrieval_k。
    top_k: int | None = Field(
        default=None,
        description="返回条数；缺省取配置 [ontology] retrieval_k，最大 20",
    )
    # element_type：可选元素类型过滤（只接受已入库类型）。
    element_type: str | None = Field(
        default=None,
        description="可选元素类型过滤（只接受 [ontology] indexed_element_types 已入库类型）",
    )
    # score_threshold：相关度阈值（共享服务钳制 0~1；0 视为不过滤）。
    score_threshold: float = Field(
        default=0.0, description="相关度阈值 0~1，默认 0（不过滤）"
    )
    # include_disabled：是否包含已停用元素。
    include_disabled: bool = Field(
        default=False, description="是否包含已停用元素，默认仅返回启用元素"
    )
    # project_id：可选目标项目（须在配置项目内）。
    project_id: str | None = Field(
        default=None,
        description="可选本体项目 ID（须在配置 [ontology] project_ids 内）",
    )


# ===========二、路由装配与端点==========
def create_search_router(require_search: Callable[[], None]) -> APIRouter:
    """构建 HTTP 检索路由并统一挂载检索鉴权依赖。

    Args:
        require_search: 检索鉴权 FastAPI 依赖（来自 ``api.admin``；优先校验
            ``RAG_SEARCH_API_KEY``，未配置时兼容回退管理密钥）。
    Returns:
        已挂两个检索端点的路由器（由 ``create_admin_app`` 装配进应用）。
    """
    # router：全部端点统一携带鉴权依赖的管理路由器。
    router = APIRouter(dependencies=[Depends(require_search)])

    @router.post("/api/search/knowledge", response_model=None)
    def search_knowledge_endpoint(
        payload: KnowledgeSearchRequest,
        response: Response,
    ) -> dict | JSONResponse:
        """文档库检索：调用共享检索服务并返回统一信封。

        Args:
            payload: 已校验的文档库检索请求体。
        Returns:
            成功信封携带 ``{knowledge_id, query, count, records}``；
            空查询等参数非法 400；内部异常 500。
        """
        try:
            result = knowledge_query_service.search_knowledge(
                payload.query,
                top_k=payload.top_k,
                score_threshold=payload.score_threshold,
                doc_id=payload.doc_id,
                knowledge_id=payload.knowledge_id,
            )
        except ValueError as exc:
            return error(400, str(exc))
        except Exception:
            logger.exception(
                "====HTTP 文档库检索失败==: knowledge_id=%s doc_id=%s",
                payload.knowledge_id,
                payload.doc_id,
            )
            return error(500, "文档库检索失败，请检查服务日志")
        trace_id = get_last_trace_id()
        if trace_id:
            response.headers["X-Retrieval-Trace-ID"] = trace_id
        return ok(result)

    @router.post("/api/search/ontology", response_model=None)
    def search_ontology_endpoint(
        payload: OntologySearchRequest,
        response: Response,
    ) -> dict | JSONResponse:
        """本体语义检索：调用共享检索服务并返回统一信封。

        Args:
            payload: 已校验的本体检索请求体。
        Returns:
            成功信封携带 ``{model_id, query, count, elements}``；空查询、
            未入库元素类型或非法项目 400；内部异常 500。
        """
        try:
            result = ontology_query_service.search_ontology(
                payload.query,
                top_k=payload.top_k,
                element_type=payload.element_type,
                score_threshold=payload.score_threshold,
                include_disabled=payload.include_disabled,
                project_id=payload.project_id,
            )
        except ValueError as exc:
            return error(400, str(exc))
        except Exception:
            logger.exception(
                "====HTTP 本体检索失败==: project_id=%s element_type=%s",
                payload.project_id,
                payload.element_type,
            )
            return error(500, "本体检索失败，请检查服务日志")
        trace_id = get_last_trace_id()
        if trace_id:
            response.headers["X-Retrieval-Trace-ID"] = trace_id
        return ok(result)

    return router
