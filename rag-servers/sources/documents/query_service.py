"""文档库检索服务：MCP 工具与 HTTP 检索端点共用的校验与调用编排。

主要 Input：查询文本、返回条数、相关度阈值、可选文档过滤与可选知识库标识。
主要 Output：``{knowledge_id, query, count, records}`` 结构字典（records 为
检索编排层返回的 content/score/title/metadata 四元组列表）。

职责边界：本模块只做参数校验、值域钳制、默认知识库解析与 Milvus 懒就绪，
检索编排委托 ``core.rag_system``（编码→混合检索→融合排序）。MCP 门面
与 admin HTTP 检索端点共用本模块，保证两套入口校验口径一致；参数非法直接
抛 ``ValueError``，由调用方按各自协议转换为结构化错误或 HTTP 400。
"""

from base.config import Config
from pipeline.retriever import MAX_TOP_K
from sources.documents.rag_system import rag_system
from sources.documents.vector_store import vector_store


# ===========一、模块常量==========
# config：应用配置单例（导入期即校验 config.ini）。
config = Config()
# DEFAULT_KNOWLEDGE_ID：当前单库部署的默认知识库标识。
DEFAULT_KNOWLEDGE_ID = config.DEFAULT_KNOWLEDGE_ID
# _milvus_ready：Milvus 懒连接标记（首用连接，幂等；进程内共享）。
_milvus_ready = False


# ===========二、Milvus 懒就绪==========
def _ensure_milvus() -> None:
    """确保文档库 Milvus 已连接且集合就绪（幂等，失败透传异常）。

    Returns:
        None。
    Raises:
        Exception: Milvus 连接或集合准备失败时透传客户端异常。
    """
    global _milvus_ready
    if _milvus_ready:
        return
    vector_store.connect()
    vector_store.create_collection_if_not_exists()
    _milvus_ready = True


# ===========三、文档库检索服务==========
def search_knowledge(
    query: str,
    top_k: int = 3,
    score_threshold: float = 0.0,
    doc_id: str | None = None,
    knowledge_id: str | None = None,
) -> dict:
    """执行文档库检索：校验与钳制参数 → 组装过滤 → 委托检索编排层。

    Args:
        query: 检索查询文本（去空白后为空即报错）。
        top_k: 返回条数（钳制 1~MAX_TOP_K）。
        score_threshold: 相关度阈值（钳制 0~1；0 视为不过滤）。
        doc_id: 可选文档过滤，命中后仅返回该文档的片段。
        knowledge_id: 可选知识库标识；None 取配置默认知识库。
    Returns:
        ``{knowledge_id, query, count, records}``；records 含
        content/score/title/metadata 四元组。
    Raises:
        ValueError: 查询为空时抛出。
        Exception: Milvus 就绪或检索编排失败时透传。
    """
    if not query or not query.strip():
        raise ValueError("query 不能为空")
    final_top_k = min(max(int(top_k), 1), MAX_TOP_K)
    threshold = min(max(float(score_threshold or 0.0), 0.0), 1.0)
    condition = {"doc_id": doc_id} if doc_id else None
    target_knowledge_id = knowledge_id or DEFAULT_KNOWLEDGE_ID
    _ensure_milvus()
    records = rag_system.retrieve(
        query,
        knowledge_id=target_knowledge_id,
        top_k=final_top_k,
        score_threshold=threshold if threshold > 0 else None,
        metadata_condition=condition,
    )
    return {
        "knowledge_id": target_knowledge_id,
        "query": query,
        "count": len(records),
        "records": records,
    }
