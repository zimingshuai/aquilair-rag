"""RAG 知识库 MCP 门面：把检索与文档状态暴露为 MCP 工具。

主要 Input：MCP 客户端的工具调用（Dify 1.6+「工具 → MCP」、Cursor、
Claude Desktop 等）。
主要 Output：JSON 序列化的工具结果——检索记录四元组、文档状态、文档
清单与进程健康信息。

依据 volcengine-mcp-server 调研 §4/§5 的行动项实现：与 ``api/retrieval``
共用同一检索底座（``rag_system``）与账本（``postgres_client``），同一
知识库双门面暴露；输出契约**不抄火山**——保留 ``score``（0~1）、
``title``、``metadata`` 完整溯源四元组；工具内 catch-all 返回结构化
``{"error": ...}`` 让模型能自我纠正（MCP 抛异常会把整次调用打成协议
错误，LLM 读不到原因；此模式仅适用于 MCP/管理面，HTTP 层仍走错误码）。

传输（``config.ini [mcp]``）：``stdio``=本地 IDE/Cursor 调试；``sse``=
Dify 按 URL 接入（端点 ``/sse``）；``streamable-http``=新协议（``/mcp``）。
无传输层鉴权：仅限可信内网使用，公网暴露必须前置网关做鉴权。

同步工具函数由 MCP SDK 自动放入线程池执行——检索链路内嵌秒级阻塞调用
（LLM 策略选择/重排/同步 Milvus 客户端），不会阻塞事件循环。
"""

import time
from datetime import date, datetime

from mcp.server.mcpserver import MCPServer

from base.config import Config
from base.create_logger import logger
from core.rag_system import rag_system
from core.vector_store import vector_store
from storage.postgres_client import postgres_client


# ===========一、模块常量==========
# config：应用配置单例（导入期 fail-fast 校验 config.ini）。
config = Config()
# DEFAULT_KNOWLEDGE_ID：当前单库部署的默认知识库（工具不暴露该参数，
# 多库化后再扩展）；MAX_TOP_K：单次返回条数防御上限。
DEFAULT_KNOWLEDGE_ID = config.DEFAULT_KNOWLEDGE_ID
MAX_TOP_K = 20
# LIST_DOC_FIELDS：list_documents 输出字段白名单——对 LLM 有用的最小集，
# etag/content_hash/object_key 等内部字段不进工具结果。
LIST_DOC_FIELDS = (
    "id",
    "title",
    "file_type",
    "status",
    "chunk_count",
    "error_msg",
    "updated_at",
)

# mcp：MCP 服务实例；instructions 是面向客户端 LLM 的全局说明，
# 按调研 §6.1 规范写成「内容范围 + 适用问题类型」。
mcp = MCPServer(
    "rag-servers-knowledge",
    instructions=(
        "供应链知识库检索服务：收录物流/冷链/仓储/采购/追溯等数字化"
        "供应链国标（GB/T）全文，适用于术语定义、条款要求、温度与"
        "追溯规范类问题。search_knowledge 返回带 0~1 相关度与来源"
        "溯源的原文片段；list_documents/get_document_status 用于"
        "了解库内文档与入库状态。"
    ),
)

# _milvus_ready：懒连接标记（首用连接，幂等；进程内共享）。
_milvus_ready = False


# ===========二、公共辅助==========
def _ensure_milvus() -> None:
    """确保 Milvus 已连接且集合就绪（幂等，失败透传异常）。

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


def _jsonable(value):
    """把 dict/list 深拷贝为纯 JSON 可序列化结构（datetime → ISO 文本）。

    Args:
        value: 任意业务数据（账本行、记录等）。
    Returns:
        仅含标量/字典/列表的安全结构。
    """
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _safe_call(tool_name: str, impl, **kwargs) -> dict:
    """统一工具执行入口：计时日志 + catch-all 结构化错误。

    MCP 工具抛异常会让客户端拿到协议级错误、LLM 无法读到原因；这里
    捕获后返回 ``{"error": ...}``，模型可据此换参重试或改走他路。

    Args:
        tool_name: 工具名（日志用）。
        impl: 实际实现函数。
        **kwargs: 透传给 impl 的参数。
    Returns:
        impl 的返回字典，或 ``{"error": "<类型>: <信息>"}``。
    """
    started = time.time()
    try:
        result = impl(**kwargs)
    except Exception as exc:
        logger.exception("====MCP 工具失败==: %s", tool_name)
        return {"error": f"{type(exc).__name__}: {exc}"}
    logger.info("====MCP 工具完成==: %s 耗时 %.2fs", tool_name, time.time() - started)
    return _jsonable(result)


# ===========三、工具实现（独立于注册，便于单测）==========
def _search_impl(
    query: str, top_k: int = 3, score_threshold: float = 0.0, doc_id: str | None = None
) -> dict:
    """检索实现：钳制参数 → 组装过滤 → 委托检索编排层。

    Args:
        query: 检索查询文本。
        top_k: 返回条数（钳制 1~MAX_TOP_K）。
        score_threshold: 相关度阈值（钳制 0~1；0 视为不过滤）。
        doc_id: 可选文档过滤，命中后仅返回该文档的片段。
    Returns:
        ``{knowledge_id, query, count, records}``；records 含
        content/score/title/metadata 四元组。
    """
    if not query or not query.strip():
        return {"error": "query 不能为空"}
    top_k = min(max(int(top_k), 1), MAX_TOP_K)
    threshold = min(max(float(score_threshold or 0.0), 0.0), 1.0)
    condition = {"doc_id": doc_id} if doc_id else None
    _ensure_milvus()
    records = rag_system.retrieve(
        query,
        knowledge_id=DEFAULT_KNOWLEDGE_ID,
        top_k=top_k,
        score_threshold=threshold if threshold > 0 else None,
        metadata_condition=condition,
    )
    return {
        "knowledge_id": DEFAULT_KNOWLEDGE_ID,
        "query": query,
        "count": len(records),
        "records": records,
    }


def _list_documents_impl() -> dict:
    """文档清单实现：读取账本并裁剪到 LLM 友好的最小字段集。

    Returns:
        ``{knowledge_id, count, documents}``；文档按账本返回顺序。
    """
    rows = postgres_client.get_documents_by_kb(DEFAULT_KNOWLEDGE_ID)
    documents = [{field: row.get(field) for field in LIST_DOC_FIELDS} for row in rows]
    return {
        "knowledge_id": DEFAULT_KNOWLEDGE_ID,
        "count": len(documents),
        "documents": documents,
    }


def _document_status_impl(doc_id: str) -> dict:
    """文档状态实现：按 doc_id 查账本单行。

    Args:
        doc_id: 稳定文档标识（list_documents 返回的 id）。
    Returns:
        文档字段字典（含 status/chunk_count/error_msg）；未知 ID 返回
        结构化 error。
    """
    if not doc_id or not str(doc_id).strip():
        return {"error": "doc_id 不能为空"}
    row = postgres_client.get_document_by_id(str(doc_id).strip())
    if row is None:
        return {"error": f"文档不存在: {doc_id}"}
    return row


def _health_impl() -> dict:
    """健康信息实现：进程存活即返回静态配置回显。

    Returns:
        服务名、默认知识库与 Milvus 目标（不做网络探测，避免拖挂调用方）。
    """
    return {
        "status": "ok",
        "service": "rag-servers-mcp",
        "knowledge_id": DEFAULT_KNOWLEDGE_ID,
        "milvus": f"{config.MILVUS_HOST}:{config.MILVUS_PORT}/{config.MILVUS_COLLECTION_NAME}",
        "tools": [
            "search_knowledge",
            "list_documents",
            "get_document_status",
            "health",
        ],
    }


# ===========四、工具注册（docstring 即面向 LLM 的工具说明）==========
@mcp.tool(structured_output=False)
def search_knowledge(
    query: str, top_k: int = 3, score_threshold: float = 0.0, doc_id: str | None = None
) -> dict:
    """在供应链国标知识库中检索术语定义、条款要求与规范原文。

    收录物流/冷链/仓储/采购/追溯等数字化供应链国标全文。当需要具体
    原文、术语定义或条款依据时调用；返回片段带 0~1 相关度分数与来源
    文档溯源。score_threshold 过高会过滤掉全部结果，默认 0 即可。

    Args:
        query: 检索查询，可用完整问题或关键词组合。
        top_k: 返回条数，默认 3，最大 20。
        score_threshold: 相关度阈值 0~1，低于阈值的片段被丢弃。
        doc_id: 可选，先 list_documents 拿到文档 ID 后可限定单文档内检索。
    """
    return _safe_call(
        "search_knowledge",
        _search_impl,
        query=query,
        top_k=top_k,
        score_threshold=score_threshold,
        doc_id=doc_id,
    )


@mcp.tool(structured_output=False)
def list_documents() -> dict:
    """列出知识库内全部文档及入库状态。

    返回每份文档的 ID、标题、类型、状态（ingested 已入库 / failed
    失败 / pending parsing 处理中）与分块数量，用于了解知识库覆盖
    范围，或取文档 ID 后配合 search_knowledge 的 doc_id 做单文档检索。
    """
    return _safe_call("list_documents", _list_documents_impl)


@mcp.tool(structured_output=False)
def get_document_status(doc_id: str) -> dict:
    """查询单份文档的入库状态与错误信息。

    Args:
        doc_id: 文档 ID（由 list_documents 获得）。
    """
    return _safe_call("get_document_status", _document_status_impl, doc_id=doc_id)


@mcp.tool(structured_output=False)
def health() -> dict:
    """服务健康检查：返回进程存活状态与服务配置回显。"""
    return _safe_call("health", _health_impl)


# ===========五、启动入口==========
def main() -> None:
    """按 ``config.ini [mcp]`` 启动 MCP 服务（阻塞运行）。

    Returns:
        None。
    """
    logger.info(
        "====MCP 服务启动==: transport=%s 默认知识库=%s 工具=4",
        config.MCP_TRANSPORT,
        DEFAULT_KNOWLEDGE_ID,
    )
    if config.MCP_TRANSPORT in (
        "sse",
        "streamable-http",
    ) and not config.MCP_HOST.startswith("127."):
        # 对外监听提示：MCP 门面无传输层鉴权，部署面必须收敛在可信内网。
        logger.warning(
            "====MCP 安全提示==: 监听 %s 无传输层鉴权，仅限可信内网；"
            "公网暴露需前置网关鉴权",
            config.MCP_HOST,
        )
    if config.MCP_TRANSPORT == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(
            transport=config.MCP_TRANSPORT,
            host=config.MCP_HOST,
            port=config.MCP_PORT,
        )


if __name__ == "__main__":
    main()
