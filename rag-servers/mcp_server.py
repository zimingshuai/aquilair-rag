"""RAG MCP 门面：把文档库检索与本体元数据检索暴露为 MCP 工具。

主要 Input：MCP 客户端的工具调用（ZCode、WorkBuddy、Cursor、
Claude Desktop 等任意 MCP 客户端智能体）。
主要 Output：JSON 序列化的工具结果——检索记录四元组、文档状态、文档
清单、本体元素语义检索与进程健康信息。

门面同时暴露两类能力：供应链国标文档库（search_knowledge 等工具，
共用 ``rag_system`` 检索底座）与本体管理平台工作区模型的元数据检索
（search_ontology，委托 ``sources.ontology.retriever`` 编排层，只查单个本体
项目——缺省查默认项目 ``[ontology] default_project_id``，可用
``project_id`` 参数指定其他已配置项目；元素集合按项目物理隔离）。
本体只入库规则、动作、函数三类
（``[ontology] indexed_element_types``），语义检索是唯一检索方式，
records 返回 ``payload`` 完整定义与 ``name``/``ref_code``/``element_type``
等标识字段；元素精确列举与单元素详情归管理端点
（运维用，不暴露给 LLM）。

依据 volcengine-mcp-server 调研 §4/§5 的行动项实现：与 ``rag_system``
检索底座共用同一文档账本（``document_ledger``），同一知识库双门面暴露；
输出契约**不抄火山**——保留 ``score``（0~1）、``title``、``metadata``
完整溯源四元组；工具内 catch-all 返回结构化 ``{"error": ...}`` 让模型
能自我纠正（MCP 抛异常会把整次调用打成协议错误，LLM 读不到原因；
此模式仅适用于 MCP/管理面，HTTP 层仍走错误码）。

传输（``config.ini [mcp]``）：``stdio``=本地 IDE/Cursor 调试；``sse``=
按 URL 接入的 MCP 客户端（端点 ``/sse``）；``streamable-http``=新协议（``/mcp``）。
无传输层鉴权：仅限可信内网使用，公网暴露必须前置网关做鉴权。

同步工具函数由 MCP SDK 自动放入线程池执行——检索链路内嵌秒级阻塞调用
（向量编码、同步 Milvus 客户端），不会阻塞事件循环。
"""

import time
from datetime import date, datetime

from mcp.server.mcpserver import MCPServer

from base.config import Config
from base.create_logger import logger
from sources.documents import query_service as knowledge_query_service
from sources.ontology import query_service as ontology_query_service
from sources.documents.document_ledger import document_ledger


# ===========一、模块常量==========
# config：应用配置单例（导入期 fail-fast 校验 config.ini）。
config = Config()
# ontology_config：本体配置单例（复用共享检索服务模块的实例；导入期即校验
# config.ini ``[ontology]`` 段，仅读配置，不连接任何服务）。
ontology_config = ontology_query_service.ontology_config
# DEFAULT_KNOWLEDGE_ID：当前单库部署的默认知识库（复用共享检索服务模块的
# 配置值；工具不暴露该参数，多库化后再扩展）。
DEFAULT_KNOWLEDGE_ID = knowledge_query_service.DEFAULT_KNOWLEDGE_ID
# LIST_DOC_FIELDS：list_documents 输出字段白名单——对 LLM 有用的最小集，
# etag/content_hash/object_key 等内部字段不进工具结果。
LIST_DOC_FIELDS = (
    "id", "title", "file_type", "status",
    "chunk_count", "error_msg", "updated_at",
)
# TOOL_NAMES：MCP 门面暴露的全部工具名——health 回显与启动日志共用，
# 避免多处硬编码工具清单与数量。
TOOL_NAMES = (
    "search_knowledge",
    "list_documents",
    "get_document_status",
    "health",
    "search_ontology",
)

# mcp：MCP 服务实例；instructions 是面向客户端 LLM 的全局说明，
# 按调研 §6.1 规范写成「内容范围 + 适用问题类型」；本体检索的项目
# 范围（默认项目与可选项目）从配置动态拼入。
mcp = MCPServer(
    "rag-servers-knowledge",
    instructions=(
        "供应链知识库检索服务：收录物流/冷链/仓储/采购/追溯等数字化"
        "供应链国标（GB/T）全文，适用于术语定义、条款要求、温度与"
        "追溯规范类问题。search_knowledge 返回带 0~1 相关度与来源"
        "溯源的原文片段；list_documents/get_document_status 用于"
        "了解库内文档与入库状态。"
        "另收录本体管理平台工作区模型中的规则、动作、函数三类定义，"
        "适用于「有哪些动作/函数、它们做什么、入参与调用关系是什么」"
        "类问题。search_ontology 语义检索三类元素（带相关度、"
        "``payload`` 完整定义与标识字段）；本体检索只查单个本体项目，缺省查默认项目 "
        f"{ontology_config.DEFAULT_PROJECT_ID}，可用 project_id 指定"
        f"其他项目（可选：{','.join(ontology_config.PROJECT_IDS)}）。"
    ),
)

# ===========二、公共辅助==========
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
    """文档库检索实现：委托共享检索服务并把参数非法转为结构化 error。

    Args:
        query: 检索查询文本。
        top_k: 返回条数（共享服务内钳制 1~MAX_TOP_K）。
        score_threshold: 相关度阈值（共享服务内钳制 0~1）。
        doc_id: 可选文档过滤，命中后仅返回该文档的片段。
    Returns:
        ``{knowledge_id, query, count, records}``；参数非法时为
        ``{"error": ...}``。
    """
    try:
        return knowledge_query_service.search_knowledge(
            query,
            top_k=top_k,
            score_threshold=score_threshold,
            doc_id=doc_id,
        )
    except ValueError as exc:
        return {"error": str(exc)}


def _list_documents_impl() -> dict:
    """文档清单实现：读取账本并裁剪到 LLM 友好的最小字段集。

    Returns:
        ``{knowledge_id, count, documents}``；文档按账本返回顺序。
    """
    rows = document_ledger.get_documents_by_kb(DEFAULT_KNOWLEDGE_ID)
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
    row = document_ledger.get_document_by_id(str(doc_id).strip())
    if row is None:
        return {"error": f"文档不存在: {doc_id}"}
    return row


def _search_ontology_impl(
    query: str,
    top_k: int = ontology_config.RETRIEVAL_K,
    element_type: str | None = None,
    score_threshold: float = 0.0,
    include_disabled: bool = False,
    project_id: str | None = None,
) -> dict:
    """本体检索实现：委托共享检索服务并把参数非法转为结构化 error。

    Args:
        query: 检索查询文本（去空白后送检索器）。
        top_k: 返回条数（共享服务内钳制 1~MAX_TOP_K）。
        element_type: 可选元素类型过滤（单值，须为已入库类型）。
        score_threshold: 相关度阈值（共享服务内钳制 0~1）。
        include_disabled: 是否包含已停用元素。
        project_id: 可选目标项目（须在配置项目内）；None 检索默认项目。
    Returns:
        ``{model_id, query, count, elements}``；参数非法时为
        ``{"error": ...}``。
    """
    try:
        return ontology_query_service.search_ontology(
            query,
            top_k=top_k,
            element_type=element_type,
            score_threshold=score_threshold,
            include_disabled=include_disabled,
            project_id=project_id,
        )
    except ValueError as exc:
        return {"error": str(exc)}


def _health_impl() -> dict:
    """健康信息实现：进程存活即返回静态配置回显。

    Returns:
        服务名、默认知识库、本体项目、Milvus 目标与工具清单（不做网络
        探测，避免拖挂调用方）。
    """
    return {
        "status": "ok",
        "service": "rag-servers-mcp",
        "knowledge_id": DEFAULT_KNOWLEDGE_ID,
        "milvus": f"{config.MILVUS_HOST}:{config.MILVUS_PORT}/{config.MILVUS_COLLECTION_NAME}",
        "tools": list(TOOL_NAMES),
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
def search_ontology(
    query: str,
    top_k: int = ontology_config.RETRIEVAL_K,
    element_type: str | None = None,
    score_threshold: float = 0.0,
    include_disabled: bool = False,
    project_id: str | None = None,
) -> dict:
    """在本体元数据中语义检索本体平台的模型定义（规则、动作、函数）。

    收录本体管理平台工作区模型中的规则、动作、函数三类定义（实体、
    属性、关系不入本库）。当需要了解「有哪些动作 / 函数、它们做什么、
    入参是什么、调用了什么」或「某条规则的触发与执行逻辑」时调用；
    返回带 0~1 相关度、``payload`` 完整定义与 ``name``/``ref_code``/
    ``element_type`` 等标识字段的元素。
    score_threshold 过高会过滤掉全部结果，默认 0 即可。

    Args:
        query: 检索查询，可用完整问题或关键词组合。
        top_k: 返回条数，默认取配置值，最大 20。
        element_type: 可选，按单个元素类型过滤，取值 rule/action/
            function 之一（仅这三类入库）。
        score_threshold: 相关度阈值 0~1，低于阈值的元素被丢弃。
        include_disabled: 是否包含已停用元素，默认仅返回启用元素。
        project_id: 可选，指定某一个本体项目；缺省只查默认项目（默认
            项目与可选项目见服务说明；结果中每条元素的 model_id 标注
            其来源项目）。
    """
    return _safe_call(
        "search_ontology",
        _search_ontology_impl,
        query=query,
        top_k=top_k,
        element_type=element_type,
        score_threshold=score_threshold,
        include_disabled=include_disabled,
        project_id=project_id,
    )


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
        "====MCP 服务启动==: transport=%s 默认知识库=%s 本体默认项目=%s 可选项目=%s 工具=%s",
        config.MCP_TRANSPORT,
        DEFAULT_KNOWLEDGE_ID,
        ontology_config.DEFAULT_PROJECT_ID,
        ",".join(ontology_config.PROJECT_IDS),
        len(TOOL_NAMES),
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
        mcp.run(transport=config.MCP_TRANSPORT, host=config.MCP_HOST, port=config.MCP_PORT)


if __name__ == "__main__":
    main()
