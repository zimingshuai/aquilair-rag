"""RAG MCP 门面：把文档库检索与本体元数据检索暴露为 MCP 工具。

主要 Input：MCP 客户端的工具调用（Dify 1.6+「工具 → MCP」、Cursor、
Claude Desktop 等）。
主要 Output：JSON 序列化的工具结果——检索记录四元组、文档状态、文档
清单、本体元素检索/列举/详情与进程健康信息。

门面同时暴露两类能力：供应链国标文档库（search_knowledge 等工具，
共用 ``rag_system`` 检索底座）与本体管理平台工作区模型的元数据检索
（search_ontology 等三工具，委托 ``ontology.retriever`` 编排层，默认
检索 ``[ontology] project_ids`` 全部项目，可用 ``project_id`` 参数限定
单一项目）。

依据 volcengine-mcp-server 调研 §4/§5 的行动项实现：与 ``rag_system``
检索底座共用同一文档账本（``document_ledger``），同一知识库双门面暴露；
输出契约**不抄火山**——保留 ``score``（0~1）、``title``、``metadata``
完整溯源四元组；工具内 catch-all 返回结构化 ``{"error": ...}`` 让模型
能自我纠正（MCP 抛异常会把整次调用打成协议错误，LLM 读不到原因；
此模式仅适用于 MCP/管理面，HTTP 层仍走错误码）。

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
from ontology.config import OntologyConfig
from ontology.retriever import OntologyRetriever
from ontology.schema import ELEMENT_TYPES
from storage.document_ledger import document_ledger


# ===========一、模块常量==========
# config：应用配置单例（导入期 fail-fast 校验 config.ini）。
config = Config()
# ontology_config：本体元数据检索配置单例（导入期即校验 config.ini
# ``[ontology]`` 段，fail-fast 写法对齐 config = Config()；仅读配置，
# 导入期不连接任何服务）。
ontology_config = OntologyConfig()
# DEFAULT_KNOWLEDGE_ID：当前单库部署的默认知识库（工具不暴露该参数，
# 多库化后再扩展）；MAX_TOP_K：单次返回条数防御上限。
DEFAULT_KNOWLEDGE_ID = config.DEFAULT_KNOWLEDGE_ID
MAX_TOP_K = 20
# MAX_ONTOLOGY_LIST_LIMIT：单次列举本体元素的防御上限（防止一次性
# 拉全量拖挂 LLM 上下文）；DEFAULT_ONTOLOGY_LIST_LIMIT：列举工具的
# 默认返回条数。
MAX_ONTOLOGY_LIST_LIMIT = 200
DEFAULT_ONTOLOGY_LIST_LIMIT = 50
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
    "list_ontology_elements",
    "get_ontology_element",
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
        "另收录本体管理平台工作区模型：实体与属性、关系、规则、动作、"
        "算法、函数七类元素，适用于「有哪些动作/函数、它们做什么、"
        "入参与调用关系是什么、某实体的属性结构」类问题。"
        "search_ontology 语义检索模型定义（带相关度与可读全文）；"
        "list_ontology_elements 按类型精确列举库内元素；"
        "get_ontology_element 按引用码取单个元素的完整定义。"
    ),
)

# _milvus_ready：懒连接标记（首用连接，幂等；进程内共享）。
_milvus_ready = False
# _ontology_retriever：懒构造的本体检索器缓存——import 期不构造、
# 不连接任何服务，首次经 _get_ontology_retriever 构建后进程内复用。
_ontology_retriever = None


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


def _get_ontology_retriever():
    """取本体元数据检索器单例（首次调用构造并缓存，懒就绪）。

    与 ``_milvus_ready`` 同思路：import 期不构造检索器，避免导入本
    模块就触发依赖装配；测试通过替换本函数注入替身。

    Returns:
        ``OntologyRetriever`` 单例（以模块级 ``ontology_config`` 构造）。
    """
    global _ontology_retriever
    if _ontology_retriever is None:
        _ontology_retriever = OntologyRetriever(ontology_config)
    return _ontology_retriever


def _element_type_error(element_type: str | None) -> str | None:
    """校验单个本体元素类型参数，非法时返回错误消息文本。

    Args:
        element_type: 工具入参的元素类型；None 表示不做类型过滤。
    Returns:
        非法时的错误消息（列出合法取值）；合法或未传返回 None。
    """
    if element_type is None:
        return None
    if element_type not in ELEMENT_TYPES:
        return f"element_type={element_type!r} 非法，可选：{ELEMENT_TYPES}"
    return None


def _project_id_error(project_id: str | None) -> str | None:
    """校验本体工具的项目过滤参数，非法时返回错误消息文本。

    Args:
        project_id: 工具入参的项目 ID；None 表示不限定项目（检索全部
            已配置项目）。
    Returns:
        非法时的错误消息（列出已配置项目）；合法或未传返回 None。
    """
    if project_id is None or project_id in ontology_config.PROJECT_IDS:
        return None
    return (
        f"project_id={project_id!r} 不在本体配置项目内，"
        f"可选：{ontology_config.PROJECT_IDS}"
    )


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
    """本体检索实现：校验与钳制参数 → 委托本体检索编排层。

    Args:
        query: 检索查询文本（去空白后送检索器）。
        top_k: 返回条数（钳制 1~MAX_TOP_K）。
        element_type: 可选元素类型过滤（单值，转单元素列表透传）。
        score_threshold: 相关度阈值（钳制 0~1；0 视为不过滤）。
        include_disabled: 是否包含已停用元素。
        project_id: 可选项目过滤（须在配置项目内）；None 检索全部项目。
    Returns:
        ``{model_id, query, count, elements}``；model_id 为指定的项目或
        主项目（未指定时），elements 为本体元素 records（含 score/
        score_source/model_id/content/payload）。
    """
    if not query or not query.strip():
        return {"error": "query 不能为空"}
    # error：元素类型与项目过滤两项校验（非法时返回首个错误消息）。
    error = _element_type_error(element_type) or _project_id_error(project_id)
    if error:
        return {"error": error}
    top_k = min(max(int(top_k), 1), MAX_TOP_K)
    threshold = min(max(float(score_threshold or 0.0), 0.0), 1.0)
    records = _get_ontology_retriever().search(
        query.strip(),
        top_k=top_k,
        element_types=[element_type] if element_type else None,
        include_disabled=include_disabled,
        score_threshold=threshold if threshold > 0 else None,
        project_id=project_id,
    )
    return {
        "model_id": project_id or ontology_config.PROJECT_ID,
        "query": query,
        "count": len(records),
        "elements": records,
    }


def _list_ontology_elements_impl(
    element_type: str | None = None,
    keyword: str | None = None,
    include_disabled: bool = False,
    limit: int = DEFAULT_ONTOLOGY_LIST_LIMIT,
    project_id: str | None = None,
) -> dict:
    """本体元素列举实现：校验与钳制参数 → 委托账本精确列举。

    Args:
        element_type: 可选元素类型过滤（单值）。
        keyword: 可选关键字，按名称或引用码包含匹配（不区分大小写）。
        include_disabled: 是否包含已停用元素。
        limit: 返回条数上限（钳制 1~MAX_ONTOLOGY_LIST_LIMIT）。
        project_id: 可选项目过滤（须在配置项目内）；None 列举全部项目。
    Returns:
        ``{model_id, count, elements}``；model_id 为指定的项目或主项目
        （未指定时），每条元素带 model_id 标注来源项目；count 为 0 时
        追加 hint 提示本体元数据可能尚未同步。
    """
    # error：元素类型与项目过滤两项校验（非法时返回首个错误消息）。
    error = _element_type_error(element_type) or _project_id_error(project_id)
    if error:
        return {"error": error}
    limit = min(max(int(limit), 1), MAX_ONTOLOGY_LIST_LIMIT)
    elements = _get_ontology_retriever().list_elements(
        element_type=element_type,
        include_disabled=include_disabled,
        keyword=keyword,
        limit=limit,
        project_id=project_id,
    )
    result = {
        "model_id": project_id or ontology_config.PROJECT_ID,
        "count": len(elements),
        "elements": elements,
    }
    if not elements:
        result["hint"] = "未找到匹配元素；若本体元数据尚未同步，请先通过管理接口触发同步"
    return result


def _get_ontology_element_impl(ref_code: str, project_id: str | None = None) -> dict:
    """本体单元素详情实现：按引用码查账本，未命中返回结构化 error。

    Args:
        ref_code: 平台稳定引用标识（去空白后查询）。
        project_id: 可选项目过滤（须在配置项目内）；None 跨全部项目查询
            （引用码在多个项目命中时返回歧义 error）。
    Returns:
        账本元素行字典（含 content/search_text/payload）；未知引用码或
        引用码歧义返回结构化 error。
    """
    if not ref_code or not str(ref_code).strip():
        return {"error": "ref_code 不能为空"}
    error = _project_id_error(project_id)
    if error:
        return {"error": error}
    try:
        element = _get_ontology_retriever().get_element(str(ref_code).strip(), project_id)
    except ValueError as exc:
        # 账本对跨项目歧义引用码抛 ValueError：转结构化 error 供模型自纠。
        return {"error": str(exc)}
    if element is None:
        return {"error": f"元素不存在: {ref_code}"}
    return element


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
    """在本体元数据中语义检索本体平台的模型定义（动作、函数等七类元素）。

    收录本体管理平台工作区模型定义：实体与属性、关系、规则、动作、
    算法、函数。当需要了解「有哪些动作 / 函数、它们做什么、入参是
    什么、调用了什么」或「某实体的属性结构」时调用；返回带 0~1 相关
    度与可读全文的元素。score_threshold 过高会过滤掉全部结果，默认
    0 即可。

    Args:
        query: 检索查询，可用完整问题或关键词组合。
        top_k: 返回条数，默认取配置值，最大 20。
        element_type: 可选，按单个元素类型过滤，取值 entity/property/
            relation/rule/action/algorithm/function 之一。
        score_threshold: 相关度阈值 0~1，低于阈值的元素被丢弃。
        include_disabled: 是否包含已停用元素，默认仅返回启用元素。
        project_id: 可选，限定某一个本体项目；缺省检索全部已配置项目
            （结果中每条元素的 model_id 标注其来源项目）。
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
def list_ontology_elements(
    element_type: str | None = None,
    keyword: str | None = None,
    include_disabled: bool = False,
    limit: int = DEFAULT_ONTOLOGY_LIST_LIMIT,
    project_id: str | None = None,
) -> dict:
    """按类型精确列举本体元素（不走向量检索），用于摸清库内定义清单。

    列出本体项目中各类型元素的名称与引用码（如全部动作、全部函数），
    用于了解平台有哪些定义；拿到引用码后配合 get_ontology_element 取
    完整定义。count 为 0 时附带 hint，提示元数据可能尚未同步。

    Args:
        element_type: 可选，按单个元素类型过滤，取值 entity/property/
            relation/rule/action/algorithm/function 之一。
        keyword: 可选，按名称或引用码包含匹配（不区分大小写）。
        include_disabled: 是否包含已停用元素，默认仅返回启用元素。
        limit: 返回条数上限，默认 50，最大 200。
        project_id: 可选，限定某一个本体项目；缺省列举全部已配置项目。
    """
    return _safe_call(
        "list_ontology_elements",
        _list_ontology_elements_impl,
        element_type=element_type,
        keyword=keyword,
        include_disabled=include_disabled,
        limit=limit,
        project_id=project_id,
    )


@mcp.tool(structured_output=False)
def get_ontology_element(ref_code: str, project_id: str | None = None) -> dict:
    """按引用码精确取单个本体元素的完整信息（含可读全文与结构化定义）。

    Args:
        ref_code: 平台稳定引用标识（由 list_ontology_elements 或
            search_ontology 结果中的 ref_code 获得）。
        project_id: 可选，限定引用码所属的本体项目；缺省跨全部已配置
            项目查询——同一引用码在多个项目存在时返回歧义 error，
            此时需带 project_id 重试。
    """
    return _safe_call(
        "get_ontology_element",
        _get_ontology_element_impl,
        ref_code=ref_code,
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
        "====MCP 服务启动==: transport=%s 默认知识库=%s 本体项目=%s 工具=%s",
        config.MCP_TRANSPORT,
        DEFAULT_KNOWLEDGE_ID,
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
