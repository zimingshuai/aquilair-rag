"""本体检索服务：MCP 工具与 HTTP 检索端点共用的校验与调用编排。

主要 Input：查询文本、返回条数、元素类型、相关度阈值、停用开关与项目 ID。
主要 Output：``{model_id, query, count, elements}`` 结构字典（elements 为
``OntologyRetriever.search`` 返回的元素 records 列表）。

职责边界：本模块只做参数校验、值域钳制与检索器懒构造，语义检索与融合分
排序仍委托 ``sources.ontology.retriever``；MCP 门面与 admin HTTP 检索端点共用本模块。
参数非法直接抛 ``ValueError``，由调用方转换为结构化错误或 HTTP 400。
"""

from pipeline.retriever import MAX_TOP_K
from sources.ontology.config import OntologyConfig
from sources.ontology.retriever import OntologyRetriever


# ===========一、模块常量与懒构造==========
# ontology_config：本体配置单例（导入期即 fail-fast 校验 config.ini [ontology] 段）。
ontology_config = OntologyConfig()
# _ontology_retriever：懒构造的本体检索器缓存——import 期不构造、不连接任何
# 服务，首次经 _get_ontology_retriever 构建后进程内复用。
_ontology_retriever = None


def _get_ontology_retriever():
    """取本体检索器单例（首次调用构造并缓存，懒就绪）。

    测试通过替换本函数注入替身（不触碰真实 Milvus/本体平台）。

    Returns:
        ``OntologyRetriever`` 单例（以模块级 ``ontology_config`` 构造）。
    """
    global _ontology_retriever
    if _ontology_retriever is None:
        _ontology_retriever = OntologyRetriever(ontology_config)
    return _ontology_retriever


# ===========二、参数校验==========
def _validate_element_type(element_type: str | None) -> None:
    """校验单个元素类型参数是否在已入库类型内。

    Args:
        element_type: 元素类型；None 表示不做类型过滤。
    Returns:
        None。
    Raises:
        ValueError: 未入库（含拼错）时抛出，消息列出已入库可选类型。
    """
    if element_type is None:
        return
    if element_type not in ontology_config.INDEXED_ELEMENT_TYPES:
        raise ValueError(
            f"element_type={element_type!r} 未入库，可选："
            f"{list(ontology_config.INDEXED_ELEMENT_TYPES)}"
        )


def _validate_project_id(project_id: str | None) -> None:
    """校验项目过滤参数是否在已配置项目内。

    Args:
        project_id: 项目 ID；None 表示不指定项目（检索默认项目）。
    Returns:
        None。
    Raises:
        ValueError: 非法时抛出，消息列出已配置项目。
    """
    if project_id is None or project_id in ontology_config.PROJECT_IDS:
        return
    raise ValueError(
        f"project_id={project_id!r} 不在本体配置项目内，"
        f"可选：{ontology_config.PROJECT_IDS}"
    )


# ===========三、本体检索服务==========
def search_ontology(
    query: str,
    top_k: int | None = None,
    element_type: str | None = None,
    score_threshold: float = 0.0,
    include_disabled: bool = False,
    project_id: str | None = None,
) -> dict:
    """执行本体检索：校验与钳制参数 → 委托本体检索编排层。

    Args:
        query: 检索查询文本（去空白后送检索器）。
        top_k: 返回条数（钳制 1~MAX_TOP_K；None 取配置 ``RETRIEVAL_K``）。
        element_type: 可选元素类型过滤（单值，须为已入库类型，转单元素
            列表透传）。
        score_threshold: 相关度阈值（钳制 0~1；0 视为不过滤）。
        include_disabled: 是否包含已停用元素。
        project_id: 可选目标项目（须在配置项目内）；None 检索默认项目。
    Returns:
        ``{model_id, query, count, elements}``；model_id 为指定的项目或
        默认项目（未指定时），elements 为本体元素 records（含 score/
        score_source/model_id/payload）。
    Raises:
        ValueError: 查询为空、元素类型未入库或项目 ID 非法时抛出。
        Exception: 本体检索器编码或 Milvus 查询失败时透传。
    """
    if not query or not query.strip():
        raise ValueError("query 不能为空")
    _validate_element_type(element_type)
    _validate_project_id(project_id)
    resolved_top_k = ontology_config.RETRIEVAL_K if top_k is None else int(top_k)
    final_top_k = min(max(resolved_top_k, 1), MAX_TOP_K)
    threshold = min(max(float(score_threshold or 0.0), 0.0), 1.0)
    records = _get_ontology_retriever().search(
        query.strip(),
        top_k=final_top_k,
        element_types=[element_type] if element_type else None,
        include_disabled=include_disabled,
        score_threshold=threshold if threshold > 0 else None,
        project_id=project_id,
    )
    return {
        "model_id": project_id or ontology_config.DEFAULT_PROJECT_ID,
        "query": query,
        "count": len(records),
        "elements": records,
    }
