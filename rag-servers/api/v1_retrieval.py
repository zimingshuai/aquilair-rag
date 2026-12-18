"""v1 知识库引擎统一检索与条目详情读取服务。

主要 Input：``RetrievalSearchRequest`` / ``RetrievalFetchRequest`` 与鉴权后的
``ApiKeyContext``；底层复用既有 ``search_knowledge`` 与 ``search_ontology``。
主要 Output：统一后的 ``RetrievalSearchData`` / ``RetrievalFetchData``；
参数/权限错误以 ``V1Error`` 上抛，由路由层转为统一信封。

多知识库检索顺序为：逐库检索（各自 top_k 与阈值在库内生效）→ 合并 → 按各库
归一化融合分降序排序（同分按请求中的知识库先后）→ 截断到请求 top_k。单库
失败不阻断其它库，结果的 ``errors`` 列出失败项；全部失败时抛 502。各库分数
各自归一化，跨库分数不可比，仅作排序参考。
"""

import json
import time

from api import v1_catalog, v1_deps
from api.v1_models import (
    Citation,
    RetrievalFetchData,
    RetrievalFetchRequest,
    RetrievalIssue,
    RetrievalItem,
    RetrievalSearchData,
    RetrievalSearchRequest,
    V1Error,
)
from base.api_keys import ApiKeyContext
from base.create_logger import get_request_id, logger
from retrieval import knowledge as knowledge_service
from retrieval import ontology as ontology_service
from retrieval.trace import get_last_trace_id


_ELLIPSIS = "…"


def _snippet(text: str, max_chars: int) -> str:
    """按字符上限截断文本并附加省略号。"""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + _ELLIPSIS


def _coerce_payload(value):
    """把 Milvus 返回的 payload 统一为 dict（兼容 JSON 字符串）。"""
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {"raw": value}
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    return {"value": value}


def _decode_or_400(knowledge_id: str) -> tuple[str, str]:
    """解析规范 knowledge_id，非法时转为 400。"""
    try:
        return v1_catalog.decode_knowledge_id(knowledge_id)
    except ValueError as exc:
        raise V1Error(400, str(exc)) from exc


def _require_allowed(context: ApiKeyContext, knowledge_id: str) -> None:
    """检查 API Key 的 knowledge_ids allowlist。"""
    if context.knowledge_ids is not None and knowledge_id not in context.knowledge_ids:
        raise V1Error(403, f"无权访问知识库: {knowledge_id}")


def _select_knowledge_ids(
    requested: list[str] | None, context: ApiKeyContext
) -> list[str]:
    """解析并校验本次检索的知识库列表（缺省取 Key allowlist 或默认库）。"""
    available = set(v1_catalog.list_available_knowledge_ids())
    if requested:
        selected: list[str] = []
        for knowledge_id in requested:
            if knowledge_id in selected:
                continue
            _require_allowed(context, knowledge_id)
            if knowledge_id not in available:
                raise V1Error(400, f"未知知识库: {knowledge_id}")
            selected.append(knowledge_id)
        return selected
    if context.knowledge_ids is not None:
        selected = sorted(
            knowledge_id
            for knowledge_id in context.knowledge_ids
            if knowledge_id in available
        )
        if not selected:
            raise V1Error(403, "当前 API Key 没有可访问的知识库")
        return selected
    selected = [
        knowledge_id
        for knowledge_id in v1_catalog.default_knowledge_ids()
        if knowledge_id in available
    ]
    if not selected:
        raise V1Error(400, "没有可检索的知识库")
    return selected


def _document_item(
    record: dict, knowledge_id: str, request: RetrievalSearchRequest
) -> RetrievalItem:
    """把文档库记录转换为统一检索条目。"""
    metadata = dict(record.get("metadata") or {})
    content = str(record.get("content") or "")
    title = str(record.get("title") or metadata.get("title") or "")
    chunk_id = str(metadata.get("chunk_id") or "")
    parent_id = str(metadata.get("parent_id") or "")
    doc_id = str(metadata.get("doc_id") or "")
    item_id = chunk_id or parent_id or doc_id
    source = str(metadata.get("object_key") or doc_id or knowledge_id)
    metadata.setdefault("score_source", "fusion_normalized")
    return RetrievalItem(
        knowledge_id=knowledge_id,
        knowledge_kind="document",
        item_id=item_id,
        score=float(record.get("score") or 0.0),
        score_source=str(metadata.get("score_source")),
        title=title,
        snippet=_snippet(content, request.snippet_max_chars),
        content=content if request.include_content else None,
        payload=None,
        citation=Citation(source=source, locator=parent_id or item_id, title=title),
        metadata=metadata,
    )


def _ontology_item(
    record: dict,
    project_id: str,
    knowledge_id: str,
    request: RetrievalSearchRequest,
) -> RetrievalItem:
    """把本体库记录转换为统一检索条目。"""
    element_id = str(record.get("element_id") or record.get("id") or "")
    ref_code = str(record.get("ref_code") or "")
    name = str(record.get("name") or "")
    metadata = {
        "model_id": record.get("model_id") or project_id,
        "element_id": element_id,
        "element_type": record.get("element_type", ""),
        "ref_code": ref_code,
        "parent_id": record.get("parent_id", ""),
        "enabled": bool(record.get("enabled", False)),
        "score_source": record.get("score_source", "fusion_normalized"),
    }
    return RetrievalItem(
        knowledge_id=knowledge_id,
        knowledge_kind="ontology",
        item_id=element_id or ref_code,
        score=float(record.get("score") or 0.0),
        score_source=str(record.get("score_source") or "fusion_normalized"),
        title=name,
        snippet=name,
        content=None,
        payload=(
            _coerce_payload(record.get("payload"))
            if request.include_payload
            else None
        ),
        citation=Citation(
            source=knowledge_id,
            locator=ref_code or element_id,
            title=name,
        ),
        metadata=metadata,
    )


def search_unified(
    request: RetrievalSearchRequest, context: ApiKeyContext
) -> RetrievalSearchData:
    """执行统一检索并返回规范化结果。

    Args:
        request: 已校验的检索请求。
        context: API Key 上下文（scope/knowledge_ids）。
    Returns:
        统一检索数据（含请求 ID、各库 trace ID、合并后的结果与部分错误）。
    Raises:
        V1Error: 参数错误 400、越权 403、所有库均失败 502 时抛出。
    """
    started = time.perf_counter()
    query = request.query.strip()
    if not query:
        raise V1Error(400, "query 不能为空")
    selected = _select_knowledge_ids(request.knowledge_ids, context)
    filters = request.filters
    results: list[RetrievalItem] = []
    errors: list[RetrievalIssue] = []
    trace_ids: list[str] = []
    succeeded = 0
    for knowledge_id in selected:
        kind, raw_id = _decode_or_400(knowledge_id)
        try:
            if kind == "document":
                payload = knowledge_service.search_knowledge(
                    query,
                    top_k=request.top_k,
                    score_threshold=request.score_threshold,
                    doc_id=filters.doc_id,
                    knowledge_id=raw_id,
                )
                records = payload.get("records") or []
                results.extend(
                    _document_item(record, knowledge_id, request)
                    for record in records
                )
            else:
                payload = ontology_service.search_ontology(
                    query,
                    top_k=request.top_k,
                    element_type=filters.element_types,
                    score_threshold=request.score_threshold,
                    include_disabled=filters.include_disabled,
                    project_id=raw_id,
                )
                records = payload.get("elements") or []
                results.extend(
                    _ontology_item(record, raw_id, knowledge_id, request)
                    for record in records
                )
        except ValueError as exc:
            raise V1Error(400, str(exc)) from exc
        except Exception:
            logger.exception("====v1 知识库检索失败==: %s", knowledge_id)
            errors.append(
                RetrievalIssue(
                    knowledge_id=knowledge_id,
                    message="知识库检索失败，请查看服务日志",
                )
            )
            continue
        succeeded += 1
        trace_id = get_last_trace_id()
        if trace_id:
            trace_ids.append(trace_id)
    if succeeded == 0:
        raise V1Error(502, "所有知识库检索失败，请查看服务日志")
    # order：知识库在本次检索顺序中的位次——各库分数各自归一化、跨库不可比，
    # 同分时按调用方声明的先后（缺省检索顺序）排，而不是按知识库 ID 字母序。
    order = {knowledge_id: index for index, knowledge_id in enumerate(selected)}
    results.sort(key=lambda item: (-item.score, order[item.knowledge_id], item.item_id))
    truncated = len(results) > request.top_k
    return RetrievalSearchData(
        request_id=get_request_id(),
        trace_ids=trace_ids,
        query=request.query,
        knowledge_ids=selected,
        count=min(len(results), request.top_k),
        results=results[: request.top_k],
        errors=errors,
        truncated=truncated,
        elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
    )


def _ontology_ref_code(project_id: str, item_id: str) -> str:
    """从元素 id（<项目>:<类型>:<引用码>）中提取引用码；原样兼容 ref_code。"""
    prefix = f"{project_id}:"
    if item_id.startswith(prefix):
        parts = item_id.split(":", 2)
        if len(parts) == 3 and parts[1] and parts[2]:
            return parts[2]
    return item_id


def _fetch_document(
    raw_id: str, knowledge_id: str, item_id: str
) -> RetrievalFetchData:
    """按 chunk_id 读取文档分块详情。"""
    row = v1_deps.vector_store.get_chunk(item_id)
    if not row or str(row.get("knowledge_id") or "") != raw_id:
        raise V1Error(404, "文档知识条目不存在")
    content = str(row.get("parent_content") or row.get("text") or "")
    title = str(row.get("title") or "")
    metadata = {
        "knowledge_id": row.get("knowledge_id"),
        "doc_id": row.get("doc_id"),
        "parent_id": row.get("parent_id"),
        "chunk_id": row.get("id") or item_id,
        "object_key": row.get("object_key"),
        "content_hash": row.get("content_hash"),
    }
    return RetrievalFetchData(
        request_id=get_request_id(),
        knowledge_id=knowledge_id,
        knowledge_kind="document",
        item_id=item_id,
        title=title,
        snippet=_snippet(str(row.get("text") or ""), 400),
        content=content,
        payload=None,
        citation=Citation(
            source=str(row.get("object_key") or raw_id),
            locator=str(row.get("parent_id") or ""),
            title=title,
        ),
        metadata=metadata,
    )


def _fetch_ontology(
    project_id: str, knowledge_id: str, item_id: str
) -> RetrievalFetchData:
    """按元素 id 或 ref_code 读取本体元素完整定义。"""
    ref_code = _ontology_ref_code(project_id, item_id)
    row = v1_deps.ontology_ledger.get_element(project_id, ref_code)
    if row is None:
        raise V1Error(404, "本体知识条目不存在")
    title = str(row.get("name") or "")
    metadata = {
        "model_id": row.get("model_id"),
        "element_type": row.get("element_type"),
        "ref_code": row.get("ref_code"),
        "parent_id": row.get("parent_id"),
        "enabled": row.get("enabled"),
        "content_hash": row.get("content_hash"),
        "element_id": row.get("id"),
    }
    return RetrievalFetchData(
        request_id=get_request_id(),
        knowledge_id=knowledge_id,
        knowledge_kind="ontology",
        item_id=str(row.get("id") or item_id),
        title=title,
        snippet=title,
        content=None,
        payload=_coerce_payload(row.get("payload")),
        citation=Citation(
            source=knowledge_id, locator=ref_code, title=title
        ),
        metadata=metadata,
    )


def fetch_item(
    request: RetrievalFetchRequest, context: ApiKeyContext
) -> RetrievalFetchData:
    """按规范知识库 ID + 条目 ID 读取完整内容。

    Args:
        request: 详情请求（knowledge_id、item_id）。
        context: API Key 上下文。
    Returns:
        ``RetrievalFetchData``。
    Raises:
        V1Error: 参数非法 400、越权 403、知识库或条目不存在 404 时抛出。
    """
    knowledge_id = request.knowledge_id
    _require_allowed(context, knowledge_id)
    kind, raw_id = _decode_or_400(knowledge_id)
    if knowledge_id not in set(v1_catalog.list_available_knowledge_ids()):
        raise V1Error(404, f"知识库不存在: {knowledge_id}")
    item_id = request.item_id.strip()
    if not item_id:
        raise V1Error(400, "item_id 不能为空")
    if kind == "document":
        return _fetch_document(raw_id, knowledge_id, item_id)
    return _fetch_ontology(raw_id, knowledge_id, item_id)
