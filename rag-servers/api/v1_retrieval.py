"""v1 本体检索与条目详情读取服务。

主要 Input：``RetrievalSearchRequest`` / ``RetrievalFetchRequest`` 与鉴权后的
``ApiKeyContext``；底层复用共享查询服务 ``search_ontology``。
主要 Output：规范化后的 ``RetrievalSearchData`` / ``RetrievalFetchData``；
参数/权限错误以 ``V1Error`` 上抛，由路由层转为统一信封。

目标项目由请求的 ``knowledge_ids`` 显式指定（必填，不做默认检索）。
多项目检索顺序为：逐项目检索（各自 top_k 与阈值在项目内生效）→ 合并 →
按各项目归一化融合分降序排序（同分按请求中的项目先后）→ 截断到请求
top_k。单项目失败不阻断其它项目，结果的 ``errors`` 列出失败项；全部失败
时抛 502。各项目分数各自归一化、跨项目不可比，仅作排序参考。
"""

import contextvars
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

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
from base.config import shared_config
from base.create_logger import get_request_id, logger
from retrieval import ontology as ontology_service
from retrieval.trace import get_last_trace_id


# _config：共享配置实例（多项目并发度与参数上限动态读取）。
_config = shared_config()
# _search_semaphore / _search_semaphore_limit：进程级全局并发检索任务信号量及其
# 容量快照（按配置创建；配置热加载变更容量时替换，已进入任务仍释放原先获取的信号量）。
_search_semaphore: threading.BoundedSemaphore | None = None
_search_semaphore_limit: int | None = None
# _search_semaphore_lock：信号量惰性创建与容量替换的互斥锁。
_search_semaphore_lock = threading.Lock()


def _acquire_search_slot() -> threading.BoundedSemaphore:
    """获取与当前配置容量匹配的全局检索信号量并占用一个槽位。

    Returns:
        已占用的信号量实例（调用方必须在 finally 中释放同一实例）。
    Raises:
        Exception: 信号量等待过程中的异常原样向上传播。
    """
    global _search_semaphore, _search_semaphore_limit
    # limit：本次获取时读取的并发上限（热加载后的新值在下一次获取即生效）。
    limit = _config.MAX_CONCURRENT_SEARCH_TASKS
    with _search_semaphore_lock:
        if _search_semaphore is None or _search_semaphore_limit != limit:
            _search_semaphore = threading.BoundedSemaphore(limit)
            _search_semaphore_limit = limit
        semaphore = _search_semaphore
    semaphore.acquire()
    return semaphore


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


def _decode_or_400(knowledge_id: str) -> str:
    """解析规范 knowledge_id 得到项目 ID，非法时转为 400。"""
    try:
        return v1_catalog.decode_knowledge_id(knowledge_id)
    except ValueError as exc:
        raise V1Error(400, str(exc)) from exc


def _require_allowed(context: ApiKeyContext, knowledge_id: str) -> None:
    """检查 API Key 的 knowledge_ids 允许范围。"""
    if context.knowledge_ids is not None and knowledge_id not in context.knowledge_ids:
        raise V1Error(403, f"无权访问知识库: {knowledge_id}")


def _select_knowledge_ids(
    requested: list[str], context: ApiKeyContext
) -> list[str]:
    """校验请求显式指定的本体项目列表（去重保序；逐项校验权限与是否已配置）。"""
    available = set(v1_catalog.list_available_knowledge_ids())
    # selected：校验通过的知识库列表（保持调用方声明的先后，供同分排序使用）。
    selected: list[str] = []
    for knowledge_id in requested:
        if knowledge_id in selected:
            continue
        _require_allowed(context, knowledge_id)
        if knowledge_id not in available:
            raise V1Error(400, f"未知知识库: {knowledge_id}")
        selected.append(knowledge_id)
    return selected


def _run_ontology_search(
    project_id: str,
    query: str,
    request: RetrievalSearchRequest,
) -> tuple[dict, str]:
    """执行单项目本体检索并返回结果与 trace_id（可在工作线程中运行）。

    Args:
        project_id: 目标本体项目 ID。
        query: 查询文本。
        request: 已校验的检索请求（top_k / 过滤条件来源）。
    Returns:
        二元组（检索载荷字典，最近一次 trace_id）。
    Raises:
        Exception: 全局信号量获取失败或底层检索失败时原样抛出。
    """
    semaphore = _acquire_search_slot()
    try:
        payload = ontology_service.search_ontology(
            query,
            top_k=request.top_k,
            element_type=request.filters.element_types,
            score_threshold=request.score_threshold,
            include_disabled=request.filters.include_disabled,
            project_id=project_id,
        )
    finally:
        semaphore.release()
    return payload, get_last_trace_id()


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
        item_id=element_id or ref_code,
        score=float(record.get("score") or 0.0),
        score_source=str(record.get("score_source") or "fusion_normalized"),
        title=name,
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
    """执行多项目检索并返回规范化结果。

    Args:
        request: 已校验的检索请求。
        context: API Key 上下文（名称、可访问的知识库范围与限流）。
    Returns:
        检索数据（含请求 ID、各项目 trace ID、合并后的结果与部分错误）。
    Raises:
        V1Error: 参数错误 400、越权 403、所有项目均失败 502 时抛出。
    """
    started = time.perf_counter()
    query = request.query.strip()
    if not query:
        raise V1Error(400, "query 不能为空")
    if len(query) > _config.MAX_QUERY_CHARS:
        raise V1Error(400, f"查询长度超过上限 {_config.MAX_QUERY_CHARS} 字符")
    if len(request.knowledge_ids) > _config.MAX_KNOWLEDGE_IDS:
        raise V1Error(
            400, f"knowledge_ids 数量不能超过 {_config.MAX_KNOWLEDGE_IDS}"
        )
    selected = _select_knowledge_ids(request.knowledge_ids, context)
    # decoded：校验通过的知识库 ID 与项目 ID 配对（保持请求顺序）。
    decoded = [
        (knowledge_id, _decode_or_400(knowledge_id))
        for knowledge_id in selected
    ]
    success_payloads: list[tuple[str, str, dict]] = []
    errors: list[RetrievalIssue] = []
    trace_ids: list[str] = []
    max_workers = min(_config.MAX_CONCURRENT_PROJECTS, len(decoded))

    def _handle_failure(knowledge_id: str, exc: Exception) -> None:
        """记录单项目失败：ValueError 归参数错误 400，其余记入部分错误。"""
        if isinstance(exc, ValueError):
            raise V1Error(400, str(exc)) from exc
        logger.exception("====v1 本体检索失败==: %s", knowledge_id)
        errors.append(
            RetrievalIssue(
                knowledge_id=knowledge_id,
                message="知识库检索失败，请查看服务日志",
            )
        )

    if max_workers > 1:
        # 多项目并发检索：每个工作线程复制当前上下文（request_id 日志关联）。
        with ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="v1-search"
        ) as pool:
            futures = [
                (
                    knowledge_id,
                    project_id,
                    pool.submit(
                        contextvars.copy_context().run,
                        _run_ontology_search,
                        project_id,
                        query,
                        request,
                    ),
                )
                for knowledge_id, project_id in decoded
            ]
            for knowledge_id, project_id, future in futures:
                try:
                    payload, trace_id = future.result()
                except Exception as exc:
                    _handle_failure(knowledge_id, exc)
                    continue
                success_payloads.append((knowledge_id, project_id, payload))
                if trace_id:
                    trace_ids.append(trace_id)
    else:
        for knowledge_id, project_id in decoded:
            try:
                payload, trace_id = _run_ontology_search(
                    project_id, query, request
                )
            except Exception as exc:
                _handle_failure(knowledge_id, exc)
                continue
            success_payloads.append((knowledge_id, project_id, payload))
            if trace_id:
                trace_ids.append(trace_id)
    if not success_payloads:
        raise V1Error(502, "所有知识库检索失败，请查看服务日志")
    results: list[RetrievalItem] = []
    for knowledge_id, project_id, payload in success_payloads:
        records = payload.get("elements") or []
        results.extend(
            _ontology_item(record, project_id, knowledge_id, request)
            for record in records
        )
    # order：项目在本次检索顺序中的位次——各项目分数各自归一化、跨项目不可比，
    # 同分时按调用方在 knowledge_ids 中声明的先后排，而不是按知识库 ID 字母序。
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
        item_id=str(row.get("id") or item_id),
        title=title,
        payload=_coerce_payload(row.get("payload")),
        citation=Citation(
            source=knowledge_id, locator=ref_code, title=title
        ),
        metadata=metadata,
    )


def fetch_item(
    request: RetrievalFetchRequest, context: ApiKeyContext
) -> RetrievalFetchData:
    """按规范知识库 ID + 条目 ID 读取本体元素的完整定义。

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
    project_id = _decode_or_400(knowledge_id)
    if knowledge_id not in set(v1_catalog.list_available_knowledge_ids()):
        raise V1Error(404, f"知识库不存在: {knowledge_id}")
    item_id = request.item_id.strip()
    if not item_id:
        raise V1Error(400, "item_id 不能为空")
    return _fetch_ontology(project_id, knowledge_id, item_id)
