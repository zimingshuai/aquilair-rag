"""检索过程 trace：一次检索的编码、召回、去重/过滤与返回结果留痕。

主要 Input：查询文本、检索类别与过滤参数，以及各阶段埋点写入的阶段数据。
主要 Output：应用日志中的检索摘要行；配置了 trace_file 时追加写入按本地
日期分目录的 JSONL（``<trace_file 所在目录>/YYYY-MM-DD/<文件名>``）；
并可通过 ``get_last_trace_id`` 读取最近一次检索的 trace_id。

职责边界：trace 只记录阶段统计、主键与分数，不记录正文与向量；查询文本
按配置保留前若干字符（``[logger] trace_query_max_chars``）。写入失败只
告警，不打断检索主链路。
"""

import contextvars
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone

from base.config import register_reload_callback, shared_config
from base.create_logger import get_request_id, logger
from base.metrics import observe_retrieval


# config：项目共享配置（TRACE_FILE 控制是否追加 JSONL 文件，查询截断长度取配置）。
config = shared_config()
# TRACE_QUERY_MAX_CHARS：trace 中查询文本的最大保留字符数（来自 config.ini
# [logger] trace_query_max_chars，热加载时同步刷新）。
TRACE_QUERY_MAX_CHARS = config.TRACE_QUERY_MAX_CHARS


def _apply_trace_config(conf) -> None:
    """配置热加载后刷新 trace 查询截断长度快照。

    Args:
        conf: 刷新后的共享配置实例。
    Returns:
        None。
    """
    global TRACE_QUERY_MAX_CHARS
    TRACE_QUERY_MAX_CHARS = conf.TRACE_QUERY_MAX_CHARS


register_reload_callback(_apply_trace_config)
# _file_lock：多线程追加 JSONL 时的互斥锁。
_file_lock = threading.Lock()
# _current_trace：当前检索上下文的 trace；search_knowledge/search_ontology 入口设置。
_current_trace: contextvars.ContextVar = contextvars.ContextVar(
    "rag_retrieval_trace", default=None
)
# _last_trace_id：最近一次完成检索的 trace_id（供 HTTP 层回写响应头）。
_last_trace_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "rag_last_trace_id", default=""
)


class RetrievalTrace:
    """一次检索的结构化过程记录。"""

    def __init__(self, query: str, kind: str, **filters) -> None:
        """初始化 trace 标识、请求上下文与过滤参数。"""
        self.trace_id = uuid.uuid4().hex[:16]
        self.request_id = get_request_id()
        self.kind = kind
        self.query = str(query)[: config.TRACE_QUERY_MAX_CHARS]
        self.filters = filters
        self.stages: dict[str, dict] = {}
        self.error: str | None = None
        self.started_at = time.perf_counter()
        self.started_iso = datetime.now(timezone.utc).isoformat()
        self._token = None

    def add_stage(self, name: str, **fields) -> None:
        """记录一个检索阶段的数据（同阶段名后写覆盖）。"""
        self.stages[name] = fields

    def set_error(self, exc: Exception) -> None:
        """记录导致检索失败的异常摘要（不包含密钥与请求头）。"""
        self.error = f"{type(exc).__name__}: {str(exc)[:200]}"

    def to_dict(self) -> dict:
        """输出可 JSON 序列化的完整 trace。"""
        return {
            "trace_id": self.trace_id,
            "request_id": self.request_id,
            "kind": self.kind,
            "query": self.query,
            "filters": self.filters,
            "stages": self.stages,
            "error": self.error,
            "started_at": self.started_iso,
            "total_ms": round((time.perf_counter() - self.started_at) * 1000, 3),
        }


def current_trace() -> RetrievalTrace | None:
    """读取当前检索上下文的 trace（未开启或非检索调用时为 None）。"""
    return _current_trace.get()


def get_last_trace_id() -> str:
    """读取当前上下文最近一次完成检索的 trace_id。"""
    return _last_trace_id.get()


def start_trace(query: str, kind: str, **filters) -> RetrievalTrace:
    """开启一次检索 trace 并绑定到当前上下文。"""
    trace = RetrievalTrace(query, kind, **filters)
    trace._token = _current_trace.set(trace)
    return trace


def current_trace_path() -> str:
    """返回当日 trace JSONL 的路径（按本地日期分目录）；未配置时返回空串。

    Returns:
        当日 trace 文件绝对路径；``RETRIEVAL_TRACE_FILE`` 为空时返回空串。
    """
    base_path = config.RETRIEVAL_TRACE_FILE
    if not base_path:
        return ""
    directory = os.path.dirname(base_path)
    filename = os.path.basename(base_path)
    date_text = datetime.now().strftime("%Y-%m-%d")
    return os.path.join(directory, date_text, filename)


def _append_trace_file(payload: dict) -> None:
    """把一条 trace 追加到当日 JSONL 文件（未配置时直接返回）。"""
    file_path = current_trace_path()
    if not file_path:
        return
    directory = os.path.dirname(file_path)
    with _file_lock:
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(file_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def finish_trace(trace: RetrievalTrace) -> None:
    """结束 trace：写应用日志摘要、可选写 JSONL、恢复上下文。

    Args:
        trace: ``start_trace`` 返回的 trace 对象。
    Returns:
        None。
    """
    payload = trace.to_dict()
    _last_trace_id.set(trace.trace_id)
    try:
        observe_retrieval(
            trace.kind,
            "error" if payload["error"] else "success",
            payload["total_ms"] / 1000.0,
        )
        error_text = f"，错误 {payload['error']}" if payload["error"] else ""
        logger.info(
            "====检索完成==: trace_id=%s，kind=%s，耗时 %s ms%s",
            trace.trace_id,
            trace.kind,
            payload["total_ms"],
            error_text,
        )
        try:
            _append_trace_file(payload)
        except OSError as exc:
            logger.warning("====检索 trace 落盘失败==: %s", exc)
    finally:
        if trace._token is not None:
            _current_trace.reset(trace._token)
