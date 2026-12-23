"""检索过程 trace：一次检索的编码、召回、去重/过滤与返回结果留痕。

主要 Input：查询文本、检索类别与过滤参数，以及各阶段埋点写入的阶段数据。
主要 Output：应用日志中的检索摘要行；配置了 trace_file 时追加写入按本地
日期分目录的 JSONL（``<trace_file 所在目录>/YYYY-MM-DD/<文件名>``）；
并可通过 ``get_last_trace_id`` 读取最近一次检索的 trace_id。

职责边界：trace 只记录阶段统计、主键与分数，不记录正文与向量；查询文本
按配置保留前若干字符（``[logger] trace_query_max_chars``）。写入失败只
告警，不打断检索主链路。写入经进程内持久写入器缓冲（``trace_buffer_size``
与 ``flush_interval_seconds``），达到阈值、定时、显式 ``flush_trace()``
或 HTTP 响应头发出前由中间件 flush 时落盘；非 HTTP 上下文（request_id 为
``-``，如直接调用 ``search_ontology``）在 ``finish_trace`` 写入后立即 flush。
"""

import atexit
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


class _TraceWriter:
    """线程安全的持久 trace JSONL 写入器（按路径维护句柄并批量落盘）。

    Input:
        无显式构造参数；缓冲条数、flush 间隔与 trace 路径实时读取共享配置。
    Return:
        ``write`` 追加一条 trace（按阈值/时间触发批量 flush）；``flush`` 与
        ``close`` 立即把缓冲落盘并关闭句柄。
    """

    def __init__(self) -> None:
        """初始化互斥锁、当前句柄、缓冲与延迟 flush 定时器。"""
        self._lock = threading.Lock()
        # _handle / _path：当前打开的追加句柄与对应文件路径。
        self._handle = None
        self._path = ""
        # _buffer：尚未落盘的序列化 JSONL 行列表。
        self._buffer: list[str] = []
        # _timer：延迟 flush 定时器（非 None 表示有待落盘缓冲）。
        self._timer: threading.Timer | None = None

    def _cancel_timer_locked(self) -> None:
        """取消尚未触发的延迟 flush 定时器（锁内调用）。"""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _close_handle_locked(self) -> None:
        """关闭当前文件句柄（锁内调用）。"""
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def _flush_locked(self) -> None:
        """把缓冲写入当日文件并落盘（锁内调用；失败时清空缓冲并抛出）。"""
        self._cancel_timer_locked()
        if not self._buffer:
            if self._handle is not None:
                self._handle.flush()
            return
        # target_path：缓冲所属日期文件（缓冲写入时的路径，跨天不串文件）。
        target_path = self._path or current_trace_path()
        if not target_path:
            return
        lines = "".join(self._buffer)
        self._buffer.clear()
        try:
            if target_path != self._path:
                self._close_handle_locked()
                self._path = target_path
            if self._handle is None:
                directory = os.path.dirname(target_path)
                if directory:
                    os.makedirs(directory, exist_ok=True)
                self._handle = open(target_path, "a", encoding="utf-8")
            self._handle.write(lines)
            self._handle.flush()
        except Exception:
            self._close_handle_locked()
            raise

    def _on_timer(self) -> None:
        """定时器回调：锁内落盘缓冲，失败时只告警不打断检索。"""
        with self._lock:
            self._timer = None
            if not self._buffer:
                return
            try:
                self._flush_locked()
            except Exception as exc:
                logger.warning("====检索 trace 落盘失败==: %s", exc)

    def write(self, payload: dict) -> None:
        """追加一条 trace 到缓冲；达到条数阈值或时间条件时立即落盘。

        Args:
            payload: 已组装完成的 trace 字典（保持既有 JSONL 字段）。
        Returns:
            None。
        Raises:
            OSError: 达到 flush 条件且落盘失败时抛出。
        """
        file_path = current_trace_path()
        if not file_path:
            return
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._lock:
            if file_path != self._path:
                self._flush_locked()
                self._close_handle_locked()
                self._path = file_path
            self._buffer.append(line)
            # buffer_size / interval：实时读取配置，热加载后立即生效。
            buffer_size = max(1, int(config.TRACE_BUFFER_SIZE))
            interval = float(config.LOG_FLUSH_INTERVAL_SECONDS)
            if len(self._buffer) >= buffer_size or interval <= 0:
                self._flush_locked()
            elif self._timer is None:
                timer = threading.Timer(interval, self._on_timer)
                timer.daemon = True
                self._timer = timer
                timer.start()

    def flush(self) -> None:
        """立即把缓冲落盘（失败时抛出 OSError，由调用方告警）。"""
        with self._lock:
            self._flush_locked()

    def close(self) -> None:
        """先落盘缓冲再关闭句柄（落盘失败时仍释放句柄并抛出）。"""
        with self._lock:
            try:
                self._flush_locked()
            finally:
                self._cancel_timer_locked()
                self._close_handle_locked()


# _trace_writer：进程内共享的 trace 写入器实例。
_trace_writer = _TraceWriter()


def flush_trace() -> None:
    """显式把 trace 缓冲落盘（评估/测试与进程退出前调用）。"""
    _trace_writer.flush()


def close_trace_writer() -> None:
    """关闭 trace 写入器：先落盘缓冲再关闭句柄。"""
    _trace_writer.close()


def _close_trace_writer_at_exit() -> None:
    """进程退出时尽力落盘并关闭 trace 写入器（避免未落缓冲丢失）。"""
    try:
        _trace_writer.close()
    except Exception:
        pass


atexit.register(_close_trace_writer_at_exit)


def _append_trace_file(payload: dict) -> None:
    """把一条 trace 交给持久写入器（未配置 trace 文件时直接返回）。"""
    _trace_writer.write(payload)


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
            # 非 HTTP 上下文没有中间件响应前 flush，写入后立即落盘供直接调用方读取。
            if trace.request_id == "-":
                flush_trace()
        except Exception as exc:
            logger.warning("====检索 trace 落盘失败==: %s", exc)
    finally:
        if trace._token is not None:
            _current_trace.reset(trace._token)
