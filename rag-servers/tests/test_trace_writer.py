"""验证持久 trace 写入器的缓冲、定时/阈值/显式 flush 与失败告警语义。

主要 Input：monkeypatch 隔离后的 trace 路径、缓冲条数与 flush 间隔配置。
主要 Output：JSONL 落盘时机、字段完整性、关闭落盘与写入失败只告警的断言结果。

隔离策略：trace 文件指向 ``tmp_path``，显式关闭/冲洗写入器，不触碰真实日志目录。
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import retrieval.trace as trace_mod
from base.create_logger import bind_request_id, reset_request_id
from retrieval.trace import close_trace_writer, finish_trace, flush_trace, start_trace


@contextmanager
def _request_context(value: str = "req-http"):
    """绑定请求标识模拟 HTTP 上下文，退出时恢复。"""
    token = bind_request_id(value)
    try:
        yield
    finally:
        reset_request_id(token)


def _configure(tmp_path, monkeypatch, *, buffer_size: int, interval: float) -> str:
    """配置 trace 临时路径、缓冲条数与 flush 间隔，返回当日实际路径。"""
    base_path = str(tmp_path / "retrieval_trace.jsonl")
    monkeypatch.setattr(trace_mod.config, "RETRIEVAL_TRACE_FILE", base_path)
    monkeypatch.setattr(trace_mod.config, "TRACE_BUFFER_SIZE", buffer_size)
    monkeypatch.setattr(trace_mod.config, "LOG_FLUSH_INTERVAL_SECONDS", interval)
    return trace_mod.current_trace_path()


def _read_lines(path: str) -> list[dict]:
    """读取 JSONL 文件全部行并反序列化。"""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle.read().splitlines() if line]


def _wait_for_lines(path: str, count: int, timeout: float = 3.0) -> list[dict]:
    """轮询等待 JSONL 文件达到指定行数。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if Path(path).exists():
            lines = _read_lines(path)
            if len(lines) >= count:
                return lines
        time.sleep(0.01)
    return _read_lines(path) if Path(path).exists() else []


def test_trace_without_request_context_flushes_immediately(tmp_path, monkeypatch):
    """非 HTTP 上下文（request_id 为 -）finish_trace 后无需显式 flush 即可读文件。"""
    path = _configure(tmp_path, monkeypatch, buffer_size=32, interval=60)
    try:
        with _request_context("-"):
            trace = start_trace("直接调用查询", "ontology")
            finish_trace(trace)
        lines = _read_lines(path)
        assert lines[0]["trace_id"] == trace.trace_id
        assert lines[0]["request_id"] == "-"
    finally:
        close_trace_writer()


def test_trace_with_request_id_stays_buffered_until_flush(tmp_path, monkeypatch):
    """HTTP 上下文（绑定 request_id）保持缓冲，显式 flush 后才落盘。"""
    path = _configure(tmp_path, monkeypatch, buffer_size=32, interval=60)
    try:
        with _request_context("req-buffered"):
            trace = start_trace("HTTP 查询", "ontology")
            finish_trace(trace)
            assert not Path(path).exists()
        flush_trace()
        lines = _read_lines(path)
        assert lines[0]["trace_id"] == trace.trace_id
        assert lines[0]["request_id"] == "req-buffered"
    finally:
        close_trace_writer()


def test_trace_flushes_when_buffer_size_reached(tmp_path, monkeypatch) -> None:
    """缓冲条数达到阈值时立即落盘，未达阈值前不创建文件。"""
    path = _configure(tmp_path, monkeypatch, buffer_size=2, interval=60)
    try:
        with _request_context():
            first = start_trace("查询一", "ontology")
            finish_trace(first)
            assert not Path(path).exists()
            second = start_trace("查询二", "ontology")
            finish_trace(second)
        lines = _read_lines(path)
        assert [line["trace_id"] for line in lines] == [first.trace_id, second.trace_id]
    finally:
        close_trace_writer()


def test_trace_flushes_by_time_interval(tmp_path, monkeypatch) -> None:
    """未达条数阈值时按 flush 间隔由定时器落盘。"""
    path = _configure(tmp_path, monkeypatch, buffer_size=32, interval=0.05)
    try:
        with _request_context():
            trace = start_trace("定时查询", "ontology")
            finish_trace(trace)
            assert not Path(path).exists()
        lines = _wait_for_lines(path, 1)
        assert lines[0]["trace_id"] == trace.trace_id
    finally:
        close_trace_writer()


def test_trace_explicit_flush_and_close_persist_jsonl_fields(
    tmp_path, monkeypatch
) -> None:
    """显式 flush_trace 与 close_trace_writer 都会落盘并保留 request_id/trace_id 字段。"""
    path = _configure(tmp_path, monkeypatch, buffer_size=32, interval=60)
    with _request_context():
        trace = start_trace("显式落盘查询", "ontology", project_id="proj-1")
        finish_trace(trace)
        assert not Path(path).exists()
    flush_trace()
    lines = _read_lines(path)
    assert lines[0]["trace_id"] == trace.trace_id
    assert lines[0]["request_id"] == trace.request_id
    assert lines[0]["kind"] == "ontology"
    assert lines[0]["filters"] == {"project_id": "proj-1"}

    with _request_context():
        second = start_trace("关闭落盘查询", "ontology")
        finish_trace(second)
        assert len(_read_lines(path)) == 1
    close_trace_writer()
    assert [line["trace_id"] for line in _read_lines(path)] == [
        trace.trace_id,
        second.trace_id,
    ]


def test_trace_write_failure_warns_without_breaking_retrieval(
    tmp_path, monkeypatch, caplog
) -> None:
    """落盘失败时 finish_trace 只告警不抛错，检索主链路不受影响。"""
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(
        trace_mod.config, "RETRIEVAL_TRACE_FILE", str(blocker / "trace.jsonl")
    )
    monkeypatch.setattr(trace_mod.config, "TRACE_BUFFER_SIZE", 1)
    monkeypatch.setattr(trace_mod.config, "LOG_FLUSH_INTERVAL_SECONDS", 0)
    caplog.set_level("WARNING", logger="rag-servers")
    try:
        trace = start_trace("失败查询", "ontology")
        finish_trace(trace)
        assert "====检索 trace 落盘失败==" in caplog.text
    finally:
        try:
            close_trace_writer()
        except OSError:
            pass


def test_trace_writer_is_thread_safe_under_concurrent_writes(
    tmp_path, monkeypatch
) -> None:
    """多线程并发写入不丢行，每行都是合法 JSON 且 trace_id 唯一。"""
    path = _configure(tmp_path, monkeypatch, buffer_size=5, interval=0.05)
    try:
        def _write(index: int) -> str:
            """在线程内绑定 HTTP 上下文并开启、结束一条 trace。"""
            with _request_context(f"req-{index}"):
                trace = start_trace(f"并发查询{index}", "ontology")
                finish_trace(trace)
                return trace.trace_id

        with ThreadPoolExecutor(max_workers=4) as pool:
            trace_ids = list(pool.map(_write, range(20)))
        flush_trace()
        lines = _read_lines(path)
        assert len(lines) == 20
        assert {line["trace_id"] for line in lines} == set(trace_ids)
    finally:
        close_trace_writer()
