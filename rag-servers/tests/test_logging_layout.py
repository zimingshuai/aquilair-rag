"""验证日志按本地日期目录与分类文件落盘、跨天切换与过期目录清理。

主要 Input：临时日志目录、``_DailyDirectoryFileHandler`` 与 ``setup_logger``。
主要 Output：日期目录文件写入、app/access/audit 分类分流与保留天数清理的
断言结果（不触碰项目真实日志目录）。
"""

import logging
import time
from datetime import datetime
from pathlib import Path

from base.create_logger import (
    LOG_CATEGORY_ACCESS,
    LOG_CATEGORY_AUDIT,
    _DailyDirectoryFileHandler,
    setup_logger,
)


# ===========一、日期目录处理器==========
def test_daily_handler_writes_today_file_and_prunes_old_date_dirs(tmp_path) -> None:
    """日志写入当日日期目录文件；过期 YYYY-MM-DD 目录被清理，非日期目录保留。"""
    log_dir = tmp_path / "logs"
    old_date_dir = log_dir / "2000-01-01"
    old_date_dir.mkdir(parents=True)
    keep_dir = log_dir / "archive"
    keep_dir.mkdir()
    today = datetime.now().strftime("%Y-%m-%d")
    handler = _DailyDirectoryFileHandler(
        str(log_dir), "app.log", level=logging.DEBUG, retention_days=7
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    test_logger = logging.getLogger("test-daily-handler-write")
    test_logger.setLevel(logging.DEBUG)
    test_logger.addHandler(handler)
    try:
        test_logger.info("业务日志一条")
    finally:
        test_logger.removeHandler(handler)
        handler.close()
    app_file = log_dir / today / "app.log"
    assert app_file.exists()
    assert "业务日志一条" in app_file.read_text(encoding="utf-8")
    assert not old_date_dir.exists()
    assert keep_dir.exists()


def test_daily_handler_switches_file_when_date_changes(tmp_path, monkeypatch) -> None:
    """跨天时自动关闭旧文件并切换到新日期目录文件。"""
    log_dir = tmp_path / "logs"
    handler = _DailyDirectoryFileHandler(
        str(log_dir), "app.log", level=logging.DEBUG, retention_days=0
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    dates = iter(["2026-01-01", "2026-01-02"])
    monkeypatch.setattr(handler, "_today", lambda: next(dates))
    test_logger = logging.getLogger("test-daily-handler-switch")
    test_logger.setLevel(logging.DEBUG)
    test_logger.addHandler(handler)
    try:
        test_logger.info("第一天")
        test_logger.info("第二天")
    finally:
        test_logger.removeHandler(handler)
        handler.close()
    assert (log_dir / "2026-01-01" / "app.log").read_text(encoding="utf-8").strip() == "第一天"
    assert (log_dir / "2026-01-02" / "app.log").read_text(encoding="utf-8").strip() == "第二天"


# ===========二、记录器分类分流==========
def test_setup_logger_routes_categories_to_separate_files(tmp_path) -> None:
    """默认 app、带分类属性的 access/audit 日志各自写入对应日期文件，不串文件。"""
    log_dir = tmp_path / "logs"
    test_logger = setup_logger(
        f"test-category-logger-{tmp_path.name}",
        log_dir=str(log_dir),
        console_level="CRITICAL",
        file_level="DEBUG",
        retention_days=0,
    )
    try:
        test_logger.info("业务日志内容")
        test_logger.info("访问日志内容", extra={"log_category": LOG_CATEGORY_ACCESS})
        test_logger.info("审计日志内容", extra={"log_category": LOG_CATEGORY_AUDIT})
        for handler in test_logger.handlers:
            handler.flush()
    finally:
        for handler in list(test_logger.handlers):
            test_logger.removeHandler(handler)
            handler.close()
    date_dir = log_dir / datetime.now().strftime("%Y-%m-%d")
    app_text = (date_dir / "app.log").read_text(encoding="utf-8")
    access_text = (date_dir / "access.log").read_text(encoding="utf-8")
    audit_text = (date_dir / "audit.log").read_text(encoding="utf-8")
    assert "业务日志内容" in app_text
    assert "访问日志内容" in access_text
    assert "审计日志内容" in audit_text
    assert "访问日志内容" not in app_text
    assert "审计日志内容" not in app_text
    assert "业务日志内容" not in access_text
    assert "业务日志内容" not in audit_text


# ===========三、延迟 flush 与落盘时机==========
def _wait_for_text(path, expected: str, timeout: float = 2.0) -> str:
    """轮询等待日志文件出现预期内容并返回文本（避免依赖固定 sleep）。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text(encoding="utf-8")
            if expected in text:
                return text
        time.sleep(0.01)
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _attach_logger(handler, name: str) -> tuple[logging.Logger, str]:
    """把处理器挂到独立测试记录器并返回记录器与当日文件路径。"""
    handler.setFormatter(logging.Formatter("%(message)s"))
    test_logger = logging.getLogger(name)
    test_logger.handlers = []
    test_logger.setLevel(logging.DEBUG)
    test_logger.propagate = False
    test_logger.addHandler(handler)
    date_dir = handler.log_dir + "/" + handler._today()
    return test_logger, date_dir + "/" + handler.filename


def test_daily_handler_delays_flush_by_interval_and_timer(tmp_path) -> None:
    """非零 flush 间隔时先缓冲，达到时间间隔后由定时器落盘。"""
    handler = _DailyDirectoryFileHandler(
        str(tmp_path / "logs"),
        "app.log",
        level=logging.DEBUG,
        retention_days=0,
        flush_interval_seconds=0.2,
    )
    test_logger, path = _attach_logger(handler, "test-delayed-flush")
    try:
        test_logger.info("延迟落盘日志")
        assert not Path(path).exists() or "延迟落盘日志" not in Path(path).read_text(
            encoding="utf-8"
        )
        assert "延迟落盘日志" in _wait_for_text(Path(path), "延迟落盘日志", timeout=3.0)
    finally:
        test_logger.removeHandler(handler)
        handler.close()


def test_daily_handler_zero_interval_flushes_each_line(tmp_path) -> None:
    """flush 间隔为 0 时每条日志立即写入磁盘，无需显式 flush。"""
    handler = _DailyDirectoryFileHandler(
        str(tmp_path / "logs"),
        "app.log",
        level=logging.DEBUG,
        retention_days=0,
        flush_interval_seconds=0,
    )
    test_logger, path = _attach_logger(handler, "test-zero-flush")
    try:
        test_logger.info("立即落盘日志")
        assert "立即落盘日志" in Path(path).read_text(encoding="utf-8")
    finally:
        test_logger.removeHandler(handler)
        handler.close()


def test_daily_handler_explicit_flush_and_close_persist_pending(tmp_path) -> None:
    """长间隔下显式 flush 立即落盘；close 也会把尚未 flush 的日志写入磁盘。"""
    log_dir = tmp_path / "logs"
    handler = _DailyDirectoryFileHandler(
        str(log_dir),
        "app.log",
        level=logging.DEBUG,
        retention_days=0,
        flush_interval_seconds=60,
    )
    test_logger, path = _attach_logger(handler, "test-explicit-flush")
    try:
        test_logger.info("显式 flush 内容")
        assert "显式 flush 内容" not in Path(path).read_text(encoding="utf-8")
        handler.flush()
        assert "显式 flush 内容" in Path(path).read_text(encoding="utf-8")
        test_logger.info("关闭前缓冲内容")
        assert "关闭前缓冲内容" not in Path(path).read_text(encoding="utf-8")
    finally:
        test_logger.removeHandler(handler)
        handler.close()
    assert "关闭前缓冲内容" in Path(path).read_text(encoding="utf-8")


def test_daily_handler_rotation_flushes_pending_before_backup(tmp_path) -> None:
    """大小轮转前先 flush 旧文件，使备份内容完整且不丢缓冲日志。"""
    log_dir = tmp_path / "logs"
    handler = _DailyDirectoryFileHandler(
        str(log_dir),
        "app.log",
        level=logging.DEBUG,
        retention_days=0,
        max_file_bytes=20,
        backup_count=2,
        flush_interval_seconds=60,
    )
    test_logger, path = _attach_logger(handler, "test-rotation-flush")
    try:
        test_logger.info("第一条轮转前日志")
        test_logger.info("第二条触发轮转的日志")
        date_dir = Path(path).parent
        rotated = date_dir / "app.log.1"
        assert rotated.exists()
        assert "第一条轮转前日志" in rotated.read_text(encoding="utf-8")
    finally:
        test_logger.removeHandler(handler)
        handler.close()
    assert "第二条触发轮转的日志" in Path(path).read_text(encoding="utf-8")
