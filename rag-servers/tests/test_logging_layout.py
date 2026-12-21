"""验证日志按本地日期目录与分类文件落盘、跨天切换与过期目录清理。

主要 Input：临时日志目录、``_DailyDirectoryFileHandler`` 与 ``setup_logger``。
主要 Output：日期目录文件写入、app/access/audit 分类分流与保留天数清理的
断言结果（不触碰项目真实日志目录）。
"""

import logging
from datetime import datetime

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
