"""验证日志与分路 trace 配置项的解析、默认值与 fail-fast 校验。

主要 Input：临时写入的最小 INI 配置文件。
主要 Output：log_dir / 日志级别 / 保留天数 / trace_path_details 的解析
结果与非法值抛错的断言结果。
"""

import pytest

from base.config import Config


def _write_config(tmp_path, logger_lines: str, retrieval_lines: str) -> str:
    """写出含 [logger] 与 [retrieval] 段的临时配置并返回路径。"""
    path = tmp_path / "config.ini"
    path.write_text(
        f"[logger]\n{logger_lines}\n[retrieval]\n{retrieval_lines}\n",
        encoding="utf-8",
    )
    return str(path)


def test_logging_defaults_apply_when_section_missing(tmp_path) -> None:
    """缺省配置使用 logs 根目录、INFO/DEBUG 级别、14 天保留与分路明细开启。"""
    config = Config(_write_config(tmp_path, "", ""))
    assert config.LOG_DIR.endswith("logs")
    assert config.CONSOLE_LEVEL == "INFO"
    assert config.FILE_LEVEL == "DEBUG"
    assert config.RETENTION_DAYS == 14
    assert config.TRACE_PATH_DETAILS is True


def test_logging_values_parsed_from_config(tmp_path) -> None:
    """显式配置的日志目录、级别、保留天数与分路开关按配置生效。"""
    config = Config(
        _write_config(
            tmp_path,
            "log_dir = custom_logs\nconsole_level = warning\nfile_level = INFO\nretention_days = 0",
            "trace_path_details = false",
        )
    )
    assert config.LOG_DIR.endswith("custom_logs")
    assert config.CONSOLE_LEVEL == "WARNING"
    assert config.FILE_LEVEL == "INFO"
    assert config.RETENTION_DAYS == 0
    assert config.TRACE_PATH_DETAILS is False


@pytest.mark.parametrize(
    ("logger_lines", "field"),
    [
        ("console_level = VERBOSE", "console_level"),
        ("file_level = TRACE", "file_level"),
        ("retention_days = -1", "retention_days"),
    ],
)
def test_invalid_logging_values_raise(tmp_path, logger_lines: str, field: str) -> None:
    """非法日志级别或负保留天数在配置校验期抛错并点名字段。"""
    with pytest.raises(ValueError, match=field):
        Config(_write_config(tmp_path, logger_lines, ""))


def test_invalid_trace_path_details_raise(tmp_path) -> None:
    """非布尔文本的 trace_path_details 在配置校验期抛错。"""
    with pytest.raises(ValueError, match="trace_path_details"):
        Config(_write_config(tmp_path, "", "trace_path_details = maybe"))
