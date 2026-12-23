"""验证日志与分路 trace 配置项的解析、默认值、环境变量覆盖与 fail-fast 校验。

主要 Input：临时写入的最小 INI 配置文件与 RAG_LOG_DIR 环境变量。
主要 Output：log_dir / 日志级别 / 保留天数 / trace 路径 / trace_path_details
的解析结果与非法值抛错的断言结果。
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


def test_logging_defaults_apply_when_section_missing(tmp_path, monkeypatch) -> None:
    """缺省配置使用 logs 根目录、INFO/DEBUG 级别、14 天保留与分路明细开启。"""
    # 清除 conftest 注入的测试日志目录覆盖，验证配置缺省值本身。
    monkeypatch.delenv("RAG_LOG_DIR", raising=False)
    config = Config(_write_config(tmp_path, "", ""))
    assert config.LOG_DIR.endswith("logs")
    assert config.CONSOLE_LEVEL == "INFO"
    assert config.FILE_LEVEL == "DEBUG"
    assert config.RETENTION_DAYS == 14
    assert config.TRACE_PATH_DETAILS is True


def test_logging_values_parsed_from_config(tmp_path, monkeypatch) -> None:
    """显式配置的日志目录、级别、保留天数与分路开关按配置生效。"""
    # 清除 conftest 注入的测试日志目录覆盖，验证配置里的 log_dir 被正确解析。
    monkeypatch.delenv("RAG_LOG_DIR", raising=False)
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


# ===========二、RAG_LOG_DIR 环境变量覆盖==========
def test_log_dir_env_override_moves_logs_and_trace(tmp_path, monkeypatch) -> None:
    """RAG_LOG_DIR 非空时覆盖 log_dir，trace JSONL 一并迁到该目录（保留文件名）。"""
    config_path = _write_config(
        tmp_path, "log_dir = logs", "trace_file = logs/retrieval_trace.jsonl"
    )
    isolated = tmp_path / "isolated_logs"
    monkeypatch.setenv("RAG_LOG_DIR", str(isolated))
    config = Config(config_path)
    assert config.LOG_DIR == str(isolated)
    assert config.RETRIEVAL_TRACE_FILE == str(isolated / "retrieval_trace.jsonl")


def test_blank_log_dir_env_falls_back_to_config(tmp_path, monkeypatch) -> None:
    """RAG_LOG_DIR 为空白时回退 [logger] log_dir，trace 仍按项目根解析。"""
    monkeypatch.setenv("RAG_LOG_DIR", "   ")
    config = Config(
        _write_config(
            tmp_path, "log_dir = custom_logs", "trace_file = logs/retrieval_trace.jsonl"
        )
    )
    assert config.LOG_DIR.endswith("custom_logs")
    assert config.RETRIEVAL_TRACE_FILE.endswith("retrieval_trace.jsonl")
    assert "custom_logs" not in config.RETRIEVAL_TRACE_FILE


def test_log_dir_env_override_keeps_empty_trace_file(tmp_path, monkeypatch) -> None:
    """未配置 trace_file 时，RAG_LOG_DIR 覆盖后仍不落 JSONL。"""
    monkeypatch.setenv("RAG_LOG_DIR", str(tmp_path / "isolated"))
    config = Config(_write_config(tmp_path, "", ""))
    assert config.LOG_DIR == str(tmp_path / "isolated")
    assert config.RETRIEVAL_TRACE_FILE == ""


# ===========三、BM25 第三路配置==========
def test_bm25_defaults_and_values(tmp_path) -> None:
    """bm25_enabled 默认关闭、权重默认 1.0；显式配置按值生效。"""
    config = Config(_write_config(tmp_path, "", ""))
    assert config.BM25_ENABLED is False
    assert config.BM25_WEIGHT == 1.0
    config = Config(
        _write_config(tmp_path, "", "bm25_enabled = true\nbm25_weight = 0.5")
    )
    assert config.BM25_ENABLED is True
    assert config.BM25_WEIGHT == 0.5


def test_invalid_bm25_values_raise(tmp_path) -> None:
    """非布尔 bm25_enabled 与负权重在配置校验期抛错并点名字段。"""
    with pytest.raises(ValueError, match="bm25_enabled"):
        Config(_write_config(tmp_path, "", "bm25_enabled = maybe"))
    with pytest.raises(ValueError, match="bm25_weight"):
        Config(_write_config(tmp_path, "", "bm25_weight = -1"))
