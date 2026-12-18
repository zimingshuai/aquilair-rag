"""验证应用级配置（上传上限、检索限流）的解析与 fail-fast 校验。

主要 Input：临时写入的 ``[app]`` 段配置与项目默认配置。
主要 Output：上限/限流取值解析与非法值触发 ``ValueError`` 的验证结果。
"""

import pytest

from base.config import Config


def _write_app_config(tmp_path, app_lines: str) -> str:
    """写出仅含 [app] 段的临时配置文件。"""
    path = tmp_path / "config.ini"
    path.write_text(f"[app]\n{app_lines}\n", encoding="utf-8")
    return str(path)


def test_project_config_exposes_app_limits() -> None:
    """项目默认配置暴露正数上传上限与非负限流值。"""
    config = Config()
    assert config.MAX_UPLOAD_MB > 0
    assert config.SEARCH_RATE_LIMIT_PER_MINUTE >= 0
    assert isinstance(config.SEARCH_API_KEY, str)


def test_upload_limit_must_be_positive(tmp_path) -> None:
    """max_upload_mb=0 在初始化时 fail-fast 抛错。"""
    path = _write_app_config(tmp_path, "max_upload_mb = 0")
    with pytest.raises(ValueError, match="max_upload_mb"):
        Config(config_file=path)


def test_rate_limit_must_not_be_negative(tmp_path) -> None:
    """search_rate_limit_per_minute 为负时初始化即抛错。"""
    path = _write_app_config(tmp_path, "search_rate_limit_per_minute = -1")
    with pytest.raises(ValueError, match="search_rate_limit_per_minute"):
        Config(config_file=path)
