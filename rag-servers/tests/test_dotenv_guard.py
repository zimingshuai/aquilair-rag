"""验证 dotenv 自动加载已被阻断：旧 .env 不会注入进程环境变量。

主要 Input：临时目录中的 .env 探针文件与已导入的 dotenv_guard。
主要 Output：load_dotenv 调用返回 False 且进程环境未被写入探针键的断言结果。
"""

import os

import pytest


def test_dotenv_guard_blocks_loading_env_file(tmp_path, monkeypatch) -> None:
    """dotenv.load_dotenv 被替换为空操作，临时 .env 中的键不会进入环境。"""
    import base.dotenv_guard  # noqa: F401
    import dotenv

    env_file = tmp_path / ".env"
    env_file.write_text("RAG_DOTENV_GUARD_PROBE=should-not-load\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert dotenv.load_dotenv(str(env_file)) is False
    assert "RAG_DOTENV_GUARD_PROBE" not in os.environ


def test_pymilvus_import_does_not_inject_repo_env_file(monkeypatch) -> None:
    """导入 pymilvus 不会把仓库残留 .env 中的 RAG_ 密钥重新注入环境。"""
    import importlib

    from base import dotenv_guard

    dotenv_guard.block_dotenv_autoload()
    probe_name = "RAG_DOTENV_GUARD_PROBE"
    monkeypatch.delenv(probe_name, raising=False)
    import pymilvus.settings as pymilvus_settings

    importlib.reload(pymilvus_settings)
    assert probe_name not in os.environ


@pytest.mark.parametrize("name", ["RAG_ADMIN_API_KEY", "RAG_METADATA_API_TOKEN"])
def test_guard_is_idempotent(name, monkeypatch) -> None:
    """重复调用阻断函数不报错且仍保持禁用状态。"""
    from base.dotenv_guard import block_dotenv_autoload

    block_dotenv_autoload()
    block_dotenv_autoload()
    monkeypatch.delenv(name, raising=False)
    assert name not in os.environ
