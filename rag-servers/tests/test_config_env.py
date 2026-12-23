"""验证纯环境变量配置覆盖（容器/Chart 场景）与既有专用变量优先级。

主要 Input：monkeypatch 设置的环境变量与临时配置文件。
主要 Output：``Config`` / ``OntologyConfig`` 解析结果、环境变量优先级与
``config.example.ini`` 键覆盖完整性的断言结果。
"""

import configparser
import json
import os
import pathlib

import pytest

from base.config import Config, OntologyConfig
from base.config_env import ENV_ALIASES, SECTION_KEYS, env_name_for

SPECIAL_ENV_NAMES = (
    "RAG_LOG_DIR",
    "RAG_ADMIN_API_KEY",
    "RAG_API_KEYS",
    "RAG_EMBEDDING_API_KEY",
    "RAG_ARK_API_KEY",
    "RAG_METADATA_API_TOKEN",
)


def _clear_env(monkeypatch) -> None:
    """清除全部配置相关环境变量，避免宿主环境污染断言。"""
    names = set(SPECIAL_ENV_NAMES)
    for section, keys in SECTION_KEYS.items():
        for key in keys:
            names.add(env_name_for(section, key))
    for aliases in ENV_ALIASES.values():
        names.update(aliases)
    for name in names:
        monkeypatch.delenv(name, raising=False)


def _write(tmp_path, content: str) -> str:
    """写入临时配置文件并返回路径。"""
    path = tmp_path / "config.ini"
    path.write_text(content, encoding="utf-8")
    return str(path)


def test_env_only_configures_without_config_file(tmp_path, monkeypatch) -> None:
    """无需 config.ini：必填业务值与各类运行期字段全部可由环境变量提供。"""
    _clear_env(monkeypatch)
    path = str(tmp_path / "missing.ini")
    api_keys = json.dumps([{"name": "env-client", "key_sha256": "c" * 64}])
    env_values = {
        "RAG_LOGGER_LOG_DIR": "logs",
        "RAG_LOGGER_CONSOLE_LEVEL": "DEBUG",
        "RAG_MILVUS_HOST": "10.0.0.5",
        "RAG_MILVUS_PORT": "19531",
        "RAG_EMBEDDING_MODEL": "test-model",
        "RAG_EMBEDDING_BASE_URL": "http://embedding.test/api/v3",
        "RAG_EMBEDDING_DIMENSIONS": "1024",
        "RAG_EMBEDDING_API_KEY": "env-embedding-key",
        "RAG_RETRIEVAL_FUSION_STRATEGY": "weighted",
        "RAG_RETRIEVAL_MAX_TOP_K": "13",
        "RAG_RETRIEVAL_BM25_ENABLED": "true",
        "RAG_APP_ADMIN_PORT": "9701",
        "RAG_APP_DOCS_ENABLED": "false",
        "RAG_ADMIN_API_KEY": "env-admin-key",
        "RAG_API_KEYS": api_keys,
        "RAG_ONTOLOGY_PLATFORM_BASE_URL": "http://platform.test/metadata/",
        "RAG_ONTOLOGY_PROJECT_IDS": "p1,p2",
        "RAG_ONTOLOGY_INDEXED_ELEMENT_TYPES": "rule,action",
        "RAG_ONTOLOGY_DATABASE_NAME": "test_db",
        "RAG_ONTOLOGY_COLLECTION_PREFIX": "elements_bm25",
        "RAG_ONTOLOGY_RETRIEVAL_K": "7",
        "RAG_METADATA_API_TOKEN": "env-metadata-token",
    }
    for name, value in env_values.items():
        monkeypatch.setenv(name, value)

    config = Config(path)
    assert config.CONFIG_FILE == path
    assert config.LOG_DIR == os.path.join(
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "logs"
    )
    assert config.CONSOLE_LEVEL == "DEBUG"
    assert (config.MILVUS_HOST, config.MILVUS_PORT) == ("10.0.0.5", "19531")
    assert config.EMBEDDING_MODEL == "test-model"
    assert config.EMBEDDING_BASE_URL == "http://embedding.test/api/v3"
    assert config.EMBEDDING_DIMENSIONS == 1024
    assert config.EMBEDDING_API_KEY == "env-embedding-key"
    assert config.FUSION_STRATEGY == "weighted"
    assert config.MAX_TOP_K == 13
    assert config.BM25_ENABLED is True
    assert config.ADMIN_PORT == 9701
    assert config.DOCS_ENABLED is False
    assert config.ADMIN_API_KEY == "env-admin-key"
    assert config.API_KEYS[0].name == "env-client"
    assert config.has_changed() is False

    ontology = OntologyConfig(path)
    assert ontology.PLATFORM_BASE_URL == "http://platform.test/metadata"
    assert ontology.PROJECT_IDS == ("p1", "p2")
    assert ontology.INDEXED_ELEMENT_TYPES == ("rule", "action")
    assert ontology.DATABASE_NAME == "test_db"
    assert ontology.COLLECTION_PREFIX == "elements_bm25"
    assert ontology.RETRIEVAL_K == 7
    assert ontology.API_TOKEN == "env-metadata-token"


def test_generic_env_overrides_file_and_ignores_blank(tmp_path, monkeypatch) -> None:
    """非空环境变量覆盖配置文件；空白值视为未设置；reload 重新读取环境变量。"""
    _clear_env(monkeypatch)
    path = _write(
        tmp_path,
        "[retrieval]\nmax_top_k = 20\nfusion_strategy = weighted\n"
        "[app]\nadmin_port = 9601\n",
    )
    monkeypatch.setenv("RAG_RETRIEVAL_MAX_TOP_K", "9")
    monkeypatch.setenv("RAG_RETRIEVAL_FUSION_STRATEGY", "   ")
    monkeypatch.setenv("RAG_APP_ADMIN_PORT", "9800")
    config = Config(path)
    assert config.MAX_TOP_K == 9
    assert config.FUSION_STRATEGY == "weighted"
    assert config.ADMIN_PORT == 9800

    monkeypatch.setenv("RAG_RETRIEVAL_MAX_TOP_K", "11")
    config.reload()
    assert config.MAX_TOP_K == 11

    monkeypatch.setenv("RAG_RETRIEVAL_MAX_TOP_K", "0")
    with pytest.raises(ValueError, match="max_top_k"):
        Config(path)


def test_special_env_names_take_precedence_over_generic(tmp_path, monkeypatch) -> None:
    """既有专用变量优先于 RAG_<段>_<键> 通用覆盖变量。"""
    _clear_env(monkeypatch)
    file_api_keys = json.dumps([{"name": "file-client", "key_sha256": "f" * 64}])
    path = _write(
        tmp_path,
        "[logger]\nlog_dir = logs\n"
        f"[app]\nadmin_api_key = file-admin\napi_keys = {file_api_keys}\n"
        "[embedding]\napi_key =\nark_api_key = file-ark\n"
        "[ontology]\nplatform_base_url = http://platform.test\n"
        "project_ids = p1\nindexed_element_types = rule\n"
        "database_name = test_db\napi_token = file-token\n",
    )
    generic_api_keys = json.dumps([{"name": "generic-client", "key_sha256": "a" * 64}])
    monkeypatch.setenv("RAG_APP_ADMIN_API_KEY", "generic-admin")
    monkeypatch.setenv("RAG_APP_API_KEYS", generic_api_keys)
    monkeypatch.setenv("RAG_LOGGER_LOG_DIR", str(tmp_path / "generic-logs"))
    monkeypatch.setenv("RAG_ONTOLOGY_API_TOKEN", "generic-token")
    monkeypatch.setenv("RAG_EMBEDDING_ARK_API_KEY", "generic-ark")
    generic_config = Config(path)
    assert generic_config.ADMIN_API_KEY == "generic-admin"
    assert generic_config.API_KEYS[0].name == "generic-client"
    assert generic_config.EMBEDDING_API_KEY == "generic-ark"
    assert OntologyConfig(path).API_TOKEN == "generic-token"

    special_api_keys = json.dumps([{"name": "special-client", "key_sha256": "b" * 64}])
    special_log_dir = str(tmp_path / "special-logs")
    monkeypatch.setenv("RAG_ADMIN_API_KEY", "special-admin")
    monkeypatch.setenv("RAG_API_KEYS", special_api_keys)
    monkeypatch.setenv("RAG_LOG_DIR", special_log_dir)
    monkeypatch.setenv("RAG_METADATA_API_TOKEN", "special-token")
    monkeypatch.setenv("RAG_ARK_API_KEY", "special-ark")
    special_config = Config(path)
    assert special_config.ADMIN_API_KEY == "special-admin"
    assert special_config.API_KEYS[0].name == "special-client"
    assert special_config.EMBEDDING_API_KEY == "special-ark"
    assert special_config.LOG_DIR == special_log_dir
    assert OntologyConfig(path).API_TOKEN == "special-token"


def test_project_registration_updates_project_ids_env(tmp_path, monkeypatch) -> None:
    """环境变量提供 project_ids 时，追加注册后重载仍包含新项目。"""
    from base.config import append_project_id_to_config

    _clear_env(monkeypatch)
    path = _write(
        tmp_path,
        "[ontology]\nplatform_base_url = http://platform.test\n"
        "project_ids = p1\nindexed_element_types = rule\n"
        "database_name = test_db\n",
    )
    monkeypatch.setenv("RAG_ONTOLOGY_PROJECT_IDS", "p1,p2")
    assert append_project_id_to_config("p3", path) == ("p1", "p2", "p3")
    assert os.environ["RAG_ONTOLOGY_PROJECT_IDS"] == "p1,p2,p3"
    assert OntologyConfig(path).PROJECT_IDS == ("p1", "p2", "p3")


def test_container_app_host_and_port_aliases(tmp_path, monkeypatch) -> None:
    """[app] host/admin_port 兼容 APP_HOST/APP_PORT，标准 RAG_APP_* 优先。"""
    _clear_env(monkeypatch)
    path = _write(tmp_path, "[app]\nhost = 127.0.0.1\nadmin_port = 9601\n")
    monkeypatch.setenv("APP_HOST", "0.0.0.0")
    monkeypatch.setenv("APP_PORT", "9701")
    config = Config(path)
    assert config.APP_HOST == "0.0.0.0"
    assert config.ADMIN_PORT == 9701

    monkeypatch.setenv("RAG_APP_HOST", "10.0.0.8")
    monkeypatch.setenv("RAG_APP_ADMIN_PORT", "9602")
    preferred = Config(path)
    assert preferred.APP_HOST == "10.0.0.8"
    assert preferred.ADMIN_PORT == 9602


def test_example_config_keys_are_covered_by_env_mapping() -> None:
    """config.example.ini 的每个键都能通过 RAG_<段>_<键> 环境变量覆盖。"""
    example = pathlib.Path(__file__).resolve().parents[1] / "config.example.ini"
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(example, encoding="utf-8")
    assert set(parser.sections()) == set(SECTION_KEYS)
    for section in parser.sections():
        configured = set(parser.options(section))
        mapped = set(SECTION_KEYS[section])
        assert configured <= mapped, f"[{section}] 未纳入环境变量映射：{configured - mapped}"
        assert mapped - configured <= {"project_id"}
