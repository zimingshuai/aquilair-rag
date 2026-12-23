"""验证统一配置文件（config.ini）的密钥读取、环境变量覆盖与新增运行期调参项。

主要 Input：临时写入的 INI 配置文件与环境变量（monkeypatch）。
主要 Output：Config / OntologyConfig 解析与校验结果、环境变量优先级与
各模块配置取值的断言结果。
"""

import json

import pytest

from base.config import Config, OntologyConfig, append_project_id_to_config

SECRET_ENV_NAMES = (
    "RAG_ADMIN_API_KEY",
    "RAG_API_KEYS",
    "RAG_EMBEDDING_API_KEY",
    "RAG_ARK_API_KEY",
    "RAG_METADATA_API_TOKEN",
)


def _write(tmp_path, content: str) -> str:
    """把最小配置内容写入临时 config.ini 并返回路径。"""
    path = tmp_path / "config.ini"
    path.write_text(content, encoding="utf-8")
    return str(path)


def _ontology_block(extra: str = "") -> str:
    """构造含必填 [ontology] 项的最小配置段文本。"""
    return (
        "[ontology]\n"
        "platform_base_url = http://platform.test/metadata\n"
        "project_ids = test-p1\n"
        "indexed_element_types = rule\n"
        "database_name = test_db\n"
        f"{extra}"
    )


# ===========一、新增运行期调参项==========
def test_runtime_tunables_defaults_and_custom_values(tmp_path) -> None:
    """未配置时取默认值；显式配置后按值生效。"""
    defaults = Config(_write(tmp_path, "[retrieval]\n"))
    assert defaults.MAX_TOP_K == 20
    assert defaults.MAX_CONCURRENT_SEARCH_TASKS == 16
    assert defaults.QUERY_PREVIEW_CHARS == 30
    assert defaults.TRACE_QUERY_MAX_CHARS == 200
    assert defaults.RATE_LIMIT_WINDOW_SECONDS == 60.0
    assert defaults.RATE_LIMIT_MAX_KEYS == 2048
    assert defaults.READINESS_TIMEOUT_SECONDS == 1.5
    assert defaults.ELEMENTS_LIST_DEFAULT_LIMIT == 50
    assert defaults.ELEMENTS_LIST_MAX_LIMIT == 200
    assert defaults.TOKEN_CHECK_INTERVAL_SECONDS == 300
    assert defaults.LOG_FLUSH_INTERVAL_SECONDS == 1.0
    assert defaults.TRACE_BUFFER_SIZE == 32
    assert defaults.MAX_REQUEST_BODY_BYTES == 1048576

    custom = Config(
        _write(
            tmp_path,
            "[logger]\nquery_preview_chars = 10\ntrace_query_max_chars = 80\n"
            "flush_interval_seconds = 0\ntrace_buffer_size = 8\n"
            "[retrieval]\nmax_top_k = 5\nmax_concurrent_search_tasks = 8\n"
            "[app]\nrate_limit_window_seconds = 30\nrate_limit_max_keys = 100\n"
            "readiness_timeout_seconds = 0.5\nelements_list_default_limit = 10\n"
            "elements_list_max_limit = 20\ntoken_check_interval_seconds = 30\n"
            "max_request_body_bytes = 4096\n",
        )
    )
    assert custom.MAX_TOP_K == 5
    assert custom.MAX_CONCURRENT_SEARCH_TASKS == 8
    assert custom.QUERY_PREVIEW_CHARS == 10
    assert custom.TRACE_QUERY_MAX_CHARS == 80
    assert custom.RATE_LIMIT_WINDOW_SECONDS == 30.0
    assert custom.RATE_LIMIT_MAX_KEYS == 100
    assert custom.READINESS_TIMEOUT_SECONDS == 0.5
    assert custom.ELEMENTS_LIST_DEFAULT_LIMIT == 10
    assert custom.ELEMENTS_LIST_MAX_LIMIT == 20
    assert custom.TOKEN_CHECK_INTERVAL_SECONDS == 30
    assert custom.LOG_FLUSH_INTERVAL_SECONDS == 0
    assert custom.TRACE_BUFFER_SIZE == 8
    assert custom.MAX_REQUEST_BODY_BYTES == 4096


@pytest.mark.parametrize(
    ("section", "lines", "field"),
    [
        ("retrieval", "max_top_k = 0", "max_top_k"),
        (
            "retrieval",
            "max_concurrent_search_tasks = 0",
            "max_concurrent_search_tasks",
        ),
        (
            "retrieval",
            "max_concurrent_search_tasks = -2",
            "max_concurrent_search_tasks",
        ),
        ("logger", "query_preview_chars = 0", "query_preview_chars"),
        ("logger", "trace_query_max_chars = -1", "trace_query_max_chars"),
        ("logger", "flush_interval_seconds = -1", "flush_interval_seconds"),
        ("logger", "trace_buffer_size = 0", "trace_buffer_size"),
        ("app", "max_request_body_bytes = 0", "max_request_body_bytes"),
        ("app", "rate_limit_window_seconds = 0", "rate_limit_window_seconds"),
        ("app", "rate_limit_max_keys = 0", "rate_limit_max_keys"),
        ("app", "readiness_timeout_seconds = 0", "readiness_timeout_seconds"),
        ("app", "token_check_interval_seconds = 0", "token_check_interval_seconds"),
        ("app", "token_check_interval_seconds = -5", "token_check_interval_seconds"),
        ("app", "elements_list_default_limit = 0", "elements_list_default_limit"),
        (
            "app",
            "elements_list_default_limit = 300\nelements_list_max_limit = 200",
            "elements_list_default_limit",
        ),
    ],
)
def test_runtime_tunables_invalid_values_raise(tmp_path, section, lines, field) -> None:
    """新增运行期调参项非法（非正数或默认超过上限）时初始化即抛错并点名字段。"""
    with pytest.raises(ValueError, match=field):
        Config(_write(tmp_path, f"[{section}]\n{lines}\n"))


def test_invalid_config_message_mentions_retry_and_restart_for_structural(tmp_path) -> None:
    """非法配置报错文案提示可修正后重试，并说明结构性配置需重启。"""
    with pytest.raises(ValueError, match="修正后重试（结构性配置需重启）"):
        Config(_write(tmp_path, "[retrieval]\nmax_top_k = 0\n"))


def test_ontology_new_tunables_parse_and_validate(tmp_path) -> None:
    """OntologyConfig 解析 validation_error_preview_count 与 ledger_query_batch_size。"""
    config = OntologyConfig(
        _write(
            tmp_path,
            _ontology_block(
                "validation_error_preview_count = 9\nledger_query_batch_size = 500\n"
            ),
        )
    )
    assert config.VALIDATION_ERROR_PREVIEW_COUNT == 9
    assert config.LEDGER_QUERY_BATCH_SIZE == 500
    for line, field in (
        ("validation_error_preview_count = 0", "validation_error_preview_count"),
        ("ledger_query_batch_size = 0", "ledger_query_batch_size"),
    ):
        with pytest.raises(ValueError, match=field):
            OntologyConfig(_write(tmp_path, _ontology_block(line + "\n")))


# ===========二、密钥读取与覆盖==========
def test_secrets_read_from_config_file_and_env_override(tmp_path, monkeypatch) -> None:
    """密钥字段从 config.ini 读取；同名环境变量存在时优先于配置文件。"""
    for name in SECRET_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    api_keys_json = json.dumps([{"name": "k1", "key_sha256": "a" * 64}])
    path = _write(
        tmp_path,
        "[app]\nadmin_api_key = cfg-admin\n"
        f"api_keys = {api_keys_json}\n"
        "[embedding]\napi_key = cfg-emb\nark_api_key = cfg-ark\n"
        + _ontology_block("api_token = cfg-token\n"),
    )
    config = Config(path)
    assert config.ADMIN_API_KEY == "cfg-admin"
    assert len(config.API_KEYS) == 1 and config.API_KEYS[0].name == "k1"
    assert config.EMBEDDING_API_KEY == "cfg-emb"
    assert OntologyConfig(path).API_TOKEN == "cfg-token"

    monkeypatch.setenv("RAG_ADMIN_API_KEY", "env-admin")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "env-emb")
    monkeypatch.setenv("RAG_API_KEYS", json.dumps([{"name": "k2", "key_sha256": "b" * 64}]))
    monkeypatch.setenv("RAG_METADATA_API_TOKEN", "env-token")
    config = Config(path)
    assert config.ADMIN_API_KEY == "env-admin"
    assert config.API_KEYS[0].name == "k2"
    assert config.EMBEDDING_API_KEY == "env-emb"
    assert OntologyConfig(path).API_TOKEN == "env-token"


def test_embedding_key_falls_back_to_ark_key(tmp_path, monkeypatch) -> None:
    """embedding api_key 为空时回退 [embedding] ark_api_key / 环境变量 RAG_ARK_API_KEY。"""
    for name in SECRET_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    path = _write(tmp_path, "[embedding]\napi_key =\nark_api_key = cfg-ark\n")
    assert Config(path).EMBEDDING_API_KEY == "cfg-ark"
    monkeypatch.setenv("RAG_ARK_API_KEY", "env-ark")
    assert Config(path).EMBEDDING_API_KEY == "env-ark"


# ===========三、配置文件路径解析==========
def test_config_file_env_and_explicit_argument(tmp_path, monkeypatch) -> None:
    """Config/OntologyConfig 按 RAG_CONFIG_FILE 解析路径；显式入参优先。"""
    env_path = _write(tmp_path, _ontology_block())
    monkeypatch.setenv("RAG_CONFIG_FILE", env_path)
    assert Config().CONFIG_FILE == env_path
    assert OntologyConfig().CONFIG_FILE == env_path
    explicit = tmp_path / "explicit.ini"
    explicit.write_text(_ontology_block(), encoding="utf-8")
    assert Config(str(explicit)).CONFIG_FILE == str(explicit)
    assert OntologyConfig(str(explicit)).CONFIG_FILE == str(explicit)


def test_append_project_id_uses_env_config_file(tmp_path, monkeypatch) -> None:
    """append_project_id_to_config 未传路径时按 RAG_CONFIG_FILE 写回。"""
    path = _write(tmp_path, _ontology_block())
    monkeypatch.setenv("RAG_CONFIG_FILE", path)
    assert append_project_id_to_config("test-p2") == ("test-p1", "test-p2")
    assert "project_ids = test-p1,test-p2" in (tmp_path / "config.ini").read_text(
        encoding="utf-8"
    )


# ===========四、模块配置取值接线==========
def test_module_constants_sourced_from_config() -> None:
    """原本硬编码的运行期常量从配置取值（测试配置 max_top_k=20、limit=50/200 等）。"""
    from api import health, ontology, v1_auth, v1_models
    from retrieval import ontology as retrieval_ontology
    from retrieval import service, trace

    config = Config()
    assert service.MAX_TOP_K == config.MAX_TOP_K == v1_models.MAX_TOP_K
    assert retrieval_ontology.LOG_QUERY_PREVIEW_CHARS == config.QUERY_PREVIEW_CHARS
    assert trace.TRACE_QUERY_MAX_CHARS == config.TRACE_QUERY_MAX_CHARS
    assert health.READINESS_TIMEOUT_SECONDS == config.READINESS_TIMEOUT_SECONDS
    assert ontology.MAX_LIST_LIMIT == config.ELEMENTS_LIST_MAX_LIMIT
    assert ontology.DEFAULT_LIST_LIMIT == config.ELEMENTS_LIST_DEFAULT_LIMIT
    assert v1_auth._limiter.window == config.RATE_LIMIT_WINDOW_SECONDS
    assert v1_auth._limiter._max_keys == config.RATE_LIMIT_MAX_KEYS
