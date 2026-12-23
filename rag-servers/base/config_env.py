"""读取 INI 配置并叠加环境变量覆盖（支持容器纯环境变量运行）。

主要 Input：INI 配置文件路径（可能不存在）与进程环境变量。
主要 Output：已读取文件并写入非空环境变量覆盖项的 ``ConfigParser`` 实例；
同名 ``RAG_<SECTION>_<KEY>`` 环境变量优先于配置文件，便于容器/Chart 注入
全套运行期配置。

除 ``RAG_<SECTION>_<KEY>`` 外，``[app] host / admin_port`` 兼容容器约定的
``APP_HOST`` / ``APP_PORT`` 环境变量（``RAG_APP_HOST`` / ``RAG_APP_ADMIN_PORT``
优先）。既有专用覆盖变量（``RAG_LOG_DIR``、``RAG_ADMIN_API_KEY``、
``RAG_API_KEYS``、``RAG_EMBEDDING_API_KEY``、``RAG_ARK_API_KEY``、
``RAG_METADATA_API_TOKEN``）仍在 ``Config`` / ``OntologyConfig`` 中优先读取。
环境变量为空串或纯空白时视为未设置，不覆盖配置文件值。
"""

import configparser
import os


# ===========一、环境变量覆盖白名单==========
# SECTION_KEYS：允许被环境变量覆盖的配置段与键（与 config.example.ini 同步维护）。
SECTION_KEYS: dict[str, tuple[str, ...]] = {
    "logger": (
        "log_dir",
        "console_level",
        "file_level",
        "retention_days",
        "query_preview_chars",
        "trace_query_max_chars",
        "max_file_bytes",
        "backup_count",
        "flush_interval_seconds",
        "trace_buffer_size",
    ),
    "milvus": ("host", "port"),
    "embedding": (
        "model",
        "base_url",
        "dimensions",
        "timeout_seconds",
        "max_workers",
        "query_cache_size",
        "max_retries",
        "retry_backoff_seconds",
        "api_key",
        "ark_api_key",
    ),
    "retrieval": (
        "fusion_strategy",
        "dense_weight",
        "sparse_weight",
        "rrf_k",
        "max_top_k",
        "max_query_chars",
        "max_knowledge_ids",
        "max_concurrent_projects",
        "max_concurrent_search_tasks",
        "trace_file",
        "trace_path_details",
        "bm25_enabled",
        "bm25_weight",
    ),
    "app": (
        "host",
        "admin_port",
        "admin_api_key",
        "api_keys",
        "search_rate_limit_per_minute",
        "rate_limit_window_seconds",
        "rate_limit_max_keys",
        "readiness_timeout_seconds",
        "elements_list_default_limit",
        "elements_list_max_limit",
        "docs_enabled",
        "gzip_min_size",
        "max_request_body_bytes",
        "catalog_cache_ttl_seconds",
        "token_check_interval_seconds",
    ),
    "ontology": (
        "platform_base_url",
        "project_ids",
        "project_id",
        "api_token",
        "database_name",
        "indexed_element_types",
        "collection_prefix",
        "ledger_collection_name",
        "metric_type",
        "retrieval_k",
        "recall_ratio",
        "encode_batch_size",
        "timeout_seconds",
        "validation_error_preview_count",
        "ledger_query_batch_size",
        "platform_max_retries",
        "platform_retry_backoff_seconds",
        "token_expiry_warn_seconds",
        "delete_batch_size",
    ),
}
# ENV_ALIASES：(段, 键) 对应的兼容环境变量名（主名称 RAG_<段>_<键> 优先）。
ENV_ALIASES: dict[tuple[str, str], tuple[str, ...]] = {
    ("app", "host"): ("APP_HOST",),
    ("app", "admin_port"): ("APP_PORT",),
}


# ===========二、覆盖与配置解析==========
def env_name_for(section: str, key: str) -> str:
    """返回配置项对应的标准环境变量名（``RAG_<SECTION>_<KEY>``）。

    Args:
        section: INI 段名（不区分大小写）。
        key: INI 键名。
    Returns:
        全大写环境变量名。
    """
    return f"RAG_{section.upper()}_{key.upper()}"


def _resolve_env_value(section: str, key: str) -> str | None:
    """按主名称与兼容别名依次读取非空环境变量值。

    Args:
        section: INI 段名。
        key: INI 键名。
    Returns:
        第一个非空环境变量值（去首尾空白）；均未设置时为 None。
    """
    # candidates：标准环境变量名在前，兼容别名在后。
    candidates = (env_name_for(section, key),) + ENV_ALIASES.get((section, key), ())
    for name in candidates:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return None


def apply_env_overrides(parser: configparser.ConfigParser) -> None:
    """把非空环境变量覆盖值写入配置解析器（缺段时自动创建）。

    Args:
        parser: 已读取配置文件的 ``ConfigParser`` 实例（原地修改）。
    Returns:
        None。
    """
    for section, keys in SECTION_KEYS.items():
        for key in keys:
            value = _resolve_env_value(section, key)
            if value is None:
                continue
            if not parser.has_section(section):
                parser.add_section(section)
            parser.set(section, key, value)


def load_config_parser(path: str) -> configparser.ConfigParser:
    """读取 INI 文件并叠加环境变量覆盖，返回配置解析器。

    Args:
        path: INI 配置文件路径；文件不存在时按空配置继续（仅使用环境变量与默认值）。
    Returns:
        关闭插值并已叠加环境变量覆盖的 ``ConfigParser`` 实例。
    """
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(path, encoding="utf-8")
    apply_env_overrides(parser)
    return parser


def sync_project_ids_env(appended_ids: tuple[str, ...]) -> None:
    """项目列表由环境变量提供时，把追加后的 ID 同步写回进程环境。

    容器/Chart 通过 ``RAG_ONTOLOGY_PROJECT_IDS`` 注入项目列表时，注册新项目
    写回 config.ini 后重载仍会应用环境变量覆盖；同步更新环境变量保证本次
    进程内新增项目立即生效（Pod 重启后以部署配置为准）。

    Args:
        appended_ids: 追加后的完整项目 ID 元组。
    Returns:
        None。
    """
    for key in ("project_ids", "project_id"):
        name = env_name_for("ontology", key)
        if os.getenv(name, "").strip():
            os.environ[name] = ",".join(appended_ids)
