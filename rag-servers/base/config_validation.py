"""校验服务运行期配置的枚举与数值调参项（fail-fast）。

主要 Input：已解析字段的 ``Config`` 实例。
主要 Output：通过校验时返回 None；任一字段非法时抛出一次性汇总全部违规项的
``ValueError``（由 ``Config`` 初始化统一调用）。
"""

from base.config_constants import (
    VALID_BOOLEAN_TEXTS,
    VALID_FUSION_STRATEGIES,
    VALID_LOG_LEVELS,
)


# ===========一、配置校验==========
def validate_config(config) -> None:
    """校验枚举型与数值型调参项，非法即抛错。

    Args:
        config: 已解析出大写属性的 ``Config`` 实例。
    Returns:
        None。
    Raises:
        ValueError: 任一调参项取值非法时抛出，消息含字段名与合法范围。
    """
    # violations：全部不合法项，一次性报出便于批量修正。
    violations: list[str] = []
    if config.CONSOLE_LEVEL not in VALID_LOG_LEVELS:
        violations.append(
            f"[logger] console_level={config.CONSOLE_LEVEL!r} 非法，"
            f"可选：{VALID_LOG_LEVELS}"
        )
    if config.FILE_LEVEL not in VALID_LOG_LEVELS:
        violations.append(
            f"[logger] file_level={config.FILE_LEVEL!r} 非法，"
            f"可选：{VALID_LOG_LEVELS}"
        )
    if config.RETENTION_DAYS < 0:
        violations.append(
            f"[logger] retention_days={config.RETENTION_DAYS} 不可为负"
        )
    if config.LOG_MAX_FILE_BYTES < 0:
        violations.append(
            f"[logger] max_file_bytes={config.LOG_MAX_FILE_BYTES} 不可为负"
        )
    if config.LOG_BACKUP_COUNT < 1:
        violations.append(
            f"[logger] backup_count={config.LOG_BACKUP_COUNT} 必须为正数"
        )
    if config.LOG_FLUSH_INTERVAL_SECONDS < 0:
        violations.append(
            "[logger] flush_interval_seconds="
            f"{config.LOG_FLUSH_INTERVAL_SECONDS} 不可为负"
        )
    for raw_field, raw_value, section in (
        ("trace_path_details", config._raw_trace_path_details, "retrieval"),
        ("bm25_enabled", config._raw_bm25_enabled, "retrieval"),
        ("docs_enabled", config._raw_docs_enabled, "app"),
    ):
        if raw_value not in VALID_BOOLEAN_TEXTS:
            violations.append(
                f"[{section}] {raw_field}={raw_value!r} 非法，"
                f"可选：{VALID_BOOLEAN_TEXTS}"
            )
    if config.BM25_WEIGHT < 0:
        violations.append(
            f"[retrieval] bm25_weight={config.BM25_WEIGHT} 不可为负"
        )
    if config.FUSION_STRATEGY not in VALID_FUSION_STRATEGIES:
        violations.append(
            f"[retrieval] fusion_strategy={config.FUSION_STRATEGY!r} 非法，"
            f"可选：{VALID_FUSION_STRATEGIES}"
        )
    # positive_items：必须为正数的数值项。
    positive_items = (
        ("[retrieval] rrf_k", config.RRF_K),
        ("[retrieval] max_top_k", config.MAX_TOP_K),
        ("[retrieval] max_query_chars", config.MAX_QUERY_CHARS),
        ("[retrieval] max_knowledge_ids", config.MAX_KNOWLEDGE_IDS),
        ("[retrieval] max_concurrent_projects", config.MAX_CONCURRENT_PROJECTS),
        (
            "[retrieval] max_concurrent_search_tasks",
            config.MAX_CONCURRENT_SEARCH_TASKS,
        ),
        ("[logger] query_preview_chars", config.QUERY_PREVIEW_CHARS),
        ("[logger] trace_query_max_chars", config.TRACE_QUERY_MAX_CHARS),
        ("[embedding] timeout_seconds", config.EMBEDDING_TIMEOUT_SECONDS),
        ("[embedding] max_workers", config.EMBEDDING_MAX_WORKERS),
        ("[app] rate_limit_window_seconds", config.RATE_LIMIT_WINDOW_SECONDS),
        ("[app] rate_limit_max_keys", config.RATE_LIMIT_MAX_KEYS),
        ("[app] readiness_timeout_seconds", config.READINESS_TIMEOUT_SECONDS),
        ("[app] elements_list_default_limit", config.ELEMENTS_LIST_DEFAULT_LIMIT),
        ("[app] elements_list_max_limit", config.ELEMENTS_LIST_MAX_LIMIT),
        ("[logger] trace_buffer_size", config.TRACE_BUFFER_SIZE),
        ("[app] max_request_body_bytes", config.MAX_REQUEST_BODY_BYTES),
        (
            "[app] token_check_interval_seconds",
            config.TOKEN_CHECK_INTERVAL_SECONDS,
        ),
    )
    for field, value in positive_items:
        if value <= 0:
            violations.append(f"{field}={value} 必须为正数")
    if config.ELEMENTS_LIST_DEFAULT_LIMIT > config.ELEMENTS_LIST_MAX_LIMIT:
        violations.append(
            "[app] elements_list_default_limit 不可大于 elements_list_max_limit"
        )
    if config.SEARCH_RATE_LIMIT_PER_MINUTE < 0:
        violations.append(
            "app search_rate_limit_per_minute="
            f"{config.SEARCH_RATE_LIMIT_PER_MINUTE} 不可为负"
        )
    # query_cache_size 允许 0（禁用缓存），仅拒绝负数。
    if config.EMBEDDING_QUERY_CACHE_SIZE < 0:
        violations.append(
            f"embedding query_cache_size={config.EMBEDDING_QUERY_CACHE_SIZE} 不可为负"
        )
    if config.EMBEDDING_MAX_RETRIES < 0:
        violations.append(
            f"[embedding] max_retries={config.EMBEDDING_MAX_RETRIES} 不可为负"
        )
    if config.EMBEDDING_RETRY_BACKOFF_SECONDS < 0:
        violations.append(
            "[embedding] retry_backoff_seconds="
            f"{config.EMBEDDING_RETRY_BACKOFF_SECONDS} 不可为负"
        )
    if config.GZIP_MIN_SIZE < 0:
        violations.append(
            f"[app] gzip_min_size={config.GZIP_MIN_SIZE} 不可为负"
        )
    if config.CATALOG_CACHE_TTL_SECONDS < 0:
        violations.append(
            "[app] catalog_cache_ttl_seconds="
            f"{config.CATALOG_CACHE_TTL_SECONDS} 不可为负"
        )
    if config.EMBEDDING_DIMENSIONS < 0:
        violations.append(
            f"embedding dimensions={config.EMBEDDING_DIMENSIONS} 必须为正数"
        )
    if config.DENSE_WEIGHT < 0 or config.SPARSE_WEIGHT < 0:
        violations.append("dense_weight / sparse_weight 不可为负")
    if config.DENSE_WEIGHT + config.SPARSE_WEIGHT <= 0:
        violations.append("dense_weight 与 sparse_weight 不可同时为 0")
    if violations:
        raise ValueError(
            "config.ini 配置非法，请在修正后重试（结构性配置需重启）：\n- "
            + "\n- ".join(violations)
        )
