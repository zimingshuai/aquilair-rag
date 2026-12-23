"""验证配置热加载结构性字段守卫、预校验与回调失败原子回滚。

主要 Input：临时完整配置文件、隔离的共享配置与回调/校验器状态。
主要 Output：结构性变化拒绝日志、旧配置与回调回滚保留、PROJECT_IDS 热加载断言。
"""

import logging

import pytest

import base.ontology_config as ontology_config_mod
from base import config as base_config
from base.config import (
    Config,
    OntologyConfig,
    register_reload_callback,
    register_reload_validator,
)


def _full_config_content(overrides: dict[tuple[str, str], str] | None = None) -> str:
    """构造包含全部配置段的测试配置文本；overrides 按 (段, 键) 覆盖值。"""
    sections = {
        "logger": {
            "log_dir": "logs", "console_level": "INFO", "file_level": "DEBUG",
            "retention_days": "14", "query_preview_chars": "30",
            "trace_query_max_chars": "200", "max_file_bytes": "52428800",
            "backup_count": "3", "flush_interval_seconds": "1.0",
            "trace_buffer_size": "32",
        },
        "milvus": {"host": "127.0.0.1", "port": "19530"},
        "embedding": {
            "model": "test-embedding-model",
            "base_url": "http://embedding.invalid/api/v3",
            "dimensions": "1024", "timeout_seconds": "5", "max_workers": "2",
            "query_cache_size": "8", "max_retries": "2",
            "retry_backoff_seconds": "1.0",
        },
        "retrieval": {
            "fusion_strategy": "rrf", "dense_weight": "1.0",
            "sparse_weight": "0.7", "rrf_k": "60", "max_top_k": "20",
            "max_query_chars": "2000", "max_knowledge_ids": "20",
            "max_concurrent_projects": "4", "trace_file": "",
            "trace_path_details": "true", "bm25_enabled": "true",
            "bm25_weight": "1.0",
        },
        "app": {
            "host": "127.0.0.1", "admin_port": "9601",
            "search_rate_limit_per_minute": "0",
            "rate_limit_window_seconds": "60", "rate_limit_max_keys": "2048",
            "readiness_timeout_seconds": "1.5",
            "elements_list_default_limit": "50",
            "elements_list_max_limit": "200", "docs_enabled": "true",
            "gzip_min_size": "1024", "catalog_cache_ttl_seconds": "5",
            "token_check_interval_seconds": "300",
            "max_request_body_bytes": "1048576",
        },
        "ontology": {
            "platform_base_url": "http://platform.test/metadata",
            "project_ids": "proj-a", "database_name": "test_db",
            "indexed_element_types": "rule,action,function",
            "collection_prefix": "elements_bm25",
            "ledger_collection_name": "ledger", "metric_type": "IP",
            "retrieval_k": "5", "recall_ratio": "3",
            "encode_batch_size": "64", "timeout_seconds": "5",
            "validation_error_preview_count": "5",
            "ledger_query_batch_size": "1000", "platform_max_retries": "2",
            "platform_retry_backoff_seconds": "1.0",
            "token_expiry_warn_seconds": "7200", "delete_batch_size": "500",
            "api_token": "test-token",
        },
    }
    for (section, key), value in (overrides or {}).items():
        sections[section][key] = value
    lines: list[str] = []
    for section, values in sections.items():
        lines.append(f"[{section}]")
        lines.extend(f"{key} = {value}" for key, value in values.items())
    return "\n".join(lines) + "\n"


def _prime_shared(tmp_path, monkeypatch):
    """写入完整配置并隔离共享配置/回调/校验器/失败指纹状态。"""
    path = tmp_path / "config.ini"
    path.write_text(_full_config_content(), encoding="utf-8")
    shared = Config(str(path))
    ont = OntologyConfig(str(path))
    monkeypatch.setattr(base_config, "_SHARED_CONFIG", shared)
    monkeypatch.setattr(ontology_config_mod, "_SHARED_ONTOLOGY_CONFIG", ont)
    monkeypatch.setattr(base_config, "_RELOAD_CALLBACKS", [])
    monkeypatch.setattr(base_config, "_RELOAD_VALIDATORS", [])
    monkeypatch.setattr(base_config, "_RELOAD_ROLLBACKS", {})
    monkeypatch.setattr(base_config, "_RELOAD_COMMITS", {})
    monkeypatch.setattr(base_config, "_FAILED_RELOAD_SIGNATURE", None)
    return path, shared, ont


@pytest.mark.parametrize(
    ("field", "section", "key", "value"),
    [
        ("MILVUS_HOST", "milvus", "host", "10.0.0.9"),
        ("MILVUS_PORT", "milvus", "port", "19531"),
        ("EMBEDDING_DIMENSIONS", "embedding", "dimensions", "512"),
        ("APP_HOST", "app", "host", "127.0.0.2"),
        ("ADMIN_PORT", "app", "admin_port", "9602"),
        ("DOCS_ENABLED", "app", "docs_enabled", "false"),
        ("GZIP_MIN_SIZE", "app", "gzip_min_size", "2048"),
        ("BM25_ENABLED", "retrieval", "bm25_enabled", "false"),
    ],
)
def test_structural_config_change_rejected_and_logged_once(
    tmp_path, monkeypatch, caplog, field, section, key, value
) -> None:
    """Config 结构性字段变化被拒绝，旧值保留且同一指纹只记一次定界日志。"""
    path, shared, _ = _prime_shared(tmp_path, monkeypatch)
    old_value = getattr(shared, field)
    path.write_text(
        _full_config_content({(section, key): value}), encoding="utf-8"
    )
    caplog.set_level(logging.ERROR, logger="rag-servers")
    assert base_config.reload_shared_config_if_changed() is False
    assert base_config.reload_shared_config_if_changed() is False
    assert getattr(shared, field) == old_value
    assert shared.MAX_TOP_K == 20
    messages = [record.getMessage() for record in caplog.records]
    structural = [
        message for message in messages
        if "配置热加载被拒绝" in message and "结构性字段" in message
    ]
    assert len(structural) == 1
    assert field in structural[0]


@pytest.mark.parametrize(
    ("field", "key", "value"),
    [
        ("DATABASE_NAME", "database_name", "other_db"),
        ("COLLECTION_PREFIX", "collection_prefix", "other_prefix"),
        ("LEDGER_COLLECTION_NAME", "ledger_collection_name", "other_ledger"),
        ("METRIC_TYPE", "metric_type", "L2"),
        ("INDEXED_ELEMENT_TYPES", "indexed_element_types", "rule"),
        ("TIMEOUT_SECONDS", "timeout_seconds", "9"),
        ("DELETE_BATCH_SIZE", "delete_batch_size", "100"),
    ],
)
def test_structural_ontology_change_rejected(
    tmp_path, monkeypatch, caplog, field, key, value
) -> None:
    """OntologyConfig 结构性字段变化被拒绝，旧值保留并点名字段。"""
    path, _, ont = _prime_shared(tmp_path, monkeypatch)
    old_value = getattr(ont, field)
    path.write_text(
        _full_config_content({("ontology", key): value}), encoding="utf-8"
    )
    caplog.set_level(logging.ERROR, logger="rag-servers")
    assert base_config.reload_shared_config_if_changed() is False
    assert getattr(ont, field) == old_value
    assert field in caplog.text


def test_reload_allows_project_ids_and_runtime_config_changes(
    tmp_path, monkeypatch
) -> None:
    """PROJECT_IDS、平台地址、令牌与运行期参数仍可热加载生效。"""
    path, shared, ont = _prime_shared(tmp_path, monkeypatch)
    path.write_text(
        _full_config_content(
            {
                ("ontology", "project_ids"): "proj-a,proj-b",
                ("ontology", "platform_base_url"): "http://platform2.test/metadata",
                ("ontology", "api_token"): "new-token",
                ("retrieval", "max_top_k"): "7",
            }
        ),
        encoding="utf-8",
    )
    assert base_config.reload_shared_config_if_changed() is True
    assert ont.PROJECT_IDS == ("proj-a", "proj-b")
    assert ont.PROJECT_ID == "proj-a"
    assert ont.PLATFORM_BASE_URL == "http://platform2.test/metadata"
    assert ont.API_TOKEN == "new-token"
    assert shared.MAX_TOP_K == 7


def test_reload_validator_failure_preserves_config_and_skips_callbacks(
    tmp_path, monkeypatch, caplog
) -> None:
    """validator 失败时共享配置不变、回调未执行，且同一指纹只告警一次。"""
    path, shared, ont = _prime_shared(tmp_path, monkeypatch)
    called: list[int] = []
    register_reload_callback(lambda conf: called.append(conf.MAX_TOP_K))

    def reject(fresh, fresh_ont) -> None:
        raise ValueError("validator says no")

    register_reload_validator(reject)
    path.write_text(
        _full_config_content({("retrieval", "max_top_k"): "7"}), encoding="utf-8"
    )
    caplog.set_level(logging.ERROR, logger="rag-servers")
    assert base_config.reload_shared_config_if_changed() is False
    assert base_config.reload_shared_config_if_changed() is False
    assert shared.MAX_TOP_K == 20
    assert ont.PROJECT_IDS == ("proj-a",)
    assert called == []
    failed = [
        record.getMessage() for record in caplog.records
        if "配置热加载失败，保留旧配置" in record.getMessage()
    ]
    assert len(failed) == 1


def test_reload_callback_failure_rolls_back_config_and_reinvokes_callbacks(
    tmp_path, monkeypatch, caplog
) -> None:
    """回调失败时恢复旧配置，并逆序显式回滚/以旧配置重调无 rollback 回调。"""
    path, shared, ont = _prime_shared(tmp_path, monkeypatch)
    seen: list[int] = []

    def apply(conf) -> None:
        seen.append(conf.MAX_TOP_K)

    def boom(conf) -> None:
        if conf.MAX_TOP_K == 7:
            raise RuntimeError("callback boom")

    register_reload_callback(apply)
    register_reload_callback(boom)
    path.write_text(
        _full_config_content({("retrieval", "max_top_k"): "7"}), encoding="utf-8"
    )
    caplog.set_level(logging.ERROR, logger="rag-servers")
    assert base_config.reload_shared_config_if_changed() is False
    assert shared.MAX_TOP_K == 20
    assert ont.PROJECT_IDS == ("proj-a",)
    assert seen == [7, 20]
    assert base_config.reload_shared_config_if_changed() is False
    failed = [
        record.getMessage() for record in caplog.records
        if "配置热加载失败，保留旧配置" in record.getMessage()
    ]
    assert len(failed) == 1


def test_reload_callback_rollback_hook_runs_on_failure(tmp_path, monkeypatch) -> None:
    """注册了 rollback 的回调在后续回调失败时按逆序收到旧配置并回滚。"""
    path, shared, _ = _prime_shared(tmp_path, monkeypatch)
    events: list[tuple[str, int]] = []

    def apply(conf) -> None:
        events.append(("apply", conf.MAX_TOP_K))

    def undo(conf, ont) -> None:
        events.append(("rollback", conf.MAX_TOP_K))

    def boom(conf) -> None:
        raise RuntimeError("boom")

    register_reload_callback(apply, rollback=undo)
    register_reload_callback(boom)
    path.write_text(
        _full_config_content({("retrieval", "max_top_k"): "7"}), encoding="utf-8"
    )
    assert base_config.reload_shared_config_if_changed() is False
    assert shared.MAX_TOP_K == 20
    assert events == [("apply", 7), ("rollback", 20)]


def test_reload_rejects_invalid_embedding_config_before_commit(
    tmp_path, monkeypatch, caplog
) -> None:
    """向量模型清空时预校验失败，旧配置保留。"""
    path, shared, _ = _prime_shared(tmp_path, monkeypatch)
    path.write_text(
        _full_config_content({("embedding", "model"): ""}), encoding="utf-8"
    )
    caplog.set_level(logging.ERROR, logger="rag-servers")
    assert base_config.reload_shared_config_if_changed() is False
    assert shared.EMBEDDING_MODEL == "test-embedding-model"
    assert "配置热加载失败，保留旧配置" in caplog.text


def test_reload_rejects_unusable_log_dir_before_commit(
    tmp_path, monkeypatch, caplog
) -> None:
    """日志目录指向文件时预校验失败，旧日志目录与配置保留。"""
    path, shared, _ = _prime_shared(tmp_path, monkeypatch)
    bad_dir = tmp_path / "not-a-dir"
    bad_dir.write_text("x", encoding="utf-8")
    old_log_dir = shared.LOG_DIR
    monkeypatch.setenv("RAG_LOG_DIR", str(bad_dir))
    path.write_text(
        _full_config_content({("retrieval", "max_top_k"): "7"}), encoding="utf-8"
    )
    caplog.set_level(logging.ERROR, logger="rag-servers")
    assert base_config.reload_shared_config_if_changed() is False
    assert shared.LOG_DIR == old_log_dir
    assert shared.MAX_TOP_K == 20
    assert "配置热加载失败，保留旧配置" in caplog.text

