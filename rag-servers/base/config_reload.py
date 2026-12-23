"""配置热加载事务：结构性字段守卫、预校验、回调执行、提交钩子与失败回滚。

主要 Input：旧/新 ``Config`` 与 ``OntologyConfig`` 实例、回调/校验器/回滚/
提交钩子映射与日志器。
主要 Output：校验通过并完成回调时返回 None；结构性字段变化或校验/回调失败
时一次性原子恢复旧共享配置并抛出原异常。
"""

import logging
import os
import threading
from contextlib import contextmanager


# ===========一、结构性字段清单与重载锁==========
# RELOAD_STRUCTURAL_CONFIG_FIELDS：Config 中需重启才能生效的结构性字段。
RELOAD_STRUCTURAL_CONFIG_FIELDS = (
    "MILVUS_HOST",
    "MILVUS_PORT",
    "EMBEDDING_DIMENSIONS",
    "APP_HOST",
    "ADMIN_PORT",
    "DOCS_ENABLED",
    "GZIP_MIN_SIZE",
    "BM25_ENABLED",
)
# RELOAD_STRUCTURAL_ONTOLOGY_FIELDS：OntologyConfig 中需重启的结构性字段。
RELOAD_STRUCTURAL_ONTOLOGY_FIELDS = (
    "DATABASE_NAME",
    "COLLECTION_PREFIX",
    "LEDGER_COLLECTION_NAME",
    "METRIC_TYPE",
    "INDEXED_ELEMENT_TYPES",
    "TIMEOUT_SECONDS",
    "DELETE_BATCH_SIZE",
)
_MISSING = object()
# _config_logger：配置热加载事务专用日志器（与项目统一日志器同名）。
_config_logger = logging.getLogger("rag-servers")
# _RELOAD_LOCK：配置重载互斥锁（可重入；共享热加载与项目注册共用同一把锁）。
_RELOAD_LOCK = threading.RLock()


@contextmanager
def config_reload_lock():
    """获取配置重载互斥锁上下文（可重入，供共享热加载与项目注册串行化）。

    Yields:
        None。
    """
    with _RELOAD_LOCK:
        yield


# ===========二、结构性字段与预校验==========
def ensure_structural_unchanged(current, fresh, fields, logger, path) -> None:
    """校验结构性字段未变化，变化时记中文定界日志并拒绝热加载。

    Args:
        current: 当前共享配置实例。
        fresh: 重新构造的配置实例。
        fields: 结构性字段名序列。
        logger: 记录拒绝日志的日志器。
        path: 配置文件路径（日志定位）。
    Returns:
        None。
    Raises:
        ValueError: 任一结构性字段变化时抛出，消息列出全部变化字段。
    """
    changes = []
    for field in fields:
        old_value = getattr(current, field, _MISSING)
        new_value = getattr(fresh, field, _MISSING)
        if old_value != new_value:
            changes.append(f"{field}: {old_value!r} -> {new_value!r}")
    if not changes:
        return
    logger.error(
        "====配置热加载被拒绝：结构性字段变化需重启====: 字段 %s，配置文件 %s",
        ", ".join(changes),
        path,
    )
    raise ValueError(
        "配置热加载被拒绝：结构性字段变化需重启：" + ", ".join(changes)
    )


def validate_embedding_runtime_config(current, fresh) -> None:
    """热加载前校验向量配置（模型/地址/维度，与向量客户端构造口径一致）。

    Args:
        current: 当前共享配置实例（用于判断向量是否已启用）。
        fresh: 重新构造的配置实例。
    Returns:
        None。
    Raises:
        ValueError: 向量配置非法时抛出。
    """
    configured = any(
        (
            current.EMBEDDING_MODEL,
            current.EMBEDDING_BASE_URL,
            current.EMBEDDING_DIMENSIONS,
            fresh.EMBEDDING_MODEL,
            fresh.EMBEDDING_BASE_URL,
            fresh.EMBEDDING_DIMENSIONS,
        )
    )
    if not configured:
        return
    violations = []
    if not fresh.EMBEDDING_MODEL:
        violations.append("[embedding] model 未配置")
    if not fresh.EMBEDDING_BASE_URL:
        violations.append("[embedding] base_url 未配置")
    if fresh.EMBEDDING_MODEL and fresh.EMBEDDING_BASE_URL:
        from vector_store.collection import DENSE_DIM

        if fresh.EMBEDDING_DIMENSIONS != DENSE_DIM:
            violations.append(
                f"[embedding] dimensions={fresh.EMBEDDING_DIMENSIONS} "
                f"必须与集合稠密维度 {DENSE_DIM} 一致"
            )
    if violations:
        raise ValueError(
            "配置热加载预校验失败（embedding）：\n- " + "\n- ".join(violations)
        )


def validate_logger_runtime_config(fresh) -> None:
    """热加载前预检日志目录可创建/可访问，避免处理器重配置半更新。

    Args:
        fresh: 重新构造的配置实例。
    Returns:
        None。
    Raises:
        ValueError: 日志目录为空或无法创建/访问时抛出。
    """
    log_dir = getattr(fresh, "LOG_DIR", "")
    if not log_dir:
        raise ValueError("配置热加载预校验失败：[logger] log_dir 不可为空")
    try:
        os.makedirs(log_dir, exist_ok=True)
    except OSError as exc:
        raise ValueError(
            f"配置热加载预校验失败：[logger] log_dir={log_dir!r} 不可用：{exc}"
        ) from exc


# ===========三、原子替换与本体配置重载==========
def reload_ontology_config_atomic(current, logger=None) -> None:
    """原子重新读取本体配置对象（一次性替换 ``__dict__`` 引用，无缺失窗口）。

    Args:
        current: 当前共享 ``OntologyConfig`` 实例。
        logger: 可选日志器；None 时使用配置事务专用日志器。
    Returns:
        None。
    Raises:
        ValueError: 新配置校验失败或结构性字段变化时抛出（旧值保持不变）。
    """
    fresh = type(current)(current.CONFIG_FILE)
    ensure_structural_unchanged(
        current,
        fresh,
        RELOAD_STRUCTURAL_ONTOLOGY_FIELDS,
        logger or _config_logger,
        current.CONFIG_FILE,
    )
    current.__dict__ = dict(fresh.__dict__)


def _restore_shared_dicts(old_config, old_ontology, old_conf_dict, old_ont_dict):
    """一次性换回旧共享配置字典引用（调用方已持有重载锁，供异常路径复用）。"""
    old_config.__dict__ = old_conf_dict
    if old_ont_dict is not None:
        old_ontology.__dict__ = old_ont_dict


def _rollback_callbacks(
    callbacks, rollbacks, old_config, old_ontology, logger
) -> None:
    """逆序执行已进入回调的回滚：显式 rollback 优先，否则用旧配置重调自身。"""
    for callback in reversed(callbacks):
        rollback = rollbacks.get(id(callback))
        try:
            if rollback is not None:
                rollback(old_config, old_ontology)
            else:
                callback(old_config)
        except Exception:
            logger.exception(
                "====配置热加载回调回滚失败==: 回调 %s", callback
            )


def _run_commit_hooks(entered, commits, logger) -> None:
    """执行成功提交后的 commit hook；失败只记错误日志，不回滚已提交配置。"""
    for callback in entered:
        commit = commits.get(id(callback))
        if commit is None:
            continue
        try:
            commit()
        except Exception:
            logger.exception("====配置热加载提交钩子失败==: 回调 %s", callback)


# ===========四、热加载事务编排==========
def run_reload_transaction(
    old_config,
    fresh_config,
    old_ontology,
    fresh_ontology,
    callbacks,
    validators,
    rollbacks,
    logger,
    commits=None,
) -> None:
    """执行原子热加载事务：预校验 → 原子提交 → 回调 → 失败回滚/成功提交钩子。

    共享配置提交与回滚均通过一次性替换 ``__dict__`` 引用完成，不制造
    属性缺失窗口；失败回滚不恢复无关 live 对象，仅恢复共享配置并调用
    回调自己的显式 rollback 或回退重调。

    Args:
        old_config: 当前共享 ``Config`` 实例（原地更新）。
        fresh_config: 新构造的 ``Config`` 实例。
        old_ontology: 当前共享 ``OntologyConfig`` 实例（原地更新）。
        fresh_ontology: 新构造的 ``OntologyConfig``；非同一配置文件时为 None。
        callbacks: 本次执行的回调函数列表。
        validators: 提交前执行的预校验函数列表。
        rollbacks: 回调 id 到可选回滚函数的映射。
        logger: 记录热加载日志的日志器。
        commits: 回调 id 到可选提交钩子的映射；None 表示无提交钩子。
    Returns:
        None。
    Raises:
        ValueError: 结构性字段变化或预校验失败时抛出。
        Exception: 回调失败时回滚后原样抛出。
    """
    ensure_structural_unchanged(
        old_config,
        fresh_config,
        RELOAD_STRUCTURAL_CONFIG_FIELDS,
        logger,
        old_config.CONFIG_FILE,
    )
    if fresh_ontology is not None:
        ensure_structural_unchanged(
            old_ontology,
            fresh_ontology,
            RELOAD_STRUCTURAL_ONTOLOGY_FIELDS,
            logger,
            old_config.CONFIG_FILE,
        )
    validate_embedding_runtime_config(old_config, fresh_config)
    validate_logger_runtime_config(fresh_config)
    for validator in list(validators):
        validator(fresh_config, fresh_ontology)
    old_conf_dict = old_config.__dict__
    old_ont_dict = old_ontology.__dict__ if fresh_ontology is not None else None
    old_config.__dict__ = dict(fresh_config.__dict__)
    if fresh_ontology is not None:
        old_ontology.__dict__ = dict(fresh_ontology.__dict__)
    entered = []
    try:
        for callback in callbacks:
            entered.append(callback)
            callback(old_config)
    except Exception:
        _restore_shared_dicts(old_config, old_ontology, old_conf_dict, old_ont_dict)
        _rollback_callbacks(entered, rollbacks, old_config, old_ontology, logger)
        logger.exception(
            "====配置热加载回调失败，已回滚旧配置==: 配置文件 %s",
            old_config.CONFIG_FILE,
        )
        raise
    _run_commit_hooks(entered, commits or {}, logger)
    logger.info("====配置热加载完成==: 配置文件 %s", old_config.CONFIG_FILE)
