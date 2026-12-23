"""向量客户端配置热加载辅助：刷新配置驱动字段并重建缓存/信号量/传输客户端。

主要 Input：``EmbeddingClient`` 实例、刷新后的共享配置实例与旧状态快照。
主要 Output：原地更新客户端运行期配置；旧资源进待清理列表仅在提交后释放，
回滚恢复仍可用的旧对象；配置非法时抛 ``ValueError`` 并保留旧值。
"""

import threading
from concurrent.futures import ThreadPoolExecutor

from vector_store.collection import DENSE_DIM


# ===========一、配置字段映射==========
# EMBEDDING_CONFIG_FIELDS：客户端属性名 → 共享配置属性名映射。
EMBEDDING_CONFIG_FIELDS = {
    "model": "EMBEDDING_MODEL",
    "base_url": "EMBEDDING_BASE_URL",
    "api_key": "EMBEDDING_API_KEY",
    "dimensions": "EMBEDDING_DIMENSIONS",
    "timeout": "EMBEDDING_TIMEOUT_SECONDS",
    "max_workers": "EMBEDDING_MAX_WORKERS",
    "query_cache_size": "EMBEDDING_QUERY_CACHE_SIZE",
    "max_retries": "EMBEDDING_MAX_RETRIES",
    "retry_backoff_seconds": "EMBEDDING_RETRY_BACKOFF_SECONDS",
}
# NETWORK_FIELDS：变化时需要关闭旧传输客户端并重建连接的重字段。
NETWORK_FIELDS = (
    "model",
    "base_url",
    "api_key",
    "dimensions",
    "timeout",
    "max_retries",
    "retry_backoff_seconds",
)


# ===========二、配置校验==========
def _validate_values(values: dict) -> dict:
    """校验向量配置字段并返回归一化后的数值字段字典。

    Args:
        values: 含 model/base_url/api_key/dimensions/timeout/max_workers/
            query_cache_size/max_retries/retry_backoff_seconds 的字段字典。
    Returns:
        数值字段已归一化为 int/float 的字段字典副本。
    Raises:
        ValueError: 任一字段非法时抛出。
    """
    if not values["model"]:
        raise ValueError("config.ini [embedding] model 未配置")
    if not values["base_url"]:
        raise ValueError("config.ini [embedding] base_url 未配置")
    if values["dimensions"] != DENSE_DIM:
        raise ValueError(
            f"config.ini [embedding] dimensions={values['dimensions']} 必须与 "
            f"Milvus 集合稠密字段维度 DENSE_DIM={DENSE_DIM} 一致；改维度需同步"
            "修改集合结构并重建集合"
        )
    try:
        max_workers = int(values["max_workers"])
        timeout = int(values["timeout"])
        query_cache_size = int(values["query_cache_size"])
        max_retries = int(values["max_retries"])
        retry_backoff_seconds = float(values["retry_backoff_seconds"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"向量配置数值字段非法：{exc}") from exc
    if max_workers <= 0:
        raise ValueError(f"max_workers={max_workers} 必须为正数")
    if timeout <= 0:
        raise ValueError(f"timeout={timeout} 必须为正数")
    if query_cache_size < 0:
        raise ValueError(f"query_cache_size={query_cache_size} 不可为负")
    if max_retries < 0:
        raise ValueError(f"max_retries={max_retries} 不可为负")
    if retry_backoff_seconds < 0:
        raise ValueError(f"retry_backoff_seconds={retry_backoff_seconds} 不可为负")
    normalized = dict(values)
    normalized.update(
        max_workers=max_workers,
        timeout=timeout,
        query_cache_size=query_cache_size,
        max_retries=max_retries,
        retry_backoff_seconds=retry_backoff_seconds,
    )
    return normalized


def validate_embedding_conf(conf) -> None:
    """热加载提交前校验共享配置中的向量参数。

    未配置任何向量字段（模型/地址/维度全空）时跳过，兼容仅含其他段的配置。

    Args:
        conf: 待校验的 ``Config`` 实例（或含同名属性的配置对象）。
    Returns:
        None。
    Raises:
        ValueError: 向量参数非法时抛出。
    """
    values = {
        field: getattr(conf, config_attr)
        for field, config_attr in EMBEDDING_CONFIG_FIELDS.items()
    }
    if not any((values["model"], values["base_url"], values["dimensions"])):
        return
    _validate_values(values)


def _current_values(client) -> dict:
    """提取客户端当前的向量配置字段值。

    Args:
        client: 当前客户端实例。
    Returns:
        当前配置字段字典。
    """
    return {
        "model": client.model,
        "base_url": client.base_url,
        "api_key": client._api_key,
        "dimensions": client.dimensions,
        "timeout": client.timeout,
        "max_workers": client.max_workers,
        "query_cache_size": client.query_cache_size,
        "max_retries": client.max_retries,
        "retry_backoff_seconds": client.retry_backoff_seconds,
    }


def _validate_updated(client, updated: dict) -> dict:
    """合并当前值与待更新值并校验，返回归一化后的完整字段字典。

    Args:
        client: 当前客户端实例。
        updated: 本次待应用的配置驱动字段字典。
    Returns:
        校验并归一化后的完整字段字典。
    Raises:
        ValueError: 任一字段非法时抛出。
    """
    values = _current_values(client)
    values.update(updated)
    return _validate_values(values)


# ===========三、状态快照、回滚与资源释放==========
def _resource_closed(resource) -> bool:
    """判断资源对象是否已经关闭（executor/传输客户端常见关闭标记）。"""
    if resource is None:
        return False
    return bool(
        getattr(resource, "closed", False)
        or getattr(resource, "_closed", False)
        or getattr(resource, "_shutdown", False)
    )


def release_embedding_pending(pending: list[tuple[str, object]]) -> None:
    """释放待清理的旧资源（仅配置提交后调用），失败汇总抛 ``RuntimeError``。

    Args:
        pending: ``(资源类型, 资源对象)`` 列表，类型为 transport 或 executor。
    Returns:
        None。
    Raises:
        RuntimeError: 任一旧资源关闭失败时抛出（全部尝试后汇总）。
    """
    errors = []
    for kind, resource in pending:
        try:
            if kind == "executor":
                resource.shutdown(wait=False)
            else:
                close = getattr(resource, "close", None)
                if callable(close):
                    close()
        except Exception as exc:
            errors.append(f"{kind}: {exc}")
    if errors:
        raise RuntimeError("向量客户端旧资源释放失败：" + "; ".join(errors))


def close_embedding_client_with_pending(client, snapshot: dict | None) -> None:
    """关闭客户端并释放未提交快照中的 pending 旧资源（lifespan 退出调用）。

    Args:
        client: ``EmbeddingClient`` 实例。
        snapshot: 未提交的旧状态快照或 None。
    Returns:
        None。
    Raises:
        RuntimeError: 客户端或待清理资源关闭失败时抛出（全部尝试后汇总）。
    """
    errors = []
    if snapshot is not None:
        try:
            release_embedding_pending(snapshot.get("pending_cleanup") or [])
        except Exception as exc:
            errors.append(f"pending: {exc}")
    try:
        close_embedding_client(client)
    except Exception as exc:
        errors.append(f"client: {exc}")
    if errors:
        raise RuntimeError("向量客户端运行时关闭失败：" + "; ".join(errors))


def snapshot_embedding_state(client) -> dict:
    """捕获客户端运行期状态快照（配置字段、缓存、信号量、执行器与客户端）。

    Args:
        client: ``EmbeddingClient`` 实例。
    Returns:
        可供 ``restore_embedding_state`` 恢复的状态字典。
    """
    snapshot = _current_values(client)
    snapshot.update(
        dense_dim=client.dense_dim,
        client=client._client,
        semaphore=client._semaphore,
        embed_cached=client._embed_cached,
        executor=client._executor,
        executor_workers=client._executor_workers,
        closed=client._closed,
    )
    return snapshot


def snapshot_embedding_request(client) -> tuple:
    """在状态锁内返回一致的编码请求运行态（传输客户端/模型/维度/信号量）。

    Args:
        client: ``EmbeddingClient`` 实例。
    Returns:
        ``(transport, model, dimensions, semaphore)`` 四元组。
    Raises:
        RuntimeError: 客户端已关闭时抛出。
        ValueError: 未注入客户端且鉴权密钥为空时抛出。
    """
    with client._state_lock:
        transport = client._get_client()
        return transport, client.model, client.dimensions, client._semaphore


def restore_embedding_state(client, snapshot: dict) -> None:
    """按快照恢复客户端运行期状态并关闭被丢弃的新资源（不关闭旧资源）。

    旧 transport/executor 在事务确认前不会被关闭，恢复时直接换回仍可用
    对象；已关闭的旧对象不恢复（置空以便按旧配置懒重建）。仅关闭本次
    应用期间新建且被丢弃的资源，最后清空 pending 快照。

    Args:
        client: ``EmbeddingClient`` 实例。
        snapshot: ``snapshot_embedding_state`` 返回的状态字典。
    Returns:
        None。
    Raises:
        RuntimeError: 被丢弃新资源的关闭失败时抛出（状态已恢复）。
    """
    with client._state_lock:
        snapshot_transport = snapshot["client"]
        old_transport = (
            None if _resource_closed(snapshot_transport) else snapshot_transport
        )
        snapshot_executor = snapshot["executor"]
        old_executor = (
            None if _resource_closed(snapshot_executor) else snapshot_executor
        )
        current_transport = client._client
        current_executor = client._executor
        with client._executor_lock:
            client._executor = old_executor
            client._executor_workers = (
                snapshot["executor_workers"] if old_executor is not None else None
            )
        client._closed = snapshot["closed"]
        client.model = snapshot["model"]
        client.base_url = snapshot["base_url"]
        client._api_key = snapshot["api_key"]
        client.dimensions = snapshot["dimensions"]
        client.dense_dim = snapshot["dense_dim"]
        client.timeout = snapshot["timeout"]
        client.max_workers = snapshot["max_workers"]
        client.query_cache_size = snapshot["query_cache_size"]
        client.max_retries = snapshot["max_retries"]
        client.retry_backoff_seconds = snapshot["retry_backoff_seconds"]
        client._client = old_transport
        client._semaphore = snapshot["semaphore"]
        client._embed_cached = snapshot["embed_cached"]
        snapshot.pop("pending_cleanup", None)
        errors = []
        if (
            current_transport is not None
            and current_transport is not old_transport
            and current_transport is not snapshot_transport
        ):
            close = getattr(current_transport, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:
                    errors.append(f"transport: {exc}")
        if (
            current_executor is not None
            and current_executor is not old_executor
            and current_executor is not snapshot_executor
        ):
            try:
                current_executor.shutdown(wait=False)
            except Exception as exc:
                errors.append(f"executor: {exc}")
        if errors:
            raise RuntimeError("向量客户端回滚释放失败：" + "; ".join(errors))


# ===========四、配置应用==========
def apply_embedding_config_state(client, conf) -> dict | None:
    """应用新配置并返回旧状态快照（不关闭旧资源；失败恢复旧状态并抛错）。

    旧 transport/executor 放入快照 ``pending_cleanup`` 待提交后释放；
    缓存/信号量/字段与资源摘除全部在客户端状态锁内完成。

    Args:
        client: ``EmbeddingClient`` 实例。
        conf: 刷新后的共享配置实例。
    Returns:
        旧状态快照字典（含 ``pending_cleanup``）；无配置驱动字段时返回 None。
    Raises:
        ValueError: 热加载后的关键参数非法时抛出（客户端保持不变）。
        Exception: 重建状态失败时抛出（客户端已恢复旧状态）。
    """
    with client._state_lock:
        if not any(client._config_driven.values()):
            return None
        updated = {
            field: getattr(conf, config_attr)
            for field, config_attr in EMBEDDING_CONFIG_FIELDS.items()
            if client._config_driven.get(field)
        }
        values = _validate_updated(client, updated)
        snapshot = snapshot_embedding_state(client)
        pending: list[tuple[str, object]] = []
        try:
            network_changed = any(
                snapshot[field] != values[field] for field in NETWORK_FIELDS
            )
            workers_changed = snapshot["max_workers"] != values["max_workers"]
            cache_changed = (
                network_changed
                or snapshot["query_cache_size"] != values["query_cache_size"]
            )
            if workers_changed:
                with client._executor_lock:
                    old_executor = client._executor
                    client._executor = None
                    client._executor_workers = None
                if old_executor is not None:
                    pending.append(("executor", old_executor))
            if network_changed and not client._injected_client:
                old_transport = client._client
                client._client = None
                if old_transport is not None:
                    pending.append(("transport", old_transport))
            client.model = values["model"]
            client.base_url = values["base_url"]
            client._api_key = values["api_key"]
            client.dimensions = values["dimensions"]
            client.dense_dim = values["dimensions"]
            client.timeout = values["timeout"]
            client.max_workers = values["max_workers"]
            client.query_cache_size = values["query_cache_size"]
            client.max_retries = values["max_retries"]
            client.retry_backoff_seconds = values["retry_backoff_seconds"]
            if cache_changed:
                client._embed_cached = client._build_cache()
            if workers_changed:
                client._semaphore = threading.Semaphore(client.max_workers)
            snapshot["pending_cleanup"] = pending
        except Exception:
            restore_embedding_state(client, snapshot)
            raise
        return snapshot


def apply_embedding_config(client, conf) -> None:
    """配置热加载后刷新字段并立即释放旧资源（显式注入参数保持不变）。

    Args:
        client: ``EmbeddingClient`` 实例。
        conf: 刷新后的共享配置实例。
    Returns:
        None。
    Raises:
        ValueError: 热加载后的关键参数非法时抛出（客户端保持旧值）。
        Exception: 旧资源关闭或状态重建失败时抛出（客户端已恢复旧状态）。
    """
    snapshot = apply_embedding_config_state(client, conf)
    if snapshot is not None:
        release_embedding_pending(snapshot.pop("pending_cleanup", []))


# ===========五、线程池与关闭生命周期==========
def submit_embedding_batch(client, texts: list[str]) -> list:
    """在客户端共享线程池中提交整批编码任务（状态锁内避免使用已关闭执行器）。

    Args:
        client: ``EmbeddingClient`` 实例。
        texts: 待编码文本列表。
    Returns:
        与输入顺序一致的 Future 列表。
    Raises:
        RuntimeError: 客户端已关闭时抛出。
        Exception: 旧线程池关闭失败时抛出。
    """
    with client._state_lock:
        if client._closed:
            raise RuntimeError("EmbeddingClient 已关闭，禁止继续编码")
        with client._executor_lock:
            if (
                client._executor is None
                or client._executor_workers != client.max_workers
            ):
                old = client._executor
                client._executor = ThreadPoolExecutor(
                    max_workers=client.max_workers,
                    thread_name_prefix="embedding-client",
                )
                client._executor_workers = client.max_workers
                if old is not None:
                    old.shutdown(wait=False)
            executor = client._executor
            return [executor.submit(client._embed_one, text) for text in texts]


def reset_embedding_executor(client) -> None:
    """丢弃旧共享线程池并清空引用（下次批量编码按新并发数懒创建）。

    Args:
        client: ``EmbeddingClient`` 实例。
    Returns:
        None。
    Raises:
        Exception: 旧线程池关闭失败时抛出。
    """
    with client._state_lock:
        with client._executor_lock:
            old = client._executor
            client._executor = None
            client._executor_workers = None
    if old is not None:
        old.shutdown(wait=False)


def close_embedding_client(client) -> None:
    """关闭共享线程池与传输客户端（幂等；不吞关闭错误）。

    Args:
        client: ``EmbeddingClient`` 实例。
    Returns:
        None。
    Raises:
        RuntimeError: 线程池或传输客户端关闭失败时抛出（全部尝试关闭后汇总）。
    """
    with client._state_lock:
        client._closed = True
        with client._executor_lock:
            executor = client._executor
            client._executor = None
            client._executor_workers = None
        transport = client._client
        client._client = None
    errors = []
    if executor is not None:
        try:
            executor.shutdown(wait=True)
        except Exception as exc:
            errors.append(f"executor: {exc}")
    close_transport = getattr(transport, "close", None)
    if callable(close_transport):
        try:
            close_transport()
        except Exception as exc:
            errors.append(f"transport: {exc}")
    if errors:
        raise RuntimeError("向量客户端关闭失败：" + "; ".join(errors))
