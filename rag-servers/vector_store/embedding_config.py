"""向量客户端配置热加载辅助：刷新由配置驱动的字段并重建缓存/连接。

主要 Input：``EmbeddingClient`` 实例与刷新后的共享 ``Config`` 实例。
主要 Output：原地更新客户端运行期配置；配置非法时抛 ``ValueError`` 并保留旧值。
"""

import threading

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
# NETWORK_FIELDS：变化时需要重建传输连接与查询缓存的重字段。
NETWORK_FIELDS = (
    "model",
    "base_url",
    "api_key",
    "dimensions",
    "timeout",
    "max_retries",
    "retry_backoff_seconds",
)


# ===========二、配置应用==========
def _validate_updated(client, updated: dict) -> None:
    """校验热加载后的关键参数，非法即抛错（调用方保留旧值）。

    Args:
        client: 当前客户端实例。
        updated: 本次待应用的字段字典。
    Returns:
        None。
    Raises:
        ValueError: 维度/并发/超时/缓存/重试参数非法时抛出。
    """
    if updated.get("dimensions", client.dimensions) != DENSE_DIM:
        raise ValueError("热加载后 embedding dimensions 与集合维度不一致")
    if int(updated.get("max_workers", client.max_workers)) <= 0:
        raise ValueError("热加载后 embedding max_workers 必须为正数")
    if int(updated.get("timeout", client.timeout)) <= 0:
        raise ValueError("热加载后 embedding timeout_seconds 必须为正数")
    if int(updated.get("query_cache_size", client.query_cache_size)) < 0:
        raise ValueError("热加载后 embedding query_cache_size 不可为负")
    if int(updated.get("max_retries", client.max_retries)) < 0:
        raise ValueError("热加载后 embedding max_retries 不可为负")
    if (
        float(updated.get("retry_backoff_seconds", client.retry_backoff_seconds))
        < 0
    ):
        raise ValueError("热加载后 embedding retry_backoff_seconds 不可为负")


def _close_transport_client(client) -> None:
    """关闭并丢弃当前传输客户端（仅用于配置变更后的连接重建）。

    Args:
        client: 当前客户端实例。
    Returns:
        None。
    """
    transport = client._client
    client._client = None
    close = getattr(transport, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            client.logger.warning("====向量 HTTP 客户端关闭失败==")


def apply_embedding_config(client, conf) -> None:
    """配置热加载后刷新由配置驱动的字段（显式注入参数保持不变）。

    Args:
        client: ``EmbeddingClient`` 实例。
        conf: 刷新后的共享配置实例。
    Returns:
        None。
    Raises:
        ValueError: 热加载后的关键参数非法时抛出（客户端保持旧值）。
    """
    if not any(client._config_driven.values()):
        return
    old = {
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
    updated = {
        field: getattr(conf, config_attr)
        for field, config_attr in EMBEDDING_CONFIG_FIELDS.items()
        if client._config_driven.get(field)
    }
    _validate_updated(client, updated)
    client.model = updated.get("model", client.model)
    client.base_url = updated.get("base_url", client.base_url)
    client._api_key = updated.get("api_key", client._api_key)
    client.dimensions = updated.get("dimensions", client.dimensions)
    client.dense_dim = client.dimensions
    client.timeout = updated.get("timeout", client.timeout)
    client.max_workers = updated.get("max_workers", client.max_workers)
    client.query_cache_size = updated.get(
        "query_cache_size", client.query_cache_size
    )
    client.max_retries = updated.get("max_retries", client.max_retries)
    client.retry_backoff_seconds = updated.get(
        "retry_backoff_seconds", client.retry_backoff_seconds
    )
    network_changed = any(
        old[field]
        != getattr(client, "_api_key" if field == "api_key" else field)
        for field in NETWORK_FIELDS
    )
    if network_changed and not client._injected_client:
        _close_transport_client(client)
    if network_changed or old["query_cache_size"] != client.query_cache_size:
        if client._embed_cached is not None:
            client._embed_cached.cache_clear()
        client._embed_cached = client._build_cache()
    if old["max_workers"] != client.max_workers:
        client._semaphore = threading.Semaphore(client.max_workers)
