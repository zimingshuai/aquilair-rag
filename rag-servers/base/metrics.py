"""运行时指标注册表：Prometheus 文本格式的 HTTP 与后台作业指标。

主要 Input：HTTP 中间件与后台作业上报的方法/路由/状态码/耗时/结果标签。
主要 Output：``/metrics`` 端点输出的 Prometheus 文本指标。

职责边界：只持有进程内计数器与直方图，不做采集与持久化；多副本部署由
Prometheus 分别抓取各实例后聚合。
"""

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)


# HTTP_REQUESTS：按方法、路由模板、状态码计数的 HTTP 请求总数。
HTTP_REQUESTS = Counter(
    "rag_http_requests_total",
    "HTTP 请求总数",
    ("method", "route", "status"),
)
# HTTP_DURATION：HTTP 请求耗时直方图（秒）；route 用路由模板避免高基数。
HTTP_DURATION = Histogram(
    "rag_http_request_duration_seconds",
    "HTTP 请求耗时（秒）",
    ("method", "route"),
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)
# JOB_RUNS：后台作业（同步/评估/本体索引）按结果计数。
JOB_RUNS = Counter(
    "rag_background_jobs_total",
    "后台作业运行次数",
    ("job", "result"),
)
# METADATA_TOKEN_SECONDS_REMAINING：本体平台令牌剩余有效秒数（未知为 -1）。
METADATA_TOKEN_SECONDS_REMAINING = Gauge(
    "rag_metadata_token_seconds_remaining",
    "本体平台令牌剩余有效秒数（-1 表示无法解析或未配置）",
)
# METADATA_TOKEN_EXPIRY_TIMESTAMP：本体平台令牌到期 Unix 时间戳（未知为 0）。
METADATA_TOKEN_EXPIRY_TIMESTAMP = Gauge(
    "rag_metadata_token_expiry_timestamp_seconds",
    "本体平台令牌到期 Unix 时间戳（0 表示未知或未配置）",
)
# RETRIEVAL_STAGE_DURATION：检索各阶段耗时（encode / search / path_details）。
RETRIEVAL_STAGE_DURATION = Histogram(
    "rag_retrieval_stage_duration_seconds",
    "检索阶段耗时（秒）",
    ("stage",),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)
# RETRIEVAL_REQUESTS：检索请求按类别与结果计数。
RETRIEVAL_REQUESTS = Counter(
    "rag_retrieval_requests_total",
    "检索请求总数",
    ("kind", "result"),
)
# EMBEDDING_REQUESTS：向量编码上游请求按结果计数（success / error）。
EMBEDDING_REQUESTS = Counter(
    "rag_embedding_requests_total",
    "向量编码上游请求总数",
    ("result",),
)
# EMBEDDING_DURATION：向量编码单条上游请求耗时（秒）。
EMBEDDING_DURATION = Histogram(
    "rag_embedding_request_duration_seconds",
    "向量编码单条上游请求耗时（秒）",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
)
# EMBEDDING_CACHE_EVENTS：查询编码缓存事件（hit / miss / disabled / wait）。
EMBEDDING_CACHE_EVENTS = Counter(
    "rag_embedding_cache_events_total",
    "查询编码缓存事件计数",
    ("event",),
)
# ONTOLOGY_SYNC_RUNS：本体同步单项目执行次数（按结果分组）。
ONTOLOGY_SYNC_RUNS = Counter(
    "rag_ontology_sync_runs_total",
    "本体同步单项目执行次数",
    ("result",),
)
# ONTOLOGY_SYNC_DURATION：本体同步单项目耗时（秒）。
ONTOLOGY_SYNC_DURATION = Histogram(
    "rag_ontology_sync_duration_seconds",
    "本体同步单项目耗时（秒）",
    ("result",),
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 300),
)


# ===========一、上报辅助==========
def observe_http_request(
    method: str, route: str, status: int, duration_seconds: float
) -> None:
    """记录一次 HTTP 请求的计数与耗时。

    Args:
        method: HTTP 方法。
        route: 路由模板（未匹配时使用固定字符串，避免路径参数造成高基数）。
        status: HTTP 状态码。
        duration_seconds: 请求耗时（秒）。
    Returns:
        None。
    """
    HTTP_REQUESTS.labels(method, route, str(status)).inc()
    HTTP_DURATION.labels(method, route).observe(duration_seconds)


def observe_job(job: str, result: str) -> None:
    """记录一次后台作业运行结果。

    Args:
        job: 作业类别（sync / eval / ontology）。
        result: 结果（success / error）。
    Returns:
        None。
    """
    JOB_RUNS.labels(job, result).inc()


def observe_token_expiry(
    expires_at_epoch: float | None, seconds_remaining: int | None
) -> None:
    """更新本体平台令牌有效期指标。

    Args:
        expires_at_epoch: 令牌到期 Unix 时间戳；None 表示未知/未配置。
        seconds_remaining: 剩余有效秒数；None 表示未知/未配置。
    Returns:
        None。
    """
    METADATA_TOKEN_EXPIRY_TIMESTAMP.set(
        float(expires_at_epoch) if expires_at_epoch is not None else 0.0
    )
    METADATA_TOKEN_SECONDS_REMAINING.set(
        float(seconds_remaining) if seconds_remaining is not None else -1.0
    )


def observe_retrieval_stage(stage: str, duration_seconds: float) -> None:
    """记录检索阶段耗时（encode / search / path_details）。

    Args:
        stage: 阶段名（固定少量取值，避免高基数）。
        duration_seconds: 阶段耗时（秒）。
    Returns:
        None。
    """
    RETRIEVAL_STAGE_DURATION.labels(stage).observe(duration_seconds)


def observe_retrieval(kind: str, result: str, duration_seconds: float) -> None:
    """记录一次检索请求结果与总耗时。

    Args:
        kind: 检索类别（如 ontology）。
        result: 结果（success / error）。
        duration_seconds: 总耗时（秒）。
    Returns:
        None。
    """
    RETRIEVAL_REQUESTS.labels(kind, result).inc()
    RETRIEVAL_STAGE_DURATION.labels("total").observe(duration_seconds)


def observe_embedding_request(result: str, duration_seconds: float) -> None:
    """记录一次向量上游请求结果与耗时。

    Args:
        result: 结果（success / error）。
        duration_seconds: 单条请求耗时（秒）。
    Returns:
        None。
    """
    EMBEDDING_REQUESTS.labels(result).inc()
    EMBEDDING_DURATION.observe(duration_seconds)


def observe_embedding_cache(event: str) -> None:
    """记录一次查询编码缓存事件。

    Args:
        event: 事件（hit / miss / disabled / wait）。
    Returns:
        None。
    """
    EMBEDDING_CACHE_EVENTS.labels(event).inc()


def observe_ontology_sync(result: str, duration_seconds: float) -> None:
    """记录一次本体单项目同步结果与耗时。

    Args:
        result: 结果（success / error）。
        duration_seconds: 项目同步耗时（秒）。
    Returns:
        None。
    """
    ONTOLOGY_SYNC_RUNS.labels(result).inc()
    ONTOLOGY_SYNC_DURATION.labels(result).observe(duration_seconds)


# ===========二、抓取输出==========
def render_metrics() -> tuple[bytes, str]:
    """生成 Prometheus 文本格式的指标快照。

    Returns:
        二元组（指标文本字节、Content-Type 头值）。
    """
    return generate_latest(), CONTENT_TYPE_LATEST
