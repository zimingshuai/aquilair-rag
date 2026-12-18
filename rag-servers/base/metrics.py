"""运行时指标注册表：Prometheus 文本格式的 HTTP 与后台作业指标。

主要 Input：HTTP 中间件与后台作业上报的方法/路由/状态码/耗时/结果标签。
主要 Output：``/metrics`` 端点输出的 Prometheus 文本指标。

职责边界：只持有进程内计数器与直方图，不做采集与持久化；多副本部署由
Prometheus 分别抓取各实例后聚合。
"""

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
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


# ===========二、抓取输出==========
def render_metrics() -> tuple[bytes, str]:
    """生成 Prometheus 文本格式的指标快照。

    Returns:
        二元组（指标文本字节、Content-Type 头值）。
    """
    return generate_latest(), CONTENT_TYPE_LATEST
