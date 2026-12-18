"""验证进程内滑动窗口限流器：窗口滑动、拒绝时的重试等待与多线程并发安全。

主要 Input：按测试注入的时间戳或同时启动的多个线程发起的限流请求。
主要 Output：``(是否放行, Retry-After 秒数)`` 的取值断言与并发放行总数。
"""

import threading

from api.rate_limit import SlidingWindowLimiter


def test_window_slides_and_reports_retry_after() -> None:
    """窗口内的请求按上限放行；最早的请求滑出窗口后重新放行。"""
    limiter = SlidingWindowLimiter(window_seconds=60.0)
    assert limiter.allow("caller", 2, now=0.0) == (True, 0)
    assert limiter.allow("caller", 2, now=1.0) == (True, 0)
    allowed, retry_after = limiter.allow("caller", 2, now=2.0)
    assert allowed is False
    assert 1 <= retry_after <= 60
    assert limiter.allow("caller", 2, now=60.0) == (True, 0)


def test_limit_of_zero_or_below_disables_rate_limit() -> None:
    """上限为 0 或负数时不做任何限制。"""
    limiter = SlidingWindowLimiter()
    for limit in (0, -1):
        assert all(limiter.allow("caller", limit, now=float(step))[0] for step in range(5))


def test_allow_is_thread_safe_under_concurrency() -> None:
    """多个线程同时放行时，放行总数恰好等于上限，不会超放。"""
    limiter = SlidingWindowLimiter()
    # thread_count：同时发起请求的线程数，应明显大于上限才能暴露并发超放。
    thread_count = 32
    # limit：窗口内允许的最大请求数。
    limit = 10
    # start：让全部线程在同一时刻进入限流器的栅栏。
    start = threading.Barrier(thread_count)
    # allowed_flags：每个线程的放行结果（下标与线程编号对应）。
    allowed_flags: list[bool] = [False] * thread_count

    def worker(index: int) -> None:
        """等待统一发令后发起一次限流请求并记录结果。

        Args:
            index: 线程编号，作为结果记录下标。
        Returns:
            None。
        """
        start.wait()
        allowed_flags[index] = limiter.allow("caller", limit)[0]

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(thread_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sum(allowed_flags) == limit
