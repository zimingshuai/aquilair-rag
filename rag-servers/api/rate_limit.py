"""进程内滑动窗口限流器：供 v1 API Key 鉴权按调用方限流。

主要 Input：限流键、每分钟上限与当前时间（缺省取 monotonic 时钟）。
主要 Output：``(是否放行, Retry-After 秒数)``。

限制：状态只在当前进程内存中，多副本部署需要在网关或共享存储层实现
全局限流；内存中最多保留 max_keys 个限流桶，超限时淘汰最久未使用的桶。
"""

import threading
import time
from collections import OrderedDict, deque


class SlidingWindowLimiter:
    """按 key 统计最近窗口内请求数的滑动窗口限流器（线程安全）。

    Input:
        window_seconds: 统计窗口长度（秒）。
        max_keys: 内存中最多保留的限流桶数量。
    Return:
        通过 ``allow`` 返回 ``(是否放行, Retry-After 秒数)``。
    """

    def __init__(self, window_seconds: float = 60.0, max_keys: int = 2048) -> None:
        """初始化窗口长度、内存桶上限与互斥锁。

        Args:
            window_seconds: 统计窗口长度（秒）。
            max_keys: 内存中最多保留的限流桶数量，超过后淘汰最久未使用的桶。
        Returns:
            None。
        """
        self.window = window_seconds
        self._max_keys = max_keys
        # _hits：限流键到窗口内请求时间戳队列的映射，按最近使用排序。
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        # _lock：请求线程池并发调用 allow 时的互斥锁——「判断数量、再追加记录」
        # 必须是原子操作，否则并发下会超放。
        self._lock = threading.Lock()

    def allow(
        self, key: str, limit: int, now: float | None = None
    ) -> tuple[bool, int]:
        """判断一次请求是否放行。

        Args:
            key: 限流桶键（通常为 API Key 名称或来源 IP + 令牌指纹）。
            limit: 窗口内允许的最大请求数；0 或负数表示不限流。
            now: 可选单调时间戳（测试注入）。
        Returns:
            (allowed, retry_after_seconds)；允许时 retry_after 为 0。
        """
        if limit <= 0:
            return True, 0
        # current：本次请求的时刻（缺省取单调时钟）。
        current = time.monotonic() if now is None else now
        with self._lock:
            bucket = self._hits.get(key)
            if bucket is None:
                bucket = deque()
                self._hits[key] = bucket
            while bucket and current - bucket[0] >= self.window:
                bucket.popleft()
            self._hits.move_to_end(key)
            if len(bucket) >= limit:
                # retry_after：窗口内最早一条请求滑出窗口还需等待的秒数（向上取整）。
                retry_after = max(1, int(self.window - (current - bucket[0])) + 1)
                return False, retry_after
            bucket.append(current)
            while len(self._hits) > self._max_keys:
                self._hits.popitem(last=False)
            return True, 0
