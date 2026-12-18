"""进程内滑动窗口限流器：供旧检索中间件与 /v1 API Key 鉴权共用。

主要 Input：限流键、每分钟上限与当前时间（缺省取 monotonic 时钟）。
主要 Output：``(是否放行, Retry-After 秒数)``。

限制：状态只在当前进程内存中，多副本部署需要在网关或共享存储层实现
全局限流；内存中最多保留 max_keys 个限流桶，超限时淘汰最久未使用的桶。
"""

import time
from collections import OrderedDict, deque


class SlidingWindowLimiter:
    """按 key 统计最近窗口请求数的滑动窗口限流器。"""

    def __init__(self, window_seconds: float = 60.0, max_keys: int = 2048) -> None:
        """初始化窗口长度与内存桶上限。"""
        self.window = window_seconds
        self._max_keys = max_keys
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()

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
        current = time.monotonic() if now is None else now
        bucket = self._hits.get(key)
        if bucket is None:
            bucket = deque()
            self._hits[key] = bucket
        while bucket and current - bucket[0] >= self.window:
            bucket.popleft()
        if len(bucket) >= limit:
            retry_after = max(1, int(self.window - (current - bucket[0])) + 1)
            self._hits.move_to_end(key)
            return False, retry_after
        bucket.append(current)
        self._hits.move_to_end(key)
        while len(self._hits) > self._max_keys:
            self._hits.popitem(last=False)
        return True, 0
