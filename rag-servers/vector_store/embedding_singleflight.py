"""单条文本编码的并发单飞合并器（相同文本并发只执行一次计算）。

主要 Input：文本键与计算回调（返回不可变编码结果）；等待中的并发调用共享结果/异常。
主要 Output：``(稠密元组, 稀疏项元组)`` 不可变结果，由调用方按需复制为可变结构。
"""

import threading

from base.metrics import observe_embedding_cache


# ===========一、单飞状态与合并器==========
class _InflightCall:
    """单条文本并发编码的单飞状态（首个请求执行，其余请求等待并共享结果）。"""

    def __init__(self) -> None:
        """初始化事件与结果占位。"""
        self.event = threading.Event()
        self.result: tuple[tuple[float, ...], tuple[tuple[int, float], ...]] | None = None
        self.error: BaseException | None = None


class SingleFlightTextEncoder:
    """按文本键合并并发单条编码请求（线程安全）。"""

    def __init__(self) -> None:
        """初始化单飞表与互斥锁。"""
        self._inflight: dict[str, _InflightCall] = {}
        self._lock = threading.Lock()

    def encode(self, text: str, compute) -> tuple[tuple[float, ...], tuple[tuple[int, float], ...]]:
        """执行或复用一个文本的单条编码结果。

        Args:
            text: 待编码文本（单飞键）。
            compute: 无参回调，返回不可变结果 ``(稠密元组, 稀疏项元组)``。
        Returns:
            不可变编码结果（稠密元组、稀疏项元组）。
        Raises:
            BaseException: 计算回调抛出的异常（等待者共享同一异常）。
        """
        while True:
            with self._lock:
                call = self._inflight.get(text)
                if call is None:
                    call = _InflightCall()
                    self._inflight[text] = call
                    leader = True
                else:
                    leader = False
            if leader:
                try:
                    call.result = compute()
                    return call.result
                except BaseException as exc:
                    call.error = exc
                    raise
                finally:
                    with self._lock:
                        if self._inflight.get(text) is call:
                            self._inflight.pop(text, None)
                    call.event.set()
            observe_embedding_cache("wait")
            call.event.wait()
            if call.error is not None:
                raise call.error
            if call.result is not None:
                return call.result
            # 极端竞态（事件异常或结果丢失）下重新竞争单飞资格。
            continue
