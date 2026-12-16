"""向量客户端测试的共享替身模块：火山方舟多模态向量 SDK 替身。

主要 Input：各文本预置的稠密向量、稀疏项、延迟与异常注入项。
主要 Output：记录请求参数、完成顺序与在途并发峰值的 ``FakeArk`` 及响应对象。

全部为进程内替身，不连接火山方舟或其他外部服务；所有文本、模型与密钥
均为假值，不包含真实凭据。
"""

import threading
import time


# ===========一、响应对象替身==========
class FakeSparseValue:
    """稀疏向量项替身，模拟 SDK 的 ``SparseEmbeddingValue``。

    Args:
        index: 词元索引。
        value: 权重。
    """

    def __init__(self, index: int, value: float) -> None:
        self.index = index
        self.value = value


class FakeResponseData:
    """单条向量响应数据替身（``response.data``）。

    Args:
        embedding: 稠密向量列表。
        sparse_embedding: 稀疏向量项列表，或 None 表示服务端未返回。
    """

    def __init__(self, embedding, sparse_embedding) -> None:
        self.embedding = embedding
        self.sparse_embedding = sparse_embedding


class FakeResponse:
    """向量响应替身，仅含 ``data`` 字段。

    Args:
        data: ``FakeResponseData`` 实例。
    """

    def __init__(self, data) -> None:
        self.data = data


# ===========二、SDK 客户端替身==========
class _FakeMultimodalEmbeddings:
    """``multimodal_embeddings`` 资源替身，将 create 调用代理给 ``FakeArk``。"""

    def __init__(self, owner: "FakeArk") -> None:
        self._owner = owner

    def create(self, **kwargs) -> FakeResponse:
        """记录请求参数并按文本返回预置响应。

        Args:
            **kwargs: ``multimodal_embeddings.create`` 的全部关键字参数。
        Returns:
            预置响应对象。
        """
        return self._owner._create(**kwargs)


class FakeArk:
    """火山方舟 SDK 客户端替身（仅实现 ``multimodal_embeddings.create``）。

    Args:
        vectors: 文本到稠密向量列表的映射。
        sparse: 文本到稀疏项序列的映射，项可为 ``(索引, 权重)`` 元组或
            ``FakeSparseValue``；值为 None 表示服务端未返回稀疏向量。
        delays: 文本到请求延迟秒数的映射，用于制造乱序完成。
        error: 所有请求统一抛出的异常；None 表示不抛。
    """

    def __init__(self, vectors=None, sparse=None, delays=None, error=None) -> None:
        self.vectors = vectors or {}
        self.sparse = sparse or {}
        self.delays = delays or {}
        self.error = error
        # requests：每次 create 的参数字典记录。
        self.requests = []
        # completion_order：实际完成请求的文本顺序。
        self.completion_order = []
        # active / max_active：当前在途请求数与在途请求峰值。
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()
        self.multimodal_embeddings = _FakeMultimodalEmbeddings(self)

    def _create(self, **kwargs) -> FakeResponse:
        """记录参数、模拟延迟/异常并构造响应数据。

        Args:
            **kwargs: ``multimodal_embeddings.create`` 的关键字参数。
        Returns:
            按预置映射构造的响应对象。
        Raises:
            Exception: 构造时注入的异常（若有）。
        """
        # text：单条请求文本；本接口一次只接受一条文本输入。
        input_items = kwargs.get("input") or [{}]
        text = input_items[0].get("text", "")
        with self._lock:
            self.requests.append(dict(kwargs))
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            # delay：按文本注入的延迟秒数，用于制造后提交先完成。
            delay = self.delays.get(text, 0)
            if delay:
                time.sleep(delay)
            if self.error is not None:
                raise self.error
            # embedding：预置稠密向量副本，避免调用方修改替身数据。
            embedding = list(self.vectors.get(text, []))
            # sparse_items：预置稀疏项序列；None 表示服务端未返回稀疏向量。
            sparse_items = self.sparse.get(text, [])
            if sparse_items is None:
                sparse_values = None
            else:
                sparse_values = [
                    item
                    if isinstance(item, FakeSparseValue)
                    else FakeSparseValue(int(item[0]), float(item[1]))
                    for item in sparse_items
                ]
            with self._lock:
                self.completion_order.append(text)
            return FakeResponse(FakeResponseData(embedding, sparse_values))
        finally:
            with self._lock:
                self.active -= 1
