"""封装火山方舟豆包视觉向量模型客户端（requests 直连多模态向量 HTTP 接口编码）。

主要 Input：单条文本或文本列表。
主要 Output：与输入逐条对应的 L2 归一化稠密向量和稀疏向量。

查询编码缓存：单条文本（查询）编码经 LRU 缓存（``[embedding]
query_cache_size``，0=禁用）；命中时不发起编码请求。批量编码（写入侧）不查
不写缓存，恒走并发直编路径。传输层用 requests 直连方舟
``/embeddings/multimodal``，不引入官方 SDK（避免牵入 volcengine SDK 全家桶）。
"""

import functools
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import requests

from base.config import Config
from base.create_logger import logger
from vector_store.collection import DENSE_DIM


# ===========一、HTTP 客户端（方舟多模态向量接口）==========
class _ArkHttpClient:
    """方舟多模态向量接口的最小 HTTP 客户端（requests 直连，不依赖官方 SDK）。

    暴露与官方 SDK 一致的调用面 ``client.multimodal_embeddings.create(...)``，
    使 ``EmbeddingClient`` 与测试注入替身无需区分传输实现。

    Args:
        base_url: 方舟 API 根地址（不含 /embeddings/multimodal）。
        api_key: 方舟鉴权密钥。
        timeout: 单次请求超时秒数。
    """

    def __init__(self, base_url: str, api_key: str, timeout: int) -> None:
        # _url：多模态向量接口完整地址（配置 base_url 已含 /api/v3）。
        self._url = f"{base_url.rstrip('/')}/embeddings/multimodal"
        self._api_key = api_key
        self._timeout = timeout
        # multimodal_embeddings：与 SDK 同名的资源入口（create 即 POST 该接口）。
        self.multimodal_embeddings = self

    def create(
        self,
        *,
        model: str,
        input: list[dict],
        dimensions: int | None = None,
        sparse_embedding: dict | None = None,
    ) -> SimpleNamespace:
        """POST 多模态向量接口并把响应整理成 SDK 同形对象。

        Args:
            model: 向量模型 ID。
            input: 输入项列表（``[{"type": "text", "text": ...}]``）。
            dimensions: 稠密向量维度（None 时不下发）。
            sparse_embedding: 稀疏向量开关（``{"type": "enabled"}``）。
        Returns:
            含 ``data.embedding`` 与 ``data.sparse_embedding``（下标/权重对象
            列表）的响应对象。
        Raises:
            requests.RequestException: HTTP 调用失败时抛出（由上层包装成
                RuntimeError）。
        """
        payload: dict[str, Any] = {"model": model, "input": input}
        if dimensions is not None:
            payload["dimensions"] = dimensions
        if sparse_embedding is not None:
            payload["sparse_embedding"] = sparse_embedding
        response = requests.post(
            self._url,
            headers={"Authorization": f"Bearer {self._api_key}"},
            json=payload,
            timeout=self._timeout,
        )
        response.raise_for_status()
        data = (response.json() or {}).get("data") or {}
        if isinstance(data, list):  # 兼容个别网关返回单元素列表的形态
            data = data[0] if data else {}
        sparse_items = [
            SimpleNamespace(index=item.get("index"), value=item.get("value"))
            for item in (data.get("sparse_embedding") or [])
        ]
        return SimpleNamespace(
            data=SimpleNamespace(
                embedding=data.get("embedding"),
                sparse_embedding=sparse_items,
            )
        )


# ===========二、向量模型客户端==========
class EmbeddingClient:
    """火山方舟豆包视觉向量模型客户端。

    Input:
        model: 向量模型 ID；为 None 时读取配置 [embedding] model。
        base_url: 方舟 API 地址；为 None 时读取配置 [embedding] base_url。
        api_key: 方舟鉴权密钥；为 None 时读取配置解析值（环境变量优先）。
        dimensions: 稠密向量输出维度；为 None 时读取配置 [embedding] dimensions。
        timeout: 单次请求超时秒数；为 None 时读取 [embedding] timeout_seconds。
        max_workers: 批量编码并发请求数；为 None 时读取 [embedding] max_workers。
        query_cache_size: 查询编码 LRU 缓存条数上限（仅缓存单条文本编码，
            0=禁用）；为 None 时读取 [embedding] query_cache_size。
        client: 注入的 SDK 客户端（测试替身）；为 None 时首次编码惰性创建 Ark。
    Return:
        提供 encode 批量双向量编码与 encode_dense 纯稠密向量编码能力；
        单条编码按 LRU 缓存命中返回，结果为全新可变结构、与缓存隔离。
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        dimensions: int | None = None,
        timeout: int | None = None,
        max_workers: int | None = None,
        query_cache_size: int | None = None,
        client: Any | None = None,
    ) -> None:
        """初始化向量模型客户端并在构造期校验非密钥参数。

        Args:
            model: 向量模型 ID；为 None 时读取项目配置。
            base_url: 方舟 API 地址；为 None 时读取项目配置。
            api_key: 方舟鉴权密钥；为 None 时读取项目配置解析值。
            dimensions: 稠密向量输出维度；为 None 时读取项目配置。
            timeout: 单次请求超时秒数；为 None 时读取项目配置。
            max_workers: 批量编码并发请求数；为 None 时读取项目配置。
            query_cache_size: 查询编码 LRU 缓存条数上限；为 None 时读取项目配置。
            client: 注入的 SDK 客户端；为 None 时首次编码惰性创建。
        Returns:
            None。
        Raises:
            ValueError: 模型 ID 或接口地址为空、维度与 Milvus 集合维度不一致、
                并发数或超时非正、缓存条数为负时抛出。
        """
        if any(
            value is None
            for value in (
                model, base_url, api_key, dimensions, timeout, max_workers,
                query_cache_size,
            )
        ):
            conf = Config()
            # 缺省字段统一由 Config 提供（环境变量优先于 config.ini）。
            model = conf.EMBEDDING_MODEL if model is None else model
            base_url = conf.EMBEDDING_BASE_URL if base_url is None else base_url
            api_key = conf.EMBEDDING_API_KEY if api_key is None else api_key
            dimensions = (
                conf.EMBEDDING_DIMENSIONS if dimensions is None else dimensions
            )
            timeout = conf.EMBEDDING_TIMEOUT_SECONDS if timeout is None else timeout
            max_workers = (
                conf.EMBEDDING_MAX_WORKERS if max_workers is None else max_workers
            )
            query_cache_size = (
                conf.EMBEDDING_QUERY_CACHE_SIZE
                if query_cache_size is None
                else query_cache_size
            )

        #   1. 校验非密钥参数（密钥在首次编码时惰性校验）
        if not model:
            raise ValueError("config.ini [embedding] model 未配置")
        if not base_url:
            raise ValueError("config.ini [embedding] base_url 未配置")
        if dimensions != DENSE_DIM:
            raise ValueError(
                f"config.ini [embedding] dimensions={dimensions} 必须与 Milvus "
                f"集合稠密字段维度 DENSE_DIM={DENSE_DIM} 一致；改维度需同步修改"
                "集合结构并重建两个集合"
            )
        if max_workers <= 0:
            raise ValueError(f"max_workers={max_workers} 必须为正数")
        if timeout <= 0:
            raise ValueError(f"timeout={timeout} 必须为正数")
        if query_cache_size < 0:
            raise ValueError(f"query_cache_size={query_cache_size} 不可为负")

        #   2. 保存配置与惰性客户端状态
        # 模型 ID、接口地址、输出维度、超时与并发数均来自配置或构造参数。
        self.model = model
        self.base_url = base_url
        self.dimensions = dimensions
        self.timeout = timeout
        self.max_workers = max_workers
        # query_cache_size：单条查询编码的 LRU 缓存条数上限（0=禁用缓存）。
        self.query_cache_size = query_cache_size
        # dense_dim：稠密向量维度，与 Milvus 集合字段维度一致。
        self.dense_dim = dimensions
        self.logger = logger
        # _api_key：方舟鉴权密钥；_client：传输客户端；_client_lock：惰性创建互斥锁。
        self._api_key = api_key
        self._client = client
        self._client_lock = threading.Lock()
        #   3. 构建查询编码 LRU 缓存包装（lru_cache 自带线程安全锁）：
        #      只缓存不可变结果（稠密元组 + 按词元索引排序的稀疏项元组），
        #      命中时不再调用 SDK；禁用（0）时不创建包装、恒走直编路径。
        self._embed_cached = (
            None
            if query_cache_size == 0
            else functools.lru_cache(maxsize=query_cache_size)(self._embed_one_cached)
        )

    # ===========三、向量编码==========
    def _get_client(self) -> Any:
        """返回传输客户端；未注入时首次调用校验密钥并惰性创建 HTTP 客户端。

        Returns:
            注入的客户端或新建的 ``_ArkHttpClient`` 实例。
        Raises:
            ValueError: 未注入客户端且鉴权密钥为空时抛出。
        """
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is None:
                if not self._api_key:
                    raise ValueError(
                        "向量模型鉴权密钥为空，请配置 config.ini [embedding] "
                        "api_key（或环境变量 RAG_EMBEDDING_API_KEY / RAG_ARK_API_KEY）"
                    )
                self._client = _ArkHttpClient(
                    base_url=self.base_url,
                    api_key=self._api_key,
                    timeout=self.timeout,
                )
        return self._client

    def _embed_one(self, text: str) -> tuple[list[float], dict[int, float]]:
        """编码单条文本并校验返回的稠密与稀疏向量。

        Args:
            text: 待编码文本。
        Returns:
            二元组：L2 归一化稠密向量与 ``{词元索引: 权重}`` 稀疏向量。
        Raises:
            RuntimeError: 服务调用异常、稠密维度不符、稀疏缺失或零向量时抛出。
        """
        client = self._get_client()
        try:
            response = client.multimodal_embeddings.create(
                model=self.model,
                input=[{"type": "text", "text": text}],
                dimensions=self.dimensions,
                sparse_embedding={"type": "enabled"},
            )
        except Exception as exc:
            self.logger.error(
                "====向量服务调用失败==: %s: %s", type(exc).__name__, exc
            )
            raise RuntimeError(
                f"向量服务调用失败：{type(exc).__name__}: {exc}"
            ) from exc

        # data：单条请求的响应数据；一次请求只产出一个稠密向量与一个稀疏向量。
        data = getattr(response, "data", None)
        dense = getattr(data, "embedding", None)
        sparse = getattr(data, "sparse_embedding", None)
        if dense is None:
            raise RuntimeError("向量服务响应缺少稠密向量")
        if len(dense) != self.dimensions:
            raise RuntimeError(
                f"稠密向量维度不符：期望 {self.dimensions}，实际 {len(dense)}"
            )
        if not sparse:
            raise RuntimeError("向量服务未返回稀疏向量")

        # norm：稠密向量 L2 范数；零向量无法归一化，按失败处理。
        norm = sum(value * value for value in dense) ** 0.5
        if norm == 0:
            raise RuntimeError("稠密向量为零向量，无法归一化")
        normalized = [value / norm for value in dense]
        # sparse_vector：稀疏向量转成 {词元索引: 权重} 字典。
        sparse_vector = {int(item.index): float(item.value) for item in sparse}
        return normalized, sparse_vector

    def _embed_one_cached(
        self, text: str
    ) -> tuple[tuple[float, ...], tuple[tuple[int, float], ...]]:
        """编码单条文本并返回不可变结果（LRU 缓存的缓存单元）。

        仅作为 ``functools.lru_cache`` 的包装对象：缓存命中时不调用 SDK；
        抛出的异常不被缓存，每次未命中都会真实调用编码。

        Args:
            text: 待编码文本（作为缓存键）。
        Returns:
            二元组：稠密向量元组与 ``((词元索引, 权重), ...)`` 排序稀疏项
            元组——全部为不可变结构，可安全共享缓存。
        Raises:
            RuntimeError: 服务调用异常或响应校验失败时抛出（不入缓存）。
        """
        dense, sparse = self._embed_one(text)
        # sparse 项按词元索引排序，保证同输入总是产出同一缓存键值形态。
        return tuple(dense), tuple(sorted(sparse.items()))

    def encode(
        self, texts: str | list[str]
    ) -> tuple[list[list[float]], list[dict[int, float]]]:
        """将文本逐条编码为稠密与稀疏向量（有界并发、结果保持输入顺序）。

        缓存语义：单条文本调用（``texts`` 为 str 或长度 1 的列表）走 LRU
        缓存（``query_cache_size`` 条上限），命中时不调 SDK；批量（长度 >1）
        不查不写缓存（写入侧恒走并发直编）；``query_cache_size=0`` 禁用
        缓存。返回的向量均为全新可变结构，调用方修改返回值不污染缓存。

        Args:
            texts: 单条文本或文本列表。
        Returns:
            二元组：第一项为 L2 归一化稠密向量列表；第二项为
            ``{词元索引: 权重}`` 格式的稀疏向量列表。
        Raises:
            RuntimeError: 任一条编码失败或响应校验失败时抛出（整批失败）。
            ValueError: 未注入客户端且鉴权密钥为空时抛出。
        """
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return [], []

        #   1. 单条文本走 LRU 缓存路径：命中即返回；返回前把不可变缓存值
        #      重建为全新 list/dict，隔离调用方对返回结构的修改。
        if len(texts) == 1 and self._embed_cached is not None:
            dense_tuple, sparse_items = self._embed_cached(texts[0])
            return [list(dense_tuple)], [dict(sparse_items)]

        #   2. 批量（含缓存禁用时的单条）走并发直编路径。
        started = time.monotonic()
        # workers：实际并发数，不超过配置上限与待编码条数。
        workers = min(self.max_workers, len(texts))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(self._embed_one, texts))
        if len(texts) > 1:
            self.logger.info(
                "====向量编码完成==: %s 条，并发 %s，耗时 %.2f 秒",
                len(texts),
                workers,
                time.monotonic() - started,
            )
        dense_vectors = [item[0] for item in results]
        sparse_vectors = [item[1] for item in results]
        return dense_vectors, sparse_vectors

    def encode_dense(self, texts: str | list[str]) -> list[list[float]]:
        """仅生成稠密向量。

        Args:
            texts: 单条文本或文本列表。
        Returns:
            与输入逐条对应的 L2 归一化稠密向量列表。
        Raises:
            RuntimeError: 向量服务调用或响应校验失败时抛出。
            ValueError: 未注入客户端且鉴权密钥为空时抛出。
        """
        dense_vectors, _ = self.encode(texts)
        return dense_vectors


# ===========四、模块导出与调试入口==========
# 包级单例：进程内复用（构造不发网络请求、不校验密钥，首次编码惰性创建 SDK 客户端）
embedding_client = EmbeddingClient()


if __name__ == "__main__":
    # sample_texts：用于人工观察编码结果的示例文本列表。
    sample_texts = ["冷链物流的定义是什么？", "采购管理规范对供应商准入的要求"]
    dense_vectors, sparse_vectors = embedding_client.encode(sample_texts)
    print("向量模型:", embedding_client.model)
    print("稠密向量维度:", len(dense_vectors[0]), "数量:", len(dense_vectors))
    print("首条稀疏向量非零项数:", len(sparse_vectors[0]))
