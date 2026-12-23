"""封装火山方舟豆包视觉向量模型客户端（requests 直连多模态向量 HTTP 接口编码）。

主要 Input：单条文本或文本列表。
主要 Output：与输入逐条对应的 L2 归一化稠密向量和稀疏向量。

查询编码缓存：单条文本（查询）编码经 LRU 缓存（``[embedding]
query_cache_size``，0=禁用）；命中时不发起编码请求。批量编码（写入侧）不查
不写缓存，恒走并发直编路径。批量编码复用受锁保护的共享有界线程池（按当前
``max_workers`` 懒创建，热加载变更并发数时安全替换旧线程池），``close()``
关闭线程池与传输客户端，关闭后继续编码抛 ``RuntimeError``。传输层用
requests 直连方舟 ``/embeddings/multimodal``，不引入官方 SDK（避免牵入
volcengine SDK 全家桶）。
"""

import functools
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any

from base.config import (
    register_reload_callback,
    register_reload_validator,
    shared_config,
)
from base.create_logger import logger
from base.metrics import observe_embedding_cache, observe_embedding_request
from vector_store.ark_http_client import ArkHttpClient as _ArkHttpClient
from vector_store.collection import DENSE_DIM
from vector_store.embedding_config import (
    apply_embedding_config,
    apply_embedding_config_state,
    close_embedding_client,
    close_embedding_client_with_pending,
    release_embedding_pending,
    reset_embedding_executor,
    restore_embedding_state,
    snapshot_embedding_request,
    submit_embedding_batch,
    validate_embedding_conf,
)
from vector_store.embedding_singleflight import SingleFlightTextEncoder


# ===========一、向量模型客户端==========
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
        max_retries: 向量接口可重试失败后的额外重试次数；为 None 时读取配置。
        retry_backoff_seconds: 重试基础退避秒数；为 None 时读取配置。
        client: 注入的 SDK 客户端（测试替身）；为 None 时首次编码惰性创建 Ark。
    Return:
        提供 encode 批量双向量编码与 encode_dense 纯稠密向量编码能力；
        单条编码按 LRU 缓存命中并做并发单飞，结果为全新可变结构、与缓存隔离；
        close() 关闭共享线程池与传输客户端，关闭后 encode 明确抛 RuntimeError。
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
        max_retries: int | None = None,
        retry_backoff_seconds: float | None = None,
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
            max_retries: 可重试失败的额外重试次数；为 None 时读取项目配置。
            retry_backoff_seconds: 重试基础退避秒数；为 None 时读取项目配置。
            client: 注入的 SDK 客户端；为 None 时首次编码惰性创建。
        Returns:
            None。
        Raises:
            ValueError: 模型 ID 或接口地址为空、维度与 Milvus 集合维度不一致、
                并发数或超时非正、缓存条数或重试参数为负时抛出。
        """
        # _config_driven：记录哪些参数来自配置（热加载时只刷新这些参数）。
        self._config_driven = {
            "model": model is None,
            "base_url": base_url is None,
            "api_key": api_key is None,
            "dimensions": dimensions is None,
            "timeout": timeout is None,
            "max_workers": max_workers is None,
            "query_cache_size": query_cache_size is None,
            "max_retries": max_retries is None,
            "retry_backoff_seconds": retry_backoff_seconds is None,
        }
        if any(
            value is None
            for value in (
                model,
                base_url,
                api_key,
                dimensions,
                timeout,
                max_workers,
                query_cache_size,
                max_retries,
                retry_backoff_seconds,
            )
        ):
            conf = shared_config()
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
            max_retries = (
                conf.EMBEDDING_MAX_RETRIES if max_retries is None else max_retries
            )
            retry_backoff_seconds = (
                conf.EMBEDDING_RETRY_BACKOFF_SECONDS
                if retry_backoff_seconds is None
                else retry_backoff_seconds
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
        if max_retries < 0:
            raise ValueError(f"max_retries={max_retries} 不可为负")
        if retry_backoff_seconds < 0:
            raise ValueError(
                f"retry_backoff_seconds={retry_backoff_seconds} 不可为负"
            )

        #   2. 保存配置与惰性客户端状态
        # 模型 ID、接口地址、输出维度、超时与并发数均来自配置或构造参数。
        self.model = model
        self.base_url = base_url
        self.dimensions = dimensions
        self.timeout = timeout
        self.max_workers = max_workers
        # query_cache_size：单条查询编码的 LRU 缓存条数上限（0=禁用缓存）。
        self.query_cache_size = query_cache_size
        # max_retries / retry_backoff_seconds：传输层重试配置。
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        # dense_dim：稠密向量维度，与 Milvus 集合字段维度一致。
        self.dense_dim = dimensions
        self.logger = logger
        # _api_key：方舟鉴权密钥；_client：传输客户端；_state_lock：客户端状态锁。
        self._api_key = api_key
        self._client = client
        self._injected_client = client is not None
        self._state_lock = threading.RLock()
        # _semaphore：跨调用全局在途请求并发上限（覆盖单条与批量路径）。
        self._semaphore = threading.Semaphore(max_workers)
        # _executor_lock / _executor / _executor_workers：共享批量线程池及其并发数。
        self._executor_lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._executor_workers: int | None = None
        # _closed：关闭标记；关闭后拒绝继续编码。
        self._closed = False
        # _single_flight：单条文本并发编码单飞合并器。
        self._single_flight = SingleFlightTextEncoder()
        #   3. 构建查询编码 LRU 缓存包装（lru_cache 自带线程安全锁）：
        #      只缓存不可变结果（稠密元组 + 按词元索引排序的稀疏项元组），
        #      命中时不再调用 SDK；禁用（0）时不创建包装、恒走直编路径。
        self._embed_cached = self._build_cache()

    # ===========三、配置热加载==========
    def _build_cache(self):
        """按当前 query_cache_size 构造新的 LRU 缓存包装（0 返回 None）。"""
        if self.query_cache_size == 0:
            return None
        return functools.lru_cache(maxsize=self.query_cache_size)(
            self._embed_one_cached
        )

    def apply_config(self, conf) -> None:
        """配置热加载后刷新由配置驱动的字段（显式注入参数保持不变）。

        Args:
            conf: 刷新后的共享配置实例。
        Returns:
            None。
        Raises:
            ValueError: 热加载后的关键参数非法时抛出。
        """
        apply_embedding_config(self, conf)

    # ===========四、线程池与关闭==========
    def _submit_batch(self, texts: list[str]) -> list:
        """在共享线程池中提交整批编码任务（持锁确保不使用已关闭执行器）。

        Args:
            texts: 待编码文本列表。
        Returns:
            与输入顺序一致的 Future 列表。
        Raises:
            RuntimeError: 客户端已关闭时抛出。
            Exception: 旧线程池关闭失败时抛出。
        """
        return submit_embedding_batch(self, texts)

    def _reset_executor(self) -> None:
        """丢弃旧共享线程池并清空引用（下次批量编码按新并发数懒创建）。

        Returns:
            None。
        Raises:
            Exception: 旧线程池关闭失败时抛出。
        """
        reset_embedding_executor(self)

    def close(self) -> None:
        """关闭共享线程池与传输客户端（幂等；关闭后 encode 抛 RuntimeError）。

        Returns:
            None。
        Raises:
            RuntimeError: 线程池或传输客户端关闭失败时抛出（全部尝试关闭后汇总）。
        """
        close_embedding_client(self)

    # ===========五、向量编码==========
    def _get_client(self) -> Any:
        """返回传输客户端；未注入时首次调用校验密钥并惰性创建 HTTP 客户端。

        Returns:
            注入的客户端或新建的 ``_ArkHttpClient`` 实例。
        Raises:
            ValueError: 未注入客户端且鉴权密钥为空时抛出。
            RuntimeError: 客户端已关闭时抛出。
        """
        with self._state_lock:
            if self._closed:
                raise RuntimeError("EmbeddingClient 已关闭，禁止继续编码")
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
                    max_retries=self.max_retries,
                    retry_backoff_seconds=self.retry_backoff_seconds,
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
        # 状态锁内取一致运行态快照，避免热加载半更新时混用新旧配置/资源。
        client, model, dimensions, semaphore = snapshot_embedding_request(self)
        request_started = time.perf_counter()
        try:
            # 全局信号量限制跨调用在途请求总数不超过 max_workers。
            with semaphore:
                response = client.multimodal_embeddings.create(
                    model=model,
                    input=[{"type": "text", "text": text}],
                    dimensions=dimensions,
                    sparse_embedding={"type": "enabled"},
                )
            observe_embedding_request(
                "success", time.perf_counter() - request_started
            )
        except Exception as exc:
            observe_embedding_request(
                "error", time.perf_counter() - request_started
            )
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

    def _compute_single_immutable(
        self, text: str
    ) -> tuple[tuple[float, ...], tuple[tuple[int, float], ...]]:
        """编码单条文本并返回不可变结果（缓存/直编路径与缓存指标记录）。

        Args:
            text: 待编码文本。
        Returns:
            二元组：稠密向量元组与排序稀疏项元组。
        Raises:
            RuntimeError: 编码失败或响应校验失败时抛出。
            ValueError: 未注入客户端且鉴权密钥为空时抛出。
        """
        if self._embed_cached is not None:
            stats_before = self._embed_cached.cache_info()
            dense_tuple, sparse_items = self._embed_cached(text)
            stats_after = self._embed_cached.cache_info()
            observe_embedding_cache(
                "hit" if stats_after.hits > stats_before.hits else "miss"
            )
            return dense_tuple, sparse_items
        observe_embedding_cache("disabled")
        dense, sparse = self._embed_one(text)
        return tuple(dense), tuple(sorted(sparse.items()))

    def _encode_single(
        self, text: str
    ) -> tuple[list[list[float]], list[dict[int, float]]]:
        """编码单条文本并做查询缓存与并发单飞（同文本并发只发一次上游请求）。

        Args:
            text: 待编码文本。
        Returns:
            二元组：单元素稠密向量列表与单元素稀疏向量列表（全新可变结构）。
        Raises:
            RuntimeError: 编码失败或响应校验失败时抛出。
            ValueError: 未注入客户端且鉴权密钥为空时抛出。
        """
        dense_tuple, sparse_items = self._single_flight.encode(
            text, lambda: self._compute_single_immutable(text)
        )
        return [list(dense_tuple)], [dict(sparse_items)]

    def encode(
        self, texts: str | list[str]
    ) -> tuple[list[list[float]], list[dict[int, float]]]:
        """将文本逐条编码为稠密与稀疏向量（有界并发、结果保持输入顺序）。

        缓存语义：单条文本调用（``texts`` 为 str 或长度 1 的列表）走 LRU
        缓存（``query_cache_size`` 条上限），命中时不调 SDK；并发相同文本
        走单飞共享结果；批量（长度 >1）不查不写缓存（写入侧恒走并发直编）；
        ``query_cache_size=0`` 禁用缓存。返回的向量均为全新可变结构，调用方
        修改返回值不污染缓存。

        Args:
            texts: 单条文本或文本列表。
        Returns:
            二元组：第一项为 L2 归一化稠密向量列表；第二项为
            ``{词元索引: 权重}`` 格式的稀疏向量列表。
        Raises:
            RuntimeError: 任一条编码失败或响应校验失败时抛出（整批失败）。
            ValueError: 未注入客户端且鉴权密钥为空时抛出。
        """
        if self._closed:
            raise RuntimeError("EmbeddingClient 已关闭，禁止继续编码")
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return [], []

        #   1. 单条文本走缓存 + 并发单飞路径（结果重建为全新 list/dict）。
        if len(texts) == 1:
            return self._encode_single(texts[0])

        #   2. 批量文本走共享线程池并发直编（信号量在 _embed_one 内统一限流）。
        started = time.monotonic()
        # workers：实际并发数，不超过配置上限与待编码条数。
        workers = min(self.max_workers, len(texts))
        futures = self._submit_batch(texts)
        wait(futures)
        results = [future.result() for future in futures]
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


# ===========六、模块导出与热加载注册==========
# 包级单例：进程内复用（构造不发网络请求、不校验密钥，首次编码惰性创建 SDK 客户端）
embedding_client = EmbeddingClient()


class _PendingReloadSnapshot:
    """保存待回滚的旧向量客户端状态（__slots__ 避免被配置快照提前覆盖）。"""

    __slots__ = ("snapshot",)

    def __init__(self) -> None:
        """初始化空快照占位。"""
        self.snapshot: dict | None = None


# _pending_reload_snapshot：最近一次 embedding 回调应用后的旧状态快照。
_pending_reload_snapshot = _PendingReloadSnapshot()


def _validate_embedding_reload(fresh_config, fresh_ontology_config) -> None:
    """热加载提交前预校验向量配置（非法时抛 ValueError 拒绝热加载）。

    Args:
        fresh_config: 新构造的共享 Config 实例。
        fresh_ontology_config: 新构造的本体配置或 None（本校验不使用）。
    Returns:
        None。
    Raises:
        ValueError: 向量配置字段非法时抛出。
    """
    validate_embedding_conf(fresh_config)


def _apply_embedding_config(conf) -> None:
    """配置热加载后刷新共享向量客户端参数并记录旧状态快照。

    Args:
        conf: 刷新后的共享配置实例。
    Returns:
        None。
    """
    _pending_reload_snapshot.snapshot = None
    _pending_reload_snapshot.snapshot = apply_embedding_config_state(
        embedding_client, conf
    )


def _rollback_embedding_config(old_config, old_ontology_config) -> None:
    """后续回调失败时按旧状态快照恢复共享向量客户端（不关闭旧资源）。

    Args:
        old_config: 已回滚的旧共享 Config 实例（本恢复使用快照）。
        old_ontology_config: 已回滚的旧本体配置（本恢复不使用）。
    Returns:
        None。
    Raises:
        RuntimeError: 回滚释放新资源失败时抛出。
    """
    snapshot = _pending_reload_snapshot.snapshot
    _pending_reload_snapshot.snapshot = None
    if snapshot is not None:
        restore_embedding_state(embedding_client, snapshot)


def _commit_embedding_config() -> None:
    """配置提交后释放被替换旧资源并清空 pending 快照。

    Returns:
        None。
    Raises:
        RuntimeError: 旧资源释放失败时抛出（配置不回滚，由事务层记录错误）。
    """
    snapshot = _pending_reload_snapshot.snapshot
    _pending_reload_snapshot.snapshot = None
    if snapshot is not None:
        release_embedding_pending(snapshot.get("pending_cleanup") or [])


def close_embedding_runtime() -> None:
    """关闭共享向量客户端并释放未提交的 pending 旧资源（lifespan 退出调用）。

    Returns:
        None。
    Raises:
        RuntimeError: 客户端或 pending 资源关闭失败时抛出（全部尝试后汇总）。
    """
    snapshot = _pending_reload_snapshot.snapshot
    _pending_reload_snapshot.snapshot = None
    close_embedding_client_with_pending(embedding_client, snapshot)


register_reload_callback(
    _apply_embedding_config,
    rollback=_rollback_embedding_config,
    commit=_commit_embedding_config,
)
register_reload_validator(_validate_embedding_reload)


if __name__ == "__main__":
    # sample_texts：用于人工观察编码结果的示例文本列表。
    sample_texts = ["冷链物流的定义是什么？", "采购管理规范对供应商准入的要求"]
    dense_vectors, sparse_vectors = embedding_client.encode(sample_texts)
    print("向量模型:", embedding_client.model)
    print("稠密向量维度:", len(dense_vectors[0]), "数量:", len(dense_vectors))
    print("首条稀疏向量非零项数:", len(sparse_vectors[0]))
