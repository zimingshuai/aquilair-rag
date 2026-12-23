"""统一检索服务：查询编码 → 混合检索（稠密+稀疏）→ 过滤 → 融合排序。

主要 Input：查询文本、检索目标 ``RetrievalTarget``（客户端、集合名、
输出字段与度量）、召回上限与可选标量过滤表达式。
主要 Output：融合排序后的命中列表（每项含 ``id``/``score``/``entity``）。

本模块只负责把查询编码成双向量并委托 ``retrieval.hybrid_search.execute_hybrid_search``
执行检索，不做结果裁剪或分数归一化（这些由检索编排层 ``retrieval/ontology.py`` 完成）。
"""

import time
from dataclasses import dataclass
from typing import Any

from base.config import register_reload_callback, shared_config
from base.create_logger import logger
from base.metrics import observe_retrieval_stage
from retrieval.hybrid_search import collect_path_hits, execute_hybrid_search
from retrieval.trace import current_trace
from vector_store.embedding_client import embedding_client


# ===========一、共享编排常量==========
# config：进程内共享配置（热加载后原地刷新）。
config = shared_config()
# MAX_TOP_K：单次返回条数防御上限（读取 config.ini [retrieval] max_top_k；
# 保留模块级别名兼容既有引用，热加载时同步更新）。
MAX_TOP_K = config.MAX_TOP_K
# SCORE_SOURCE_FUSION：records.metadata.score_source 取值，标明分数来自
# Milvus 混合检索融合分归一化（相对分，仅本次请求内可比）。
SCORE_SOURCE_FUSION = "fusion_normalized"


# ===========二、检索目标==========
@dataclass(frozen=True)
class RetrievalTarget:
    """描述一个待检索的 Milvus 集合及其检索参数。

    Input:
        client: 已连接的 ``MilvusClient`` 实例（或测试替身）。
        collection_name: 目标集合名。
        output_fields: 命中需要随行返回的字段名元组。
        metric_type: 稠密向量度量方式（IP / COSINE / L2）。
    Return:
        冻结的检索目标对象，供 ``RetrievalService.retrieve`` 使用。
    """

    client: Any  # MilvusClient（已连接）或测试替身
    collection_name: str  # 目标 Milvus 集合名
    output_fields: tuple[str, ...]  # 命中返回字段白名单
    metric_type: str  # 稠密向量度量方式
    bm25_field: str = ""  # BM25 稀疏向量字段名（空串表示该集合没有 BM25 第三路）


# ===========三、统一检索服务==========
class RetrievalService:
    """本体知识库的统一检索服务。

    Input:
        embedder: 双向量编码客户端；缺省使用项目包级单例。
        fusion_strategy: 融合策略名；缺省取 ``[retrieval]`` 配置。
        dense_weight: 稠密向量融合权重；缺省取 ``[retrieval]`` 配置。
        sparse_weight: 稀疏向量融合权重；缺省取 ``[retrieval]`` 配置。
        rrf_k: RRF 平滑常数；缺省取 ``[retrieval]`` 配置。
        trace_path_details: 是否采集分路召回明细写入 trace；缺省取
            ``[retrieval] trace_path_details``。
        bm25_enabled: 是否启用 BM25 第三路；缺省取 ``[retrieval] bm25_enabled``。
        bm25_weight: BM25 第三路融合权重（仅加权融合生效）；缺省取
            ``[retrieval] bm25_weight``。
    Return:
        提供 ``retrieve(...)``：编码查询并执行混合检索，返回融合排序命中。
    """

    def __init__(
        self,
        embedder: Any | None = None,
        fusion_strategy: str | None = None,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
        rrf_k: int | None = None,
        trace_path_details: bool | None = None,
        bm25_enabled: bool | None = None,
        bm25_weight: float | None = None,
    ) -> None:
        """装配编码客户端与融合参数（缺省值取自全局 ``[retrieval]`` 配置）。

        Args:
            embedder: 双向量编码客户端；None 时使用包级单例。
            fusion_strategy: 融合策略名；None 时取配置 ``FUSION_STRATEGY``。
            dense_weight: 稠密向量权重；None 时取配置 ``DENSE_WEIGHT``。
            sparse_weight: 稀疏向量权重；None 时取配置 ``SPARSE_WEIGHT``。
            rrf_k: RRF 平滑常数；None 时取配置 ``RRF_K``。
            trace_path_details: 是否采集分路召回明细；None 时取配置
                ``TRACE_PATH_DETAILS``。
            bm25_enabled: 是否启用 BM25 第三路；None 时取配置 ``BM25_ENABLED``。
            bm25_weight: BM25 第三路权重；None 时取配置 ``BM25_WEIGHT``。
        Returns:
            None。
        """
        # conf：全局共享配置，提供 [retrieval] 段缺省融合参数。
        conf = shared_config()
        self.logger = logger
        # embedder：双向量编码客户端（注入替身优先，否则用包级单例）。
        self.embedder = embedder if embedder is not None else embedding_client
        # _config_driven：记录哪些参数未显式注入（热加载时只刷新这些参数，
        # 显式构造参数保持调用方语义不被配置覆盖）。
        self._config_driven = {
            "fusion_strategy": fusion_strategy is None,
            "dense_weight": dense_weight is None,
            "sparse_weight": sparse_weight is None,
            "rrf_k": rrf_k is None,
            "trace_path_details": trace_path_details is None,
            "bm25_enabled": bm25_enabled is None,
            "bm25_weight": bm25_weight is None,
        }
        # 融合参数：显式入参优先，未传时回退全局 [retrieval] 段配置。
        self.fusion_strategy = (
            fusion_strategy if fusion_strategy is not None else conf.FUSION_STRATEGY
        )
        self.dense_weight = (
            dense_weight if dense_weight is not None else conf.DENSE_WEIGHT
        )
        self.sparse_weight = (
            sparse_weight if sparse_weight is not None else conf.SPARSE_WEIGHT
        )
        self.rrf_k = rrf_k if rrf_k is not None else conf.RRF_K
        # trace_path_details：是否在 trace 中记录稠密/稀疏分路召回明细。
        self.trace_path_details = (
            trace_path_details
            if trace_path_details is not None
            else conf.TRACE_PATH_DETAILS
        )
        # bm25_enabled / bm25_weight：BM25 第三路开关与权重（目标集合须有对应字段）。
        self.bm25_enabled = (
            bm25_enabled if bm25_enabled is not None else conf.BM25_ENABLED
        )
        self.bm25_weight = (
            bm25_weight if bm25_weight is not None else conf.BM25_WEIGHT
        )

    def apply_config(self, conf) -> None:
        """配置热加载后刷新由配置驱动的融合参数（显式注入参数保持不变）。

        Args:
            conf: 刷新后的共享配置实例。
        Returns:
            None。
        """
        if self._config_driven.get("fusion_strategy"):
            self.fusion_strategy = conf.FUSION_STRATEGY
        if self._config_driven.get("dense_weight"):
            self.dense_weight = conf.DENSE_WEIGHT
        if self._config_driven.get("sparse_weight"):
            self.sparse_weight = conf.SPARSE_WEIGHT
        if self._config_driven.get("rrf_k"):
            self.rrf_k = conf.RRF_K
        if self._config_driven.get("trace_path_details"):
            self.trace_path_details = conf.TRACE_PATH_DETAILS
        if self._config_driven.get("bm25_enabled"):
            self.bm25_enabled = conf.BM25_ENABLED
        if self._config_driven.get("bm25_weight"):
            self.bm25_weight = conf.BM25_WEIGHT

    def retrieve(
        self,
        query: str,
        target: RetrievalTarget,
        limit: int,
        expr: str | None = None,
    ) -> list[dict]:
        """编码查询文本并在目标集合内执行稠密+稀疏混合检索。

        Args:
            query: 待编码与检索的查询文本。
            target: 检索目标（客户端、集合名、输出字段、度量与分组字段）。
            limit: 单路召回数量上限（语义由调用方按 top_k 与放大倍数决定）。
            expr: 可选的 Milvus 标量过滤表达式。
        Returns:
            融合排序后的命中列表，每项含 ``id``/``score``/``entity``。
        Raises:
            Exception: 查询向量编码失败时记录中文错误日志后原样抛出；
                Milvus 检索失败时透传客户端异常（不吞、不降级）。
        """
        # trace：当前检索过程记录（直接调用且未开启 trace 时为 None）。
        trace = current_trace()
        #   1. 查询编码：一次编码同时取得稠密与稀疏向量。
        encode_started = time.perf_counter()
        try:
            dense_vectors, sparse_vectors = self.embedder.encode([query])
        except Exception as exc:
            encode_elapsed = time.perf_counter() - encode_started
            observe_retrieval_stage("encode", encode_elapsed)
            if trace is not None:
                trace.add_stage(
                    "encode",
                    error=f"{type(exc).__name__}: {str(exc)[:200]}",
                    elapsed_ms=round(encode_elapsed * 1000, 3),
                )
            self.logger.error("====查询向量编码失败==: %s", exc)
            raise
        encode_elapsed = time.perf_counter() - encode_started
        observe_retrieval_stage("encode", encode_elapsed)
        if trace is not None:
            trace.add_stage(
                "encode",
                elapsed_ms=round(encode_elapsed * 1000, 3),
                dense_dim=len(dense_vectors[0]),
                sparse_nonzero=len(sparse_vectors[0]),
            )
        #   2. 混合检索：过滤表达式与融合参数按目标与配置透传。
        # bm25_query：启用 BM25 且目标集合有 BM25 字段时，第三路用原始查询文本。
        bm25_query = query if (self.bm25_enabled and target.bm25_field) else None
        search_started = time.perf_counter()
        hits = execute_hybrid_search(
            client=target.client,
            collection_name=target.collection_name,
            dense_vec=dense_vectors[0],
            sparse_vec=sparse_vectors[0],
            limit=limit,
            expr=expr,
            output_fields=list(target.output_fields),
            metric_type=target.metric_type,
            fusion_strategy=self.fusion_strategy,
            dense_weight=self.dense_weight,
            sparse_weight=self.sparse_weight,
            rrf_k=self.rrf_k,
            bm25_query=bm25_query,
            bm25_field=target.bm25_field,
            bm25_weight=self.bm25_weight,
        )
        search_elapsed = time.perf_counter() - search_started
        observe_retrieval_stage("search", search_elapsed)
        search_stage = {
            "elapsed_ms": round(search_elapsed * 1000, 3),
            "collection": target.collection_name,
            "limit": limit,
            "returned": len(hits),
            "bm25": bm25_query is not None,
            "hits": [
                {"id": hit.get("id"), "raw_score": hit.get("score")}
                for hit in hits
            ],
        }
        if trace is not None and self.trace_path_details:
            path_started = time.perf_counter()
            try:
                search_stage["paths"] = collect_path_hits(
                    client=target.client,
                    collection_name=target.collection_name,
                    dense_vec=dense_vectors[0],
                    sparse_vec=sparse_vectors[0],
                    limit=limit,
                    expr=expr,
                    metric_type=target.metric_type,
                    bm25_query=bm25_query,
                    bm25_field=target.bm25_field,
                )
            except Exception as exc:
                # 分路明细是观测补充：采集失败不影响已完成的混合检索结果，
                # 失败原因写入 trace 的 paths_error 并记警告日志（不静默）。
                search_stage["paths_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                self.logger.warning("====分路召回明细采集失败==: %s", exc)
            path_elapsed = time.perf_counter() - path_started
            observe_retrieval_stage("path_details", path_elapsed)
            search_stage["paths_elapsed_ms"] = round(path_elapsed * 1000, 3)
        if trace is not None:
            trace.add_stage("search", **search_stage)
        return hits


# ===========四、模块导出==========
# retrieval_service：统一检索服务包级单例（默认编码器与全局配置）。
retrieval_service = RetrievalService()


def _apply_retrieval_config(conf) -> None:
    """配置热加载后刷新检索上限快照与共享检索服务参数。

    Args:
        conf: 刷新后的共享配置实例。
    Returns:
        None。
    """
    global MAX_TOP_K
    MAX_TOP_K = conf.MAX_TOP_K
    retrieval_service.apply_config(conf)


register_reload_callback(_apply_retrieval_config)


# ===========五、模块调试入口==========
if __name__ == "__main__":

    class _DemoEmbedder:
        """调试入口用编码器替身：返回固定双向量（不连真实向量服务）。"""

        def encode(self, texts: list[str]):
            """返回与输入条数对应的固定稠密与稀疏向量。

            Args:
                texts: 待编码文本列表。
            Returns:
                二元组（稠密向量列表、稀疏向量列表）。
            """
            return [[0.1, 0.2]], [{1: 0.5}]

    class _DemoClient:
        """调试入口用 Milvus 客户端替身：返回一条固定命中（不连真实 Milvus）。"""

        def hybrid_search(self, **kwargs):
            """忽略真实检索参数并返回固定命中。

            Args:
                kwargs: 共享检索力学传入的检索参数。
            Returns:
                MilvusClient 形状的两层命中列表。
            """
            return [[{"id": "demo-1", "distance": 0.9, "entity": {"name": "示例"}}]]

    # demo_target：调试入口使用的检索目标（假集合与假客户端）。
    demo_target = RetrievalTarget(
        client=_DemoClient(),
        collection_name="demo",
        output_fields=("name",),
        metric_type="IP",
    )
    print(retrieval_service.retrieve("库存风险金额", demo_target, limit=3))
