"""检索力学层：双向量编码、Milvus 混合检索、父块去重与重排。

主要 Input：查询文本或双向量、过滤表达式与召回参数。
主要 Output：混合检索命中列表、去重后的父块候选或重排分数列表。

检索侧统一门面——回答「怎么搜、怎么归并、怎么打分」：
- 查询期索引类型与度量方式取 ``vector_store.effective_dense_index()``，而非直接用 config——配置改了但还没重建时，不会把新参数（如 HNSW 的 ef、COSINE 度量）发给旧 IVF 索引

- 涉及配置项及修改位置见 README「配置速查表」:
（[embedding] 向量服务、[rerank] 重排服务、[retrieval] 召回权重段）。

api 层与后续 RAGAS 评估可直接复用。
"""

import time

import requests
from pymilvus import AnnSearchRequest, RRFRanker, WeightedRanker

from base.config import Config
from base.create_logger import logger
from core.embedding_client import embedding_client
from core.vector_schema import (
    HYBRID_OUTPUT_FIELDS,
    SPARSE_METRIC_TYPE,
    build_dense_search_param,
    compute_ivf_params,
)
from core.vector_store import vector_store


# ===========一、模块常量==========
# RECORD_META_FIELDS：父块候选随行透传的溯源字段。``title`` 供 records
# 顶层标题使用（``content_hash`` 用于比对命中子块与 PG 账本 chunk_map 的同一性。
RECORD_META_FIELDS = (
    "knowledge_id",
    "doc_id",
    "object_key",
    "source",
    "title",
    "content_hash",
)


# ===========二、检索器==========
class Searcher:
    """面向向量库与重排服务的检索工具集。
    Input:
        ``Config`` 的召回权重、IVF 开关与重排服务地址。
    Return:
        提供文本/向量两级混合检索、父块去重与重排打分能力。
    """

    def __init__(self) -> None:
        """装配协作组件的包级单例并读取检索配置。
        Returns:
            None。
        """
        config = Config()
        self.logger = logger
        self.embedding_client = embedding_client
        # vector_store 仅借用其 get_collection() 句柄与连接生命周期。
        self.vector_store = vector_store
      
        # 检索属性（config.ini [retrieval] 调参项）：度量方式、索引类型
        # （决定查询期参数构造）、稠密:稀疏融合策略与权重、IVF 动态开关。
        self.metric_type = config.METRIC_TYPE
        self.dense_index_type = config.DENSE_INDEX_TYPE
        self.fusion_strategy = config.FUSION_STRATEGY
        self.dense_weight = config.DENSE_WEIGHT
        self.sparse_weight = config.SPARSE_WEIGHT
        self.rrf_k = config.RRF_K
        self.hnsw_ef = config.HNSW_EF
        self.ivf_auto = config.IVF_AUTO
        self.nprobe = config.NPROBE
        self.ivf_rule = (
            config.IVF_LIST_SCALE,
            config.IVF_POINTS_PER_LIST,
            config.IVF_MAX_NLIST,
            config.NPROBE_RATIO,
        )
        self.cache_seconds = config.NPROBE_CACHE_SECONDS
        self.rerank_url = config.RERANK_URL
        self.rerank_timeout = config.RERANK_TIMEOUT_SECONDS
      
        # _nprobe_cache：动态 nprobe 缓存 (时间戳, nprobe)。
        self._nprobe_cache: tuple[float, int] | None = None
      
        # _index_cache：存量索引 (时间戳, (索引类型, 度量方式)) 缓存。
        self._index_cache: tuple[float, tuple[str, str]] | None = None

    # ===========二 1、混合检索==========
    def _fusion_ranker(self):
        """按配置 构造粗排融合器。
        Returns:
            ``RRFRanker(rrf_k)``（rrf 策略）或 WeightedRanker(稠密权重, 稀疏权重)``（weighted 策略，未知配置值亦回退此默认）。
        """
        if self.fusion_strategy == "rrf":
            return RRFRanker(k=self.rrf_k)
        return WeightedRanker(self.dense_weight, self.sparse_weight)

    def _query_nprobe(self, collection) -> int:
        """取当前生效的查询期 nprobe（60s 缓存）。
        Args:
            collection: 目标集合对象（动态模式下用于读实体规模）。
        Returns:
            查询期 nprobe 数值；手动模式直接返回配置值。
        """
        if not self.ivf_auto:
            return self.nprobe
        now = time.time()
        if self._nprobe_cache and now - self._nprobe_cache[0] < self.cache_seconds:
            return self._nprobe_cache[1]
        try:
            _, nprobe = compute_ivf_params(collection.num_entities, *self.ivf_rule)
        except Exception as exc:
            self.logger.warning("====读取实体数失败，nprobe 取配置值==: %s", exc)
            return self.nprobe
        self._nprobe_cache = (now, nprobe)
        return nprobe

    def _query_index(self) -> tuple[str, str]:
        """取查询期实际生效的 ``(索引类型, 度量方式)``（带缓存）。

        以存量索引真实参数为准：配置改了但尚未重建时，避免把新配置的
        查询参数发给旧索引（Milvus 会直接报 metric / param mismatch）。

        Returns:
            ``(index_type, metric_type)`` 二元组。
        """
        now = time.time()
        if self._index_cache and now - self._index_cache[0] < self.cache_seconds:
            return self._index_cache[1]
        effective = self.vector_store.effective_dense_index()
        if effective != (self.dense_index_type, self.metric_type):
            self.logger.warning(
                "====查询期按存量索引参数执行==: 存量 %s/%s ≠ 配置 %s/%s",
                effective[0],
                effective[1],
                self.dense_index_type,
                self.metric_type,
            )
        self._index_cache = (now, effective)
        return effective

    def hybrid_search(
        self,
        dense_vec: list[float],
        sparse_dict: dict[int, float],
        top_k: int,
        expr: str | None = None,
        recall_ratio: int = 3,
    ) -> list[dict]:
        """执行 稠密与稀疏向量 混合检索

        Args:
            dense_vec: 查询的 1024 维稠密向量。
            sparse_dict: ``{词元索引: 权重}`` 格式的查询稀疏向量。
            top_k: 目标返回数量。
            expr: 可选的 Milvus 标量过滤表达式。
            recall_ratio: 初始召回数量相对 ``top_k`` 的倍数。
        Returns:
            命中列表:``id`` 为分块主键，``score``: 为混合检索分数，``entity``: 包含文本、父块和溯源元数据。
        Raises:
            Exception: Milvus 检索失败时透传客户端异常；调用前需已完成``vector_store.connect()`` 与集合初始化。
        """
        collection = self.vector_store.get_collection()
        limit = max(top_k * recall_ratio, top_k)
      
        # 查询期参数按存量索引真实类型构造：IVF 族动态 nprobe，HNSW 用 ef，
        # FLAT 为空；度量方式同样取存量索引真实值。
        index_type, metric_type = self._query_index()
        dense_param = build_dense_search_param(
            index_type,
            limit,
            nprobe=(
                self._query_nprobe(collection) if index_type.startswith("IVF") else None
            ),
            hnsw_ef=self.hnsw_ef if index_type == "HNSW" else None,
        )

        dense_request = AnnSearchRequest(
            data=[dense_vec],
            anns_field="dense_vector",
            param={"metric_type": metric_type, **dense_param},
            limit=limit,
            expr=expr,
        )
        sparse_request = AnnSearchRequest(
            data=[sparse_dict],
            anns_field="sparse_vector",
            param={"metric_type": SPARSE_METRIC_TYPE},
            limit=limit,
            expr=expr,
        )

        ranker = self._fusion_ranker()
        search_kwargs = {
            "reqs": [dense_request, sparse_request],
            "limit": limit,
            "output_fields": HYBRID_OUTPUT_FIELDS,
        }
        try:
            # 新版 pymilvus 将融合器参数更名为 rerank
            search_results = collection.hybrid_search(rerank=ranker, **search_kwargs)
        except TypeError:
            # 兼容仍使用 ranker 参数名的旧版 pymilvus
            search_results = collection.hybrid_search(ranker=ranker, **search_kwargs)
        hits = []
        # merged_result：hybrid_search 只返回一组融合后的检索结果。
        merged_result = (
            search_results[0] if isinstance(search_results, list) else search_results
        )
        for hit in merged_result:
            entity = (
                hit.entity.to_dict() if hasattr(hit.entity, "to_dict") else hit.entity
            )
            hits.append({"id": hit.id, "score": hit.score, "entity": entity})
        return hits

    def search(self, query_text: str, expr: str, limit: int) -> list[dict]:
        """对任意[查询文本做 BGE-M3 编码后执行混合检索]。

        Args:
            query_text: 用于编码与检索的文本（可能是策略改写产物）。
            expr: Milvus 标量过滤表达式（由上层构造）。
            limit: 召回数量上限。
        Returns:
            混合检索命中列表（``id``/``score``/``entity`` 字典）；
            向量编码失败时返回空列表。
        """
        try:
            dense_vectors, sparse_vectors = self.embedding_client.encode([query_text])
        except Exception as exc:
            self.logger.error("====查询向量编码失败==: %s", exc)
            return []
        return self.hybrid_search(
            dense_vectors[0],
            sparse_vectors[0],
            top_k=limit,
            expr=expr,
            recall_ratio=1,
        )

    @staticmethod
    def merge_hits(hit_groups: list[list[dict]]) -> list[dict]:
        """合并多路（子查询/多策略）召回结果并按融合分重排序。

        同一子块被多路命中时保留最高分；跨路分数虽同尺度可比，但拼接
        顺序不保证全局降序，故统一重新排序，供下游按序去重父块。

        Args:
            hit_groups: 每路召回的命中列表。
        Returns:
            按 ``score`` 降序、按 ``id`` 去重后的命中列表。
        """
        best_by_id: dict[str, dict] = {}
        for index, hits in enumerate(hit_groups):
            for offset, hit in enumerate(hits):
                key = str(hit.get("id") or f"anonymous_{index}_{offset}")
                current = best_by_id.get(key)
                if current is None or float(hit.get("score") or 0.0) > float(
                    current.get("score") or 0.0
                ):
                    best_by_id[key] = hit
        return sorted(
            best_by_id.values(),
            key=lambda hit: float(hit.get("score") or 0.0),
            reverse=True,
        )

    @staticmethod
    def dedupe_parents(hits: list[dict]) -> list[dict]:
        """把子块命中按 parent_id 去重为父块候选（保持融合分序）。

        Args:
            hits: 混合检索命中列表（已按融合分降序）。
        Returns:
            父块候选列表：``parent_id``/``content``/``fusion_score``/
            ``metadata``；父块内容缺失时回退子块文本。``metadata`` 除
            ``RECORD_META_FIELDS`` 外还带 ``chunk_id``——触发该父块入选的
            子块主键，是「返回的父块因哪个子块被召回」的唯一线索。
        """
        parents: list[dict] = []
        seen_parent_ids: set[str] = set()
        for hit in hits:
            entity = hit.get("entity") or {}
            parent_id = entity.get("parent_id") or f"hit_{hit.get('id', len(parents))}"
            if parent_id in seen_parent_ids:
                continue
            seen_parent_ids.add(parent_id)
            metadata = {field: entity.get(field, "") for field in RECORD_META_FIELDS}
            metadata["chunk_id"] = str(hit.get("id") or "")
            parents.append(
                {
                    "parent_id": parent_id,
                    "content": entity.get("parent_content") or entity.get("text") or "",
                    "fusion_score": float(hit.get("score") or 0.0),
                    "metadata": metadata,
                }
            )
        return parents

    # ===========二 2、重排==========
    def rerank_scores(self, query: str, parents: list[dict]) -> list[float] | None:
        """调用 BGE-Reranker 服务给父块打分（TEI 已归一化 0~1）。

        Args:
            query: 用户原始查询（重排基准，非改写产物）。
            parents: 父块候选列表。
        Returns:
            与输入顺序对应的分数列表；服务调用失败**或响应格式异常**时
            返回 ``None``，由调用方回退融合分排序（链路不中断）。
        """
        try:
            response = requests.post(
                self.rerank_url,
                json={
                    "query": query,
                    "texts": [parent["content"] for parent in parents],
                    "truncate": True,
                },
                timeout=self.rerank_timeout,
            )
            response.raise_for_status()
            ranked_items = response.json()
        except Exception as exc:
            self.logger.warning("====重排服务失败，回退融合分排序==: %s", exc)
            return None
        return self._parse_rerank_items(ranked_items, len(parents))

    def _parse_rerank_items(self, ranked_items, count: int) -> list[float] | None:
        """解析重排响应为按输入顺序排列的分数列表。

        响应契约：``[{"index": i, "score": s}, ...]``。任何偏离（返回字典、
        缺字段、index 非整数、score 非数字）都视为服务异常并降级，
        不让格式问题打断整条检索链路。

        Args:
            ranked_items: 重排服务返回的已解析 JSON 对象。
            count: 送入重排的候选数量。
        Returns:
            长度为 ``count`` 的分数列表；格式异常时返回 ``None``。
        """
        if not isinstance(ranked_items, list):
            self.logger.warning(
                "====重排响应不是列表，回退融合分排序==: %s", type(ranked_items)
            )
            return None
        scores = [0.0] * count
        try:
            for item in ranked_items:
                index = int(item["index"])
                score = float(item["score"])
                if 0 <= index < count:
                    scores[index] = score
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            self.logger.warning("====重排响应格式异常，回退融合分排序==: %s", exc)
            return None
        return scores


# ===========三、模块导出==========
# 包级单例
searcher = Searcher()
