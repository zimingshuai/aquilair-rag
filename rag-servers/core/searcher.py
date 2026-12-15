"""检索力学层：双向量编码、Milvus 混合检索与父块去重。

主要 Input：查询文本或双向量、过滤表达式与召回参数。
主要 Output：混合检索命中列表或去重后的父块候选。

检索侧统一门面——回答「怎么搜、怎么归并、怎么打分」：
- 检索走 ``MilvusClient`` 接口（``vector_store.get_client()``），度量方式
  直接取 config（稠密索引固定 AUTOINDEX，无存量索引错配问题）

- 涉及配置项及修改位置见 README「配置速查表」:
（[embedding] 向量服务、[retrieval] 召回权重段）。

api 层与后续 RAGAS 评估可直接复用。
"""

from base.config import Config
from base.create_logger import logger
from core.embedding_client import embedding_client
from core.hybrid_search import execute_hybrid_search, make_fusion_ranker
from core.vector_schema import HYBRID_OUTPUT_FIELDS
from core.vector_store import vector_store


# ===========一、模块常量==========
# RECORD_META_FIELDS：父块候选随行透传的溯源字段。``title`` 供 records
# 顶层标题使用（``content_hash`` 可用于比对命中子块与 Milvus 集合记录的同一性。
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
    """面向向量库的检索工具集。
    Input:
        ``Config`` 的召回权重与融合策略配置。
    Return:
        提供文本/向量两级混合检索与父块去重能力。
    """

    def __init__(self) -> None:
        """装配协作组件的包级单例并读取检索配置。
        Returns:
            None。
        """
        config = Config()
        self.logger = logger
        self.embedding_client = embedding_client
        # vector_store 借用其 get_client() 客户端、集合名与连接生命周期。
        self.vector_store = vector_store

        # 检索属性（config.ini [retrieval] 段）：度量方式与稠密:稀疏融合策略。
        self.metric_type = config.METRIC_TYPE
        self.fusion_strategy = config.FUSION_STRATEGY
        self.dense_weight = config.DENSE_WEIGHT
        self.sparse_weight = config.SPARSE_WEIGHT
        self.rrf_k = config.RRF_K

    # ===========二 1、混合检索==========
    def _fusion_ranker(self):
        """按配置构造粗排融合器（委托共享函数 ``core/hybrid_search.py``）。

        Returns:
            ``RRFRanker(rrf_k)``（rrf 策略）或 WeightedRanker(稠密权重, 稀疏权重)``（weighted 策略，未知配置值亦回退此默认）。
        """
        return make_fusion_ranker(
            self.fusion_strategy, self.dense_weight, self.sparse_weight, self.rrf_k
        )

    def hybrid_search(
        self,
        dense_vec: list[float],
        sparse_dict: dict[int, float],
        top_k: int,
        expr: str | None = None,
        recall_ratio: int = 3,
        group_by_field: str | None = None,
    ) -> list[dict]:
        """执行 稠密与稀疏向量 混合检索（力学委托 ``core/hybrid_search.py``）。

        Args:
            dense_vec: 查询的稠密向量（``DENSE_DIM`` 维）。
            sparse_dict: ``{词元索引: 权重}`` 格式的查询稀疏向量。
            top_k: 目标返回数量。
            expr: 可选的 Milvus 标量过滤表达式。
            recall_ratio: 初始召回数量相对 ``top_k`` 的倍数；
                传 ``group_by_field`` 时该数量语义变为「服务端分组组数」。
            group_by_field: 可选的服务端分组字段（如 ``parent_id``）；
                提供时 Milvus 每组只返回分值最佳的 1 条。
        Returns:
            命中列表:``id`` 为分块主键，``score``: 为混合检索分数，``entity``: 包含文本、父块和溯源元数据。
        Raises:
            Exception: Milvus 检索失败时透传客户端异常；调用前需已完成``vector_store.connect()`` 与集合初始化。
        """
        limit = max(top_k * recall_ratio, top_k)
        # 请求构造、hybrid_search 调用与命中解析委托共享函数：
        # 本体元数据集合等第二个 Milvus 集合复用同一套检索力学。
        return execute_hybrid_search(
            client=self.vector_store.get_client(),
            collection_name=self.vector_store.collection_name,
            dense_vec=dense_vec,
            sparse_vec=sparse_dict,
            limit=limit,
            expr=expr,
            output_fields=HYBRID_OUTPUT_FIELDS,
            metric_type=self.metric_type,
            fusion_strategy=self.fusion_strategy,
            dense_weight=self.dense_weight,
            sparse_weight=self.sparse_weight,
            rrf_k=self.rrf_k,
            group_by_field=group_by_field,
        )

    def search(
        self, query_text: str, expr: str, limit: int, group_by_field: str | None = None
    ) -> list[dict]:
        """对查询文本做向量编码后执行混合检索。

        Args:
            query_text: 用于编码与检索的文本（可能是策略改写产物）。
            expr: Milvus 标量过滤表达式（由上层构造）。
            limit: 召回数量上限。
            group_by_field: 可选的服务端分组字段（如 ``parent_id``），
                透传 ``hybrid_search``。
        Returns:
            混合检索命中列表（``id``/``score``/``entity`` 字典）。
        Raises:
            Exception: 查询向量编码失败时记录错误日志后原样向上抛出；
                Milvus 检索失败时透传客户端异常。编码失败不做「返回空
                列表」降级，由 MCP 门面 ``_safe_call`` 捕获并转结构化
                error（评估侧逐条 try/except 兜底），调用方须可处理异常。
        """
        try:
            dense_vectors, sparse_vectors = self.embedding_client.encode([query_text])
        except Exception as exc:
            self.logger.error("====查询向量编码失败==: %s", exc)
            raise
        return self.hybrid_search(
            dense_vectors[0],
            sparse_vectors[0],
            top_k=limit,
            expr=expr,
            recall_ratio=1,
            group_by_field=group_by_field,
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


# ===========三、模块导出==========
# 包级单例
searcher = Searcher()
