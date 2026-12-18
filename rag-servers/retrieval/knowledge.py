"""文档库检索模块：父块去重、编排检索与共享查询服务入口。

主要 Input：检索请求的 query、knowledge_id、top_k、score_threshold、
可选 metadata_condition、doc_id，以及统一检索服务返回的子块命中列表。
主要 Output：按融合分归一化排序的去重父块 records 列表，与
``{knowledge_id, query, count, records}`` 共享服务返回字典。

本模块合并原编排层（RAGSystem）、后处理（父块去重与溯源元数据）与
查询服务（HTTP 检索端点与直接调用共用入口）：编码与混合检索委托
``retrieval.service``，检索失败原样抛出，不做静默降级。
"""

import time

from base.config import Config
from base.create_logger import logger
from retrieval.hybrid_search import normalize_scores
from retrieval.service import MAX_TOP_K, SCORE_SOURCE_FUSION, RetrievalTarget
from retrieval.service import retrieval_service as retrieval_service_instance
from retrieval.trace import current_trace, finish_trace, start_trace
from vector_store.collections import vector_store
from vector_store.filters import FILTERABLE_FIELDS as _FILTERABLE_FIELDS
from vector_store.filters import build_expr as _build_filter_expr
from vector_store.schemas import HYBRID_OUTPUT_FIELDS


# ===========一、模块常量==========
# config：应用配置单例（导入期即校验 config.ini）。
config = Config()
# DEFAULT_KNOWLEDGE_ID：当前单库部署的默认知识库标识。
DEFAULT_KNOWLEDGE_ID = config.DEFAULT_KNOWLEDGE_ID
# FILTERABLE_FIELDS：兼容再导出——过滤白名单与 metadata_condition 翻译
# 定义在 ``vector_store/filters.py``。
FILTERABLE_FIELDS = _FILTERABLE_FIELDS
# GROUP_BY_PARENT_FIELD：服务端分组字段——检索下放 Milvus 按 parent_id
# 分组、每组只返回分值最佳的 1 条子块（客户端仍保留父块去重）。
GROUP_BY_PARENT_FIELD = "parent_id"
# RECORD_META_FIELDS：父块候选随行透传的溯源字段。
RECORD_META_FIELDS = (
    "knowledge_id",
    "doc_id",
    "object_key",
    "source",
    "title",
    "content_hash",
)
# _milvus_ready：Milvus 懒连接标记（首用连接，幂等；进程内共享）。
_milvus_ready = False


# ===========二、父块去重与溯源元数据==========
class Searcher:
    """文档库检索结果后处理（父块去重与溯源元数据）。

    Input:
        无（纯无状态工具集）。
    Return:
        通过静态方法 ``dedupe_parents(hits)`` 返回父块候选列表。
    """

    @staticmethod
    def dedupe_parents(hits: list[dict]) -> list[dict]:
        """把子块命中按 parent_id 去重为父块候选（保持融合分序）。

        Args:
            hits: 混合检索命中列表（已按融合分降序）。
        Returns:
            父块候选列表：``parent_id``/``content``/``fusion_score``/
            ``metadata``；父块内容缺失时回退子块文本。``metadata`` 除
            ``RECORD_META_FIELDS`` 外还带 ``chunk_id``——触发该父块入选的
            子块主键。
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


# searcher：父块去重器包级单例。
searcher = Searcher()


# ===========三、Milvus 懒就绪==========
def _ensure_milvus() -> None:
    """确保文档库 Milvus 已连接且集合就绪（幂等，失败透传异常）。

    Returns:
        None。
    Raises:
        Exception: Milvus 连接或集合准备失败时透传客户端异常。
    """
    global _milvus_ready
    if _milvus_ready:
        return
    vector_store.connect()
    vector_store.create_collection_if_not_exists()
    _milvus_ready = True


# ===========四、检索编排==========
class RAGSystem:
    """面向通用 RAG 调用方的文档库检索编排器。

    Input:
        ``Config`` 的检索参数、统一检索服务与文档库父块去重器单例。
    Return:
        ``retrieve(...)`` 返回按融合分归一化排序的父块 records 列表。
    """

    def __init__(self) -> None:
        """装配配置与各协作组件的包级单例。

        Returns:
            None。
        """
        self.conf = Config()
        self.logger = logger
        # 协作组件：统一检索服务（编码+混合检索）与文档库父块去重器。
        self.retrieval_service = retrieval_service_instance
        self.searcher = searcher
        # 编排参数：召回放大倍数（设计文档 §7.2）。
        self.recall_ratio = max(self.conf.RECALL_RATIO, 1)

    def retrieve(
        self,
        query: str,
        knowledge_id: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_condition: dict | None = None,
    ) -> list[dict]:
        """执行完整文档库检索流水线并返回父块 records。

        Args:
            query: 用户检索查询。
            knowledge_id: 知识库标识（Milvus 过滤与溯源必带）。
            top_k: 返回条数；缺省用配置 ``retrieval_k``。
            score_threshold: 分数阈值（0~1，归一化融合分）。
            metadata_condition: 可选过滤条件（结构化或平坦字典形态）。
        Returns:
            records 列表，每项含 ``content``（父块全文）、``title``、
            ``metadata``（溯源信息）与 ``score``（0~1 相关度）。
        """
        start_time = time.time()
        final_k = top_k or self.conf.RETRIEVAL_K
        expr = self._build_expr(knowledge_id, metadata_condition)
        recall_limit = max(final_k * self.recall_ratio, final_k)
        # target：文档库集合检索目标（输出字段白名单与按 parent_id 服务端分组）。
        target = RetrievalTarget(
            client=vector_store.get_client(),
            collection_name=vector_store.collection_name,
            output_fields=tuple(HYBRID_OUTPUT_FIELDS),
            metric_type=self.conf.METRIC_TYPE,
            group_by_field=GROUP_BY_PARENT_FIELD,
        )
        hits = self.retrieval_service.retrieve(
            query, target, limit=recall_limit, expr=expr
        )
        parents = self.searcher.dedupe_parents(hits)
        trace = current_trace()
        if trace is not None:
            trace.add_stage(
                "dedupe",
                raw_hits=len(hits),
                parents=len(parents),
                parent_ids=[parent.get("parent_id") for parent in parents],
                child_ids=[hit.get("id") for hit in hits],
            )
        records = self._build_records(parents, final_k, score_threshold)
        self.logger.info(
            "====检索完成==: 子块命中 %s → 去重父块 %s → 返回 %s 条，耗时 %.2fs",
            len(hits),
            len(parents),
            len(records),
            time.time() - start_time,
        )
        return records

    # ===========五、结果排序与组装==========
    def _build_records(
        self,
        parents: list[dict],
        top_k: int,
        score_threshold: float | None,
    ) -> list[dict]:
        """归一化融合分并组装最终 records（候选须已按融合分降序）。

        Args:
            parents: 去重后的父块候选（已按 ``fusion_score`` 降序）。
            top_k: 返回条数上限。
            score_threshold: 可选分数阈值（归一化后的融合分 0~1）。
        Returns:
            按 ``score`` 降序的 records 列表；``metadata.score_source`` 恒为
            ``SCORE_SOURCE_FUSION``。
        """
        if not parents:
            trace = current_trace()
            if trace is not None:
                trace.add_stage(
                    "final",
                    top_k=top_k,
                    threshold=score_threshold,
                    returned=0,
                    kept=[],
                    dropped_threshold=[],
                    dropped_top_k=[],
                )
            self.logger.warning("====没有检索到相似文档，返回空结果==")
            return []

        # 候选已由上游保证按融合分降序（来自 Milvus 服务端融合排序，
        # dedupe_parents 保持原序）；此处只做归一化与逐条过滤，不再重复排序。
        paired = [(parent, parent["fusion_score"]) for parent in parents]
        ordered = [parent for parent, _ in paired]
        ordered_scores = self._normalize_scores([score for _, score in paired])

        records = []
        trace = current_trace()
        kept: list[dict] = []
        dropped_threshold: list[dict] = []
        dropped_top_k: list[dict] = []
        for parent, score in zip(ordered, ordered_scores):
            if len(records) >= top_k:
                dropped_top_k.append(
                    {"parent_id": parent.get("parent_id"), "score": round(score, 4)}
                )
                continue
            # 逐条过滤（不 break）：低分候选跳过后仍继续看后续候选。
            if score_threshold is not None and score < score_threshold:
                dropped_threshold.append(
                    {"parent_id": parent.get("parent_id"), "score": round(score, 4)}
                )
                continue
            kept.append(
                {"parent_id": parent.get("parent_id"), "score": round(score, 4)}
            )
            records.append(
                {
                    "content": parent["content"],
                    "title": parent["metadata"].get("title", ""),
                    "metadata": {
                        **parent["metadata"],
                        "parent_id": parent["parent_id"],
                        "score_source": SCORE_SOURCE_FUSION,
                    },
                    "score": round(score, 4),
                }
            )
        if trace is not None:
            trace.add_stage(
                "final",
                top_k=top_k,
                threshold=score_threshold,
                returned=len(records),
                kept=kept,
                dropped_threshold=dropped_threshold,
                dropped_top_k=dropped_top_k,
            )
        return records

    @staticmethod
    def _normalize_scores(values: list[float]) -> list[float]:
        """把融合分线性压到 0~1（薄委托 ``retrieval.hybrid_search``）。

        Args:
            values: 融合分列表（已按降序排列）。
        Returns:
            与输入等长、落在 0~1 的分数列表；全为非正数时返回全 0。
        """
        return normalize_scores(values)

    # ===========六、过滤表达式构造==========
    def _build_expr(self, knowledge_id: str, metadata_condition: dict | None) -> str:
        """构造知识库隔离 + 元数据过滤的完整表达式（薄委托 filters）。

        Args:
            knowledge_id: 知识库标识（强制隔离条件）。
            metadata_condition: 可选过滤条件（结构化或平坦形态）。
        Returns:
            以 ``and`` 连接的 Milvus 过滤表达式。
        """
        return _build_filter_expr(knowledge_id, metadata_condition)


# rag_system：文档库检索编排器包级单例。
rag_system = RAGSystem()


# ===========七、文档库检索共享服务==========
def search_knowledge(
    query: str,
    top_k: int = 3,
    score_threshold: float = 0.0,
    doc_id: str | None = None,
    knowledge_id: str | None = None,
) -> dict:
    """执行文档库检索：校验与钳制参数 → 组装过滤 → 委托检索编排层。

    Args:
        query: 检索查询文本（去空白后为空即报错）。
        top_k: 返回条数（钳制 1~MAX_TOP_K）。
        score_threshold: 相关度阈值（钳制 0~1；0 视为不过滤）。
        doc_id: 可选文档过滤，命中后仅返回该文档的片段。
        knowledge_id: 可选知识库标识；None 取配置默认知识库。
    Returns:
        ``{knowledge_id, query, count, records}``；records 含
        content/score/title/metadata 四元组。
    Raises:
        ValueError: 查询为空时抛出。
        Exception: Milvus 就绪或检索编排失败时透传。
    """
    if not query or not query.strip():
        raise ValueError("query 不能为空")
    final_top_k = min(max(int(top_k), 1), MAX_TOP_K)
    threshold = min(max(float(score_threshold or 0.0), 0.0), 1.0)
    condition = {"doc_id": doc_id} if doc_id else None
    target_knowledge_id = knowledge_id or DEFAULT_KNOWLEDGE_ID
    trace = start_trace(
        query,
        "knowledge",
        knowledge_id=target_knowledge_id,
        top_k=final_top_k,
        score_threshold=threshold,
        doc_id=doc_id,
    )
    try:
        _ensure_milvus()
        records = rag_system.retrieve(
            query,
            knowledge_id=target_knowledge_id,
            top_k=final_top_k,
            score_threshold=threshold if threshold > 0 else None,
            metadata_condition=condition,
        )
        return {
            "knowledge_id": target_knowledge_id,
            "query": query,
            "count": len(records),
            "records": records,
        }
    except Exception as exc:
        trace.set_error(exc)
        raise
    finally:
        finish_trace(trace)


# ===========八、模块调试入口==========
if __name__ == "__main__":
    # 调试入口：统一检索服务经 vector_store 取文档库客户端。
    vector_store.connect()
    vector_store.create_collection_if_not_exists()
    results = rag_system.retrieve(
        "冷链运输过程中温度有什么要求？",
        knowledge_id=rag_system.conf.DEFAULT_KNOWLEDGE_ID,
    )
    for record in results:
        print(f"[{record['score']}] {record['title']} :: {record['content'][:80]}")
