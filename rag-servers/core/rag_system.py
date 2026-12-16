"""文档库检索编排：过滤表达式构造、统一检索调用与 records 组装。
本服务只做检索，答案生成由调用方智能体完成。

主要 Input：检索请求的 query、knowledge_id、top_k、score_threshold
和可选 metadata_condition。
主要 Output：按相关度降序的去重父块 records 列表（content/title/metadata/score）。

检索链路：查询编码 → 混合检索（稠密+稀疏）→ 过滤 → 融合排序 → 父块去重
→ 融合分归一化排序 → 截断 top_k 并按分数阈值过滤。

职责边界（重要）：本模块是文档库编排层，只回答「查哪个集合、怎么裁、
怎么组装」；编码与混合检索委托统一检索服务 ``pipeline/retriever.py``，
父块去重与溯源元数据委托 ``core/searcher.py``。编码或检索失败原样抛出，
不做静默降级。
"""

import time

from base.config import Config
from base.create_logger import logger
from core.filters import FILTERABLE_FIELDS as _FILTERABLE_FIELDS
from core.filters import build_expr as _build_filter_expr
from core.hybrid_search import normalize_scores
from core.searcher import searcher as searcher_instance
from core.vector_schema import HYBRID_OUTPUT_FIELDS
from core.vector_store import vector_store
from pipeline.retriever import RetrievalTarget
from pipeline.retriever import retrieval_service as retrieval_service_instance


# ===========一、编排常量==========
# FILTERABLE_FIELDS：兼容再导出——过滤白名单与 metadata_condition 翻译
# 已下沉 ``core/filters.py``（2026-08-27），此处保留名字供既有引用方使用。
FILTERABLE_FIELDS = _FILTERABLE_FIELDS
# SCORE_SOURCE_FUSION：records.metadata.score_source 取值，标明分数来自
# Milvus 混合检索融合分归一化（相对分，仅本次请求内可比）。
SCORE_SOURCE_FUSION = "fusion_normalized"
# GROUP_BY_PARENT_FIELD：服务端分组字段——检索下放 Milvus 按 parent_id
# 分组、每组只返回分值最佳的 1 条子块（客户端仍保留父块去重）。
GROUP_BY_PARENT_FIELD = "parent_id"


# ===========二、检索编排==========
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
        self.searcher = searcher_instance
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
            score_threshold: 分数阈值（0~1，归一化融合分）；低于阈值的片段被丢弃。
            metadata_condition: 可选过滤条件，支持结构化形态与平坦
                字典形态（翻译规则见 ``core/filters.py``）。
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
        records = self._build_records(parents, final_k, score_threshold)
        self.logger.info(
            "====检索完成==: 子块命中 %s → 去重父块 %s → 返回 %s 条，耗时 %.2fs",
            len(hits),
            len(parents),
            len(records),
            time.time() - start_time,
        )
        return records

    # ===========三、结果排序与组装==========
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
            ``SCORE_SOURCE_FUSION``。融合分归一化到 0~1 以满足调用方
            （融合分原始尺度取决于融合策略：加权权重和可 >1，RRF 约
            1/(k+rank)，都不落在 0~1）。
        """
        if not parents:
            self.logger.warning("====没有检索到相似文档，返回空结果==")
            return []

        # 候选已由上游保证按融合分降序（来自 Milvus 服务端融合排序，
        # dedupe_parents 保持原序）；此处只做归一化与逐条过滤，不再重复排序。
        paired = [(parent, parent["fusion_score"]) for parent in parents]
        ordered = [parent for parent, _ in paired]
        ordered_scores = self._normalize_scores([score for _, score in paired])

        records = []
        for parent, score in zip(ordered, ordered_scores):
            if len(records) >= top_k:
                break
            # 逐条过滤（不 break）：低分候选跳过后仍继续看后续候选，
            # 避免个别异常分数把后面的合格片段一起丢掉。
            if score_threshold is not None and score < score_threshold:
                continue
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
        return records

    @staticmethod
    def _normalize_scores(values: list[float]) -> list[float]:
        """把融合分线性压到 0~1（保序，最高分记为 1.0）。

        用最大值归一化而非 min-max：min-max 会把本批最低分强行打成 0，
        在候选数很少时（如 2 条）几乎必被 ``score_threshold`` 过滤掉。
        负分（L2 距离体系下可能出现）先截到 0。

        逻辑下沉共享函数 ``core/hybrid_search.py``，本方法保留为薄委托，
        维持既有内部引用（含测试直接调用）的签名不变。

        Args:
            values: 融合分列表（已按降序排列）。
        Returns:
            与输入等长、落在 0~1 的分数列表；全为非正数时返回全 0。
        """
        return normalize_scores(values)

    # ===========四、过滤表达式构造==========
    def _build_expr(self, knowledge_id: str, metadata_condition: dict | None) -> str:
        """构造知识库隔离 + 元数据过滤的完整表达式。

        翻译与校验已下沉 ``core/filters.py``：本方法保留为薄委托，
        维持 ``retrieve(...)`` 对内签名不变。

        Args:
            knowledge_id: 知识库标识（强制隔离条件）。
            metadata_condition: 可选过滤条件（结构化或平坦形态）。
        Returns:
            以 ``and`` 连接的 Milvus 过滤表达式；过滤组带括号防 or 串扰。
        """
        return _build_filter_expr(knowledge_id, metadata_condition)


# ===========五、模块导出==========
# 包级单例
rag_system = RAGSystem()


if __name__ == "__main__":
    # 调试入口：统一检索服务经 vector_store 取文档库客户端，连接约定同 sync_service。
    vector_store.connect()
    vector_store.create_collection_if_not_exists()
    results = rag_system.retrieve(
        "冷链运输过程中温度有什么要求？",
        knowledge_id=rag_system.conf.DEFAULT_KNOWLEDGE_ID,
    )
    for record in results:
        print(f"[{record['score']}] {record['title']} :: {record['content'][:80]}")
