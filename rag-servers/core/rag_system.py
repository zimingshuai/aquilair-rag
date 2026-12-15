"""Dify 外部知识库检索编排：查询策略选择、改写调度与结果组装。
本服务只做检索，答案生成由 Dify Agent 完成

主要 Input：Dify 检索请求的 query、knowledge_id、top_k、score_threshold
和可选 metadata_condition。
主要 Output：按相关度降序的去重父块 records 列表（content/title/metadata/score）。

编排遵循设计文档 §6.1 检索流程与 §7.2 查询改写策略：
策略选择（可配置开关，LLM 失败回退直接检索）→ 按策略决定「拿什么文本去搜」→ 混合检索
召回（knowledge_id 隔离过滤）→ 父块归并 → 按融合分归一化排序 → 截断 top_k 并按分数阈值过滤。

职责边界（重要）：本模块是编排层，只回答「问什么、怎么问、结果怎么裁」，
不理解 Milvus 连接与检索力学细节；编码/混合检索/父块去重等检索力学统一委托 ``core/searcher.py``。

任何改写环节失败都降级到可用性最高的路径，链路不中断。
"""

import math
import time
from concurrent.futures import ThreadPoolExecutor

from base.config import Config
from base.create_logger import logger
from core.filters import FILTERABLE_FIELDS as _FILTERABLE_FIELDS
from core.filters import build_expr as _build_filter_expr
from core.hybrid_search import normalize_scores
from core.llm_client import llm_client as llm_client_instance
from core.prompts import RAGPrompts
from core.searcher import searcher as searcher_instance
from core.strategy_selector import (
    STRATEGY_BACKTRACKING,
    STRATEGY_DIRECT,
    STRATEGY_HYDE,
    STRATEGY_SUB_QUERY,
)
from core.strategy_selector import strategy_selector as strategy_selector_instance


# ===========一、编排常量==========
# FILTERABLE_FIELDS：兼容再导出——过滤白名单与 metadata_condition 翻译
# 已下沉 ``core/filters.py``（2026-08-27），此处保留名字供既有引用方使用。
FILTERABLE_FIELDS = _FILTERABLE_FIELDS
# SCORE_SOURCE_FUSION：records.metadata.score_source 取值，标明分数来自
# Milvus 混合检索融合分归一化（相对分，仅本次请求内可比）。
SCORE_SOURCE_FUSION = "fusion_normalized"
# GROUP_BY_PARENT_FIELD：服务端分组字段——检索下放 Milvus 按 parent_id
# 分组、每组只返回分值最佳的 1 条子块（客户端仍保留多路合并后去重）。
GROUP_BY_PARENT_FIELD = "parent_id"


# ===========二、检索编排==========
class RAGSystem:
    """面向 Dify 外部知识库协议的检索编排器。

    Input:
        ``Config`` 的检索参数，及 LLM、策略选择与检索器单例。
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
        # 协作组件：LLM 改写、策略选择与检索力学门面。
        self.llm = llm_client_instance
        self.strategy_selector = strategy_selector_instance
        self.searcher = searcher_instance
        # 编排参数：召回放大倍数、子查询上限与查询改写开关（设计文档 §7.2）。
        self.recall_ratio = max(self.conf.RECALL_RATIO, 1)
        self.max_sub_queries = self.conf.MAX_SUB_QUERIES
        self.query_rewrite_enabled = self.conf.QUERY_REWRITE_STRATEGY

    def retrieve(
        self,
        query: str,
        knowledge_id: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_condition: dict | None = None,
    ) -> list[dict]:
        """执行完整检索流水线并返回父块 records。

        Args:
            query: 用户检索查询。
            knowledge_id: 知识库标识（Milvus 过滤与溯源必带）。
            top_k: 返回条数；缺省用配置 ``retrieval_k``。
            score_threshold: 分数阈值（0~1，归一化融合分）；低于阈值的片段被丢弃。
            metadata_condition: 可选过滤条件，支持 Dify 结构化形态与平坦
                字典形态（翻译规则见 ``core/filters.py``）。
        Returns:
            records 列表，每项含 ``content``（父块全文）、``title``、
            ``metadata``（溯源信息）与 ``score``（0~1 相关度）。
        """
        start_time = time.time()
        final_k = top_k or self.conf.RETRIEVAL_K
        expr = self._build_expr(knowledge_id, metadata_condition)

        hits = self.retrieve_and_merge(query, expr, final_k)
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

    def retrieve_and_merge(self, query: str, expr: str, top_k: int) -> list[dict]:
        """按所选策略完成召回，返回未去重的子块命中列表。

        Args:
            query: 用户原始查询（策略选择与查询改写的输入）。
            expr: Milvus 标量过滤表达式。
            top_k: 目标返回数量（召回量按其放大）。
        Returns:
            混合检索命中列表（``id``/``score``/``entity`` 字典）。
        """
        recall_limit = max(top_k * self.recall_ratio, top_k)
        strategy = self._select_strategy(query)

        # 各策略统一走服务端按父块分组召回：recall_limit 语义为「分组组数」。
        if strategy == STRATEGY_HYDE:
            hits = self._retrieve_with_hyde(query, expr, recall_limit)
        elif strategy == STRATEGY_SUB_QUERY:
            hits = self._retrieve_with_sub_queries(query, expr, recall_limit)
        elif strategy == STRATEGY_BACKTRACKING:
            hits = self._retrieve_with_backtracking(query, expr, recall_limit)
        else:
            hits = self.searcher.search(
                query, expr, recall_limit, group_by_field=GROUP_BY_PARENT_FIELD
            )

        self.logger.info("====策略 '%s' 召回完成==: %s 个候选子块", strategy, len(hits))
        return hits

    # ===========三、策略实现==========
    def _select_strategy(self, query: str) -> str:
        """按配置开关决定是否走 LLM 策略选择。

        Args:
            query: 用户原始查询。
        Returns:
            策略名称；开关关闭时恒为「直接检索」。
        """
        if not self.query_rewrite_enabled:
            return STRATEGY_DIRECT
        return self.strategy_selector.select_strategy(query)

    def _retrieve_with_hyde(self, query: str, expr: str, limit: int) -> list[dict]:
        """假设问题检索：先生成假设答案，再以假设答案召回。

        Args:
            query: 用户原始查询。
            expr: Milvus 标量过滤表达式。
            limit: 召回数量上限。
        Returns:
            命中列表；改写失败时回退原始查询直接检索。
        """
        self.logger.info("使用 假设问题检索")
        try:
            hypothetical = self.llm.generate(
                RAGPrompts.hyde_prompt().format(query=query)
            ).strip()
            self.logger.info("====HyDE 假设答案==: %s", hypothetical[:100])
            search_text = hypothetical
        except Exception as exc:
            self.logger.warning("====HyDE 改写失败，回退直接检索==: %s", exc)
            search_text = query
        return self.searcher.search(
            search_text, expr, limit, group_by_field=GROUP_BY_PARENT_FIELD
        )

    def _retrieve_with_sub_queries(
        self, query: str, expr: str, limit: int
    ) -> list[dict]:
        """子查询检索：拆分子问题分别召回后合并。

        每路分摊召回预算 ``ceil(limit / 子问题数)``，保证合并去重后仍有
        ≥limit 个候选（recall_ratio 因此对子查询策略同样生效）。

        Args:
            query: 用户原始查询。
            expr: Milvus 标量过滤表达式。
            limit: 整体召回数量上限。
        Returns:
            按 chunk id 去重、按融合分降序的合并命中列表；
            拆分失败时回退原始查询直接检索。
        Raises:
            Exception: 任一路检索失败时原样向上抛出（不吞异常，由 MCP
                门面转结构化错误），不做静默降级。
        """
        self.logger.info("使用 子查询检索")
        try:
            raw_output = self.llm.generate(
                RAGPrompts.subquery_prompt().format(query=query)
            )
            sub_queries = [
                line.strip() for line in raw_output.splitlines() if line.strip()
            ][: self.max_sub_queries]
        except Exception as exc:
            self.logger.warning("====子查询拆分失败，回退直接检索==: %s", exc)
            sub_queries = []

        if not sub_queries:
            return self.searcher.search(
                query, expr, limit, group_by_field=GROUP_BY_PARENT_FIELD
            )

        self.logger.info("====子问题列表==: %s", sub_queries)
        # per_query：每个子问题的召回预算，向上取整避免总量不足 limit。
        per_query = max(1, math.ceil(limit / len(sub_queries)))
        #   1. 子问题互相独立，线程池并发召回缩短多路总时延：
        #      pool.map 保序，结果顺序与子问题列表一致；任一路抛出的
        #      异常经 map 向上传递，不吞不降级。
        #   2. 每路按父块分组召回；合并后同一父块可能跨路再现，
        #      由 retrieve() 的 dedupe_parents 做客户端去重。
        with ThreadPoolExecutor(max_workers=len(sub_queries)) as pool:
            groups = list(
                pool.map(
                    lambda sub_query: self.searcher.search(
                        sub_query, expr, per_query, group_by_field=GROUP_BY_PARENT_FIELD
                    ),
                    sub_queries,
                )
            )
        return self.searcher.merge_hits(groups)

    def _retrieve_with_backtracking(
        self, query: str, expr: str, limit: int
    ) -> list[dict]:
        """回溯问题检索：先简化问题，再以简化问题召回。

        Args:
            query: 用户原始查询。
            expr: Milvus 标量过滤表达式。
            limit: 召回数量上限。
        Returns:
            命中列表；简化失败时回退原始查询直接检索。
        """
        self.logger.info("使用 回溯问题检索")
        try:
            simplified = self.llm.generate(
                RAGPrompts.backtracking_prompt().format(query=query)
            ).strip()
            self.logger.info("====回溯简化问题==: %s", simplified)
            search_text = simplified
        except Exception as exc:
            self.logger.warning("====回溯简化失败，回退直接检索==: %s", exc)
            search_text = query
        return self.searcher.search(
            search_text, expr, limit, group_by_field=GROUP_BY_PARENT_FIELD
        )

    # ===========四、结果排序与组装==========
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
            ``SCORE_SOURCE_FUSION``。融合分归一化到 0~1 以满足 Dify 协议
            （融合分原始尺度取决于策略：加权权重和可 >1，RRF 约 1/(k+rank)，
            都不落在 0~1）。
        """
        if not parents:
            self.logger.warning("====没有检索到相似文档，返回空结果==")
            return []

        # 候选已由上游保证按融合分降序：直接检索路来自 Milvus 服务端
        # 排序，子查询路经 merge_hits 重排，dedupe_parents 保持原序；
        # 此处只做归一化与逐条过滤，不再重复排序。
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

    # ===========五、过滤表达式构造==========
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


# ===========六、模块导出==========
# 包级单例
rag_system = RAGSystem()


if __name__ == "__main__":
    # 调试入口：检索力学经 searcher 落到 vector_store，连接约定同 sync_service；
    # LLM 未配置 Key 时策略选择自动回退直接检索。
    from core.vector_store import vector_store

    vector_store.connect()
    vector_store.create_collection_if_not_exists()
    results = rag_system.retrieve(
        "冷链运输过程中温度有什么要求？",
        knowledge_id=rag_system.conf.DEFAULT_KNOWLEDGE_ID,
    )
    for record in results:
        print(f"[{record['score']}] {record['title']} :: {record['content'][:80]}")
