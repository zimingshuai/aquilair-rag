"""验证检索编排的分数契约、阈值过滤与子查询召回预算。

主要 Input：伪造的父块候选与子查询召回结果。
主要 Output：records 分数落在 0~1、阈值逐条过滤、子查询预算分摊与
服务端分组参数透传的验证结果。

覆盖口径：融合分归一化到 Dify 要求的 0~1（候选由上游保证降序，
``_build_records`` 不再重复排序）；``score_threshold`` 过滤不在首个低分处
break；子查询策略每路按 ``ceil(limit / 子问题数)`` 分摊预算、线程池并发
执行且合并结果与顺序版一致、任一路异常原样向上抛出；所有召回路径都
透传 ``group_by_field="parent_id"``（服务端按父块分组）。
"""

import pytest
from core.rag_system import (
    GROUP_BY_PARENT_FIELD,
    SCORE_SOURCE_FUSION,
    rag_system,
)


# ===========一、测试辅助==========
def _parent(parent_id: str, fusion_score: float) -> dict:
    """构造一个父块候选。

    Args:
        parent_id: 父块标识。
        fusion_score: 混合检索融合分。
    Returns:
        与 ``searcher.dedupe_parents`` 输出同构的候选字典。
    """
    return {
        "parent_id": parent_id,
        "content": f"内容-{parent_id}",
        "fusion_score": fusion_score,
        "metadata": {"doc_id": "d1", "title": "标准文档", "knowledge_id": "kb"},
    }


# ===========二、分数契约==========
def test_fusion_scores_are_normalized_in_order() -> None:
    """验证候选按融合分降序传入时，归一化保持顺序且落在 0~1。

    候选按融合分降序构造（上游契约：直接检索路来自 Milvus 服务端排序，
    子查询路经 merge_hits 重排）；融合分刻意超出 1（加权权重和 1.7 的
    真实量级）。

    Returns:
        None；断言失败说明分数不满足 Dify 0~1 契约。
    """
    parents = [_parent("p2", 1.6), _parent("p3", 0.8), _parent("p1", 0.4)]
    records = rag_system._build_records(parents, top_k=3, score_threshold=None)

    assert [record["metadata"]["parent_id"] for record in records] == [
        "p2",
        "p3",
        "p1",
    ]
    scores = [record["score"] for record in records]
    assert all(0.0 <= score <= 1.0 for score in scores)
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == 1.0
    assert all(
        record["metadata"]["score_source"] == SCORE_SOURCE_FUSION for record in records
    )


def test_normalize_scores_edge_cases() -> None:
    """验证归一化对空列表、全零与负分的处理。

    Returns:
        None；断言失败时由 pytest 报告越界或异常取值。
    """
    assert rag_system._normalize_scores([]) == []
    assert rag_system._normalize_scores([0.0, 0.0]) == [0.0, 0.0]
    # 负分（L2 体系下可能出现）先截到 0，不产生负 score。
    assert rag_system._normalize_scores([2.0, -1.0]) == [1.0, 0.0]


# ===========三、阈值过滤==========
def test_score_threshold_filters_each_record() -> None:
    """验证阈值过滤按归一化融合分进行，低于阈值的记录被丢弃。

    Returns:
        None；断言失败说明阈值过滤失效或误丢合格记录。
    """
    parents = [_parent("p1", 1.0), _parent("p2", 0.4), _parent("p3", 0.2)]
    records = rag_system._build_records(parents, top_k=3, score_threshold=0.5)
    assert [record["metadata"]["parent_id"] for record in records] == ["p1"]
    assert [record["score"] for record in records] == [1.0]


def test_empty_parents_return_empty_records() -> None:
    """验证无候选时返回空 records（Dify 约定 ``{"records": []}``）。

    Returns:
        None；断言失败说明空结果路径异常。
    """
    assert rag_system._build_records([], top_k=3, score_threshold=None) == []


# ===========四、子查询召回预算与服务端分组==========
def test_sub_query_budget_is_split_across_sub_queries(monkeypatch) -> None:
    """验证每个子问题分摊 ``ceil(limit / 子问题数)`` 的召回预算。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；断言失败说明 recall_ratio 对子查询策略仍不起作用。
    """
    monkeypatch.setattr(
        rag_system.llm, "generate", lambda prompt: "子问题一\n子问题二\n子问题三"
    )
    # requested：记录每路实际请求的（召回条数, 分组字段）。
    requested: list[tuple[int, str | None]] = []

    def _fake_search(
        query_text: str, expr: str, limit: int, group_by_field: str | None = None
    ) -> list[dict]:
        """记录召回预算并按预算返回同等数量的伪命中。

        Args:
            query_text: 子问题文本。
            expr: 过滤表达式。
            limit: 该路的召回预算。
            group_by_field: 服务端分组字段。
        Returns:
            长度为 ``limit`` 的伪命中列表。
        """
        requested.append((limit, group_by_field))
        return [
            {
                "id": f"{query_text}-{index}",
                "score": 0.5,
                "entity": {"parent_id": f"p-{query_text}-{index}"},
            }
            for index in range(limit)
        ]

    monkeypatch.setattr(rag_system.searcher, "search", _fake_search)
    hits = rag_system._retrieve_with_sub_queries("原始查询", "expr", limit=9)

    assert requested == [
        (3, GROUP_BY_PARENT_FIELD),
        (3, GROUP_BY_PARENT_FIELD),
        (3, GROUP_BY_PARENT_FIELD),
    ]
    assert len(hits) == 9


def test_sub_query_budget_rounds_up(monkeypatch) -> None:
    """验证预算向上取整，保证合并后候选量不少于 limit。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；断言失败说明 top_k=5 时可能返回不足 5 条。
    """
    monkeypatch.setattr(rag_system.llm, "generate", lambda prompt: "问一\n问二\n问三")
    requested: list[tuple[int, str | None]] = []

    def _fake_search(
        query_text: str, expr: str, limit: int, group_by_field: str | None = None
    ) -> list[dict]:
        """仅记录召回预算。

        Args:
            query_text: 子问题文本。
            expr: 过滤表达式。
            limit: 该路的召回预算。
            group_by_field: 服务端分组字段。
        Returns:
            空命中列表。
        """
        requested.append((limit, group_by_field))
        return []

    monkeypatch.setattr(rag_system.searcher, "search", _fake_search)
    rag_system._retrieve_with_sub_queries("原始查询", "expr", limit=5)
    assert requested == [(2, GROUP_BY_PARENT_FIELD)] * 3


def test_sub_query_falls_back_to_direct_search(monkeypatch) -> None:
    """验证子问题拆分失败时回退原始查询直接检索（带服务端分组）。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；断言失败说明降级路径不可用。
    """

    def _raise(prompt: str) -> str:
        """模拟 LLM 调用失败。

        Args:
            prompt: 提示词。
        Returns:
            不返回，直接抛出异常。
        """
        raise RuntimeError("LLM 401")

    monkeypatch.setattr(rag_system.llm, "generate", _raise)
    calls: list[tuple[str, int, str | None]] = []
    monkeypatch.setattr(
        rag_system.searcher,
        "search",
        lambda query_text, expr, limit, group_by_field=None: calls.append(
            (query_text, limit, group_by_field)
        )
        or [],
    )
    rag_system._retrieve_with_sub_queries("原始查询", "expr", limit=7)
    assert calls == [("原始查询", 7, GROUP_BY_PARENT_FIELD)]


def test_sub_query_concurrent_merge_matches_sequential(monkeypatch) -> None:
    """验证并发召回路径的合并结果与顺序执行逐条一致。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；断言失败说明并发化改变了多路合并的产物或顺序。
    """
    monkeypatch.setattr(rag_system.llm, "generate", lambda prompt: "问一\n问二\n问三")

    def _fake_search(
        query_text: str, expr: str, limit: int, group_by_field: str | None = None
    ) -> list[dict]:
        """按子问题返回可区分的伪命中。

        Args:
            query_text: 子问题文本。
            expr: 过滤表达式。
            limit: 该路的召回预算。
            group_by_field: 服务端分组字段。
        Returns:
            以子问题文本标记主键与父块的伪命中列表。
        """
        return [
            {
                "id": f"{query_text}-{index}",
                "score": 0.9 - index * 0.1,
                "entity": {"parent_id": f"p-{query_text}-{index}"},
            }
            for index in range(limit)
        ]

    monkeypatch.setattr(rag_system.searcher, "search", _fake_search)
    concurrent_hits = rag_system._retrieve_with_sub_queries("原始查询", "expr", limit=9)

    # 顺序版基线：同一 fake searcher 按子问题顺序逐路执行后合并。
    sub_queries = ["问一", "问二", "问三"]
    sequential_hits = rag_system.searcher.merge_hits(
        [_fake_search(sub_query, "expr", 3, "parent_id") for sub_query in sub_queries]
    )

    assert [(hit["id"], hit["score"]) for hit in concurrent_hits] == [
        (hit["id"], hit["score"]) for hit in sequential_hits
    ]


def test_sub_query_route_error_propagates(monkeypatch) -> None:
    """验证子查询某一路检索异常时原样向上抛出（不吞不降级）。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；断言失败说明异常被静默吞掉或转为空结果。
    """
    monkeypatch.setattr(rag_system.llm, "generate", lambda prompt: "问一\n问二")

    def _fake_search(
        query_text: str, expr: str, limit: int, group_by_field: str | None = None
    ) -> list[dict]:
        """对任一路模拟向量服务故障。

        Args:
            query_text: 子问题文本。
            expr: 过滤表达式。
            limit: 该路的召回预算。
            group_by_field: 服务端分组字段。
        Raises:
            RuntimeError: 固定模拟服务不可用。
        """
        raise RuntimeError("向量服务不可用")

    monkeypatch.setattr(rag_system.searcher, "search", _fake_search)
    with pytest.raises(RuntimeError, match="向量服务不可用"):
        rag_system._retrieve_with_sub_queries("原始查询", "expr", limit=6)


def test_direct_strategy_passes_group_by_field(monkeypatch) -> None:
    """验证直接检索路径透传 ``group_by_field="parent_id"``。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；断言失败说明服务端分组未在直接检索路径生效。
    """
    monkeypatch.setattr(rag_system, "_select_strategy", lambda query: "direct")
    captured: dict = {}

    def _fake_search(
        query_text: str, expr: str, limit: int, group_by_field: str | None = None
    ) -> list[dict]:
        """记录直接检索的调用参数。

        Args:
            query_text: 查询文本。
            expr: 过滤表达式。
            limit: 召回预算。
            group_by_field: 服务端分组字段。
        Returns:
            空命中列表。
        """
        captured.update(
            {
                "limit": limit,
                "group_by_field": group_by_field,
                "query_text": query_text,
            }
        )
        return []

    monkeypatch.setattr(rag_system.searcher, "search", _fake_search)
    hits = rag_system.retrieve_and_merge("原始查询", "expr", top_k=3)
    assert hits == []
    # recall_limit = top_k × recall_ratio = 3 × 3 = 9（语义为「分组组数」）。
    assert captured == {
        "limit": 9,
        "group_by_field": GROUP_BY_PARENT_FIELD,
        "query_text": "原始查询",
    }
