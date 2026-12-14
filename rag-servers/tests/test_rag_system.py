"""验证检索编排的分数契约、阈值过滤与子查询召回预算。

主要 Input：伪造的父块候选、重排结果与子查询召回结果。
主要 Output：records 分数落在 0~1、阈值逐条过滤、子查询预算分摊的验证结果。

覆盖审查提出的缺口：重排降级后融合分必须归一化到 Dify 要求的 0~1 且
重新排序；``score_threshold`` 过滤不再在首个低分处 break；子查询策略
每路按 ``ceil(limit / 子问题数)`` 分摊预算，使 recall_ratio 真正生效。
"""

from core.rag_system import SCORE_SOURCE_FUSION, SCORE_SOURCE_RERANK, rag_system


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
def test_records_keep_rerank_scores_and_mark_source(monkeypatch) -> None:
    """验证重排成功时按重排分降序并标注分数来源。

    Args:
        monkeypatch: pytest 提供的属性替换工具。
    Returns:
        None；断言失败时由 pytest 报告顺序或来源标记异常。
    """
    monkeypatch.setattr(
        rag_system.searcher, "rerank_scores", lambda query, parents: [0.2, 0.95]
    )
    records = rag_system._build_records(
        "查询", [_parent("p1", 1.5), _parent("p2", 0.1)], top_k=2, score_threshold=None
    )
    assert [record["score"] for record in records] == [0.95, 0.2]
    assert records[0]["metadata"]["score_source"] == SCORE_SOURCE_RERANK
    assert records[0]["metadata"]["parent_id"] == "p2"


def test_fusion_fallback_scores_are_normalized_and_reordered(monkeypatch) -> None:
    """验证重排失败时融合分归一化到 0~1 且重新按分数降序。

    候选顺序刻意乱序（模拟子查询按子问题追加的拼接结果），
    融合分刻意超出 1（加权权重和 1.7 的真实量级）。

    Args:
        monkeypatch: pytest 提供的属性替换工具。
    Returns:
        None；断言失败说明降级分数不满足 Dify 0~1 契约。
    """
    monkeypatch.setattr(
        rag_system.searcher, "rerank_scores", lambda query, parents: None
    )
    parents = [_parent("p1", 0.4), _parent("p2", 1.6), _parent("p3", 0.8)]
    records = rag_system._build_records("查询", parents, top_k=3, score_threshold=None)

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
def test_score_threshold_filters_each_record(monkeypatch) -> None:
    """验证阈值过滤逐条进行，不在首个低分处丢弃后续候选。

    重排服务可能给出非单调的分数序列（或分数并列），逐条过滤保证
    后面的合格片段仍能返回。

    Args:
        monkeypatch: pytest 提供的属性替换工具。
    Returns:
        None；断言失败说明合格片段被连带丢弃。
    """
    monkeypatch.setattr(
        rag_system.searcher,
        "rerank_scores",
        lambda query, parents: [0.9, 0.2, 0.75],
    )
    parents = [_parent("p1", 1.0), _parent("p2", 1.0), _parent("p3", 1.0)]
    records = rag_system._build_records("查询", parents, top_k=3, score_threshold=0.5)
    assert [record["metadata"]["parent_id"] for record in records] == ["p1", "p3"]


def test_empty_parents_return_empty_records() -> None:
    """验证无候选时返回空 records（Dify 约定 ``{"records": []}``）。

    Returns:
        None；断言失败说明空结果路径异常。
    """
    assert rag_system._build_records("查询", [], top_k=3, score_threshold=None) == []


# ===========四、子查询召回预算==========
def test_sub_query_budget_is_split_across_sub_queries(monkeypatch) -> None:
    """验证每个子问题分摊 ``ceil(limit / 子问题数)`` 的召回预算。

    Args:
        monkeypatch: pytest 提供的属性替换工具。
    Returns:
        None；断言失败说明 recall_ratio 对子查询策略仍不起作用。
    """
    monkeypatch.setattr(
        rag_system.llm, "generate", lambda prompt: "子问题一\n子问题二\n子问题三"
    )
    # requested_limits：记录每路实际请求的召回条数。
    requested_limits: list[int] = []

    def _fake_search(query_text: str, expr: str, limit: int) -> list[dict]:
        """记录召回预算并按预算返回同等数量的伪命中。

        Args:
            query_text: 子问题文本。
            expr: 过滤表达式。
            limit: 该路的召回预算。
        Returns:
            长度为 ``limit`` 的伪命中列表。
        """
        requested_limits.append(limit)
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

    assert requested_limits == [3, 3, 3]
    assert len(hits) == 9


def test_sub_query_budget_rounds_up(monkeypatch) -> None:
    """验证预算向上取整，保证合并后候选量不少于 limit。

    Args:
        monkeypatch: pytest 提供的属性替换工具。
    Returns:
        None；断言失败说明 top_k=5 时可能返回不足 5 条。
    """
    monkeypatch.setattr(rag_system.llm, "generate", lambda prompt: "问一\n问二\n问三")
    requested_limits: list[int] = []

    def _fake_search(query_text: str, expr: str, limit: int) -> list[dict]:
        """仅记录召回预算。

        Args:
            query_text: 子问题文本。
            expr: 过滤表达式。
            limit: 该路的召回预算。
        Returns:
            空命中列表。
        """
        requested_limits.append(limit)
        return []

    monkeypatch.setattr(rag_system.searcher, "search", _fake_search)
    rag_system._retrieve_with_sub_queries("原始查询", "expr", limit=5)
    assert requested_limits == [2, 2, 2]


def test_sub_query_falls_back_to_direct_search(monkeypatch) -> None:
    """验证子问题拆分失败时回退原始查询直接检索。

    Args:
        monkeypatch: pytest 提供的属性替换工具。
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
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(
        rag_system.searcher,
        "search",
        lambda query_text, expr, limit: calls.append((query_text, limit)) or [],
    )
    rag_system._retrieve_with_sub_queries("原始查询", "expr", limit=7)
    assert calls == [("原始查询", 7)]
