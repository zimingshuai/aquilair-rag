"""验证检索器的重排降级契约与多路召回合并。

主要 Input：伪造的重排服务响应与多路命中列表。
主要 Output：重排解析降级、多路去重排序的验证结果。

覆盖审查提出的缺口：重排响应格式异常（返回字典、缺字段、类型不对）
必须走降级而不是打断整条检索链路；子查询多路结果合并需按 chunk id
去重并恢复全局分数降序。均为纯函数级验证，不连 Milvus 与重排服务。
"""

from core.searcher import searcher


# ===========一、测试替身==========
class _FakeResponse:
    """最小 requests 响应替身。

    Input:
        payload: ``json()`` 返回的对象。
    Return:
        提供 ``raise_for_status()`` 与 ``json()`` 两个被消费的方法。
    """

    def __init__(self, payload) -> None:
        """记录待返回的响应体。

        Args:
            payload: 任意可作为 JSON 解析结果的对象。
        Returns:
            None。
        """
        self.payload = payload

    def raise_for_status(self) -> None:
        """模拟 2xx 响应，不抛异常。

        Returns:
            None。
        """
        return None

    def json(self):
        """返回预置响应体。

        Returns:
            初始化时传入的 payload。
        """
        return self.payload


def _hit(chunk_id: str, score: float) -> dict:
    """构造一条混合检索命中。

    Args:
        chunk_id: 分块主键。
        score: 融合分。
    Returns:
        与 ``hybrid_search`` 输出同构的命中字典。
    """
    return {"id": chunk_id, "score": score, "entity": {"parent_id": f"p_{chunk_id}"}}


# ===========二、重排响应解析==========
def test_parse_rerank_items_maps_scores_by_index() -> None:
    """验证正常响应按 index 回填到输入顺序。

    Returns:
        None；断言失败时由 pytest 报告错位的分数。
    """
    items = [{"index": 2, "score": 0.9}, {"index": 0, "score": 0.4}]
    assert searcher._parse_rerank_items(items, 3) == [0.4, 0.0, 0.9]


def test_parse_rerank_items_returns_none_on_bad_shapes() -> None:
    """验证格式异常一律降级为 ``None``，不抛异常。

    Returns:
        None；断言失败说明异常响应会打断检索链路。
    """
    bad_payloads = (
        {"scores": [0.5]},  # 返回字典而非列表
        [{"score": 0.5}],  # 缺 index 字段
        [{"index": 0}],  # 缺 score 字段
        [{"index": "第一条", "score": 0.5}],  # index 非整数
        [{"index": 0, "score": "高"}],  # score 非数字
        ["0.5"],  # 元素不是对象
    )
    for payload in bad_payloads:
        assert searcher._parse_rerank_items(payload, 2) is None


def test_rerank_scores_degrades_on_bad_response(monkeypatch) -> None:
    """验证重排服务返回异常格式时 ``rerank_scores`` 返回 ``None``。

    Args:
        monkeypatch: pytest 提供的属性替换工具。
    Returns:
        None；断言失败说明格式异常会冒泡成检索失败。
    """
    monkeypatch.setattr(
        "core.searcher.requests.post",
        lambda *args, **kwargs: _FakeResponse({"unexpected": True}),
    )
    parents = [{"content": "甲"}, {"content": "乙"}]
    assert searcher.rerank_scores("查询", parents) is None


def test_rerank_scores_returns_scores_on_valid_response(monkeypatch) -> None:
    """验证正常响应下返回与输入等长的分数列表。

    Args:
        monkeypatch: pytest 提供的属性替换工具。
    Returns:
        None；断言失败时由 pytest 报告分数列表异常。
    """
    monkeypatch.setattr(
        "core.searcher.requests.post",
        lambda *args, **kwargs: _FakeResponse(
            [{"index": 0, "score": 0.2}, {"index": 1, "score": 0.8}]
        ),
    )
    parents = [{"content": "甲"}, {"content": "乙"}]
    assert searcher.rerank_scores("查询", parents) == [0.2, 0.8]


# ===========三、多路召回合并==========
def test_merge_hits_dedupes_by_id_and_sorts_desc() -> None:
    """验证多路命中按 id 去重取最高分，并恢复全局分数降序。

    Returns:
        None；断言失败时由 pytest 报告顺序或去重结果不符。
    """
    groups = [
        [_hit("c1", 0.3), _hit("c2", 0.9)],
        [_hit("c1", 0.7), _hit("c3", 0.5)],
    ]
    merged = searcher.merge_hits(groups)
    assert [hit["id"] for hit in merged] == ["c2", "c1", "c3"]
    assert [hit["score"] for hit in merged] == [0.9, 0.7, 0.5]


def test_merge_hits_handles_empty_groups() -> None:
    """验证空输入与空分组不报错。

    Returns:
        None；断言失败说明空召回会中断链路。
    """
    assert searcher.merge_hits([]) == []
    assert searcher.merge_hits([[], []]) == []


# ===========四、父块去重==========
def test_dedupe_parents_keeps_first_occurrence_order() -> None:
    """验证父块去重保持融合分序并透传溯源元数据。

    Returns:
        None；断言失败时由 pytest 报告父块顺序或元数据缺失。
    """
    hits = [
        {
            "id": "c1",
            "score": 0.9,
            "entity": {
                "parent_id": "p1",
                "parent_content": "父块一",
                "doc_id": "d1",
                "knowledge_id": "kb",
                "title": "供应链国标.pdf",
                "content_hash": "abc123",
            },
        },
        {"id": "c2", "score": 0.5, "entity": {"parent_id": "p1", "text": "子块"}},
        {"id": "c3", "score": 0.4, "entity": {"parent_id": "p2", "text": "子块二"}},
    ]
    parents = searcher.dedupe_parents(hits)
    assert [parent["parent_id"] for parent in parents] == ["p1", "p2"]
    assert parents[0]["content"] == "父块一"
    assert parents[0]["metadata"]["doc_id"] == "d1"
    # 父块内容缺失时回退子块文本。
    assert parents[1]["content"] == "子块二"


def test_dedupe_parents_carries_traceability_fields() -> None:
    """验证 title / content_hash / chunk_id 随父块候选透传。

    title 缺失会让 Dify records 的顶层标题恒为空（设计文档 §3.3 要求
    返回来源文档标题）；chunk_id 是"父块因哪个子块被召回"的唯一线索。

    Returns:
        None；断言失败说明溯源链在父块归并处断掉。
    """
    hits = [
        {
            "id": "doc_a_parent_0_child_2",
            "score": 0.8,
            "entity": {
                "parent_id": "doc_a_parent_0",
                "parent_content": "父块正文",
                "title": "供应链国标.pdf",
                "content_hash": "hash-1",
                "object_key": "kb/doc_a/供应链国标.pdf",
            },
        }
    ]
    metadata = searcher.dedupe_parents(hits)[0]["metadata"]
    assert metadata["title"] == "供应链国标.pdf"
    assert metadata["content_hash"] == "hash-1"
    assert metadata["chunk_id"] == "doc_a_parent_0_child_2"
    assert metadata["object_key"] == "kb/doc_a/供应链国标.pdf"
