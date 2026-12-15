"""验证检索器的多路召回合并与父块去重。

主要 Input：多路伪造命中列表与父块命中样例。
主要 Output：多路去重排序、父块去重与溯源字段透传的验证结果。

覆盖审查提出的缺口：子查询多路结果合并需按 chunk id 去重并恢复全局
分数降序；父块去重需保持融合分序并透传 title/content_hash/chunk_id
等溯源字段。均为纯函数级验证，不连 Milvus。
"""

from core.searcher import searcher


# ===========一、测试辅助==========
def _hit(chunk_id: str, score: float) -> dict:
    """构造一条混合检索命中。

    Args:
        chunk_id: 分块主键。
        score: 融合分。
    Returns:
        与 ``hybrid_search`` 输出同构的命中字典。
    """
    return {"id": chunk_id, "score": score, "entity": {"parent_id": f"p_{chunk_id}"}}


# ===========二、多路召回合并==========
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


# ===========三、父块去重==========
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
