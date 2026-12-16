"""验证文档库检索结果后处理：父块去重与溯源元数据透传。

主要 Input：伪造的子块命中列表（含父块内容与溯源字段）。
主要 Output：父块去重顺序、父块内容回退与溯源字段透传的验证结果。

覆盖口径：父块去重保持融合分序并透传 title/content_hash/chunk_id 等
溯源字段；父块内容缺失时回退子块文本。不连 Milvus。
"""

from sources.documents.searcher import searcher


# ===========一、父块去重==========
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
