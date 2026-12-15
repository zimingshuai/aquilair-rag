"""验证检索器的混合检索参数透传、多路召回合并与父块去重。

主要 Input：多路伪造命中列表、父块命中样例与捕获参数的替身。
主要 Output：参数透传、多路去重排序、父块去重与溯源字段透传的验证结果。

覆盖口径：``hybrid_search`` 把 client/集合名/度量/融合策略/分组字段
透传给共享检索力学；``search`` 查询编码失败记录错误日志后向上抛出
（不返回空列表，由 MCP ``_safe_call`` 转结构化错误）；多路合并按 chunk id
去重并恢复全局分数降序；父块去重保持融合分序并透传 title/content_hash/
chunk_id 等溯源字段。不连 Milvus。
"""

import pytest

from core.searcher import searcher


# ===========一、测试辅助==========
class _FakeVectorStore:
    """最小向量存储替身：提供客户端与集合名访问器。

    Return:
        ``get_client()`` 返回占位对象，``collection_name`` 固定集合名。
    """

    collection_name = "rag_chunks"

    @staticmethod
    def get_client():
        """返回占位客户端对象（检索力学替身会捕获该参数）。

        Returns:
            占位 object 实例。
        """
        return object()


def _hit(chunk_id: str, score: float) -> dict:
    """构造一条混合检索命中。

    Args:
        chunk_id: 分块主键。
        score: 融合分。
    Returns:
        与 ``hybrid_search`` 输出同构的命中字典。
    """
    return {"id": chunk_id, "score": score, "entity": {"parent_id": f"p_{chunk_id}"}}


# ===========二、混合检索参数透传==========
def test_hybrid_search_passes_group_by_field(monkeypatch) -> None:
    """验证 ``hybrid_search`` 透传分组字段并放大召回量。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；断言失败说明服务端分组参数未透传或召回放大失效。
    """
    captured: dict = {}

    def _fake_execute(**kwargs) -> list[dict]:
        """记录共享检索力学收到的全部参数。

        Args:
            kwargs: ``execute_hybrid_search`` 关键字参数。
        Returns:
            空命中列表。
        """
        captured.update(kwargs)
        return []

    monkeypatch.setattr(searcher, "vector_store", _FakeVectorStore())
    monkeypatch.setattr(
        "core.searcher.execute_hybrid_search", _fake_execute
    )
    result = searcher.hybrid_search(
        [0.1] * 1024,
        {1: 0.5},
        top_k=3,
        expr='knowledge_id == "kb"',
        recall_ratio=3,
        group_by_field="parent_id",
    )
    assert result == []
    assert captured["collection_name"] == "rag_chunks"
    # limit = top_k × recall_ratio（语义为「服务端分组组数」）。
    assert captured["limit"] == 9
    assert captured["group_by_field"] == "parent_id"
    assert captured["expr"] == 'knowledge_id == "kb"'


def test_hybrid_search_defaults_without_grouping(monkeypatch) -> None:
    """验证未传分组字段时不携带服务端分组参数。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；断言失败说明默认路径误传分组字段。
    """
    captured: dict = {}

    def _fake_execute(**kwargs) -> list[dict]:
        """记录共享检索力学收到的全部参数。

        Args:
            kwargs: ``execute_hybrid_search`` 关键字参数。
        Returns:
            空命中列表。
        """
        captured.update(kwargs)
        return []

    monkeypatch.setattr(searcher, "vector_store", _FakeVectorStore())
    monkeypatch.setattr(
        "core.searcher.execute_hybrid_search", _fake_execute
    )
    searcher.hybrid_search([0.1] * 1024, {1: 0.5}, top_k=2)
    assert captured["group_by_field"] is None
    assert captured["limit"] == 6


def test_search_raises_on_encode_failure(monkeypatch, caplog) -> None:
    """验证查询向量编码失败时记录错误日志并向上抛出（不做空结果降级）。

    Args:
        monkeypatch: pytest 属性替换工具。
        caplog: pytest 日志捕获夹具。
    Returns:
        None；断言失败说明编码异常被吞掉或错误日志缺失。
    """

    def _raise_encode(texts):
        """模拟向量服务故障。

        Args:
            texts: 待编码文本列表。
        Raises:
            RuntimeError: 固定模拟服务不可用。
        """
        raise RuntimeError("向量服务不可用")

    monkeypatch.setattr(searcher.embedding_client, "encode", _raise_encode)
    with pytest.raises(RuntimeError, match="向量服务不可用"):
        searcher.search("查询", "expr", 3)
    assert "====查询向量编码失败==" in caplog.text


def test_search_passes_group_by_field(monkeypatch) -> None:
    """验证 ``search`` 编码后透传分组字段。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；断言失败说明分组参数在文本检索入口丢失。
    """
    monkeypatch.setattr(
        searcher.embedding_client,
        "encode",
        lambda texts: ([[0.1] * 1024], [{1: 0.5}]),
    )
    captured: dict = {}

    def _fake_hybrid_search(dense_vec, sparse_dict, **kwargs):
        """记录混合检索收到的参数。

        Args:
            dense_vec: 稠密向量。
            sparse_dict: 稀疏向量。
            kwargs: 其余关键字参数。
        Returns:
            空命中列表。
        """
        captured.update(kwargs)
        return []

    monkeypatch.setattr(searcher, "hybrid_search", _fake_hybrid_search)
    searcher.search("查询", "expr", 5, group_by_field="parent_id")
    assert captured == {
        "top_k": 5,
        "expr": "expr",
        "recall_ratio": 1,
        "group_by_field": "parent_id",
    }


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
