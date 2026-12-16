"""验证文档库检索编排：分数契约、阈值过滤与统一检索服务委托。

主要 Input：伪造的父块候选、统一检索服务替身与文档库集合替身。
主要 Output：records 分数落在 0~1、阈值逐条过滤、统一检索目标字段、
召回放大倍数与服务端分组字段透传的验证结果。

覆盖口径：融合分归一化到 0~1（候选由上游保证降序，``_build_records``
不再重复排序）；``score_threshold`` 过滤不在首个低分处 break；文档库
检索经统一检索服务执行，检索目标声明集合名、输出字段白名单、度量与
``group_by_field="parent_id"``（服务端按父块分组）。
"""

import pytest

import sources.documents.rag_system as rag_system_module
from pipeline.retriever import SCORE_SOURCE_FUSION
from sources.documents.rag_system import (
    GROUP_BY_PARENT_FIELD,
    rag_system,
)
from sources.documents.vector_schema import HYBRID_OUTPUT_FIELDS


# ===========一、测试辅助==========
class _FakeVectorStore:
    """文档库存储替身：提供客户端与集合名访问器。"""

    collection_name = "chunks"

    def __init__(self) -> None:
        """初始化占位客户端对象。

        Returns:
            None。
        """
        self.client = object()  # 占位 MilvusClient

    def get_client(self):
        """返回占位客户端对象。

        Returns:
            占位 object 实例。
        """
        return self.client


class _FakeRetrievalService:
    """统一检索服务替身：记录检索入参并返回预设命中。"""

    def __init__(self, hits: list[dict] | None = None) -> None:
        """初始化预设命中与调用记录。

        Args:
            hits: retrieve 返回的命中列表。
        Returns:
            None。
        """
        self.hits = list(hits or [])  # retrieve 返回的命中列表
        self.captured = None  # 最近一次 retrieve 的入参快照

    def retrieve(self, query, target, limit, expr=None):
        """记录检索入参并返回预设命中。

        Args:
            query: 查询文本。
            target: 检索目标。
            limit: 召回上限。
            expr: 过滤表达式。
        Returns:
            预设命中列表。
        """
        self.captured = {
            "query": query,
            "target": target,
            "limit": limit,
            "expr": expr,
        }
        return list(self.hits)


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

    候选按融合分降序构造（上游契约：Milvus 服务端融合排序后经
    dedupe_parents 保序）；融合分刻意超出 1（加权权重和 1.7 的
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


# ===========四、统一检索服务委托==========
def test_retrieve_builds_target_and_delegates_to_retrieval_service(monkeypatch) -> None:
    """验证文档库检索构造统一目标、透传召回倍数并组装去重父块 records。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；目标字段、召回参数或 records 组装不符即失败。
    """
    fake_store = _FakeVectorStore()
    hits = [
        {
            "id": "c1",
            "score": 0.9,
            "entity": {
                "parent_id": "p1",
                "parent_content": "父块一",
                "title": "标题一",
                "knowledge_id": "kb",
            },
        },
        {
            "id": "c2",
            "score": 0.5,
            "entity": {"parent_id": "p1", "parent_content": "重复父块"},
        },
        {
            "id": "c3",
            "score": 0.4,
            "entity": {"parent_id": "p2", "parent_content": "父块二"},
        },
    ]
    fake_service = _FakeRetrievalService(hits)
    monkeypatch.setattr(rag_system_module, "vector_store", fake_store)
    monkeypatch.setattr(rag_system, "retrieval_service", fake_service)

    records = rag_system.retrieve("原始查询", knowledge_id="kb", top_k=3)

    captured = fake_service.captured
    assert captured["query"] == "原始查询"
    assert captured["expr"] == 'knowledge_id == "kb"'
    # recall_limit = top_k × recall_ratio（语义为「服务端分组组数」）。
    assert captured["limit"] == 3 * rag_system.recall_ratio
    target = captured["target"]
    assert target.client is fake_store.client
    assert target.collection_name == "chunks"
    assert target.output_fields == tuple(HYBRID_OUTPUT_FIELDS)
    assert target.metric_type == rag_system.conf.METRIC_TYPE
    assert target.group_by_field == GROUP_BY_PARENT_FIELD
    # 重复父块被去重；records 保留首个父块内容与溯源元数据。
    assert [record["metadata"]["parent_id"] for record in records] == ["p1", "p2"]
    assert records[0]["content"] == "父块一"
    assert records[0]["title"] == "标题一"
    assert records[0]["metadata"]["score_source"] == SCORE_SOURCE_FUSION


def test_retrieve_uses_configured_top_k_and_metadata_filter(monkeypatch) -> None:
    """验证未传 top_k 取配置默认值且 metadata_condition 进入过滤表达式。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；默认条数或过滤条件未生效即失败。
    """
    fake_service = _FakeRetrievalService()
    monkeypatch.setattr(rag_system_module, "vector_store", _FakeVectorStore())
    monkeypatch.setattr(rag_system, "retrieval_service", fake_service)

    rag_system.retrieve(
        "查询", knowledge_id="kb", metadata_condition={"doc_id": "d1"}
    )

    final_k = rag_system.conf.RETRIEVAL_K
    assert fake_service.captured["limit"] == max(
        final_k * rag_system.recall_ratio, final_k
    )
    assert fake_service.captured["expr"] == 'knowledge_id == "kb" and doc_id == "d1"'


def test_retrieve_propagates_retrieval_error(monkeypatch) -> None:
    """验证统一检索服务异常原样向上抛出（不吞、不降级）。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；异常被吞或转为空结果即失败。
    """

    class _FailingService:
        """模拟检索失败的统一服务替身。"""

        def retrieve(self, query, target, limit, expr=None):
            """固定抛出检索异常。

            Args:
                query: 查询文本。
                target: 检索目标。
                limit: 召回上限。
                expr: 过滤表达式。
            Raises:
                RuntimeError: 固定模拟服务不可用。
            """
            raise RuntimeError("向量服务不可用")

    monkeypatch.setattr(rag_system_module, "vector_store", _FakeVectorStore())
    monkeypatch.setattr(rag_system, "retrieval_service", _FailingService())
    with pytest.raises(RuntimeError, match="向量服务不可用"):
        rag_system.retrieve("查询", knowledge_id="kb")
