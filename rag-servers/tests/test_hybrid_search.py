"""验证混合检索的请求构造、融合器选择、分数归一化与命中解析。

主要 Input：伪造的 MilvusClient（记录 ``hybrid_search`` 入参并返回固定命中）。
主要 Output：两路检索请求字段、融合器类型、输出字段、归一化分数与命中
解析结果的断言。

隔离策略：不连接真实 Milvus；``AnnSearchRequest`` 由 pymilvus 真实构造。
"""

from pymilvus import RRFRanker, WeightedRanker

from vector_store.collection import SPARSE_METRIC_TYPE

from retrieval.hybrid_search import (
    collect_path_hits,
    execute_hybrid_search,
    make_fusion_ranker,
    normalize_scores,
)


class _FakeClient:
    """MilvusClient 替身：记录 hybrid_search 入参并返回预设命中。"""

    def __init__(self, hits):
        """保存预设命中（主键、融合分、输出字段三元组列表）。

        Args:
            hits: ``(id, distance, entity)`` 三元组列表。
        """
        self._hits = hits
        self.kwargs = None

    def hybrid_search(self, **kwargs):
        """记录入参并返回预设命中。

        Args:
            kwargs: ``MilvusClient.hybrid_search`` 的关键字参数。
        Returns:
            单查询的两层命中列表。
        """
        self.kwargs = kwargs
        return [
            [
                {"id": hit_id, "distance": score, "entity": entity}
                for hit_id, score, entity in self._hits
            ]
        ]


def _search(client, fusion_strategy="rrf"):
    """执行一次混合检索并返回命中列表。"""
    return execute_hybrid_search(
        client=client,
        collection_name="elements_demo",
        dense_vec=[0.1, 0.2],
        sparse_vec={1: 0.5},
        limit=9,
        expr='model_id == "proj-a" and enabled == true',
        output_fields=["name", "ref_code"],
        metric_type="IP",
        fusion_strategy=fusion_strategy,
        dense_weight=0.6,
        sparse_weight=0.4,
        rrf_k=30,
    )


# ===========一、请求构造与命中解析==========
def test_hybrid_search_builds_two_requests_and_parses_hits() -> None:
    """两路请求分别走稠密与稀疏向量字段并带同一过滤表达式，命中按融合分解析。"""
    client = _FakeClient([("e1", 0.032, {"name": "规则一"}), ("e2", 0.025, None)])
    hits = _search(client)

    kwargs = client.kwargs
    dense_request, sparse_request = kwargs["reqs"]
    assert dense_request.anns_field == "dense_vector"
    assert sparse_request.anns_field == "sparse_vector"
    assert dense_request.param == {"metric_type": "IP"}
    assert SPARSE_METRIC_TYPE == "IP"
    assert sparse_request.param == {"metric_type": SPARSE_METRIC_TYPE}
    assert dense_request.limit == sparse_request.limit == kwargs["limit"] == 9
    assert (
        dense_request.expr
        == sparse_request.expr
        == 'model_id == "proj-a" and enabled == true'
    )
    assert kwargs["collection_name"] == "elements_demo"
    assert kwargs["output_fields"] == ["name", "ref_code"]
    assert isinstance(kwargs["ranker"], RRFRanker)
    assert hits == [
        {"id": "e1", "score": 0.032, "entity": {"name": "规则一"}},
        {"id": "e2", "score": 0.025, "entity": {}},
    ]

    weighted_client = _FakeClient([])
    _search(weighted_client, fusion_strategy="weighted")
    assert isinstance(weighted_client.kwargs["ranker"], WeightedRanker)


# ===========二、融合器与分数归一化==========
def test_fusion_ranker_and_score_normalization() -> None:
    """rrf 策略构造倒数排名融合器，其余构造加权融合器；分数按最大值归一化。"""
    assert isinstance(make_fusion_ranker("rrf", 0.6, 0.4, 30), RRFRanker)
    assert isinstance(make_fusion_ranker("weighted", 0.6, 0.4, 30), WeightedRanker)
    assert normalize_scores([2.0, -1.0, 1.0]) == [1.0, 0.0, 0.5]
    assert normalize_scores([0.0, 0.0]) == [0.0, 0.0]
    assert normalize_scores([]) == []


# ===========三、分路召回明细==========
class _PathFakeClient:
    """MilvusClient 替身：记录单路 search 入参并按字段返回预设命中。"""

    def __init__(self) -> None:
        """初始化调用记录。"""
        self.calls: list[dict] = []

    def search(self, **kwargs):
        """记录单路检索参数并返回固定命中。"""
        self.calls.append(kwargs)
        anns_field = kwargs["anns_field"]
        scores = {"dense_vector": [0.8, 0.6], "sparse_vector": [0.5, 0.4]}
        return [
            [
                {"id": f"{anns_field}-hit-{index}", "distance": score}
                for index, score in enumerate(scores[anns_field], 1)
            ]
        ]


def test_collect_path_hits_searches_both_paths_and_parses_scores() -> None:
    """分路明细对稠密/稀疏各发一次单路检索，带同一过滤与上限并解析主键分数。"""
    client = _PathFakeClient()
    paths = collect_path_hits(
        client=client,
        collection_name="elements_demo",
        dense_vec=[0.1, 0.2],
        sparse_vec={1: 0.5},
        limit=9,
        expr='model_id == "proj-a"',
        metric_type="IP",
    )
    assert [call["anns_field"] for call in client.calls] == [
        "dense_vector",
        "sparse_vector",
    ]
    assert client.calls[0]["search_params"] == {"metric_type": "IP"}
    assert client.calls[1]["search_params"] == {"metric_type": SPARSE_METRIC_TYPE}
    assert all(call["limit"] == 9 for call in client.calls)
    assert all(call["filter"] == 'model_id == "proj-a"' for call in client.calls)
    assert all(call["data"] == [[0.1, 0.2]] for call in client.calls[:1])
    assert all(call["data"] == [{1: 0.5}] for call in client.calls[1:])
    assert paths == {
        "dense": [
            {"id": "dense_vector-hit-1", "score": 0.8},
            {"id": "dense_vector-hit-2", "score": 0.6},
        ],
        "sparse": [
            {"id": "sparse_vector-hit-1", "score": 0.5},
            {"id": "sparse_vector-hit-2", "score": 0.4},
        ],
    }


def test_collect_path_hits_passes_empty_filter_when_none() -> None:
    """无过滤表达式时单路检索传空串（Milvus filter 不接受 None）。"""
    client = _PathFakeClient()
    collect_path_hits(
        client=client,
        collection_name="elements_demo",
        dense_vec=[0.1],
        sparse_vec={1: 0.5},
        limit=3,
        expr=None,
        metric_type="IP",
    )
    assert [call["filter"] for call in client.calls] == ["", ""]
