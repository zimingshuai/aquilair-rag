"""验证评估指标纯函数的计算口径与边界行为（不依赖检索服务）。"""

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from metrics import (
    average_precision_at_k,
    full_recall_at_k,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    summarize_constraints,
    summarize_latency,
    summarize_paths,
    summarize_queries,
)


# ===========一、单查询指标==========
def test_ranking_metrics_on_ranked_refs() -> None:
    """命中、召回、精度、MRR、AP 与全召回按 top-k 正确计算。"""
    ranked = ["A", "B", "C", "D"]
    relevant = {"B", "D"}
    assert hit_at_k(ranked, relevant, 1) == 0
    assert hit_at_k(ranked, relevant, 2) == 1
    assert recall_at_k(ranked, relevant, 2) == 0.5
    assert recall_at_k(ranked, relevant, 4) == 1.0
    assert precision_at_k(ranked, relevant, 2) == 0.5
    assert mrr_at_k(ranked, relevant, 10) == 0.5
    # AP@4：相关位置 2、4 → (1/2 + 2/4) / 2 = 0.5
    assert average_precision_at_k(ranked, relevant, 4) == 0.5
    assert full_recall_at_k(ranked, ["B", "D"], 4) == 1.0
    assert full_recall_at_k(ranked, ["B", "D"], 3) == 0.0


def test_ndcg_uses_graded_gains_for_expected_and_acceptable() -> None:
    """NDCG 对期望命中（权重 2）与可接受命中（权重 1）给不同增益。"""
    perfect = ndcg_at_k(["E", "A"], ["E"], ["A"], 2)
    swapped = ndcg_at_k(["A", "E"], ["E"], ["A"], 2)
    assert perfect == 1.0
    assert swapped < perfect
    missed = ndcg_at_k(["X", "Y"], ["E"], ["A"], 2)
    assert missed == 0.0


# ===========二、分组汇总==========
def _query_result(**overrides) -> dict:
    """构造一条查询结果样例（可按需覆盖字段）。"""
    base = {
        "id": "q1",
        "project_id": "p1",
        "category": "semantic",
        "query": "示例查询",
        "expected_ref_codes": ["E1"],
        "acceptable_ref_codes": [],
        "filters": {"element_types": None, "include_disabled": False},
        "forbidden_ref_codes": [],
        "results": [
            {
                "ref_code": "E1", "element_type": "rule", "enabled": True,
                "model_id": "p1", "payload_bytes": 100,
            },
            {
                "ref_code": "X1", "element_type": "rule", "enabled": True,
                "model_id": "p1", "payload_bytes": 200,
            },
        ],
        "latency_ms": 10.0,
        "trace": None,
        "error": None,
    }
    base.update(overrides)
    return base


def test_summarize_queries_groups_and_balance_metrics() -> None:
    """按整体/项目/类别/期望类型汇总，并计算平衡性与上下文体量。"""
    item = _query_result()
    summary = summarize_queries([item], k=5, element_type_of={"E1": "rule"})
    overall = summary["overall"]
    assert overall["queries"] == 1
    assert overall["hit@1"] == 1.0
    assert overall["precision@k"] == 0.2  # 1 个相关 / k=5
    assert overall["recall@k"] == 1.0
    assert overall["noise_ratio@k"] == 0.8
    assert overall["avg_context_bytes"] == 300.0
    assert overall["bytes_per_relevant_hit"] == 300.0
    assert "p1" in summary["by_project"]
    assert "semantic" in summary["by_category"]
    assert summary["by_element_type"]["rule"]["queries"] == 1


# ===========三、分路召回、约束与延迟==========
def test_summarize_paths_reports_single_path_and_exclusive_hits() -> None:
    """分路指标从 trace 的 stages.search.paths 计算，并统计单路独占命中。"""
    item = _query_result(trace={
        "stages": {
            "search": {
                "paths": {
                    "dense": [{"id": "p1:rule:E1", "score": 0.9}],
                    "sparse": [{"id": "p1:rule:X1", "score": 0.5}],
                }
            }
        },
        "total_ms": 50.0,
    })
    paths = summarize_paths([item], k=5)
    assert paths["available"] is True
    assert paths["queries_with_paths"] == 1
    assert paths["paths"]["dense"]["hit@1"] == 1.0
    assert paths["paths"]["dense"]["exclusive_hit@k_rate"] == 1.0
    assert paths["paths"]["sparse"]["hit@1"] == 0.0
    latency = summarize_latency([item])
    assert latency["client_ms"]["count"] == 1
    assert latency["server_total_ms"]["mean"] == 50.0


def test_summarize_constraints_flags_forbidden_leaks_and_violations() -> None:
    """forbidden 泄漏、停用过滤违规、跨项目违规与空结果/错误率均被统计。"""
    leak = _query_result(
        category="isolation",
        expected_ref_codes=[],
        forbidden_ref_codes=["E1"],
    )
    filtered = _query_result(
        id="q2",
        category="filtered",
        expected_ref_codes=["E1"],
        filters={"element_types": ["function"], "include_disabled": False},
        results=[{
            "ref_code": "E1", "element_type": "rule", "enabled": False,
            "model_id": "p2", "payload_bytes": 1,
        }],
    )
    failed = _query_result(
        id="q3", expected_ref_codes=["E1"], results=[], error="HTTP 500: boom"
    )
    constraints = summarize_constraints([leak, filtered, failed])
    assert constraints["forbidden_queries"] == 1
    assert constraints["forbidden_leak_queries"] == 1
    assert constraints["forbidden_leak_rate"] == 1.0
    assert constraints["filter_violations"] == 2  # 类型不符 + 停用未允许
    assert constraints["project_violations"] == 1
    assert constraints["error_count"] == 1
    assert constraints["empty_result_count"] == 0  # 失败不算空结果