"""检索质量指标计算（确定性纯函数、仅标准库；评估模块独立于服务运行时）。

主要 Input：按查询整理的结果记录（返回元素列表、延迟、可选 trace 分路明细）。
主要 Output：分组汇总的指标字典——排名相关性（MRR/NDCG/MAP/Accuracy@1）、
上下文检索（Recall/Hit/FullRecall）、平衡性（Precision/噪声率/返回条数/
上下文 payload 体积）、准确率/召回率、边界约束通过率、分路召回指标与延迟分位。

指标与业务概念的对应：
- 排名相关性：``mrr@10``、``ndcg@k``、``map@k``、``hit@1``（Accuracy@1）
- 上下文检索：``recall@k``、``hit@k``、``full_recall@k``（多期望全部命中率）
- 平衡性：``precision@k``、``noise_ratio@k``（1-Precision）、``avg_returned``、
  ``avg_context_bytes``、``bytes_per_relevant_hit``
- 准确率 / 召回率：``precision@k`` / ``recall@k``（另给 ``hit@1`` 作 top1 准确率）
- 边界约束：项目隔离、类型过滤、停用排除的 forbidden 泄漏检查（应恒为 0）
- 分路召回：从 trace 的 ``stages.search.paths`` 统计 dense / sparse 单路指标
"""

import math


# ===========一、单查询指标==========
def _relevant_set(expected: list[str], acceptable: list[str]) -> set[str]:
    """相关集合 = 期望引用码 ∪ 可接受引用码。"""
    return set(expected) | set(acceptable)


def hit_at_k(ranked: list[str], relevant: set[str], k: int) -> int:
    """top-k 是否命中至少一个相关元素（1/0）。"""
    return int(bool(ranked[:k]) and any(ref in relevant for ref in ranked[:k]))


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """top-k 召回率：命中相关数 / 相关总数（无相关时返回 0）。"""
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """top-k 准确率（精度）：命中相关数 / k（不足 k 条按 k 计）。"""
    if k <= 0:
        return 0.0
    return len(set(ranked[:k]) & relevant) / k


def mrr_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    """首个相关元素的排名倒数（只在前 k 名内查找，无命中返回 0）。"""
    for rank, ref in enumerate(ranked[:k], 1):
        if ref in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    ranked: list[str], expected: list[str], acceptable: list[str], k: int
) -> float:
    """NDCG@k：期望命中权重 2、可接受命中权重 1 的分级增益归一化折扣。"""
    gains = []
    expected_set, acceptable_set = set(expected), set(acceptable)
    for ref in ranked[:k]:
        if ref in expected_set:
            gains.append(2.0)
        elif ref in acceptable_set:
            gains.append(1.0)
        else:
            gains.append(0.0)
    ideal = sorted(
        [2.0] * len(expected_set) + [1.0] * len(acceptable_set), reverse=True
    )[:k]
    dcg = sum(gain / math.log2(index + 2) for index, gain in enumerate(gains))
    idcg = sum(gain / math.log2(index + 2) for index, gain in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """AP@k：相关位置上精度的平均值（分母取 min(相关总数, k)）。"""
    if not relevant or k <= 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, ref in enumerate(ranked[:k], 1):
        if ref in relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / min(len(relevant), k)


def full_recall_at_k(ranked: list[str], expected: list[str], k: int) -> float:
    """全部期望元素都在 top-k 中时为 1，否则为 0（上下文完整性）。"""
    if not expected:
        return 0.0
    return float(set(expected).issubset(set(ranked[:k])))


# ===========二、分组汇总==========
def _mean(values: list[float]) -> float | None:
    """求平均值（空列表返回 None）。"""
    return sum(values) / len(values) if values else None


def _percentile(values: list[float], percent: float) -> float | None:
    """最近秩百分位（percent 为 0~100；空列表返回 None）。"""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percent / 100.0 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def _round(value: float | None, digits: int = 4) -> float | None:
    """数值四舍五入（None 原样返回）。"""
    return round(value, digits) if value is not None else None


def _summarize_group(items: list[dict], k: int) -> dict:
    """汇总一组查询结果（只统计有期望元素的检索质量用例）。"""
    judged = [item for item in items if item.get("expected_ref_codes")]
    metrics = {
        "queries": len(judged),
        "hit@1": None, "hit@k": None, "accuracy@1": None,
        "precision@k": None, "recall@k": None, "full_recall@k": None,
        "mrr@10": None, "ndcg@k": None, "map@k": None,
        "noise_ratio@k": None, "avg_returned": None,
        "avg_context_bytes": None, "bytes_per_relevant_hit": None,
    }
    if not judged:
        return metrics
    totals = {
        "hit@1": 0.0, "hit@k": 0.0, "precision": 0.0, "recall": 0.0,
        "full_recall": 0.0, "mrr": 0.0, "ndcg": 0.0, "ap": 0.0,
        "returned": 0.0, "context_bytes": 0.0, "relevant_hits": 0.0,
    }
    for item in judged:
        results = item.get("results") or []
        ranked = [result.get("ref_code", "") for result in results]
        expected = item.get("expected_ref_codes") or []
        acceptable = item.get("acceptable_ref_codes") or []
        relevant = _relevant_set(expected, acceptable)
        totals["hit@1"] += hit_at_k(ranked, relevant, 1)
        totals["hit@k"] += hit_at_k(ranked, relevant, k)
        totals["precision"] += precision_at_k(ranked, relevant, k)
        totals["recall"] += recall_at_k(ranked, relevant, k)
        totals["full_recall"] += full_recall_at_k(ranked, expected, k)
        totals["mrr"] += mrr_at_k(ranked, relevant, 10)
        totals["ndcg"] += ndcg_at_k(ranked, expected, acceptable, k)
        totals["ap"] += average_precision_at_k(ranked, relevant, k)
        totals["returned"] += len(results)
        totals["context_bytes"] += sum(
            float(result.get("payload_bytes") or 0) for result in results
        )
        totals["relevant_hits"] += len(set(ranked[:k]) & relevant)
    count = len(judged)
    precision = totals["precision"] / count
    metrics.update({
        "hit@1": _round(totals["hit@1"] / count),
        "hit@k": _round(totals["hit@k"] / count),
        "accuracy@1": _round(totals["hit@1"] / count),
        "precision@k": _round(precision),
        "recall@k": _round(totals["recall"] / count),
        "full_recall@k": _round(totals["full_recall"] / count),
        "mrr@10": _round(totals["mrr"] / count),
        "ndcg@k": _round(totals["ndcg"] / count),
        "map@k": _round(totals["ap"] / count),
        "noise_ratio@k": _round(1.0 - precision),
        "avg_returned": _round(totals["returned"] / count),
        "avg_context_bytes": _round(totals["context_bytes"] / count, 1),
        "bytes_per_relevant_hit": _round(
            totals["context_bytes"] / totals["relevant_hits"], 1
        ) if totals["relevant_hits"] > 0 else None,
    })
    return metrics


def summarize_queries(
    query_results: list[dict], k: int, element_type_of: dict[str, str] | None = None
) -> dict:
    """按整体/项目/类别/元素类型汇总检索质量指标。

    Args:
        query_results: 查询结果列表（含 project_id、category、expected 等字段）。
        k: 指标截断位次（与评估 top_k 一致）。
        element_type_of: 可选 ref_code → element_type 映射（用于按期望类型分桶）。
    Returns:
        含 overall / by_project / by_category / by_element_type 的汇总字典。
    """
    def group_key_items(groups: dict[str, list[dict]]) -> dict:
        """把分组字典转换为汇总结果字典。"""
        return {
            key: _summarize_group(items, k) for key, items in sorted(groups.items())
        }

    by_project: dict[str, list[dict]] = {}
    by_category: dict[str, list[dict]] = {}
    by_element_type: dict[str, list[dict]] = {}
    for item in query_results:
        by_project.setdefault(item["project_id"], []).append(item)
        by_category.setdefault(item["category"], []).append(item)
        if element_type_of:
            types = {
                element_type_of.get(ref_code, "unknown")
                for ref_code in (item.get("expected_ref_codes") or [])
            }
            for element_type in types:
                by_element_type.setdefault(element_type, []).append(item)
    return {
        "overall": _summarize_group(query_results, k),
        "by_project": group_key_items(by_project),
        "by_category": group_key_items(by_category),
        "by_element_type": group_key_items(by_element_type),
    }


# ===========三、分路召回指标==========
def _path_ref_codes(path_hits: list[dict] | None, project_id: str) -> list[str]:
    """把 trace 分路命中主键转成 ref_code 顺序列表（兼容项目 ID 含特殊字符）。"""
    refs = []
    for hit in path_hits or []:
        element_id = str(hit.get("id") or "")
        parts = element_id.split(":", 2)
        refs.append(parts[2] if len(parts) == 3 else element_id)
    return refs


def summarize_paths(query_results: list[dict], k: int) -> dict:
    """从每条查询的 trace 分路明细汇总各路召回指标与独占贡献。

    Args:
        query_results: 查询结果列表（每项可含 ``trace``）。
        k: 截断位次。
    Returns:
        ``{"available": bool, "queries_with_paths": n, "paths": {path: metrics}}``。
    """
    judged = [
        item for item in query_results
        if item.get("expected_ref_codes") and item.get("trace")
    ]
    available_queries = [
        item for item in judged
        if ((item["trace"].get("stages") or {}).get("search") or {}).get("paths")
    ]
    if not available_queries:
        return {"available": False, "queries_with_paths": 0, "paths": {}}
    path_names = sorted({
        name
        for item in available_queries
        for name in item["trace"]["stages"]["search"]["paths"]
    })
    summary: dict[str, dict] = {}
    for path_name in path_names:
        hit1 = hitk = recall = mrr = exclusive = 0.0
        for item in available_queries:
            paths = item["trace"]["stages"]["search"]["paths"]
            if path_name not in paths:
                continue
            expected = item.get("expected_ref_codes") or []
            acceptable = item.get("acceptable_ref_codes") or []
            relevant = _relevant_set(expected, acceptable)
            ranked = _path_ref_codes(paths.get(path_name), item["project_id"])
            hit1 += hit_at_k(ranked, relevant, 1)
            hitk += hit_at_k(ranked, relevant, k)
            recall += recall_at_k(ranked, relevant, k)
            mrr += mrr_at_k(ranked, relevant, 10)
            other_paths_hit = any(
                any(ref in relevant for ref in _path_ref_codes(
                    other_hits, item["project_id"]
                )[:k])
                for other_name, other_hits in paths.items()
                if other_name != path_name
            )
            if hit_at_k(ranked, relevant, k) and not other_paths_hit:
                exclusive += 1
        count = len(available_queries)
        summary[path_name] = {
            "queries": count,
            "hit@1": _round(hit1 / count),
            "hit@k": _round(hitk / count),
            "recall@k": _round(recall / count),
            "mrr@10": _round(mrr / count),
            "exclusive_hit@k_rate": _round(exclusive / count),
        }
    return {
        "available": True,
        "queries_with_paths": len(available_queries),
        "paths": summary,
    }


# ===========四、边界约束与延迟==========
def summarize_constraints(query_results: list[dict]) -> dict:
    """汇总边界约束遵守情况：forbidden 泄漏、过滤/项目违规、错误与空结果率。"""
    forbidden_queries = [
        item for item in query_results if item.get("forbidden_ref_codes")
    ]
    leak_queries = 0
    filter_violations = 0
    project_violations = 0
    for item in query_results:
        results = item.get("results") or []
        returned_refs = {result.get("ref_code") for result in results}
        if set(item.get("forbidden_ref_codes") or []) & returned_refs:
            leak_queries += 1
        filters = item.get("filters") or {}
        allowed_types = filters.get("element_types")
        include_disabled = bool(filters.get("include_disabled"))
        for result in results:
            if allowed_types and result.get("element_type") not in allowed_types:
                filter_violations += 1
            if not include_disabled and result.get("enabled") is False:
                filter_violations += 1
            if result.get("model_id") and result["model_id"] != item["project_id"]:
                project_violations += 1
    total = len(query_results)
    error_count = sum(1 for item in query_results if item.get("error"))
    empty_count = sum(
        1 for item in query_results
        if not item.get("error") and not item.get("results")
    )
    return {
        "queries": total,
        "forbidden_queries": len(forbidden_queries),
        "forbidden_leak_queries": leak_queries,
        "forbidden_leak_rate": _round(
            leak_queries / len(forbidden_queries), 4
        ) if forbidden_queries else 0.0,
        "filter_violations": filter_violations,
        "project_violations": project_violations,
        "error_count": error_count,
        "error_rate": _round(error_count / total, 4) if total else 0.0,
        "empty_result_count": empty_count,
        "empty_result_rate": _round(empty_count / total, 4) if total else 0.0,
    }


def summarize_latency(query_results: list[dict]) -> dict:
    """汇总客户端延迟与 trace 服务端分阶段耗时（P50/P95/P99 与均值）。"""
    client_ms = [
        float(item["latency_ms"])
        for item in query_results
        if item.get("latency_ms") is not None
    ]
    server_total = []
    encode_ms = []
    search_ms = []
    path_details_ms = []
    for item in query_results:
        trace = item.get("trace")
        if not trace:
            continue
        if trace.get("total_ms") is not None:
            server_total.append(float(trace["total_ms"]))
        stages = trace.get("stages") or {}
        encode = stages.get("encode") or {}
        search = stages.get("search") or {}
        if encode.get("elapsed_ms") is not None:
            encode_ms.append(float(encode["elapsed_ms"]))
        if search.get("elapsed_ms") is not None:
            search_ms.append(float(search["elapsed_ms"]))
        if search.get("paths_elapsed_ms") is not None:
            path_details_ms.append(float(search["paths_elapsed_ms"]))

    def stats(values: list[float]) -> dict:
        """计算一组耗时的均值与分位。"""
        return {
            "count": len(values),
            "mean": _round(_mean(values), 3),
            "p50": _round(_percentile(values, 50), 3),
            "p95": _round(_percentile(values, 95), 3),
            "p99": _round(_percentile(values, 99), 3),
        }

    return {
        "client_ms": stats(client_ms),
        "server_total_ms": stats(server_total),
        "encode_ms": stats(encode_ms),
        "search_ms": stats(search_ms),
        "path_details_ms": stats(path_details_ms),
    }