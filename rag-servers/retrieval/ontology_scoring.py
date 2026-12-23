"""本体检索命中打分与组装：融合分归一化、阈值过滤、top_k 截断与 trace 记录。

主要 Input：日志器、混合检索命中列表、top_k 上限与可选分数阈值。
主要 Output：按归一化融合分排序后的本体元素 records 列表（含 payload）。
"""

from base.create_logger import logger as default_logger
from retrieval.hybrid_search import normalize_scores
from retrieval.service import SCORE_SOURCE_FUSION
from retrieval.trace import current_trace


# ===========一、命中打分与组装==========
def score_and_build(
    hits: list[dict],
    top_k: int,
    score_threshold: float | None,
    logger=None,
) -> list[dict]:
    """按归一化融合分排序并组装最终 records。

    Args:
        hits: 混合检索命中列表（入库类型 parent_id 均为自身，无分组语义）。
        top_k: 返回条数上限。
        score_threshold: 可选分数阈值（0~1）。
        logger: 日志记录器；None 时使用项目统一日志器。
    Returns:
        records 列表；``score_source`` 恒为 ``fusion_normalized``。
    """
    active_logger = logger if logger is not None else default_logger
    if not hits:
        trace = current_trace()
        if trace is not None:
            trace.add_stage(
                "final",
                top_k=top_k,
                threshold=score_threshold,
                returned=0,
                kept=[],
                dropped_threshold=[],
                dropped_top_k=[],
            )
        active_logger.warning("====本体检索没有命中任何元素，返回空结果==")
        return []
    scores = normalize_scores([float(hit.get("score") or 0.0) for hit in hits])
    paired = sorted(zip(hits, scores), key=lambda pair: pair[1], reverse=True)
    records = []
    trace = current_trace()
    kept: list[dict] = []
    dropped_threshold: list[dict] = []
    dropped_top_k: list[dict] = []
    for hit, score in paired:
        if len(records) >= top_k:
            dropped_top_k.append(
                {"element_id": hit.get("id"), "score": round(score, 4)}
            )
            continue
        # 逐条过滤（不 break）：低分候选跳过后仍继续看后续候选。
        if score_threshold is not None and score < score_threshold:
            dropped_threshold.append(
                {"element_id": hit.get("id"), "score": round(score, 4)}
            )
            continue
        kept.append({"element_id": hit.get("id"), "score": round(score, 4)})
        entity = hit.get("entity") or {}
        records.append(
            {
                "element_id": hit.get("id"),
                "model_id": entity.get("model_id", ""),
                "element_type": entity.get("element_type", ""),
                "ref_code": entity.get("ref_code", ""),
                "name": entity.get("name", ""),
                "enabled": entity.get("enabled", False),
                "parent_id": entity.get("parent_id", ""),
                "score": round(score, 4),
                "score_source": SCORE_SOURCE_FUSION,
                "payload": entity.get("payload") or {},
            }
        )
    if trace is not None:
        trace.add_stage(
            "final",
            top_k=top_k,
            threshold=score_threshold,
            returned=len(records),
            kept=kept,
            dropped_threshold=dropped_threshold,
            dropped_top_k=dropped_top_k,
        )
    return records
