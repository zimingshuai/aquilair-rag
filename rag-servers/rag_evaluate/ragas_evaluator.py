"""RAGAS 评估执行器：自动补全、数据集构造、指标运行与报告生成。

主要 Input：``EvalRequest`` 评估请求（记录 + 指标 + 可选自动检索）。
主要 Output：评估报告字典（aggregate / per_record / meta），由
``eval_jobs`` 注入 report_id 后持久化为 JSON。

降级约定（沿用项目链路约定）：
- 字段覆盖不全的指标整指标剔除（``meta.dropped_metrics``），不中断整轮；
- ``autofill_contexts`` 自动检索失败的记录保持缺席，由覆盖校验决定去留；
- ragas 指标任务重试耗尽得 NaN，报告中以 ``null`` 呈现并在 notes 说明；
- 全部指标不可运行时抛 ``EvalFailure``，作业记为 failed。
"""

import math
import time
from datetime import datetime

from base.config import Config
from base.create_logger import logger
from rag_evaluate.eval_records import (
    EvalRecord,
    EvalRequest,
    resolve_metric_names,
    resolve_runnable_metrics,
    to_dataset_rows,
)


# ===========一、失败信号==========
class EvalFailure(RuntimeError):
    """评估无法产出有效报告（无可运行指标等），作业将记为 failed。"""


# ===========二、自动补全==========
def _autofill_contexts(
    records: list[EvalRecord], knowledge_id: str | None, top_k: int
) -> int:
    """为缺 contexts 的记录走生产检索链路补全上下文（回归评估用）。

    逐条失败仅记日志不中断（单条降级）；全部补全后仍缺席的记录交由
    覆盖校验剔除。

    Args:
        records: 评估记录列表（原地补全）。
        knowledge_id: 目标知识库标识。
        top_k: 每条记录的检索返回条数。
    Returns:
        成功补全上下文的记录数。
    Raises:
        EvalFailure: 未提供 knowledge_id 时抛出。
    """
    if not knowledge_id:
        raise EvalFailure("autofill_contexts=true 需要同时提供 knowledge_id")
    # 延迟导入：检索编排单例的装配成本只在评估时支付。
    from sources.documents.rag_system import rag_system

    filled = 0
    for record in records:
        if record.contexts:
            continue
        try:
            hits = rag_system.retrieve(record.question, knowledge_id, top_k=top_k)
        except Exception as exc:
            logger.warning("====评估自动检索失败==: %s，原因: %s", record.question, exc)
            continue
        contexts = [hit["content"] for hit in hits if hit.get("content")]
        if contexts:
            record.contexts = contexts
            filled += 1
    return filled


# ===========三、ragas 执行==========
def _run_ragas(dataset_rows: dict[str, list], metric_names: list[str]) -> list[dict]:
    """构造 Dataset 并执行 ragas 评估，返回逐记录分数行。

    Args:
        dataset_rows: ``to_dataset_rows`` 产出的列式数据。
        metric_names: 已通过覆盖校验的可运行指标名。
    Returns:
        ragas ``result.scores``——与记录顺序对齐的逐记录分数字典列表。
    Raises:
        Exception: ragas 评估框架级异常（数据结构/依赖问题），由作业层
            捕获记为 failed；单指标任务失败已在 ragas 内部降级为 NaN。
    """
    # 延迟导入：ragas 及其 langchain 家族导入成本只在评估时支付，
    # 保持 admin 服务启动图轻量。
    from datasets import Dataset
    from ragas import evaluate
    from ragas import metrics as ragas_metrics
    from ragas.run_config import RunConfig

    from rag_evaluate.langchain_bridge import RagasChatModel, RagasEmbeddings
    from pipeline.llm_client import LLMClient

    conf = Config()
    # judge_llm：评估裁判专用客户端（[eval] llm_* 段，缺省回退 [llm]），
    # 独立于检索链路——换裁判模型不影响线上检索。
    judge_llm = LLMClient(
        base_url=conf.EVAL_LLM_BASE_URL,
        api_key=conf.EVAL_LLM_API_KEY,
        model=conf.EVAL_LLM_MODEL,
    )
    result = evaluate(
        dataset=Dataset.from_dict(dataset_rows),
        metrics=[getattr(ragas_metrics, name) for name in metric_names],
        llm=RagasChatModel(client=judge_llm),
        embeddings=RagasEmbeddings(),
        show_progress=False,
        raise_exceptions=False,
        run_config=RunConfig(
            timeout=conf.EVAL_TIMEOUT,
            max_retries=conf.EVAL_MAX_RETRIES,
            max_wait=conf.EVAL_MAX_WAIT,
            max_workers=conf.EVAL_MAX_WORKERS,
        ),
    )
    return list(result.scores)


def _jsonable_score(value: object) -> float | None:
    """把 ragas 分数规整为可 JSON 序列化的浮点数。

    Args:
        value: ragas 输出的分数（float/NaN/numpy 标量/None）。
    Returns:
        保留 4 位小数的浮点数；NaN/None 返回 ``None``。
    """
    if value is None:
        return None
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        return None
    return round(number, 4)


# ===========四、报告组装==========
def run_evaluation(
    request: EvalRequest, *, evaluate_fn: object | None = None
) -> dict:
    """执行一轮 RAGAS 评估并组装报告。

    Args:
        request: 已校验的评估请求。
        evaluate_fn: 可注入的评估执行函数（签名
            ``(dataset_rows, metric_names) -> 逐记录分数行``，测试用）；
            缺省走 ``_run_ragas`` 真实评估。
    Returns:
        报告字典：``created_at / duration_seconds / request / model /
        aggregate / per_record / meta``（report_id 由作业层注入）。
    Raises:
        EvalFailure: 自动检索配置缺失或无可运行指标时抛出。
    """
    started = time.monotonic()
    conf = Config()
    notes: list[str] = []
    autofilled = 0

    if request.autofill_contexts:
        autofilled = _autofill_contexts(
            request.records, request.knowledge_id, request.top_k
        )
        notes.append(f"自动补全上下文 {autofilled}/{len(request.records)} 条")

    requested = resolve_metric_names(request)
    runnable, dropped = resolve_runnable_metrics(requested, request.records)
    if not runnable:
        raise EvalFailure(
            "所选指标字段覆盖不全（answer/contexts/ground_truth 缺失），无可运行指标"
        )
    if dropped:
        notes.append(f"字段覆盖不全被剔除的指标: {dropped}")

    scores = (evaluate_fn or _run_ragas)(
        to_dataset_rows(request.records), runnable
    )

    aggregate = {}
    for name in runnable:
        values = [
            score
            for row in scores
            if (score := _jsonable_score(row.get(name))) is not None
        ]
        aggregate[name] = (
            round(sum(values) / len(values), 4) if values else None
        )
    null_metrics = [name for name in runnable if aggregate[name] is None]
    if null_metrics:
        notes.append(f"指标任务全部失败（得 NaN）: {null_metrics}")

    per_record = [
        {
            "question": record.question,
            "scores": {name: _jsonable_score(row.get(name)) for name in runnable},
        }
        for record, row in zip(request.records, scores)
    ]

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "duration_seconds": round(time.monotonic() - started, 2),
        "request": {
            "record_count": len(request.records),
            "metrics": requested,
            "autofill_contexts": request.autofill_contexts,
            "knowledge_id": request.knowledge_id,
            "top_k": request.top_k,
        },
        "model": {
            "llm_base_url": conf.EVAL_LLM_BASE_URL,
            "llm_model": conf.EVAL_LLM_MODEL,
            "embedding_model": conf.EMBEDDING_MODEL,
        },
        "aggregate": aggregate,
        "per_record": per_record,
        "meta": {
            "runnable_metrics": runnable,
            "dropped_metrics": dropped,
            "contexts_autofilled": autofilled,
            "notes": notes,
        },
    }
