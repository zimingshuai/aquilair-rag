"""评估请求契约：记录模型、指标白名单与字段覆盖校验。

主要 Input：管理接口收到的评估集请求（记录列表 + 指标选择 + 可选项）。
主要 Output：规范化后的 ``EvalRecord`` 列表、本次可运行的指标集合与
ragas ``Dataset.from_dict`` 所需的列式数据。

字段语义（设计文档 §9.2 评估数据集格式）：
- ``question``：必填；``answer``：被评估系统的回答（本服务只检索，回答
  由调用方随评估集提供）；
- ``contexts``：检索到的上下文片段列表（可由服务端自动检索补全）；
- ``ground_truth``：人工标注的参考答案。

指标字段依赖（ragas 经典口径）：faithfulness / answer_relevancy 需
``answer``；context_precision / context_recall 需 ``ground_truth``；
四者均需 ``contexts``。覆盖不全的指标由调用方按 ``resolve_runnable_metrics``
剔除（降级不中断），而不是让整轮评估失败。
"""

from pydantic import BaseModel, Field, field_validator

from base.config import Config

# ===========一、指标白名单与字段依赖==========
# 四个指标名与 ragas.metrics 导出名一致，直接用于 getattr 取指标对象。
METRIC_FAITHFULNESS = "faithfulness"
METRIC_ANSWER_RELEVANCY = "answer_relevancy"
METRIC_CONTEXT_PRECISION = "context_precision"
METRIC_CONTEXT_RECALL = "context_recall"
# METRIC_NAMES：默认评估全部四项（顺序即报告展示顺序）。
METRIC_NAMES = (
    METRIC_FAITHFULNESS,
    METRIC_ANSWER_RELEVANCY,
    METRIC_CONTEXT_PRECISION,
    METRIC_CONTEXT_RECALL,
)
# ANSWER_METRICS / GROUND_TRUTH_METRICS：需要 answer / ground_truth 的指标
# （contexts 四者必需，不单列）。
ANSWER_METRICS = (METRIC_FAITHFULNESS, METRIC_ANSWER_RELEVANCY)
GROUND_TRUTH_METRICS = (METRIC_CONTEXT_PRECISION, METRIC_CONTEXT_RECALL)


# ===========二、请求模型==========
class EvalRecord(BaseModel):
    """单条评估记录（设计文档 §9.2）。"""

    # question：必填检索问题。
    question: str = Field(min_length=1)
    # answer：被评估系统的回答；缺席时 answer 类指标被剔除。
    answer: str | None = None
    # contexts：检索上下文片段；缺席时可由服务端自动检索补全。
    contexts: list[str] | None = None
    # ground_truth：人工标注参考答案；缺席时 context 类指标被剔除。
    ground_truth: str | None = None

    @field_validator("question")
    @classmethod
    def _clean_question(cls, raw: str) -> str:
        """question 必须含非空白内容。

        Args:
            raw: 请求中的问题文本。
        Returns:
            去除首尾空白后的原值。
        Raises:
            ValueError: 纯空白时抛出（FastAPI 转 422）。
        """
        cleaned = raw.strip()
        if not cleaned:
            raise ValueError("question 不可为空白")
        return cleaned

    @field_validator("answer", "ground_truth")
    @classmethod
    def _blank_to_none(cls, raw: str | None) -> str | None:
        """answer/ground_truth 纯空白视为缺席。

        Args:
            raw: 请求中的文本。
        Returns:
            去除首尾空白后的值；空白返回 ``None``。
        """
        if raw is None:
            return None
        return raw.strip() or None

    @field_validator("contexts")
    @classmethod
    def _clean_contexts(cls, raw: list[str] | None) -> list[str] | None:
        """剔除上下文中的纯空白片段；全部为空时视为缺席。

        Args:
            raw: 请求中的上下文片段列表。
        Returns:
            清洗后的片段列表；空列表或缺席返回 ``None``。
        """
        if raw is None:
            return None
        cleaned = [item.strip() for item in raw if item and item.strip()]
        return cleaned or None


class EvalRequest(BaseModel):
    """POST /api/eval 请求体。"""

    # records：评估集；上限取 [eval] max_records（LLM 裁判按记录×指标计费）。
    records: list[EvalRecord] = Field(
        min_length=1, max_length=Config().EVAL_MAX_RECORDS
    )
    # metrics：指标名白名单校验；缺省评估全部四项。
    metrics: list[str] | None = None
    # knowledge_id：autofill_contexts=true 时必填，自动检索的目标知识库。
    knowledge_id: str | None = None
    # top_k：自动检索补全上下文时的返回条数。
    top_k: int = Field(default=3, ge=1, le=20)
    # autofill_contexts：为缺 contexts 的记录走检索链路自动补全（回归评估用）。
    autofill_contexts: bool = False

    @field_validator("metrics")
    @classmethod
    def _check_metrics(cls, raw: list[str] | None) -> list[str] | None:
        """指标名必须在白名单内，重复名去重保序。

        Args:
            raw: 请求中的指标名列表。
        Returns:
            去重后的指标名列表；缺席返回 ``None``（评估全部）。
        Raises:
            ValueError: 含未知指标名时抛出（FastAPI 转 422）。
        """
        if raw is None:
            return None
        cleaned: list[str] = []
        for name in raw:
            if name not in METRIC_NAMES:
                raise ValueError(
                    f"未知指标 {name!r}，可选：{', '.join(METRIC_NAMES)}"
                )
            if name not in cleaned:
                cleaned.append(name)
        return cleaned or None

    @field_validator("knowledge_id")
    @classmethod
    def _clean_knowledge_id(cls, raw: str | None) -> str | None:
        """knowledge_id 纯空白视为缺席。"""
        if raw is None:
            return None
        return raw.strip() or None


# ===========三、覆盖校验与数据集转换==========
def resolve_metric_names(request: EvalRequest) -> list[str]:
    """取本次评估的指标名列表（未指定时为全部四项）。

    Args:
        request: 已校验的评估请求。
    Returns:
        指标名列表（保序）。
    """
    return list(request.metrics) if request.metrics else list(METRIC_NAMES)


def resolve_runnable_metrics(
    metric_names: list[str], records: list[EvalRecord]
) -> tuple[list[str], dict[str, int]]:
    """按记录字段覆盖度拆分可运行指标与被剔除指标。

    指标级降级：某指标要求的字段（answer/contexts/ground_truth）只要在
    任一记录上缺失即整指标剔除，避免 ragas 对缺字段记录抛错中断整轮。

    Args:
        metric_names: 待运行的指标名列表。
        records: 规范化后的评估记录。
    Returns:
        二元组：可运行指标名列表与 ``{指标名: 缺字段记录数}``。
    """
    runnable: list[str] = []
    dropped: dict[str, int] = {}
    for name in metric_names:
        missing = sum(
            1
            for record in records
            if (name in ANSWER_METRICS and not record.answer)
            or (not record.contexts)
            or (name in GROUND_TRUTH_METRICS and not record.ground_truth)
        )
        if missing:
            dropped[name] = missing
        else:
            runnable.append(name)
    return runnable, dropped


def to_dataset_rows(records: list[EvalRecord]) -> dict[str, list]:
    """记录列表转 ragas ``Dataset.from_dict`` 所需列式字典。

    缺席字段以 ``None`` 占位——可运行指标已保证其所需字段在全部记录上
    存在，占位值不会被任何指标读到。

    Args:
        records: 规范化后的评估记录。
    Returns:
        ``question/answer/contexts/ground_truth`` 四列对齐的字典。
    """
    return {
        "question": [record.question for record in records],
        "answer": [record.answer for record in records],
        "contexts": [record.contexts for record in records],
        "ground_truth": [record.ground_truth for record in records],
    }
