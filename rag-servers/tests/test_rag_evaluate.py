"""验证 rag_evaluate 评估模块：契约校验、适配桥、报告组装与作业生命周期。

主要 Input：EvalRequest 评估请求与注入的假评估函数 / 假模型客户端。
主要 Output：§9.2 契约校验结果、ragas 适配行为与报告 JSON 存取。

隔离策略：真实 ragas 执行不进单元测试——评估器经 ``evaluate_fn`` 注入
假分数行覆盖报告组装逻辑；桥接层用假 ``LLMClient`` /
``EmbeddingClient`` 验证适配行为；作业层用 tmp_path 报告目录与
monkeypatch 的 ``run_evaluation`` 验证线程生命周期与落盘回读。
"""

import math
import os
import threading
import time

import pytest
from pydantic import ValidationError

import rag_evaluate.eval_jobs as eval_jobs_mod
from rag_evaluate.eval_jobs import get_evaluation, start_evaluation
from rag_evaluate.eval_records import (
    METRIC_NAMES,
    EvalRecord,
    EvalRequest,
    resolve_metric_names,
    resolve_runnable_metrics,
    to_dataset_rows,
)
from rag_evaluate.langchain_bridge import RagasChatModel, RagasEmbeddings
from rag_evaluate.ragas_evaluator import EvalFailure, run_evaluation

# ===========一、测试辅助==========
@pytest.fixture(autouse=True)
def _reset_job_state():
    """隔离作业层模块状态：清空状态表并防御性释放互斥槽。

    Yields:
        None（用例执行）。
    """
    yield
    eval_jobs_mod._JOBS.clear()
    if eval_jobs_mod._EVAL_SLOT.locked():
        eval_jobs_mod._EVAL_SLOT.release()


def _request(**overrides) -> EvalRequest:
    """构造最小合法评估请求并按需覆盖字段。

    Args:
        overrides: 请求字段覆盖值。
    Returns:
        已构造的 ``EvalRequest``。
    """
    record = {
        "question": "供应商A的付款账期是多少天？",
        "answer": "月结 60 天",
        "contexts": ["供应商A的付款账期为月结 60 天。"],
        "ground_truth": "月结 60 天",
    }
    payload = {"records": [record]}
    payload.update(overrides)
    return EvalRequest(**payload)


class _FakeLLMClient:
    """恒定回复的假补全客户端（记录收到的提示词）。"""

    def __init__(self, text: str = "假回答") -> None:
        """固定返回文本。

        Args:
            text: 每次补全返回的文本。
        Returns:
            None。
        """
        self.text = text
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        """记录提示词并返回固定文本。

        Args:
            prompt: 待补全提示词。
        Returns:
            固定文本。
        """
        self.prompts.append(prompt)
        return self.text


class _FailingLLMClient:
    """恒定抛错的假补全客户端（验证异常透传给 ragas 重试）。"""

    def generate(self, prompt: str) -> str:
        """模拟服务失败。

        Args:
            prompt: 待补全提示词（未使用）。
        Returns:
            None。
        Raises:
            RuntimeError: 每次调用抛出。
        """
        raise RuntimeError("LLM 服务调用失败")


class _FakeEmbeddingClient:
    """确定性假双向量客户端（按文本长度回定向量）。"""

    def encode_dense(self, texts):
        """返回与文本长度对齐的伪向量。

        Args:
            texts: 待编码文本列表。
        Returns:
            每项 ``[长度, 1.0]`` 的伪稠密向量列表。
        """
        return [[float(len(text)), 1.0] for text in texts]


def _wait_terminal(report_id: str, timeout: float = 5.0) -> dict:
    """轮询作业直至终态。

    Args:
        report_id: 评估报告标识。
        timeout: 最长等待秒数。
    Returns:
        终态作业视图。
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = get_evaluation(report_id)
        if job is not None and job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.02)
    raise AssertionError("评估作业未在时限内到达终态")


# ===========二、请求契约==========
def test_eval_request_rejects_unknown_metric_and_blank_question() -> None:
    """验证未知指标名与空白问题被 422 契约拒绝。"""
    with pytest.raises(ValidationError):
        _request(metrics=["not_a_metric"])
    with pytest.raises(ValidationError):
        _request(records=[{"question": "   "}])
    with pytest.raises(ValidationError):
        _request(records=[])


def test_eval_record_cleans_blank_fields() -> None:
    """验证纯空白 answer/ground_truth/contexts 规整为缺席。"""
    record = EvalRecord(
        question=" 问题 ",
        answer="  ",
        contexts=[" ", "片段", ""],
        ground_truth=" ",
    )
    assert record.question == "问题"
    assert record.answer is None
    assert record.contexts == ["片段"]
    assert record.ground_truth is None


def test_resolve_runnable_metrics_drops_by_coverage() -> None:
    """验证字段覆盖不全的指标被剔除且带缺席计数。"""
    records = [
        _request().records[0],
        EvalRecord(question="问题B", contexts=["片段"], ground_truth="参考"),
    ]
    runnable, dropped = resolve_runnable_metrics(list(METRIC_NAMES), records)
    assert runnable == ["context_precision", "context_recall"]
    assert dropped == {
        "faithfulness": 1,
        "answer_relevancy": 1,
    }


def test_resolve_metric_names_defaults_and_order() -> None:
    """验证未指定指标时默认全四项、指定时去重保序。"""
    assert resolve_metric_names(_request()) == list(METRIC_NAMES)
    assert resolve_metric_names(
        _request(metrics=["context_recall", "faithfulness", "context_recall"])
    ) == ["context_recall", "faithfulness"]


def test_to_dataset_rows_alignment() -> None:
    """验证列式数据与记录逐条对齐。"""
    rows = to_dataset_rows(_request().records)
    assert rows["question"] == ["供应商A的付款账期是多少天？"]
    assert rows["contexts"] == [["供应商A的付款账期为月结 60 天。"]]


# ===========二 A、裁判模型配置解析==========
def test_eval_llm_config_resolves_with_fallback(tmp_path) -> None:
    """验证裁判 LLM 配置：显式覆盖生效、留空回退复用 [llm] 已解析值。"""
    from base.config import Config

    # 项目默认配置：[eval] llm_model 已填方舟接入点，base_url 留空回退。
    config = Config()
    raw_model = config.cf.get("eval", "llm_model", fallback="").strip()
    if raw_model:
        assert config.EVAL_LLM_MODEL == raw_model
    else:
        assert config.EVAL_LLM_MODEL == config.LLM_MODEL
    assert config.EVAL_LLM_BASE_URL == config.LLM_BASE_URL
    # Key 回退链：[eval] api_key 为空时与 [llm] 已解析 Key（含方舟回退）一致。
    assert config.EVAL_LLM_API_KEY == config.LLM_API_KEY

    # 临时配置：显式覆盖 base_url/model，api_key 留空继续走回退链。
    ini = tmp_path / "config.ini"
    ini.write_text(
        "[llm]\n"
        "base_url = https://rewrite.example.com/v1\n"
        "model = rewrite-model\n"
        "api_key =\n"
        "[eval]\n"
        "llm_base_url = https://judge.example.com/v1\n"
        "llm_model = ep-20260831174701-9mmz8\n"
        "api_key =\n",
        encoding="utf-8",
    )
    overridden = Config(config_file=str(ini))
    assert overridden.EVAL_LLM_BASE_URL == "https://judge.example.com/v1"
    assert overridden.EVAL_LLM_MODEL == "ep-20260831174701-9mmz8"
    # api_key 留空 → 回退 [llm]：env 未注入时为空串（同 fail-closed 语义）。
    expected_key = os.getenv("RAG_LLM_API_KEY", "") or overridden.LLM_API_KEY
    assert overridden.EVAL_LLM_API_KEY == expected_key


class _Human:
    """最小消息桩（避免引入 Langchain 消息构造细节）。"""

    def __init__(self, content: str) -> None:
        """保存文本内容。

        Args:
            content: 消息文本。
        Returns:
            None。
        """
        self.content = content


# ===========三、Langchain 适配桥==========
def test_chat_model_returns_client_text() -> None:
    """验证补全模型把消息拼接为提示词并包装客户端输出。"""
    client = _FakeLLMClient(text="模型输出")
    model = RagasChatModel(client=client)
    result = model._generate([_Human("提示词")])
    assert result.generations[0].message.content == "模型输出"
    assert client.prompts == ["提示词"]


def test_chat_model_propagates_client_failure() -> None:
    """验证客户端失败异常透传（由 ragas 按退避策略重试）。"""
    model = RagasChatModel(client=_FailingLLMClient())
    with pytest.raises(RuntimeError):
        model._generate([_Human("提示词")])


def test_embeddings_delegate_to_client() -> None:
    """验证稠密向量适配的批量与单条路径。"""
    adapter = RagasEmbeddings(client=_FakeEmbeddingClient())
    assert adapter.embed_query("问题") == [2.0, 1.0]
    assert adapter.embed_documents(["问题", "上下文"]) == [[2.0, 1.0], [3.0, 1.0]]


# ===========四、评估器报告组装==========
def test_run_evaluation_builds_report_with_injected_scores() -> None:
    """验证注入假分数时的聚合均值与逐记录对齐。"""

    def fake_evaluate(dataset_rows, metric_names):
        """按记录顺序返回固定分数行。"""
        assert metric_names == ["faithfulness", "context_recall"]
        assert len(dataset_rows["question"]) == 2
        return [
            {"faithfulness": 0.8, "context_recall": 0.6},
            {"faithfulness": 1.0, "context_recall": 0.8},
        ]

    request = _request(metrics=["faithfulness", "context_recall"])
    request.records.append(
        EvalRecord(
            question="问题B",
            answer="答案B",
            contexts=["片段B"],
            ground_truth="参考B",
        )
    )
    report = run_evaluation(request, evaluate_fn=fake_evaluate)
    assert report["aggregate"] == {"faithfulness": 0.9, "context_recall": 0.7}
    assert [row["question"] for row in report["per_record"]] == [
        "供应商A的付款账期是多少天？",
        "问题B",
    ]
    assert report["meta"]["runnable_metrics"] == ["faithfulness", "context_recall"]
    assert report["request"]["record_count"] == 2
    # 报告 model 段必须反映评估裁判配置（[eval] llm_*），而非 [llm] 改写模型。
    from base.config import Config

    conf = Config()
    assert report["model"]["llm_model"] == conf.EVAL_LLM_MODEL
    assert report["model"]["llm_base_url"] == conf.EVAL_LLM_BASE_URL


def test_run_evaluation_converts_nan_to_null() -> None:
    """验证 NaN 分数以 null 呈现并计入 notes。"""

    def fake_evaluate(dataset_rows, metric_names):
        """全部指标任务失败的分数行（NaN）。"""
        return [
            {name: math.nan for name in metric_names},
        ]

    report = run_evaluation(_request(), evaluate_fn=fake_evaluate)
    assert report["aggregate"]["faithfulness"] is None
    assert report["per_record"][0]["scores"]["faithfulness"] is None
    assert any("NaN" in note for note in report["meta"]["notes"])


def test_run_evaluation_fails_without_runnable_metrics() -> None:
    """验证全记录缺 answer/contexts 时抛 EvalFailure。"""
    request = _request(records=[{"question": "问题", "ground_truth": "参考"}])
    with pytest.raises(EvalFailure):
        run_evaluation(request, evaluate_fn=lambda rows, names: [])


def test_autofill_contexts_uses_retrieval(monkeypatch) -> None:
    """验证自动补全走检索编排并原地填充记录。"""
    filled: list[tuple[str, str, int]] = []

    class _FakeRAG:
        """记录调用参数的假检索编排器。"""

        def retrieve(self, query, knowledge_id, top_k=3):
            """返回固定父块 records。"""
            filled.append((query, knowledge_id, top_k))
            return [{"content": f"{query} 的检索片段"}]

    import sources.documents.rag_system as rag_system_mod

    monkeypatch.setattr(rag_system_mod, "rag_system", _FakeRAG())
    request = _request(
        autofill_contexts=True,
        knowledge_id="kb-supplychain-001",
        records=[{"question": "问题", "answer": "答案", "ground_truth": "参考"}],
    )
    report = run_evaluation(request, evaluate_fn=lambda rows, names: [])
    assert filled == [("问题", "kb-supplychain-001", 3)]
    assert request.records[0].contexts == ["问题 的检索片段"]
    assert report["meta"]["contexts_autofilled"] == 1


def test_autofill_requires_knowledge_id() -> None:
    """验证开启自动补全但缺 knowledge_id 时抛 EvalFailure。"""
    request = _request(autofill_contexts=True)
    with pytest.raises(EvalFailure):
        run_evaluation(request, evaluate_fn=lambda rows, names: [])


# ===========五、作业生命周期与报告存取==========
def test_job_lifecycle_completes_and_persists(monkeypatch, tmp_path) -> None:
    """验证作业从 running 到 completed、报告落盘且可回读。"""
    monkeypatch.setattr(eval_jobs_mod.config, "EVAL_REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(
        "rag_evaluate.ragas_evaluator.run_evaluation",
        lambda request, **kwargs: {
            "created_at": "2026-08-31T12:00:00",
            "duration_seconds": 0.1,
            "request": {},
            "model": {},
            "aggregate": {"faithfulness": 0.9},
            "per_record": [],
            "meta": {"runnable_metrics": ["faithfulness"], "dropped_metrics": {}, "contexts_autofilled": 0, "notes": []},
        },
    )
    job = start_evaluation(_request())
    assert job is not None and job["status"] == "running"

    finished = _wait_terminal(job["report_id"])
    assert finished["status"] == "completed"
    assert finished["report"]["aggregate"] == {"faithfulness": 0.9}

    # 进程重启语义：清空内存态后从磁盘回读已完成报告。
    eval_jobs_mod._JOBS.clear()
    restored = get_evaluation(job["report_id"])
    assert restored is not None
    assert restored["status"] == "completed"
    assert restored["report"]["aggregate"] == {"faithfulness": 0.9}
    assert not eval_jobs_mod._EVAL_SLOT.locked()


def test_job_failure_records_reason(monkeypatch, tmp_path) -> None:
    """验证 EvalFailure 落 failed 态并释放互斥槽。"""
    monkeypatch.setattr(eval_jobs_mod.config, "EVAL_REPORT_DIR", str(tmp_path))

    def failing_run(request, **kwargs):
        """模拟无可运行指标的业务失败。"""
        raise EvalFailure("无可运行指标")

    monkeypatch.setattr("rag_evaluate.ragas_evaluator.run_evaluation", failing_run)
    job = start_evaluation(_request())
    finished = _wait_terminal(job["report_id"])
    assert finished["status"] == "failed"
    assert finished["reason"] == "无可运行指标"
    assert get_evaluation(job["report_id"])["status"] == "failed"
    assert not eval_jobs_mod._EVAL_SLOT.locked()


def test_job_conflict_when_slot_busy(monkeypatch, tmp_path) -> None:
    """验证已有评估在执行时重复触发返回 None。"""
    monkeypatch.setattr(eval_jobs_mod.config, "EVAL_REPORT_DIR", str(tmp_path))
    release = threading.Event()

    def blocking_run(request, **kwargs):
        """阻塞直至用例放行，模拟分钟级评估。"""
        release.wait(timeout=5)
        return {"aggregate": {}, "per_record": [], "meta": {}, "request": {}, "model": {}}

    monkeypatch.setattr("rag_evaluate.ragas_evaluator.run_evaluation", blocking_run)
    first = start_evaluation(_request())
    assert first is not None
    assert start_evaluation(_request()) is None
    release.set()
    _wait_terminal(first["report_id"])


def test_get_evaluation_rejects_malformed_id() -> None:
    """验证非法 report_id（含路径穿越形态）直接拒绝。"""
    assert get_evaluation("../../etc/passwd") is None
    assert get_evaluation("unknown-id") is None
