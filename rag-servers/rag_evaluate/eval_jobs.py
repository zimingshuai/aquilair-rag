"""评估作业生命周期：后台线程执行、状态查询与报告 JSON 存取。

主要 Input：``EvalRequest`` 评估请求。
主要 Output：作业状态视图（running / completed / failed）与报告目录下的
JSON 报告文件。

并发模型：与 ``api.admin._trigger_sync`` 同款互斥——本进程同一时刻至多
一轮评估（LLM 裁判按「记录 × 指标」次数调用且耗时分钟级），重复触发由
管理接口转 409。报告先写临时文件再原子替换；管理服务重启后内存作业态
丢失，状态查询回读磁盘上的已完成报告。
"""

import json
import os
import re
import tempfile
import threading
import uuid
from datetime import datetime

from base.config import Config
from base.create_logger import bind_request_id, get_request_id, logger
from base.metrics import observe_job
from rag_evaluate.eval_records import EvalRequest

# ===========一、模块常量==========
# config：应用配置单例（报告目录、重试参数等）。
config = Config()
# REPORT_ID_PATTERN：合法 report_id 形态（本模块生成），用于状态查询的
# 路径拼接前校验，杜绝路径穿越。
REPORT_ID_PATTERN = re.compile(r"eval-\d{8}-\d{6}-[0-9a-f]{6}")
# TERMINAL_STATES：终态集合（写入 finished_at）。
TERMINAL_STATES = ("completed", "failed")
# _JOBS：进程内作业状态表（report_id -> 状态视图）。
_JOBS: dict[str, dict] = {}
# _JOBS_LOCK：状态表读写锁。
_JOBS_LOCK = threading.Lock()
# _EVAL_SLOT：评估执行互斥槽（非阻塞获取，防重复触发双跑）。
_EVAL_SLOT = threading.Lock()


# ===========二、作业触发==========
def start_evaluation(request: EvalRequest) -> dict | None:
    """把评估请求投递到后台线程执行。

    Args:
        request: 已校验的评估请求。
    Returns:
        触发成功的作业状态视图；已有一轮评估在执行时返回 ``None``。
    """
    if not _EVAL_SLOT.acquire(blocking=False):
        return None
    report_id = _new_report_id()
    job = {
        "report_id": report_id,
        "status": "running",
        "submitted_at": _now_iso(),
        "finished_at": None,
    }
    with _JOBS_LOCK:
        _JOBS[report_id] = job
    request_id = get_request_id()
    threading.Thread(
        target=_execute,
        args=(report_id, request, request_id),
        daemon=True,
        name="admin-eval",
    ).start()
    return dict(job)


def _execute(report_id: str, request: EvalRequest, request_id: str = "-") -> None:
    """线程体：执行评估、持久化报告并更新作业状态。

    评估框架级异常与业务失败统一落 failed，原因写入作业视图供轮询端点
    返回；不向线程外传播。

    Args:
        report_id: 本轮报告标识。
        request: 评估请求。
        request_id: 触发请求的标识（写进后台线程日志，便于关联）。
    Returns:
        None。
    """
    bind_request_id(request_id)
    try:
        # 延迟导入：ragas 及其 langchain 家族只在真正评估时装载。
        from rag_evaluate.ragas_evaluator import EvalFailure, run_evaluation

        report = {"report_id": report_id, **run_evaluation(request)}
        _save_report(report)
        logger.info(
            "====RAGAS 评估完成==: %s，aggregate=%s",
            report_id,
            report.get("aggregate"),
        )
        # completed 状态置在存取与日志全部成功之后，避免收尾环节异常
        # 把已完成的作业误标为 failed。
        _update_job(report_id, status="completed", report=report)
        observe_job("eval", "success")
    except EvalFailure as exc:
        observe_job("eval", "error")
        logger.warning("====RAGAS 评估失败==: %s，原因: %s", report_id, exc)
        _update_job(report_id, status="failed", reason=str(exc))
    except Exception:
        observe_job("eval", "error")
        logger.exception("====RAGAS 评估异常==: %s", report_id)
        _update_job(report_id, status="failed", reason="评估执行异常，详见服务日志")
    finally:
        _EVAL_SLOT.release()


def get_evaluation(report_id: str) -> dict | None:
    """查询评估作业状态；进程重启后回读磁盘上的已完成报告。

    Args:
        report_id: 评估报告标识。
    Returns:
        作业状态视图；标识非法或作业/报告均不存在时返回 ``None``。
    """
    if not REPORT_ID_PATTERN.fullmatch(report_id):
        return None
    with _JOBS_LOCK:
        job = _JOBS.get(report_id)
    if job is not None:
        return dict(job)
    report = _load_report(report_id)
    if report is None:
        return None
    return {
        "report_id": report_id,
        "status": "completed",
        "submitted_at": report.get("created_at"),
        "finished_at": report.get("created_at"),
        "report": report,
    }


# ===========三、状态与报告存取==========
def _update_job(report_id: str, **fields: object) -> None:
    """按 report_id 更新内存作业视图，终态时补写 finished_at。

    Args:
        report_id: 评估报告标识。
        **fields: 待合并的状态字段（status / report / reason）。
    Returns:
        None。
    """
    with _JOBS_LOCK:
        job = _JOBS.get(report_id)
        if job is None:
            return
        job.update(fields)
        if job.get("status") in TERMINAL_STATES:
            job["finished_at"] = _now_iso()


def _new_report_id() -> str:
    """生成时间戳 + 短随机后缀的报告标识。

    Returns:
        ``eval-YYYYmmdd-HHMMSS-xxxxxx`` 形态的标识。
    """
    return "eval-{}-{}".format(
        datetime.now().strftime("%Y%m%d-%H%M%S"), uuid.uuid4().hex[:6]
    )


def _now_iso() -> str:
    """当前时间的秒级 ISO 字符串。

    Returns:
        如 ``2026-08-31T12:00:00``。
    """
    return datetime.now().isoformat(timespec="seconds")


def _report_path(report_id: str) -> str:
    """报告文件绝对路径（report_id 已经 ``REPORT_ID_PATTERN`` 校验）。

    Args:
        report_id: 评估报告标识。
    Returns:
        报告目录下的 JSON 文件路径。
    """
    return os.path.join(config.EVAL_REPORT_DIR, f"{report_id}.json")


def _save_report(report: dict) -> None:
    """原子化写入报告 JSON（临时文件 + os.replace）。

    Args:
        report: 已组装的完整报告字典。
    Returns:
        None。
    Raises:
        OSError: 报告目录创建或文件写入失败（评估结果仅存在于内存作业态）。
    """
    os.makedirs(config.EVAL_REPORT_DIR, exist_ok=True)
    descriptor, temp_path = tempfile.mkstemp(
        dir=config.EVAL_REPORT_DIR, suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False)
        os.replace(temp_path, _report_path(report["report_id"]))
    except OSError:
        # 写入失败时清理半成品临时文件，避免报告目录残留垃圾。
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise


def _load_report(report_id: str) -> dict | None:
    """读取磁盘上的已完成报告。

    Args:
        report_id: 评估报告标识。
    Returns:
        报告字典；文件缺失或损坏时返回 ``None``。
    """
    try:
        with open(_report_path(report_id), encoding="utf-8") as handle:
            report = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("====评估报告读取失败==: %s，原因: %s", report_id, exc)
        return None
    return report if isinstance(report, dict) else None
