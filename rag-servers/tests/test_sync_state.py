"""验证进程内同步状态注册表的标记、释放与线程安全。

主要 Input：项目 ID 与并发线程（直接调用同步状态模块的接口）。
主要 Output：``is_active`` 在标记/释放前后的布尔断言与并发读写一致性的
断言结果。

全部为进程内测试：不连接任何外部服务。
"""

import threading

from ingestion.ontology.sync_state import (
    is_active,
    mark_blocked,
    mark_failed,
    mark_finished,
    mark_started,
    mark_write_started,
)


# ===========一、基本标记与释放==========
def test_mark_started_and_finished_toggle_state() -> None:
    """验证标记开始后为 active，释放后恢复非 active 且释放幂等。"""
    project_id = "test-sync-state-project"
    assert is_active(project_id) is False
    try:
        mark_started(project_id)
        assert is_active(project_id) is True
    finally:
        mark_finished(project_id)
    assert is_active(project_id) is False
    # 重复释放不报错、不影响其他项目。
    mark_finished(project_id)
    assert is_active(project_id) is False


def test_projects_are_isolated() -> None:
    """验证一个项目处于同步中不影响其他项目的状态。"""
    active_project = "test-sync-active-project"
    other_project = "test-sync-other-project"
    try:
        mark_started(active_project)
        assert is_active(active_project) is True
        assert is_active(other_project) is False
    finally:
        mark_finished(active_project)


# ===========二、阶段状态机==========
def test_write_phase_failure_becomes_blocked_and_finish_clears() -> None:
    """写入阶段失败转为 blocked，重复开始/写入不解除，成功结束才清除。"""
    project_id = "test-sync-blocked-project"
    try:
        mark_started(project_id)
        assert is_active(project_id) is True
        mark_write_started(project_id)
        mark_failed(project_id)
        assert is_active(project_id) is True  # writing 失败 → blocked
        # blocked 下再次开始/写入/失败均保持阻断。
        mark_started(project_id)
        mark_write_started(project_id)
        mark_failed(project_id)
        assert is_active(project_id) is True
    finally:
        mark_finished(project_id)
    assert is_active(project_id) is False


def test_failure_before_write_releases_state() -> None:
    """syncing 阶段失败不阻断检索；未知项目失败同样保持非 active。"""
    project_id = "test-sync-prewrite-project"
    mark_started(project_id)
    mark_failed(project_id)
    assert is_active(project_id) is False
    mark_failed("test-sync-unknown-project")
    assert is_active("test-sync-unknown-project") is False


def test_mark_blocked_persists_until_finished() -> None:
    """启动恢复标记的 blocked 在开始/写入后仍阻断，直到成功结束清除。"""
    project_id = "test-sync-restart-project"
    try:
        mark_blocked(project_id)
        assert is_active(project_id) is True
        mark_started(project_id)
        assert is_active(project_id) is True
        mark_write_started(project_id)
        assert is_active(project_id) is True
        mark_finished(project_id)
        assert is_active(project_id) is False
    finally:
        mark_finished(project_id)


# ===========三、线程安全==========
def test_concurrent_mark_and_check_is_thread_safe() -> None:
    """验证并发标记/检查/释放不产生竞态异常且最终全部释放。"""
    project_id = "test-sync-threaded-project"
    barrier = threading.Barrier(8)
    errors: list[Exception] = []

    def worker() -> None:
        """并发执行标记、检查与释放。"""
        try:
            barrier.wait()
            mark_started(project_id)
            assert is_active(project_id) is True
            mark_finished(project_id)
        except Exception as exc:  # pragma: no cover - 断言失败收集
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert is_active(project_id) is False
