"""进程内本体项目同步状态注册表：标记哪些项目正在全量重建，供检索侧拒绝访问。

主要 Input：项目 ID（``mark_started`` / ``mark_finished`` / ``is_active``
调用时传入的字符串）。
主要 Output：无返回值，或 ``is_active`` 返回布尔值表示该项目当前是否正在
同步；本模块只维护进程内线程安全状态，不做持久化（崩溃恢复由启动期读取
账本 ``syncing`` 行后重新注册）。
"""

import threading

# ===========一、进程内状态注册表==========
# _lock：保护活跃项目集合的互斥锁（索引器标记 / 检索侧检查并发访问）。
_lock = threading.Lock()
# _active_projects：当前正在同步的本体项目 ID 集合（进程内唯一状态源）。
_active_projects: set[str] = set()


# ===========二、状态操作接口==========
def mark_started(project_id: str) -> None:
    """标记指定本体项目开始同步（进入不可检索状态）。

    Args:
        project_id: 本体项目 ID。
    Returns:
        None。
    """
    with _lock:
        _active_projects.add(project_id)


def mark_finished(project_id: str) -> None:
    """标记指定本体项目同步结束（恢复可检索状态）。

    Args:
        project_id: 本体项目 ID。
    Returns:
        None。
    """
    with _lock:
        _active_projects.discard(project_id)


def is_active(project_id: str) -> bool:
    """检查指定本体项目当前是否正在同步。

    Args:
        project_id: 本体项目 ID。
    Returns:
        项目处于同步中返回 True，否则返回 False。
    """
    with _lock:
        return project_id in _active_projects
