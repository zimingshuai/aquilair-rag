"""进程内本体项目同步状态机：标记同步阶段，供检索侧拒绝同步中/半写数据。

主要 Input：项目 ID（``mark_started`` / ``mark_write_started`` / ``mark_blocked``
/ ``mark_failed`` / ``mark_finished`` / ``is_active`` 调用时传入的字符串）。
主要 Output：无返回值，或 ``is_active`` 返回布尔值表示该项目当前是否处于
同步中、写入中或失败待重建（blocked）；本模块只维护进程内线程安全状态，
不做持久化（崩溃或失败恢复由启动期读取账本 ``syncing`` / ``failed`` 行后
重新注册为 blocked）。

状态流转：
- ``syncing``：开始同步（拉取/校验/编码阶段），失败后释放（不阻断检索）。
- ``writing``：进入 Milvus 写入阶段，失败后转 ``blocked``（半写数据不可检索）。
- ``blocked``：写入失败或启动恢复，直到下一次完整同步成功才解除。
"""

import threading

# ===========一、状态常量与进程内注册表==========
# STATE_SYNCING / STATE_WRITING / STATE_BLOCKED：项目同步状态取值。
STATE_SYNCING = "syncing"
STATE_WRITING = "writing"
STATE_BLOCKED = "blocked"
# _lock：保护状态字典的互斥锁（索引器标记 / 检索侧检查并发访问）。
_lock = threading.Lock()
# _states：项目 ID -> 当前同步状态（进程内唯一状态源）。
_states: dict[str, str] = {}


# ===========二、状态流转接口==========
def mark_started(project_id: str) -> None:
    """标记项目开始同步；已处于 ``blocked`` 时保持阻断不变。

    Args:
        project_id: 本体项目 ID。
    Returns:
        None。
    """
    with _lock:
        if _states.get(project_id) != STATE_BLOCKED:
            _states[project_id] = STATE_SYNCING


def mark_write_started(project_id: str) -> None:
    """标记项目进入 Milvus 写入阶段；已处于 ``blocked`` 时保持阻断。

    Args:
        project_id: 本体项目 ID。
    Returns:
        None。
    """
    with _lock:
        if _states.get(project_id) != STATE_BLOCKED:
            _states[project_id] = STATE_WRITING


def mark_blocked(project_id: str) -> None:
    """把项目标记为阻断（写入失败半写或启动恢复失败待重建）。

    Args:
        project_id: 本体项目 ID。
    Returns:
        None。
    """
    with _lock:
        _states[project_id] = STATE_BLOCKED


def mark_failed(project_id: str) -> None:
    """按当前阶段处理失败：写入中或已阻断转 ``blocked``，否则移除状态。

    Args:
        project_id: 本体项目 ID。
    Returns:
        None。
    """
    with _lock:
        if _states.get(project_id) in (STATE_WRITING, STATE_BLOCKED):
            _states[project_id] = STATE_BLOCKED
        else:
            _states.pop(project_id, None)


def mark_finished(project_id: str) -> None:
    """标记项目同步成功结束，解除任何状态（含 ``blocked``）。

    Args:
        project_id: 本体项目 ID。
    Returns:
        None。
    """
    with _lock:
        _states.pop(project_id, None)


def is_active(project_id: str) -> bool:
    """检查项目是否处于不可检索状态（syncing / writing / blocked）。

    Args:
        project_id: 本体项目 ID。
    Returns:
        项目处于同步中、写入中或失败阻断时返回 True，否则返回 False。
    """
    with _lock:
        return project_id in _states
