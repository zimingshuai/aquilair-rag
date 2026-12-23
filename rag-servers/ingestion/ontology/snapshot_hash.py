"""工作区模型快照内容哈希计算（同步变更检测依据）。

主要 Input：本体平台返回的工作区模型原始 dict。
主要 Output：剔除画布坐标 ``position`` 后规范化 JSON 的 sha256 十六进制摘要。
"""

import hashlib
import json


# ===========一、快照规范化与哈希==========
def _strip_position(value: object) -> object:
    """递归剔除字典中的 ``position`` 键（画布坐标），不修改入参。

    Args:
        value: 任意嵌套结构（dict / list / 标量）。
    Returns:
        剔除 ``position`` 后的新结构；标量原样返回。
    """
    if isinstance(value, dict):
        return {
            key: _strip_position(item)
            for key, item in value.items()
            if key != "position"
        }
    if isinstance(value, list):
        return [_strip_position(item) for item in value]
    return value


def compute_snapshot_hash(data: dict) -> str:
    """计算工作区模型快照的内容哈希（变更检测依据）。

    先递归剔除所有字典中的 ``position`` 键——画布坐标只反映布局拖动，
    不应触发重建；再对剩余结构做规范化 JSON（``ensure_ascii=False``、
    键排序、紧凑分隔符、不可序列化对象取 ``str``）后取 sha256。

    Args:
        data: 工作区模型原始 dict（纯函数，不做修改）。
    Returns:
        sha256 十六进制摘要文本。
    """
    normalized = json.dumps(
        _strip_position(data),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
