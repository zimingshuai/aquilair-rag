"""新项目注册的参数校验：项目 ID 形态、长度与集合名冲突检查。

主要 Input：候选项目 ID、集合前缀与已配置项目 ID 列表。
主要 Output：校验通过返回 None；违规时返回 ``(HTTP 状态码, 错误消息)``。
"""

import re

from vector_store.schemas import MODEL_ID_MAX_LENGTH, project_collection_name


# PROJECT_ID_PATTERN：可注册项目 ID 的合法字符集（同时避免路径分隔符进入 URL）。
PROJECT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


# ===========一、项目 ID 校验==========
def validate_new_project_id(
    project_id: str,
    collection_prefix: str,
    existing_project_ids: tuple[str, ...],
) -> tuple[int, str] | None:
    """校验待注册项目 ID 的形态、长度、集合名合法性与冲突。

    Args:
        project_id: 已去首尾空白的候选项目 ID。
        collection_prefix: 本体元素集合名前缀。
        existing_project_ids: 已配置的项目 ID 列表。
    Returns:
        校验通过返回 None；否则返回 ``(HTTP 状态码, 错误消息)``。
    """
    if not project_id:
        return 400, "project_id 不可为空"
    if "," in project_id or any(char.isspace() for char in project_id):
        return 400, f"project_id={project_id!r} 非法，不可包含逗号或空白字符"
    if len(project_id.encode("utf-8")) > MODEL_ID_MAX_LENGTH:
        return (
            400,
            f"project_id 长度超过上限 {MODEL_ID_MAX_LENGTH} 字节（UTF-8）",
        )
    if not PROJECT_ID_PATTERN.fullmatch(project_id):
        return (
            400,
            f"project_id={project_id!r} 非法，只允许字母、数字、下划线与连字符",
        )
    try:
        candidate_collection = project_collection_name(
            collection_prefix, project_id
        )
    except ValueError as exc:
        return 400, str(exc)
    if project_id in existing_project_ids:
        return 409, f"项目 {project_id!r} 已在配置 project_ids 内"
    for existing_project in existing_project_ids:
        try:
            existing_collection = project_collection_name(
                collection_prefix, existing_project
            )
        except ValueError:
            continue
        if existing_collection == candidate_collection:
            return (
                409,
                f"项目 {project_id!r} 规范化后的集合名与已有项目 "
                f"{existing_project!r} 冲突",
            )
    return None
