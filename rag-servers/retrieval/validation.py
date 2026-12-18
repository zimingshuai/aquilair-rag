"""本体检索共享查询服务的参数校验（元素类型与项目 ID）。

主要 Input：调用方传入的元素类型（单个/列表/None）、项目 ID 与配置的
已入库类型、项目列表。
主要 Output：规范化后的元素类型列表（或 None）；非法输入抛 ``ValueError``。
"""


def normalize_element_types(
    element_type, indexed_types
) -> list[str] | None:
    """把单个元素类型或类型列表规范化为已校验的列表。

    Args:
        element_type: None、单个字符串或字符串列表/元组。
        indexed_types: 已入库类型集合。
    Returns:
        校验通过的类型列表；None 或空列表返回 None（不过滤）。
    Raises:
        ValueError: 任一类型未入库或参数形态非法时抛出。
    """
    if element_type is None:
        return None
    if isinstance(element_type, str):
        values = [element_type]
    else:
        try:
            values = list(element_type)
        except TypeError as exc:
            raise ValueError("element_type 必须是字符串或字符串列表") from exc
    if not values:
        return None
    for value in values:
        if not isinstance(value, str) or value not in indexed_types:
            raise ValueError(
                f"element_type={value!r} 未入库，可选：{list(indexed_types)}"
            )
    return values


def validate_project_id(project_id: str | None, project_ids) -> None:
    """校验项目过滤参数是否在已配置项目内。

    Args:
        project_id: 项目 ID；None 表示不指定项目（检索默认项目）。
        project_ids: 配置的项目 ID 列表。
    Returns:
        None。
    Raises:
        ValueError: 非法时抛出，消息列出已配置项目。
    """
    if project_id is None or project_id in project_ids:
        return
    raise ValueError(
        f"project_id={project_id!r} 不在本体配置项目内，可选：{project_ids}"
    )
