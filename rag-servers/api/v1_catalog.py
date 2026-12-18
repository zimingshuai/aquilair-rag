"""v1 知识库目录：本体项目以带命名空间的 knowledge_id 对外提供。

主要 Input：本体账本模型行与配置中的项目列表。
主要 Output：``KnowledgeBaseItem`` 列表、规范 ID 编解码与可用 ID 集合。

规范 ID：本体库 ``ontology:<项目ID>``。
"""

from api import v1_deps
from api.v1_models import KnowledgeBaseItem


ONTOLOGY_PREFIX = "ontology:"


def ontology_knowledge_id(project_id: str) -> str:
    """拼装本体项目的规范知识库 ID。"""
    return f"{ONTOLOGY_PREFIX}{project_id}"


def decode_knowledge_id(knowledge_id: str) -> str:
    """解析规范 ID 得到项目 ID。

    Args:
        knowledge_id: 规范知识库 ID。
    Returns:
        项目 ID。
    Raises:
        ValueError: 前缀非法或项目 ID 为空时抛出。
    """
    if knowledge_id.startswith(ONTOLOGY_PREFIX):
        project_id = knowledge_id[len(ONTOLOGY_PREFIX):]
        if project_id:
            return project_id
    raise ValueError(
        f"knowledge_id={knowledge_id!r} 非法，需以 '{ONTOLOGY_PREFIX}' 开头并带项目 ID"
    )


def _ontology_entry(project_id: str, row: dict) -> KnowledgeBaseItem:
    """组装一个本体项目的目录条目。"""
    return KnowledgeBaseItem(
        knowledge_id=ontology_knowledge_id(project_id),
        name=str(row.get("name") or project_id),
        description="",
        status=str(row.get("status") or "not_synced"),
        stats={
            "element_count": row.get("element_count", 0),
            "revision": row.get("revision", 0),
        },
        config={
            "indexed_element_types": list(
                v1_deps.ontology_config.INDEXED_ELEMENT_TYPES
            )
        },
        created_at=None,
        updated_at=row.get("updated_at") or row.get("synced_at"),
    )


def list_catalog_entries() -> list[KnowledgeBaseItem]:
    """按配置中的项目顺序列出全部本体项目的目录条目。"""
    rows = {
        str(row.get("id")): row
        for row in v1_deps.ontology_ledger.list_models()
    }
    return [
        _ontology_entry(project_id, rows.get(project_id, {}))
        for project_id in v1_deps.ontology_config.PROJECT_IDS
    ]


def list_available_knowledge_ids() -> list[str]:
    """返回全部已配置本体项目的规范知识库 ID（供检索校验用）。"""
    return [
        ontology_knowledge_id(project_id)
        for project_id in v1_deps.ontology_config.PROJECT_IDS
    ]


def filter_entries_for_context(entries: list[KnowledgeBaseItem], context) -> list[KnowledgeBaseItem]:
    """按 API Key 的 knowledge_ids 允许范围过滤目录条目（None 表示全部）。"""
    if context.knowledge_ids is None:
        return entries
    allowed = set(context.knowledge_ids)
    return [entry for entry in entries if entry.knowledge_id in allowed]
