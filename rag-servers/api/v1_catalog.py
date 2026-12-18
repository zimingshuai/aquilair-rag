"""v1 知识库目录：文档库与本体项目统一为带命名空间的 knowledge_id。

主要 Input：文档账本文档库行、本体账本模型行与配置中的项目列表。
主要 Output：``KnowledgeBaseItem`` 列表、规范 ID 编解码与可用 ID 集合。

规范 ID：
- 文档库：``documents:<知识库ID>``（如 ``documents:kb-supplychain-001``）
- 本体库：``ontology:<项目ID>``
"""

from api import v1_deps
from api.v1_models import KnowledgeBaseItem


ONTOLOGY_PREFIX = "ontology:"
DOCUMENT_PREFIX = "documents:"
_DOCUMENT_STATUSES = ("pending", "ingested", "failed", "deleted")


def document_knowledge_id(knowledge_id: str) -> str:
    """拼装文档库规范 ID。"""
    return f"{DOCUMENT_PREFIX}{knowledge_id}"


def ontology_knowledge_id(project_id: str) -> str:
    """拼装本体库规范 ID。"""
    return f"{ONTOLOGY_PREFIX}{project_id}"


def decode_knowledge_id(knowledge_id: str) -> tuple[str, str]:
    """解析规范 ID 为 (kind, 原始 ID)。

    Args:
        knowledge_id: 规范知识库 ID。
    Returns:
        ("document", 知识库 ID) 或 ("ontology", 项目 ID)。
    Raises:
        ValueError: 前缀非法或原始 ID 为空时抛出。
    """
    if knowledge_id.startswith(ONTOLOGY_PREFIX):
        raw_id = knowledge_id[len(ONTOLOGY_PREFIX):]
        if raw_id:
            return "ontology", raw_id
    elif knowledge_id.startswith(DOCUMENT_PREFIX):
        raw_id = knowledge_id[len(DOCUMENT_PREFIX):]
        if raw_id:
            return "document", raw_id
    raise ValueError(
        f"knowledge_id={knowledge_id!r} 非法，需以 '{DOCUMENT_PREFIX}' 或 '{ONTOLOGY_PREFIX}' 开头"
    )


def _document_status(documents: list[dict]) -> tuple[str, dict]:
    """由文档行统计文档库状态与计数。"""
    counts = {status: 0 for status in _DOCUMENT_STATUSES}
    for document in documents:
        status = str(document.get("status") or "")
        if status in counts:
            counts[status] += 1
    active = sum(counts[status] for status in ("pending", "ingested", "failed"))
    if active == 0:
        status = "empty"
    elif counts["pending"]:
        status = "syncing"
    elif counts["failed"]:
        status = "degraded"
    else:
        status = "ready"
    stats = {
        "documents": active,
        "ingested": counts["ingested"],
        "pending": counts["pending"],
        "failed": counts["failed"],
        "deleted": counts["deleted"],
    }
    return status, stats


def _document_entry(raw_id: str, row: dict | None) -> KnowledgeBaseItem:
    """组装一个文档知识库目录条目（需要查询该库文档统计）。"""
    row = row or {}
    documents = v1_deps.document_ledger.get_documents_by_kb(raw_id)
    status, stats = _document_status(documents)
    return KnowledgeBaseItem(
        knowledge_id=document_knowledge_id(raw_id),
        kind="document",
        name=raw_id,
        description=str(row.get("description") or ""),
        status=status,
        stats=stats,
        config={},
        created_at=row.get("created_at"),
        updated_at=row.get("updated_at"),
    )


def _ontology_entry(project_id: str, row: dict) -> KnowledgeBaseItem:
    """组装一个本体知识库目录条目。"""
    return KnowledgeBaseItem(
        knowledge_id=ontology_knowledge_id(project_id),
        kind="ontology",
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


def list_document_entries() -> list[KnowledgeBaseItem]:
    """列出全部文档知识库（账本知识库行 + 始终包含默认知识库）。"""
    rows = {
        str(row.get("id")): row
        for row in v1_deps.document_ledger.list_knowledge_bases()
    }
    default_id = v1_deps.config.DEFAULT_KNOWLEDGE_ID
    if default_id not in rows:
        rows[default_id] = {"id": default_id, "description": ""}
    return [
        _document_entry(raw_id, row)
        for raw_id, row in sorted(rows.items())
    ]


def list_ontology_entries() -> list[KnowledgeBaseItem]:
    """列出配置中的全部本体项目知识库。"""
    rows = {
        str(row.get("id")): row
        for row in v1_deps.ontology_ledger.list_models()
    }
    return [
        _ontology_entry(project_id, rows.get(project_id, {}))
        for project_id in v1_deps.ontology_config.PROJECT_IDS
    ]


def list_catalog_entries() -> list[KnowledgeBaseItem]:
    """列出全部知识库目录条目（文档库 + 本体库，按规范 ID 排序）。"""
    entries = list_document_entries() + list_ontology_entries()
    return sorted(entries, key=lambda item: item.knowledge_id)


def list_available_knowledge_ids() -> list[str]:
    """返回当前存在的全部规范知识库 ID（不计算文档统计，供检索校验用）。"""
    document_ids = {
        str(row.get("id"))
        for row in v1_deps.document_ledger.list_knowledge_bases()
    }
    document_ids.add(v1_deps.config.DEFAULT_KNOWLEDGE_ID)
    ids = [document_knowledge_id(raw_id) for raw_id in document_ids]
    ids.extend(
        ontology_knowledge_id(project_id)
        for project_id in v1_deps.ontology_config.PROJECT_IDS
    )
    return sorted(ids)


def default_knowledge_ids() -> list[str]:
    """全量密钥未指定 knowledge_ids 时的默认检索集合。"""
    ids = [document_knowledge_id(v1_deps.config.DEFAULT_KNOWLEDGE_ID)]
    default_project = v1_deps.ontology_config.DEFAULT_PROJECT_ID
    if default_project:
        ids.append(ontology_knowledge_id(default_project))
    return ids


def filter_entries_for_context(entries: list[KnowledgeBaseItem], context) -> list[KnowledgeBaseItem]:
    """按 API Key 的 knowledge_ids allowlist 过滤目录条目（None 表示全部）。"""
    if context.knowledge_ids is None:
        return entries
    allowed = set(context.knowledge_ids)
    return [entry for entry in entries if entry.knowledge_id in allowed]
