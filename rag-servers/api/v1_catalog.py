"""v1 知识库目录：本体项目以带命名空间的 knowledge_id 对外提供。

主要 Input：本体账本模型行与配置中的项目列表。
主要 Output：``KnowledgeBaseItem`` 列表、规范 ID 编解码与可用 ID 集合。

规范 ID：本体库 ``ontology:<项目ID>``。目录列表带短 TTL 进程内缓存
（``[app] catalog_cache_ttl_seconds``，0 = 禁用），避免每次请求查询 Milvus。
"""

import threading
import time

from api import v1_deps
from api.v1_models import KnowledgeBaseItem
from base.config import shared_config


ONTOLOGY_PREFIX = "ontology:"
# _config：共享配置实例（目录缓存 TTL 来源）。
_config = shared_config()
# _CACHE_LOCK / _CACHE / _CACHE_GENERATION：目录缓存互斥锁、缓存条目与失效代际
# （代际用于阻止并发中的旧查询在失效后回写陈旧条目）。
_CACHE_LOCK = threading.Lock()
_CACHE: dict | None = None
_CACHE_GENERATION = 0


def invalidate_catalog_cache() -> None:
    """清空知识库目录缓存（同步收尾、项目注册 / 删除后调用；TTL 仍作兜底）。

    Returns:
        None。
    """
    global _CACHE, _CACHE_GENERATION
    with _CACHE_LOCK:
        _CACHE = None
        _CACHE_GENERATION += 1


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
    """按配置中的项目顺序列出全部本体项目的目录条目（带短 TTL 缓存）。"""
    global _CACHE
    ledger = v1_deps.ontology_ledger
    project_ids = tuple(v1_deps.ontology_config.PROJECT_IDS)
    ttl = float(_config.CATALOG_CACHE_TTL_SECONDS)
    now = time.monotonic()
    generation = 0
    if ttl > 0:
        with _CACHE_LOCK:
            generation = _CACHE_GENERATION
            cached = _CACHE
            if (
                cached is not None
                and cached["ledger"] is ledger
                and cached["project_ids"] == project_ids
                and now < cached["expires_at"]
            ):
                return [
                    entry.model_copy(deep=True) for entry in cached["entries"]
                ]
    rows = {
        str(row.get("id")): row
        for row in ledger.list_models()
    }
    entries = [
        _ontology_entry(project_id, rows.get(project_id, {}))
        for project_id in project_ids
    ]
    if ttl > 0:
        with _CACHE_LOCK:
            if _CACHE_GENERATION == generation:
                _CACHE = {
                    "ledger": ledger,
                    "project_ids": project_ids,
                    "expires_at": time.monotonic() + ttl,
                    "entries": entries,
                }
    return [entry.model_copy(deep=True) for entry in entries]


def list_available_knowledge_ids() -> list[str]:
    """返回全部已配置本体项目的规范知识库 ID（供检索校验用）。"""
    return [
        ontology_knowledge_id(project_id)
        for project_id in v1_deps.ontology_config.PROJECT_IDS
    ]


def filter_entries_for_context(
    entries: list[KnowledgeBaseItem], context
) -> list[KnowledgeBaseItem]:
    """按 API Key 的 knowledge_ids 允许范围过滤目录条目（None 表示全部）。"""
    if context.knowledge_ids is None:
        return entries
    allowed = set(context.knowledge_ids)
    return [entry for entry in entries if entry.knowledge_id in allowed]
