"""文档库检索结果后处理：父块去重与溯源元数据透传。

主要 Input：统一检索服务返回的子块命中列表（``id``/``score``/``entity``）。
主要 Output：按 ``parent_id`` 去重、保持融合分序的父块候选列表。

职责边界：本模块只做文档库结果后处理；查询编码与混合检索已统一收口到
``pipeline/retriever.py``，父块内容来自命中 ``entity`` 的 ``parent_content``
（缺失时回退子块 ``text``）。
"""


# ===========一、模块常量==========
# RECORD_META_FIELDS：父块候选随行透传的溯源字段。``title`` 供 records
# 顶层标题使用（``content_hash`` 可用于比对命中子块与 Milvus 集合记录的同一性。
RECORD_META_FIELDS = (
    "knowledge_id",
    "doc_id",
    "object_key",
    "source",
    "title",
    "content_hash",
)


# ===========二、父块去重器==========
class Searcher:
    """文档库检索结果后处理（父块去重与溯源元数据）。

    Input:
        无（纯无状态工具集）。
    Return:
        通过静态方法 ``dedupe_parents(hits)`` 返回父块候选列表。
    """

    @staticmethod
    def dedupe_parents(hits: list[dict]) -> list[dict]:
        """把子块命中按 parent_id 去重为父块候选（保持融合分序）。

        Args:
            hits: 混合检索命中列表（已按融合分降序）。
        Returns:
            父块候选列表：``parent_id``/``content``/``fusion_score``/
            ``metadata``；父块内容缺失时回退子块文本。``metadata`` 除
            ``RECORD_META_FIELDS`` 外还带 ``chunk_id``——触发该父块入选的
            子块主键，是「返回的父块因哪个子块被召回」的唯一线索。
        """
        parents: list[dict] = []
        seen_parent_ids: set[str] = set()
        for hit in hits:
            entity = hit.get("entity") or {}
            parent_id = entity.get("parent_id") or f"hit_{hit.get('id', len(parents))}"
            if parent_id in seen_parent_ids:
                continue
            seen_parent_ids.add(parent_id)
            metadata = {field: entity.get(field, "") for field in RECORD_META_FIELDS}
            metadata["chunk_id"] = str(hit.get("id") or "")
            parents.append(
                {
                    "parent_id": parent_id,
                    "content": entity.get("parent_content") or entity.get("text") or "",
                    "fusion_score": float(hit.get("score") or 0.0),
                    "metadata": metadata,
                }
            )
        return parents


# ===========三、模块导出==========
# 包级单例
searcher = Searcher()
