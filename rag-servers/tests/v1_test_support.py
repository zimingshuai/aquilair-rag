"""v1 API 测试替身与装配工厂（不连接 Milvus/MinIO/编码服务）。

主要 Input：pytest monkeypatch。
主要 Output：带 TestClient 的 ``v1_env``：假账本、假向量存储、检索桩与
默认鉴权快照，所有外部调用均可在测试断言中检查。
"""

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

import api.v1_auth as v1_auth
from api import v1_deps, v1_retrieval
from api.admin import create_admin_app
from api.rate_limit import SlidingWindowLimiter
from base.api_keys import hash_api_key, parse_api_keys


DOC_A = "kb-a"
DOC_B = "kb-b"
PROJECT_A = "proj-a"
PROJECT_B = "proj-b"


class FakeDocumentLedger:
    """文档账本替身：两个知识库、按知识库返回预设文档行。"""

    def __init__(self) -> None:
        """初始化固定知识库行与文档状态行。"""
        self.kb_rows = [
            {
                "id": DOC_A,
                "description": "知识库 A",
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-02T00:00:00Z",
            },
            {"id": DOC_B, "description": "知识库 B"},
        ]
        self.docs = {
            DOC_A: [
                {"id": "doc-1", "status": "ingested"},
                {"id": "doc-2", "status": "failed"},
                {"id": "doc-3", "status": "deleted"},
            ],
            DOC_B: [],
        }

    def list_knowledge_bases(self) -> list[dict]:
        """返回全部知识库登记行。"""
        return [dict(row) for row in self.kb_rows]

    def get_documents_by_kb(self, knowledge_id: str) -> list[dict]:
        """返回某知识库的文档状态行。"""
        return [dict(row) for row in self.docs.get(knowledge_id, [])]


class FakeOntologyLedger:
    """本体账本替身：两个项目模型行与一个可按 ref_code 取到的元素。"""

    def __init__(self) -> None:
        """初始化固定模型行与元素载荷。"""
        self.models = [
            {
                "id": PROJECT_A,
                "name": "项目 A",
                "status": "ingested",
                "element_count": 3,
                "revision": 7,
                "updated_at": "2026-01-03T00:00:00Z",
            },
            {
                "id": PROJECT_B,
                "name": "项目 B",
                "status": "failed",
                "element_count": 0,
                "revision": 0,
            },
        ]
        self.elements = {
            (PROJECT_A, "R-1"): {
                "id": f"{PROJECT_A}:rule:R-1",
                "model_id": PROJECT_A,
                "element_type": "rule",
                "ref_code": "R-1",
                "name": "规则一",
                "enabled": True,
                "parent_id": f"{PROJECT_A}:rule:R-1",
                "payload": {"name": "规则一", "definition": {"x": 1}},
                "content_hash": "hash-r1",
            }
        }

    def list_models(self) -> list[dict]:
        """返回全部本体项目模型行。"""
        return [dict(row) for row in self.models]

    def get_element(self, project_id: str | None, ref_code: str) -> dict | None:
        """按项目与 ref_code 取单个元素行。"""
        row = self.elements.get((project_id, ref_code))
        return dict(row) if row is not None else None


class FakeVectorStore:
    """向量存储替身：提供一个可读取的文档分块。"""

    def __init__(self) -> None:
        """初始化分块行（chunk-1 属于 DOC_A）。"""
        self.chunks = {
            "chunk-1": {
                "id": "chunk-1",
                "knowledge_id": DOC_A,
                "doc_id": "doc-1",
                "parent_id": "parent-1",
                "text": "子块文本",
                "parent_content": "父块完整文本",
                "title": "手册.pdf",
                "object_key": f"{DOC_A}/doc-1/手册.pdf",
                "content_hash": "hash-chunk",
            }
        }

    def get_chunk(self, chunk_id: str) -> dict | None:
        """按主键取分块行。"""
        row = self.chunks.get(chunk_id)
        return dict(row) if row is not None else None


def install_api_key(
    monkeypatch,
    token: str = "unit-v1-key",
    *,
    name: str = "mcp-server",
    scopes: tuple[str, ...] = ("retrieval",),
    knowledge_ids: list[str] | None = None,
    rate_limit_per_minute: int | None = None,
    enabled: bool = True,
) -> dict[str, str]:
    """把单个哈希 Key 装入 v1 鉴权快照并返回 Authorization 头。"""
    record = {
        "name": name,
        "key_sha256": hash_api_key(token),
        "scopes": list(scopes),
        "enabled": enabled,
    }
    if knowledge_ids is not None:
        record["knowledge_ids"] = knowledge_ids
    if rate_limit_per_minute is not None:
        record["rate_limit_per_minute"] = rate_limit_per_minute
    monkeypatch.setattr(v1_auth, "API_KEYS", parse_api_keys(json.dumps([record])))
    return {"Authorization": f"Bearer {token}"}


def enable_legacy_keys(
    monkeypatch,
    search: str = "legacy-search-key",
    admin: str = "legacy-admin-key",
) -> dict[str, str]:
    """启用历史静态密钥并返回检索密钥的 Authorization 头。"""
    monkeypatch.setattr(v1_auth, "LEGACY_SEARCH_KEY", search)
    monkeypatch.setattr(v1_auth, "LEGACY_ADMIN_KEY", admin)
    return {"Authorization": f"Bearer {search}"}


def build_v1_env(monkeypatch) -> SimpleNamespace:
    """构造完整隔离的 v1 测试环境。"""
    monkeypatch.setattr(v1_auth, "API_KEYS", ())
    monkeypatch.setattr(v1_auth, "LEGACY_SEARCH_KEY", "")
    monkeypatch.setattr(v1_auth, "LEGACY_ADMIN_KEY", "")
    monkeypatch.setattr(v1_auth, "_limiter", SlidingWindowLimiter())
    monkeypatch.setattr(v1_auth.config, "SEARCH_RATE_LIMIT_PER_MINUTE", 0)
    document_ledger = FakeDocumentLedger()
    ontology_ledger = FakeOntologyLedger()
    vector_store = FakeVectorStore()
    monkeypatch.setattr(
        v1_deps,
        "ontology_config",
        SimpleNamespace(
            PROJECT_IDS=(PROJECT_A, PROJECT_B),
            DEFAULT_PROJECT_ID=PROJECT_A,
            INDEXED_ELEMENT_TYPES=("rule", "action", "function"),
        ),
    )
    monkeypatch.setattr(
        v1_deps, "config", SimpleNamespace(DEFAULT_KNOWLEDGE_ID=DOC_A)
    )
    monkeypatch.setattr(v1_deps, "document_ledger", document_ledger)
    monkeypatch.setattr(v1_deps, "ontology_ledger", ontology_ledger)
    monkeypatch.setattr(v1_deps, "vector_store", vector_store)
    state = SimpleNamespace(
        doc_calls=[],
        ont_calls=[],
        doc_records=[],
        ont_records=[],
        fail_ids=set(),
        trace_queue=[],
    )

    def fake_doc_search(
        query, top_k=3, score_threshold=0.0, doc_id=None, knowledge_id=None
    ):
        """文档库检索桩：记录参数并按预设返回或抛错。"""
        state.doc_calls.append(
            {
                "query": query,
                "top_k": top_k,
                "score_threshold": score_threshold,
                "doc_id": doc_id,
                "knowledge_id": knowledge_id,
            }
        )
        if knowledge_id in state.fail_ids:
            raise RuntimeError("stub document failure")
        records = [dict(record) for record in state.doc_records]
        return {
            "knowledge_id": knowledge_id,
            "query": query,
            "count": len(records),
            "records": records,
        }

    def fake_ontology_search(
        query,
        top_k=None,
        element_type=None,
        score_threshold=0.0,
        include_disabled=False,
        project_id=None,
    ):
        """本体库检索桩：记录参数并按预设返回或抛错。"""
        state.ont_calls.append(
            {
                "query": query,
                "top_k": top_k,
                "element_type": element_type,
                "score_threshold": score_threshold,
                "include_disabled": include_disabled,
                "project_id": project_id,
            }
        )
        if project_id in state.fail_ids:
            raise RuntimeError("stub ontology failure")
        records = [dict(record) for record in state.ont_records]
        return {
            "model_id": project_id or PROJECT_A,
            "query": query,
            "count": len(records),
            "elements": records,
        }

    def fake_last_trace_id() -> str:
        """返回预设 trace 队列中的下一个 ID。"""
        if state.trace_queue:
            return state.trace_queue.pop(0)
        return "trace-stub"

    monkeypatch.setattr(
        v1_retrieval.knowledge_service, "search_knowledge", fake_doc_search
    )
    monkeypatch.setattr(
        v1_retrieval.ontology_service, "search_ontology", fake_ontology_search
    )
    monkeypatch.setattr(v1_retrieval, "get_last_trace_id", fake_last_trace_id)
    return SimpleNamespace(
        client=TestClient(create_admin_app()),
        state=state,
        document_ledger=document_ledger,
        ontology_ledger=ontology_ledger,
        vector_store=vector_store,
        monkeypatch=monkeypatch,
    )
