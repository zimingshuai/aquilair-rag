"""v1 API 测试替身与装配工厂（不连接 Milvus/编码服务）。

主要 Input：pytest monkeypatch。
主要 Output：带 TestClient 的 ``v1_env``：假本体账本、检索桩与默认鉴权
快照，所有外部调用均可在测试断言中检查。
"""

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

import api.v1_auth as v1_auth
from api import v1_deps, v1_retrieval
from api.admin import create_admin_app
from api.rate_limit import SlidingWindowLimiter
from base.api_keys import hash_api_key, parse_api_keys


# PROJECT_A / PROJECT_B：两个假本体项目 ID。
PROJECT_A = "proj-a"
PROJECT_B = "proj-b"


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


def install_api_key(
    monkeypatch,
    token: str = "unit-v1-key",
    *,
    name: str = "mcp-server",
    knowledge_ids: list[str] | None = None,
    rate_limit_per_minute: int | None = None,
    enabled: bool = True,
) -> dict[str, str]:
    """把单个哈希 Key 装入 v1 鉴权快照并返回 Authorization 头。"""
    record = {
        "name": name,
        "key_sha256": hash_api_key(token),
        "enabled": enabled,
    }
    if knowledge_ids is not None:
        record["knowledge_ids"] = knowledge_ids
    if rate_limit_per_minute is not None:
        record["rate_limit_per_minute"] = rate_limit_per_minute
    monkeypatch.setattr(v1_auth, "API_KEYS", parse_api_keys(json.dumps([record])))
    return {"Authorization": f"Bearer {token}"}


def install_admin_key(monkeypatch, admin: str = "unit-admin-key") -> dict[str, str]:
    """只启用管理密钥（未配置任何 API Key）并返回其 Authorization 头。"""
    monkeypatch.setattr(v1_auth, "API_KEYS", ())
    monkeypatch.setattr(v1_auth, "ADMIN_API_KEY", admin)
    return {"Authorization": f"Bearer {admin}"}


def build_v1_env(monkeypatch) -> SimpleNamespace:
    """构造完整隔离的 v1 测试环境。"""
    monkeypatch.setattr(v1_auth, "API_KEYS", ())
    monkeypatch.setattr(v1_auth, "ADMIN_API_KEY", "")
    monkeypatch.setattr(v1_auth, "_limiter", SlidingWindowLimiter())
    monkeypatch.setattr(v1_auth.config, "SEARCH_RATE_LIMIT_PER_MINUTE", 0)
    ontology_ledger = FakeOntologyLedger()
    monkeypatch.setattr(
        v1_deps,
        "ontology_config",
        SimpleNamespace(
            PROJECT_IDS=(PROJECT_A, PROJECT_B),
            INDEXED_ELEMENT_TYPES=("rule", "action", "function"),
        ),
    )
    monkeypatch.setattr(v1_deps, "ontology_ledger", ontology_ledger)
    state = SimpleNamespace(ont_calls=[], ont_records=[], fail_ids=set(), trace_queue=[])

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
            "model_id": project_id,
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
        v1_retrieval.ontology_service, "search_ontology", fake_ontology_search
    )
    monkeypatch.setattr(v1_retrieval, "get_last_trace_id", fake_last_trace_id)
    return SimpleNamespace(
        client=TestClient(create_admin_app()),
        state=state,
        ontology_ledger=ontology_ledger,
        monkeypatch=monkeypatch,
    )
