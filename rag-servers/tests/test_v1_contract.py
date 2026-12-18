"""验证 /v1 知识库引擎的 OpenAPI 契约、鉴权、目录与按 Key 限流。

主要 Input：经 TestClient 构造的 v1 HTTP 请求（真实路由 + 假账本/假检索桩）。
主要 Output：状态码、统一信封、目录字段与限流头断言。
"""

import json

import pytest

import api.v1_auth as v1_auth
from base.api_keys import parse_api_keys
from tests.v1_test_support import (
    DOC_A,
    DOC_B,
    PROJECT_A,
    build_v1_env,
    install_admin_key,
    install_api_key,
)


@pytest.fixture()
def env(monkeypatch):
    """构造隔离的 v1 测试环境。"""
    return build_v1_env(monkeypatch)


def test_openapi_exposes_v1_operations_and_security(env) -> None:
    """OpenAPI 暴露四个 v1 接口、稳定 operationId 与 Bearer 安全方案。"""
    spec = env.client.get("/openapi.json").json()
    paths = spec["paths"]
    assert {
        "/v1/knowledge-bases",
        "/v1/knowledge-bases/{knowledge_id}",
        "/v1/retrieval/search",
        "/v1/retrieval/fetch",
    } <= set(paths)
    assert paths["/v1/knowledge-bases"]["get"]["operationId"] == "listKnowledgeBases"
    assert paths["/v1/knowledge-bases/{knowledge_id}"]["get"]["operationId"] == "getKnowledgeBase"
    assert paths["/v1/retrieval/search"]["post"]["operationId"] == "searchKnowledge"
    assert paths["/v1/retrieval/fetch"]["post"]["operationId"] == "fetchKnowledgeItem"
    assert "HTTPBearer" in spec["components"]["securitySchemes"]
    schema = spec["components"]["schemas"]["RetrievalSearchRequest"]
    assert {"query", "knowledge_ids", "top_k", "filters", "include_content"} <= set(
        schema["properties"]
    )
    # 目标知识库必填且至少 1 项：契约层就不允许缺省检索。
    assert "knowledge_ids" in schema["required"]
    assert schema["properties"]["knowledge_ids"]["minItems"] == 1


def test_missing_or_wrong_bearer_returns_401_envelope(env) -> None:
    """无 Authorization、错误 scheme 或错误 token 均返回 401 统一信封。"""
    for headers in (
        None,
        {"Authorization": "Basic abc"},
        {"Authorization": "Bearer wrong-token"},
    ):
        response = env.client.get("/v1/knowledge-bases", headers=headers)
        assert response.status_code == 401
        body = response.json()
        assert body == {"code": 401, "message": body["message"], "data": None}
        assert response.headers.get("WWW-Authenticate") == "Bearer"


def test_hashed_api_key_scope_limits_catalog_and_search(env) -> None:
    """哈希 API Key 只能看到 allowlist 中的知识库，越权检索返回 403。"""
    allowed = [f"documents:{DOC_A}"]
    headers = install_api_key(
        env.monkeypatch, "scope-key", knowledge_ids=allowed
    )
    response = env.client.get("/v1/knowledge-bases", headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 0
    assert [item["knowledge_id"] for item in body["data"]["knowledge_bases"]] == allowed
    assert body["data"]["count"] == 1

    detail = env.client.get("/v1/knowledge-bases/documents:kb-a", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["data"]["kind"] == "document"
    denied = env.client.get("/v1/knowledge-bases/documents:kb-b", headers=headers)
    assert denied.status_code == 404
    denied_ontology = env.client.get(
        f"/v1/knowledge-bases/ontology:{PROJECT_A}", headers=headers
    )
    assert denied_ontology.status_code == 404
    denied_search = env.client.post(
        "/v1/retrieval/search",
        headers=headers,
        json={"query": "x", "knowledge_ids": [f"documents:{DOC_B}"]},
    )
    assert denied_search.status_code == 403
    assert denied_search.json()["code"] == 403


def test_disabled_key_rejected_and_admin_key_sees_all_knowledge_bases(env) -> None:
    """停用的 Key 返回 401；管理密钥在未配置 API Key 时可访问且不受知识库范围限制。"""
    disabled_headers = install_api_key(env.monkeypatch, "disabled-key", enabled=False)
    assert env.client.get("/v1/knowledge-bases", headers=disabled_headers).status_code == 401
    headers = install_admin_key(env.monkeypatch)
    response = env.client.get("/v1/knowledge-bases", headers=headers)
    assert response.status_code == 200
    ids = [item["knowledge_id"] for item in response.json()["data"]["knowledge_bases"]]
    assert ids == [
        f"documents:{DOC_A}",
        f"documents:{DOC_B}",
        f"ontology:{PROJECT_A}",
        "ontology:proj-b",
    ]


def test_api_key_parsing_rejects_unknown_field_and_duplicate() -> None:
    """API Key 配置出现未知字段或重名时解析即报错，不会被静默忽略。"""
    base = {"name": "mcp-server", "key_sha256": "a" * 64}
    with pytest.raises(ValueError, match="未知字段"):
        parse_api_keys(json.dumps([{**base, "knowledge_id": ["ontology:x"]}]))
    with pytest.raises(ValueError, match="name 重复"):
        parse_api_keys(json.dumps([base, {**base, "key_sha256": "b" * 64}]))
    with pytest.raises(ValueError, match="key_sha256"):
        parse_api_keys(json.dumps([{**base, "key_sha256": "not-a-hash"}]))


def test_catalog_fields_and_detail(env) -> None:
    """目录返回文档库/本体库统一字段与状态统计，详情可按规范 ID 读取。"""
    headers = install_admin_key(env.monkeypatch)
    response = env.client.get("/v1/knowledge-bases", headers=headers)
    assert response.status_code == 200
    items = {item["knowledge_id"]: item for item in response.json()["data"]["knowledge_bases"]}
    document = items[f"documents:{DOC_A}"]
    assert document["kind"] == "document"
    assert document["name"] == DOC_A
    assert document["status"] == "degraded"
    assert document["stats"] == {
        "documents": 2,
        "ingested": 1,
        "pending": 0,
        "failed": 1,
        "deleted": 1,
    }
    assert document["description"] == "知识库 A"
    empty = items[f"documents:{DOC_B}"]
    assert empty["status"] == "empty"
    assert empty["stats"]["documents"] == 0
    ontology = items[f"ontology:{PROJECT_A}"]
    assert ontology["kind"] == "ontology"
    assert ontology["name"] == "项目 A"
    assert ontology["status"] == "ingested"
    assert ontology["stats"] == {"element_count": 3, "revision": 7}
    assert ontology["config"]["indexed_element_types"] == ["rule", "action", "function"]
    assert items["ontology:proj-b"]["status"] == "failed"

    detail = env.client.get(f"/v1/knowledge-bases/ontology:{PROJECT_A}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["data"]["knowledge_id"] == f"ontology:{PROJECT_A}"
    missing = env.client.get("/v1/knowledge-bases/unknown:x", headers=headers)
    assert missing.status_code == 404


def test_per_key_rate_limit_returns_429_with_retry_after(env) -> None:
    """单 Key 超过 rate_limit_per_minute 时返回 429 与 Retry-After。"""
    headers = install_api_key(
        env.monkeypatch,
        "limited-key",
        name="limited-client",
        knowledge_ids=[f"documents:{DOC_A}"],
        rate_limit_per_minute=1,
    )
    first = env.client.get("/v1/knowledge-bases", headers=headers)
    assert first.status_code == 200
    second = env.client.get("/v1/knowledge-bases", headers=headers)
    assert second.status_code == 429
    assert second.json()["code"] == 429
    assert int(second.headers["Retry-After"]) >= 1


def test_global_rate_limit_applies_when_key_has_no_own_limit(env) -> None:
    """Key 未单独配置限流时，按全局缺省上限限流并返回 429 与 Retry-After。"""
    env.monkeypatch.setattr(v1_auth.config, "SEARCH_RATE_LIMIT_PER_MINUTE", 2)
    headers = install_admin_key(env.monkeypatch)
    assert env.client.get("/v1/knowledge-bases", headers=headers).status_code == 200
    assert env.client.get("/v1/knowledge-bases", headers=headers).status_code == 200
    third = env.client.get("/v1/knowledge-bases", headers=headers)
    assert third.status_code == 429
    assert int(third.headers["Retry-After"]) >= 1
