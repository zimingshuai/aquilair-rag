"""验证 /v1 查询接口的 OpenAPI 契约、鉴权、目录、条目详情与按 Key 限流。

主要 Input：经 TestClient 构造的 v1 HTTP 请求（真实路由 + 假账本/假检索桩）。
主要 Output：状态码、统一信封、目录字段与限流头断言。
"""

import json

import pytest

import api.v1_auth as v1_auth
from api.envelope import auth_failure
from api.v1_models import ITEM_ID_MAX_LENGTH, KNOWLEDGE_ID_MAX_LENGTH
from base.api_keys import parse_api_keys
from tests.v1_test_support import (
    PROJECT_A,
    PROJECT_B,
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
    assert {"query", "knowledge_ids", "top_k", "filters", "include_payload"} <= set(
        schema["properties"]
    )
    # 目标项目必填且至少 1 项：契约层就不允许缺省检索。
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
    """哈希 API Key 只能看到允许范围内的项目，越权读取与检索被拒绝。"""
    allowed = [f"ontology:{PROJECT_A}"]
    headers = install_api_key(env.monkeypatch, "scope-key", knowledge_ids=allowed)
    response = env.client.get("/v1/knowledge-bases", headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 0
    assert [item["knowledge_id"] for item in body["data"]["knowledge_bases"]] == allowed
    assert body["data"]["count"] == 1

    detail = env.client.get(f"/v1/knowledge-bases/ontology:{PROJECT_A}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["data"]["knowledge_id"] == f"ontology:{PROJECT_A}"
    denied = env.client.get(f"/v1/knowledge-bases/ontology:{PROJECT_B}", headers=headers)
    assert denied.status_code == 404
    denied_fetch = env.client.post(
        "/v1/retrieval/fetch",
        headers=headers,
        json={"knowledge_id": f"ontology:{PROJECT_B}", "item_id": "x"},
    )
    assert denied_fetch.status_code == 403
    denied_search = env.client.post(
        "/v1/retrieval/search",
        headers=headers,
        json={"query": "x", "knowledge_ids": [f"ontology:{PROJECT_B}"]},
    )
    assert denied_search.status_code == 403
    assert denied_search.json()["code"] == 403


def test_disabled_key_rejected_and_admin_key_sees_all_projects(env) -> None:
    """停用的 Key 返回 401；管理密钥在未配置 API Key 时可访问且不受项目范围限制。"""
    disabled_headers = install_api_key(env.monkeypatch, "disabled-key", enabled=False)
    assert env.client.get("/v1/knowledge-bases", headers=disabled_headers).status_code == 401
    headers = install_admin_key(env.monkeypatch)
    response = env.client.get("/v1/knowledge-bases", headers=headers)
    assert response.status_code == 200
    ids = [item["knowledge_id"] for item in response.json()["data"]["knowledge_bases"]]
    assert ids == [f"ontology:{PROJECT_A}", f"ontology:{PROJECT_B}"]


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
    """目录按配置顺序返回各项目的名称、状态与统计，详情可按规范 ID 读取。"""
    headers = install_admin_key(env.monkeypatch)
    response = env.client.get("/v1/knowledge-bases", headers=headers)
    assert response.status_code == 200
    items = {item["knowledge_id"]: item for item in response.json()["data"]["knowledge_bases"]}
    ontology = items[f"ontology:{PROJECT_A}"]
    assert ontology["name"] == "项目 A"
    assert ontology["status"] == "ingested"
    assert ontology["stats"] == {"element_count": 3, "revision": 7}
    assert ontology["config"]["indexed_element_types"] == ["rule", "action", "function"]
    assert ontology["updated_at"] == "2026-01-03T00:00:00Z"
    assert items[f"ontology:{PROJECT_B}"]["status"] == "failed"

    detail = env.client.get(f"/v1/knowledge-bases/ontology:{PROJECT_A}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["data"]["knowledge_id"] == f"ontology:{PROJECT_A}"
    missing = env.client.get("/v1/knowledge-bases/unknown:x", headers=headers)
    assert missing.status_code == 404


def test_fetch_returns_element_definition(env) -> None:
    """按条目取详情返回元素的完整结构化载荷；不存在或非法 ID 返回 404 / 400。"""
    headers = install_admin_key(env.monkeypatch)
    response = env.client.post(
        "/v1/retrieval/fetch",
        headers=headers,
        json={"knowledge_id": f"ontology:{PROJECT_A}", "item_id": f"{PROJECT_A}:rule:R-1"},
    )
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["item_id"] == f"{PROJECT_A}:rule:R-1"
    assert data["payload"] == {"name": "规则一", "definition": {"x": 1}}
    assert data["citation"]["locator"] == "R-1"
    assert data["metadata"]["element_type"] == "rule"

    missing = env.client.post(
        "/v1/retrieval/fetch",
        headers=headers,
        json={"knowledge_id": f"ontology:{PROJECT_A}", "item_id": "no-such"},
    )
    assert missing.status_code == 404
    malformed = env.client.post(
        "/v1/retrieval/fetch",
        headers=headers,
        json={"knowledge_id": "proj-a", "item_id": "x"},
    )
    assert malformed.status_code == 400


def test_per_key_rate_limit_returns_429_with_retry_after(env) -> None:
    """单 Key 超过 rate_limit_per_minute 时返回 429 与 Retry-After。"""
    headers = install_api_key(
        env.monkeypatch,
        "limited-key",
        name="limited-client",
        knowledge_ids=[f"ontology:{PROJECT_A}"],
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


def test_overlong_knowledge_id_and_item_id_rejected_with_422(env) -> None:
    """fetch 的 knowledge_id/item_id 与 search 的 knowledge_ids 单项超长均返回 422。"""
    headers = install_admin_key(env.monkeypatch)
    too_long_knowledge = "ontology:" + "a" * KNOWLEDGE_ID_MAX_LENGTH
    cases = [
        (
            "/v1/retrieval/fetch",
            {"knowledge_id": too_long_knowledge, "item_id": "x"},
        ),
        (
            "/v1/retrieval/fetch",
            {
                "knowledge_id": f"ontology:{PROJECT_A}",
                "item_id": "x" * (ITEM_ID_MAX_LENGTH + 1),
            },
        ),
        (
            "/v1/retrieval/search",
            {"query": "查询", "knowledge_ids": [too_long_knowledge]},
        ),
    ]
    for path, payload in cases:
        response = env.client.post(path, headers=headers, json=payload)
        assert response.status_code == 422
        assert response.json()["code"] == 422
        assert response.json()["data"]["errors"]


def test_missing_admin_key_message_prefers_config_file() -> None:
    """未配置管理密钥的 401 文案提示配置可热加载、环境变量覆盖需重启。"""
    response = auth_failure("Bearer any-token", "")
    assert response.status_code == 401
    message = json.loads(response.body)["message"]
    assert "config.ini [app] admin_api_key" in message
    assert "RAG_ADMIN_API_KEY" in message
    assert "热加载" in message
    assert "重启进程" in message
    assert message.index("config.ini [app] admin_api_key") < message.index(
        "RAG_ADMIN_API_KEY"
    )
