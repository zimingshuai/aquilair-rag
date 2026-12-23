"""验证统一检索的项目必传约束、结果字段与多项目合并排序。

主要 Input：经 TestClient 构造的 ``/v1/retrieval/search`` 请求。
主要 Output：缺省项目时的拒绝行为、结果字段契约、实际检索的项目列表与
合并后的结果顺序断言。

隔离策略：本体检索与账本全部替换为替身（见 ``tests/v1_test_support.py``），
不连接真实服务。
"""

import pytest

from tests.v1_test_support import (
    PROJECT_A,
    PROJECT_B,
    build_v1_env,
    install_api_key,
)


@pytest.fixture()
def env(monkeypatch):
    """构造隔离的 v1 测试环境。"""
    return build_v1_env(monkeypatch)


def test_search_rejects_missing_knowledge_ids(env) -> None:
    """不传或传空 knowledge_ids 时请求被拒绝，不做任何默认检索。"""
    headers = install_api_key(env.monkeypatch, "full-access-key")
    for payload in ({"query": "库存风险金额"}, {"query": "库存风险金额", "knowledge_ids": []}):
        response = env.client.post("/v1/retrieval/search", headers=headers, json=payload)
        assert response.status_code == 422
        assert response.json()["code"] == 422
    assert env.state.ont_calls == []


def test_search_returns_element_fields_and_optional_payload(env) -> None:
    """结果带项目、元素标识、引用与元数据；include_payload=False 时不返回载荷。"""
    headers = install_api_key(env.monkeypatch, "full-access-key")
    env.state.ont_records = [
        {
            "id": f"{PROJECT_A}:rule:R-1",
            "ref_code": "R-1",
            "name": "规则一",
            "element_type": "rule",
            "enabled": True,
            "score": 0.9,
            "payload": {"definition": {"x": 1}},
        }
    ]
    response = env.client.post(
        "/v1/retrieval/search",
        headers=headers,
        json={
            "query": "库存风险金额",
            "knowledge_ids": [f"ontology:{PROJECT_A}"],
            "filters": {"element_types": ["rule"]},
        },
    )
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["knowledge_ids"] == [f"ontology:{PROJECT_A}"]
    item = data["results"][0]
    assert item["knowledge_id"] == f"ontology:{PROJECT_A}"
    assert item["item_id"] == f"{PROJECT_A}:rule:R-1"
    assert item["score"] == 0.9
    assert item["title"] == "规则一"
    assert item["payload"] == {"definition": {"x": 1}}
    assert item["citation"] == {
        "source": f"ontology:{PROJECT_A}",
        "locator": "R-1",
        "title": "规则一",
    }
    assert item["metadata"]["element_type"] == "rule"
    assert "content" not in item and "snippet" not in item
    assert env.state.ont_calls[0]["element_type"] == ["rule"]

    without_payload = env.client.post(
        "/v1/retrieval/search",
        headers=headers,
        json={"query": "库存风险金额", "knowledge_ids": [f"ontology:{PROJECT_A}"], "include_payload": False},
    )
    assert without_payload.json()["data"]["results"][0]["payload"] is None


def test_tied_scores_follow_requested_project_order(env) -> None:
    """多项目同分时按请求中 knowledge_ids 的先后排序，而不是按知识库 ID 字母序。"""
    headers = install_api_key(env.monkeypatch, "full-access-key")
    env.state.ont_records = [{"id": "e1", "ref_code": "R-1", "name": "规则一", "score": 1.0}]
    project_first = [f"ontology:{PROJECT_A}", f"ontology:{PROJECT_B}"]
    reversed_first = [f"ontology:{PROJECT_B}", f"ontology:{PROJECT_A}"]
    for knowledge_ids, expected_first in (
        (project_first, f"ontology:{PROJECT_A}"),
        (reversed_first, f"ontology:{PROJECT_B}"),
    ):
        response = env.client.post(
            "/v1/retrieval/search",
            headers=headers,
            json={"query": "库存风险金额", "knowledge_ids": knowledge_ids},
        )
        assert response.status_code == 200
        results = response.json()["data"]["results"]
        assert [item["score"] for item in results] == [1.0, 1.0]
        assert results[0]["knowledge_id"] == expected_first


def test_search_rejects_over_limit_query_and_knowledge_ids(env) -> None:
    """超长查询与超过数量上限的知识库列表在请求校验层被拒绝。"""
    headers = install_api_key(env.monkeypatch, "full-access-key")
    too_long = env.client.post(
        "/v1/retrieval/search",
        headers=headers,
        json={
            "query": "x" * 2001,
            "knowledge_ids": [f"ontology:{PROJECT_A}"],
        },
    )
    assert too_long.status_code == 422
    assert too_long.json()["code"] == 422
    too_many = env.client.post(
        "/v1/retrieval/search",
        headers=headers,
        json={
            "query": "x",
            "knowledge_ids": [f"ontology:{PROJECT_A}"] * 21,
        },
    )
    assert too_many.status_code == 422
    assert too_many.json()["code"] == 422


def test_multi_project_search_runs_in_parallel(env) -> None:
    """多项目检索并发执行：两个项目可同时进入检索桩（否则屏障超时失败）。"""
    import threading

    from api import v1_retrieval

    headers = install_api_key(env.monkeypatch, "full-access-key")
    env.monkeypatch.setattr(v1_retrieval._config, "MAX_CONCURRENT_PROJECTS", 2)
    barrier = threading.Barrier(2, timeout=2)

    def slow_search(query, **kwargs):
        barrier.wait()
        return {"model_id": kwargs["project_id"], "query": query, "count": 0, "elements": []}

    env.monkeypatch.setattr(
        v1_retrieval.ontology_service, "search_ontology", slow_search
    )
    response = env.client.post(
        "/v1/retrieval/search",
        headers=headers,
        json={
            "query": "并发查询",
            "knowledge_ids": [f"ontology:{PROJECT_A}", f"ontology:{PROJECT_B}"],
        },
    )
    assert response.status_code == 200
    assert response.json()["data"]["knowledge_ids"] == [
        f"ontology:{PROJECT_A}",
        f"ontology:{PROJECT_B}",
    ]
