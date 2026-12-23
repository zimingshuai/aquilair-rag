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


def _reset_search_semaphore(monkeypatch) -> None:
    """重置模块级全局检索信号量，保证用例间互不影响。"""
    from api import v1_retrieval

    monkeypatch.setattr(v1_retrieval, "_search_semaphore", None)
    monkeypatch.setattr(v1_retrieval, "_search_semaphore_limit", None)


def _search_request(*knowledge_ids: str):
    """构造知识库列表指定为 ontology:<项目> 的检索请求。"""
    from api.v1_models import RetrievalSearchRequest

    return RetrievalSearchRequest(
        query="并发查询",
        knowledge_ids=[f"ontology:{knowledge_id}" for knowledge_id in knowledge_ids],
    )


def test_global_search_concurrency_limit_across_requests(env) -> None:
    """跨请求共享进程级信号量：同时活跃检索任务数不超过配置上限，结束后完全释放。"""
    import threading
    import time

    from api import v1_retrieval
    from base.api_keys import ApiKeyContext

    _reset_search_semaphore(env.monkeypatch)
    env.monkeypatch.setattr(v1_retrieval._config, "MAX_CONCURRENT_PROJECTS", 2)
    env.monkeypatch.setattr(v1_retrieval._config, "MAX_CONCURRENT_SEARCH_TASKS", 2)
    lock = threading.Lock()
    stats = {"active": 0, "peak": 0}

    def slow_search(query, **kwargs):
        with lock:
            stats["active"] += 1
            stats["peak"] = max(stats["peak"], stats["active"])
        time.sleep(0.08)
        with lock:
            stats["active"] -= 1
        return {
            "model_id": kwargs["project_id"],
            "query": query,
            "count": 0,
            "elements": [],
        }

    env.monkeypatch.setattr(
        v1_retrieval.ontology_service, "search_ontology", slow_search
    )
    context = ApiKeyContext(name="test", knowledge_ids=None)
    results: list = []
    failures: list = []

    def _call() -> None:
        try:
            results.append(
                v1_retrieval.search_unified(
                    _search_request(PROJECT_A, PROJECT_B), context
                )
            )
        except Exception as exc:
            failures.append(exc)

    threads = [threading.Thread(target=_call) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert all(not thread.is_alive() for thread in threads)
    assert not failures and len(results) == 2
    # 两个请求各 2 个项目 = 4 个任务，全局上限 2 时峰值恰为 2（不降级、不超限）。
    assert stats["peak"] == 2
    # 全部结束后槽位归还：后续请求可正常执行且活跃数归零。
    follow_up = v1_retrieval.search_unified(_search_request(PROJECT_A), context)
    assert follow_up.count == 0
    assert stats["active"] == 0
    assert stats["peak"] == 2


def test_search_semaphore_replaced_on_config_change_keeps_release_safe(env) -> None:
    """热加载变更容量时替换信号量：在途旧任务释放旧信号量，不污染新信号量容量。"""
    import threading

    from api import v1_retrieval
    from base.api_keys import ApiKeyContext

    _reset_search_semaphore(env.monkeypatch)
    env.monkeypatch.setattr(v1_retrieval._config, "MAX_CONCURRENT_PROJECTS", 4)
    env.monkeypatch.setattr(v1_retrieval._config, "MAX_CONCURRENT_SEARCH_TASKS", 1)
    first_entered = threading.Event()
    release_first = threading.Event()
    barrier = threading.Barrier(2, timeout=3)

    def slow_search(query, **kwargs):
        if kwargs["project_id"] == PROJECT_A:
            first_entered.set()
            release_first.wait(timeout=3)
        else:
            barrier.wait()
        return {
            "model_id": kwargs["project_id"],
            "query": query,
            "count": 0,
            "elements": [],
        }

    env.monkeypatch.setattr(
        v1_retrieval.ontology_service, "search_ontology", slow_search
    )
    context = ApiKeyContext(name="test", knowledge_ids=None)
    first_result: dict = {}

    def _first() -> None:
        first_result["data"] = v1_retrieval.search_unified(_search_request(PROJECT_A), context)

    first_thread = threading.Thread(target=_first)
    first_thread.start()
    assert first_entered.wait(timeout=3)
    # 配置热加载：上限 1 → 2，后续任务使用新信号量而不是被旧在途任务阻塞。
    env.monkeypatch.setattr(v1_retrieval._config, "MAX_CONCURRENT_SEARCH_TASKS", 2)
    second_results: list = []
    errors: list = []

    def _second() -> None:
        try:
            second_results.append(
                v1_retrieval.search_unified(_search_request(PROJECT_B), context)
            )
        except Exception as exc:
            errors.append(exc)

    second_threads = [threading.Thread(target=_second) for _ in range(2)]
    for thread in second_threads:
        thread.start()
    try:
        for thread in second_threads:
            thread.join(timeout=5)
        assert all(not thread.is_alive() for thread in second_threads)
        assert not errors and len(second_results) == 2
    finally:
        release_first.set()
    first_thread.join(timeout=5)
    assert not first_thread.is_alive() and "data" in first_result
    # 旧任务 finally 释放的是旧信号量；新信号量容量保持 2 且可继续并发。
    assert v1_retrieval._search_semaphore_limit == 2
    assert v1_retrieval._search_semaphore._value == 2
    final_results: list = []
    final_errors: list = []

    def _final() -> None:
        try:
            final_results.append(
                v1_retrieval.search_unified(_search_request(PROJECT_B), context)
            )
        except Exception as exc:
            final_errors.append(exc)

    final_threads = [threading.Thread(target=_final) for _ in range(2)]
    for thread in final_threads:
        thread.start()
    for thread in final_threads:
        thread.join(timeout=5)
    assert all(not thread.is_alive() for thread in final_threads)
    assert not final_errors and len(final_results) == 2
    assert v1_retrieval._search_semaphore._value == 2


def test_search_exception_releases_global_slot(env) -> None:
    """检索抛错时 finally 仍释放信号量槽位，后续检索不会被永久阻塞。"""
    import threading

    from api import v1_retrieval
    from base.api_keys import ApiKeyContext

    _reset_search_semaphore(env.monkeypatch)
    env.monkeypatch.setattr(v1_retrieval._config, "MAX_CONCURRENT_PROJECTS", 1)
    env.monkeypatch.setattr(v1_retrieval._config, "MAX_CONCURRENT_SEARCH_TASKS", 1)
    env.state.fail_ids.add(PROJECT_A)
    context = ApiKeyContext(name="test", knowledge_ids=None)
    with pytest.raises(Exception):
        v1_retrieval.search_unified(_search_request(PROJECT_A), context)
    assert v1_retrieval._search_semaphore._value == 1
    env.state.fail_ids.clear()
    result: dict = {}

    def _follow_up() -> None:
        result["data"] = v1_retrieval.search_unified(_search_request(PROJECT_A), context)

    thread = threading.Thread(target=_follow_up)
    thread.start()
    thread.join(timeout=3)
    assert not thread.is_alive() and "data" in result
    assert v1_retrieval._search_semaphore._value == 1
