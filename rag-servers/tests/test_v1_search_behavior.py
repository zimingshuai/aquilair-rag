"""验证统一检索的知识库必传约束与多库合并排序。

主要 Input：经 TestClient 构造的 ``/v1/retrieval/search`` 请求。
主要 Output：缺省知识库时的拒绝行为、实际检索的知识库列表与合并后的
结果顺序断言。

隔离策略：文档库与本体检索、账本、向量存储全部替换为替身（见
``tests/v1_test_support.py``），不连接真实服务。
"""

import pytest

from tests.v1_test_support import (
    DOC_A,
    PROJECT_A,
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
    for payload in ({"query": "出库截留"}, {"query": "出库截留", "knowledge_ids": []}):
        response = env.client.post("/v1/retrieval/search", headers=headers, json=payload)
        assert response.status_code == 422
        assert response.json()["code"] == 422
    assert env.state.ont_calls == []
    assert env.state.doc_calls == []


def test_tied_scores_follow_requested_knowledge_order(env) -> None:
    """多库同分时按请求中 knowledge_ids 的先后排序，而不是按知识库 ID 字母序。"""
    headers = install_api_key(env.monkeypatch, "full-access-key")
    env.state.doc_records = [
        {"content": "文档条目", "score": 1.0, "metadata": {"chunk_id": "chunk-1"}}
    ]
    env.state.ont_records = [
        {"id": f"{PROJECT_A}:rule:R-1", "ref_code": "R-1", "name": "规则一", "score": 1.0}
    ]
    ontology_first = [f"ontology:{PROJECT_A}", f"documents:{DOC_A}"]
    document_first = [f"documents:{DOC_A}", f"ontology:{PROJECT_A}"]
    for knowledge_ids, expected_first in (
        (ontology_first, f"ontology:{PROJECT_A}"),
        (document_first, f"documents:{DOC_A}"),
    ):
        response = env.client.post(
            "/v1/retrieval/search",
            headers=headers,
            json={"query": "出库截留", "knowledge_ids": knowledge_ids},
        )
        assert response.status_code == 200
        results = response.json()["data"]["results"]
        assert [item["score"] for item in results] == [1.0, 1.0]
        assert results[0]["knowledge_id"] == expected_first
