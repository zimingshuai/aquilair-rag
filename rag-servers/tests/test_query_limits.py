"""验证共享检索入口的查询长度上限（直接调用路径）。

主要 Input：被替换为不可调用桩的检索器与临时收紧的查询上限配置。
主要 Output：超长查询抛出 ValueError 且不触发底层检索的断言结果。
"""

import pytest

from retrieval import ontology as ontology_query_service


def test_search_ontology_rejects_over_long_query_before_retrieval(monkeypatch) -> None:
    """超出 max_query_chars 的查询在进入检索器前直接拒绝。"""
    monkeypatch.setattr(ontology_query_service._app_config, "MAX_QUERY_CHARS", 5)

    def _forbidden():
        raise AssertionError("超长查询不应进入检索器")

    monkeypatch.setattr(
        ontology_query_service, "_get_ontology_retriever", _forbidden
    )
    with pytest.raises(ValueError, match="长度超过上限"):
        ontology_query_service.search_ontology(
            "123456", project_id=ontology_query_service.ontology_config.PROJECT_ID
        )
