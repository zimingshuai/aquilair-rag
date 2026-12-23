"""验证本体账本元素集合加载缓存：命中复用、失败不缓存、异常与清理失效。

主要 Input：内存 MilvusClient 替身（见 ontology_ledger_fakes）、预置的元素集合
与项目配置（假值）。
主要 Output：重复查询不重复 has_collection / load_collection、查询失败后缓存
失效、集合缺失不缓存、替换客户端不复用旧缓存与项目清理失效的断言结果。
"""

import pytest
from pymilvus import MilvusClient

from ontology_ledger_fakes import (
    MOCK_PROJECT_ID,
    FakeMilvusClient,
    build_element_row,
    element_collection,
    make_ledger,
    seed_collection,
)
from vector_store.schemas import build_ontology_fields


# ===========一、测试辅助==========
def _seed_elements(client, rows=(), loaded: bool = False) -> None:
    """向替身客户端预置主项目的元素集合（缺省未加载，触发账本加载路径）。"""
    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
        description="ontology metadata elements (dense+sparse hybrid)",
    )
    for field_name, dtype, field_kwargs in build_ontology_fields():
        schema.add_field(field_name=field_name, datatype=dtype, **field_kwargs)
    seed_collection(
        client,
        element_collection(MOCK_PROJECT_ID),
        schema,
        list(rows),
        loaded=loaded,
    )


# ===========二、缓存命中与失效==========
def test_element_collection_cache_hits_across_queries(tmp_path) -> None:
    """首次查询确认存在并加载；后续列举与详情查询不再重复检查或加载。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；重复 has_collection / load_collection 或查询结果不符即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    _seed_elements(client, [build_element_row("e1")], loaded=False)
    collection = element_collection(MOCK_PROJECT_ID)
    assert [row["id"] for row in ledger.list_elements(MOCK_PROJECT_ID)] == ["e1"]
    assert [row["id"] for row in ledger.list_elements(MOCK_PROJECT_ID)] == ["e1"]
    assert ledger.get_element(MOCK_PROJECT_ID, "e1")["id"] == "e1"
    assert client.has_collection_calls.count(collection) == 1
    assert client.load_calls.count(collection) == 1


def test_element_collection_cache_invalidated_after_query_failure(tmp_path) -> None:
    """缓存命中后集合未加载导致查询失败：缓存失效，下一次查询重新检查并加载。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；失败被吞、缓存未失效或未重新加载即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    _seed_elements(client, [build_element_row("e1")], loaded=False)
    collection = element_collection(MOCK_PROJECT_ID)
    assert len(ledger.list_elements(MOCK_PROJECT_ID)) == 1
    # 模拟服务端集合被卸载：缓存仍在，查询抛错并触发缓存失效。
    client.collections[collection]["loaded"] = False
    with pytest.raises(RuntimeError, match="not loaded"):
        ledger.list_elements(MOCK_PROJECT_ID)
    assert client.has_collection_calls.count(collection) == 1
    # 失效后重新检查与加载，查询恢复正常。
    assert [row["id"] for row in ledger.list_elements(MOCK_PROJECT_ID)] == ["e1"]
    assert client.has_collection_calls.count(collection) == 2
    assert client.load_calls.count(collection) == 2


def test_element_collection_cache_invalidated_after_get_element_failure(tmp_path) -> None:
    """详情查询遇到服务端异常时同样使集合缓存失效并透传异常。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；异常被吞或缓存未失效即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    _seed_elements(client, [build_element_row("e1")], loaded=True)
    collection = element_collection(MOCK_PROJECT_ID)
    assert ledger.get_element(MOCK_PROJECT_ID, "e1")["id"] == "e1"
    client.collections[collection]["loaded"] = False
    with pytest.raises(RuntimeError, match="not loaded"):
        ledger.get_element(MOCK_PROJECT_ID, "e1")
    client.collections[collection]["loaded"] = True
    assert ledger.get_element(MOCK_PROJECT_ID, "e1")["id"] == "e1"
    assert client.has_collection_calls.count(collection) == 2
    assert client.load_calls.count(collection) == 2


def test_missing_collection_failure_not_cached_and_client_replacement_rechecks(tmp_path) -> None:
    """集合缺失失败不缓存；替换客户端后不复用旧客户端的缓存命中。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；缺失被缓存或旧客户端缓存泄漏到新客户端即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    collection = element_collection(MOCK_PROJECT_ID)
    with pytest.raises(RuntimeError, match="不存在"):
        ledger.list_elements(MOCK_PROJECT_ID)
    # 补齐集合后下一次查询立即成功（失败未缓存）。
    _seed_elements(client, [build_element_row("e1")], loaded=False)
    assert [row["id"] for row in ledger.list_elements(MOCK_PROJECT_ID)] == ["e1"]
    assert client.has_collection_calls.count(collection) == 2
    # 替换客户端：新客户端无该集合时不得复用旧客户端缓存，必须报缺失。
    ledger._client = FakeMilvusClient()
    with pytest.raises(RuntimeError, match="不存在"):
        ledger.list_elements(MOCK_PROJECT_ID)


def test_delete_model_invalidates_element_collection_cache(tmp_path) -> None:
    """delete_model（项目清理）先失效该项目元素集合缓存，不残留已加载标记。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；清理后仍命中旧缓存或未报集合缺失即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    _seed_elements(client, [build_element_row("e1")], loaded=True)
    collection = element_collection(MOCK_PROJECT_ID)
    assert len(ledger.list_elements(MOCK_PROJECT_ID)) == 1
    # 模拟下线清理：元素集合已被删除，再执行账本行删除。
    del client.collections[collection]
    ledger.delete_model(MOCK_PROJECT_ID)
    with pytest.raises(RuntimeError, match="不存在"):
        ledger.list_elements(MOCK_PROJECT_ID)
    assert client.has_collection_calls.count(collection) == 2
