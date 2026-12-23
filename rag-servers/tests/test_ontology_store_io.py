"""验证本体存储层的写入、删除、计数与客户端/集合名访问（不连真实 Milvus）。

主要 Input：伪造的 MilvusClient 替身（见 ontology_store_fakes）。
主要 Output：空写入短路、写入/删除/计数的客户端调用轨迹、客户端获取与
项目集合名派生的验证结果。
"""

from ontology_store_fakes import (
    STORE_COLLECTION,
    STORE_PROJECT_ID,
    _consistent_index_details,
    _patch_env,
)


# ===========一、写入与删除==========
def test_upsert_empty_rows_returns_zero_without_touching_client() -> None:
    """验证空列表直接返回 0 且不触碰客户端（无写入调用）。

    Returns:
        None；断言失败说明空写入会产生多余的 Milvus 交互。
    """
    store, fake_client = _patch_env(exists=True, index_details=_consistent_index_details())
    assert store.upsert(STORE_PROJECT_ID, []) == 0
    assert fake_client.upserted == []


def test_upsert_writes_rows_via_client_upsert() -> None:
    """验证非空列表经 client.upsert 写入并返回写入条数（不调用 insert）。

    Returns:
        None；断言失败说明写入路径或计数不符，或仍走 insert 堆积重复版本。
    """
    store, fake_client = _patch_env(exists=True, index_details=_consistent_index_details())
    rows = [{"id": "proj-1:entity:e1", "model_id": "proj-1"}]
    assert store.upsert(STORE_PROJECT_ID, rows) == 1
    assert fake_client.upserted == [rows]


def test_delete_by_model_builds_escaped_expression() -> None:
    """验证删除表达式形如 model_id == "<id>"，双引号被转义。

    Returns:
        None；断言失败说明含引号的项目 ID 会破坏表达式。
    """
    store, fake_client = _patch_env(exists=True, index_details=_consistent_index_details())
    store.delete_by_model("proj-1")
    assert fake_client.deleted[-1] == 'model_id == "proj-1"'
    store.delete_by_model('proj"quote')
    assert fake_client.deleted[-1] == 'model_id == "proj\\"quote"'


def test_delete_stale_keeps_new_ids_and_escapes_project() -> None:
    """验证清理旧行按差集分批删除、无新主键时删除项目全部旧行。"""
    store, fake_client = _patch_env(
        exists=True, index_details=_consistent_index_details()
    )
    fake_client.query_rows = [{"id": "id-a"}, {"id": "id-old"}]
    store.delete_stale("proj-1", ["id-a", "id-b"])
    assert fake_client.deleted[-1] == 'model_id == "proj-1" and id in ["id-old"]'
    assert fake_client.query_iterator_calls[-1]["kwargs"].get("consistency_level") == "Strong"
    store.delete_stale('proj"quote', [])
    assert fake_client.deleted[-1] == 'model_id == "proj\\"quote"'


def test_count_uses_server_count() -> None:
    """验证计数走服务端 count(*) 并解析返回行。

    Returns:
        None；断言失败说明计数口径与共享检索层脱节。
    """
    store, fake_client = _patch_env(exists=True, index_details=_consistent_index_details())
    # count_rows：query 返回的 count(*) 行（7 个实体）。
    fake_client.query_rows = [{"count(*)": 7}]
    assert store.count(STORE_PROJECT_ID) == 7
    assert fake_client.queried["collection_name"] == STORE_COLLECTION
    assert fake_client.queried["filter"] == ""
    assert fake_client.queried["output_fields"] == ["count(*)"]


# ===========二、客户端与集合名访问==========
def test_get_client_returns_injected_client() -> None:
    """验证公开 ``get_client`` 返回构造时注入的 MilvusClient 替身。

    Returns:
        None；断言失败说明检索层无法取得同一客户端。
    """
    store, fake_client = _patch_env(exists=True, index_details=_consistent_index_details())
    assert store.get_client() is fake_client
    assert store.get_client() is fake_client


def test_collection_name_for_derives_project_collection_name() -> None:
    """验证项目集合名按前缀 + 项目 ID 规范化派生。

    Returns:
        None；断言失败说明检索目标集合名与存储层不一致。
    """
    store, _ = _patch_env(exists=True, index_details=_consistent_index_details())
    assert store.collection_name_for(STORE_PROJECT_ID) == STORE_COLLECTION
