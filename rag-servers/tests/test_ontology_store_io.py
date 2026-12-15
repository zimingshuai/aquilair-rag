"""验证本体存储层的写入、删除、计数与检索委托（不连真实 Milvus）。

主要 Input：伪造的 MilvusClient 替身（见 ontology_store_fakes）与记录
参数的 ``execute_hybrid_search`` 替身。
主要 Output：空写入短路、写入/删除/计数的客户端调用轨迹、检索委托
参数契约与服务端分组字段透传的验证结果。
"""

import ontology.store as store_module
from ontology.schema import ONTOLOGY_OUTPUT_FIELDS
from ontology_store_fakes import (
    STORE_COLLECTION,
    STORE_PARAMS,
    STORE_PROJECT_ID,
    _consistent_index_details,
    _patch_env,
)


# ===========一、写入与删除==========
def test_insert_empty_rows_returns_zero_without_touching_client() -> None:
    """验证空列表直接返回 0 且不触碰客户端（无写入调用）。

    Returns:
        None；断言失败说明空写入会产生多余的 Milvus 交互。
    """
    store, fake_client = _patch_env(exists=True, index_details=_consistent_index_details())
    assert store.insert(STORE_PROJECT_ID, []) == 0
    assert fake_client.inserted == []


def test_insert_writes_rows_via_client() -> None:
    """验证非空列表经 client.insert 写入并返回写入条数。

    Returns:
        None；断言失败说明写入路径或计数不符。
    """
    store, fake_client = _patch_env(exists=True, index_details=_consistent_index_details())
    rows = [{"id": "proj-1:entity:e1", "model_id": "proj-1"}]
    assert store.insert(STORE_PROJECT_ID, rows) == 1
    assert fake_client.inserted == [rows]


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


# ===========二、检索委托==========
def test_search_delegates_with_contract_params(monkeypatch) -> None:
    """验证检索委托携带客户端、集合名、输出字段白名单、度量与融合参数，
    并透传 limit/expr 与服务端分组字段。

    Args:
        monkeypatch: pytest 属性替换工具（替换 execute_hybrid_search）。
    Returns:
        None；断言失败说明委托参数与构造配置脱节。
    """
    store, fake_client = _patch_env(exists=True, index_details=_consistent_index_details())
    captured: dict = {}
    sentinel = [{"id": "hit-1", "score": 0.9, "entity": {"name": "元素"}}]

    def fake_execute(**kwargs):
        """按关键字参数记录全部调用参数并返回哨兵结果。

        Args:
            kwargs: 与 ``execute_hybrid_search`` 契约一致的关键字参数。
        Returns:
            预设的哨兵命中列表。
        """
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(store_module, "execute_hybrid_search", fake_execute)
    result = store.search(
        STORE_PROJECT_ID,
        [0.1, 0.2], {3: 0.5}, 5, expr='element_type == "entity"', group_by_field="parent_id"
    )
    assert result is sentinel
    # client 与 collection_name 都随委托传递（MilvusClient 接口）。
    assert captured["client"] is fake_client
    assert captured["collection_name"] == STORE_COLLECTION
    assert captured["output_fields"] == ONTOLOGY_OUTPUT_FIELDS
    assert captured["metric_type"] == STORE_PARAMS["metric_type"]
    assert captured["fusion_strategy"] == STORE_PARAMS["fusion_strategy"]
    assert captured["dense_weight"] == STORE_PARAMS["dense_weight"]
    assert captured["sparse_weight"] == STORE_PARAMS["sparse_weight"]
    assert captured["rrf_k"] == STORE_PARAMS["rrf_k"]
    assert captured["limit"] == 5
    assert captured["expr"] == 'element_type == "entity"'
    assert captured["dense_vec"] == [0.1, 0.2]
    assert captured["sparse_vec"] == {3: 0.5}
    # 服务端分组字段按调用方指定透传。
    assert captured["group_by_field"] == "parent_id"


def test_search_group_by_field_defaults_to_none(monkeypatch) -> None:
    """验证未指定分组字段时以 None 透传（不做服务端分组）。

    Args:
        monkeypatch: pytest 属性替换工具（替换 execute_hybrid_search）。
    Returns:
        None；断言失败说明默认路径携带了意外分组字段。
    """
    store, _ = _patch_env(exists=True, index_details=_consistent_index_details())
    captured: dict = {}

    def fake_execute(**kwargs):
        """记录调用参数并返回空命中。

        Args:
            kwargs: 与 ``execute_hybrid_search`` 契约一致的关键字参数。
        Returns:
            空命中列表。
        """
        captured.update(kwargs)
        return []

    monkeypatch.setattr(store_module, "execute_hybrid_search", fake_execute)
    store.search(STORE_PROJECT_ID, [0.1], {1: 0.2}, 3)
    assert captured["expr"] is None
    assert captured["limit"] == 3
    assert captured["group_by_field"] is None
