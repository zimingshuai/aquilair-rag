"""验证本体存储层的写入、删除、检索委托与连接别名复用（不连真实 Milvus）。

主要 Input：伪造的 Milvus 集合/连接对象（见 ontology_store_fakes）与
记录参数的 ``execute_hybrid_search`` 替身。
主要 Output：空写入短路、写入刷新、删除表达式转义、检索委托参数契约
与共享连接别名复用的验证结果。
"""

import ontology.store as store_module
from ontology.schema import ONTOLOGY_OUTPUT_FIELDS
from ontology_store_fakes import (
    EXECUTE_PARAMS,
    FAKE_ALIAS,
    STORE_PARAMS,
    _consistent_indexes,
    _patch_env,
)


# ===========一、写入与删除==========
def test_insert_empty_rows_returns_zero_without_touching_collection(monkeypatch) -> None:
    """验证空列表直接返回 0 且不触碰集合（无 Collection 构造）。

    Returns:
        None；断言失败说明空写入会产生多余的 Milvus 交互。
    """
    store, fake_collection, _, factory, _ = _patch_env(
        monkeypatch, exists=True, indexes=_consistent_indexes()
    )
    assert store.insert([]) == 0
    assert factory.calls == []
    assert fake_collection.inserted == []
    assert fake_collection.flushed == 0


def test_insert_writes_rows_and_flushes(monkeypatch) -> None:
    """验证非空列表走 insert + flush 并返回写入条数。

    Returns:
        None；断言失败说明写入路径缺刷新或计数不符。
    """
    store, fake_collection, _, _, _ = _patch_env(
        monkeypatch, exists=True, indexes=_consistent_indexes()
    )
    rows = [{"id": "proj-1:entity:e1", "model_id": "proj-1"}]
    assert store.insert(rows) == 1
    assert fake_collection.inserted == [rows]
    assert fake_collection.flushed == 1


def test_delete_by_model_builds_escaped_expression(monkeypatch) -> None:
    """验证删除表达式形如 model_id == "<id>"，双引号被转义。

    Returns:
        None；断言失败说明含引号的项目 ID 会破坏表达式。
    """
    store, fake_collection, _, _, _ = _patch_env(
        monkeypatch, exists=True, indexes=_consistent_indexes()
    )
    store.delete_by_model("proj-1")
    assert fake_collection.deleted[-1] == 'model_id == "proj-1"'
    store.delete_by_model('proj"quote')
    assert fake_collection.deleted[-1] == 'model_id == "proj\\"quote"'


# ===========二、检索委托==========
def test_search_delegates_with_contract_params(monkeypatch) -> None:
    """验证检索委托携带输出字段白名单、度量与融合参数，并透传 limit/expr。

    Returns:
        None；断言失败说明委托参数与构造配置脱节。
    """
    store, fake_collection, _, _, _ = _patch_env(
        monkeypatch, exists=True, indexes=_consistent_indexes()
    )
    captured: dict = {}
    sentinel = [{"id": "hit-1", "score": 0.9, "entity": {"name": "元素"}}]

    def fake_execute(*args):
        """按 ``EXECUTE_PARAMS`` 顺序记录全部位置参数并返回哨兵结果。

        Args:
            *args: 与 ``execute_hybrid_search`` 签名顺序一致的位置参数。
        Returns:
            预设的哨兵命中列表。
        """
        captured.update(dict(zip(EXECUTE_PARAMS, args)))
        return sentinel

    monkeypatch.setattr(store_module, "execute_hybrid_search", fake_execute)
    result = store.search([0.1, 0.2], {3: 0.5}, 5, expr='element_type == "entity"')
    assert result is sentinel
    assert captured["collection"] is fake_collection
    assert captured["output_fields"] == ONTOLOGY_OUTPUT_FIELDS
    assert captured["metric_type"] == STORE_PARAMS["metric_type"]
    assert captured["dense_param"] == {"nprobe": STORE_PARAMS["nprobe"]}
    assert captured["fusion_strategy"] == STORE_PARAMS["fusion_strategy"]
    assert captured["dense_weight"] == STORE_PARAMS["dense_weight"]
    assert captured["sparse_weight"] == STORE_PARAMS["sparse_weight"]
    assert captured["rrf_k"] == STORE_PARAMS["rrf_k"]
    assert captured["limit"] == 5
    assert captured["expr"] == 'element_type == "entity"'
    assert captured["dense_vec"] == [0.1, 0.2]
    assert captured["sparse_vec"] == {3: 0.5}
    # 默认无过滤时 expr 以 None 原样透传。
    store.search([0.1], {1: 0.2}, 3)
    assert captured["expr"] is None
    assert captured["limit"] == 3


# ===========三、连接别名复用==========
def test_all_calls_use_shared_alias(monkeypatch) -> None:
    """验证创建与已存在路径下所有 Collection / utility 调用都带共享别名。

    Returns:
        None；断言失败说明存在绕开共享连接的独立连接。
    """
    #   1. 集合不存在路径：创建调用、存在性检查与取集合都带别名。
    store, fake_collection, fake_utility, factory, _ = _patch_env(
        monkeypatch, exists=False
    )
    store.ensure_collection()
    store.get_collection()
    assert all(call["using"] == FAKE_ALIAS for call in factory.calls)
    assert fake_collection.using == FAKE_ALIAS
    assert all(using == FAKE_ALIAS for _, using in fake_utility.calls)
    #   2. 集合已存在路径：同样全部携带别名。
    store2, fake_collection2, fake_utility2, factory2, _ = _patch_env(
        monkeypatch, exists=True, indexes=_consistent_indexes()
    )
    store2.ensure_collection()
    assert all(call["using"] == FAKE_ALIAS for call in factory2.calls)
    assert all(using == FAKE_ALIAS for _, using in fake_utility2.calls)
    assert fake_collection2.using == FAKE_ALIAS
