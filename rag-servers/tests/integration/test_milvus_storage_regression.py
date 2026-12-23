"""真实 Milvus 存储回归：强一致分页查询、线级 Strong 与 delete_stale 分批删除。

主要 Input：真实 ``config.ini`` 连接参数、``RAG_RUN_MILVUS_INTEGRATION=1``
与随机 ``zz_it_*`` 临时集合（不触碰现役 ``elements_bm25_*`` 与生产 ``ledger``）。
主要 Output：对 Strong 一致性线级请求、Eventually/Bounded 集合写后立即可读、
主键游标分页与 delete_stale 差集分批删除结果的真实服务端断言；所有临时集合
在 finally 中清理。
"""

import json

import pytest
from pymilvus import DataType
from pymilvus.client.ts_utils import ConsistencyLevel

from milvus_it_support import (
    INTEGRATION_SKIP_REASON,
    RecordingMilvusClient,
    close_quietly,
    connect_milvus,
    dense_vector,
    drop_collections_quietly,
    integration_enabled,
    load_configs,
    ontology_element_row,
    query_request_consistency,
    temp_collection_name,
    temp_project_id,
)
from vector_store.collection import CollectionSpec, VectorCollection, query_all_strong
from vector_store.ontology_store import OntologyStore


pytestmark = pytest.mark.skipif(
    not integration_enabled(),
    reason=INTEGRATION_SKIP_REASON,
)


def _strong_collection_spec() -> CollectionSpec:
    """构造最终一致（Eventually）的最小集合规格，用于验证 Strong 读。

    Returns:
        含主键、双向量与标量字段 ``tag`` 的集合规格；集合级一致性设为
        ``Eventually``，使 Strong 读显式生效可被真实服务端验证。
    """
    return CollectionSpec(
        fields=(
            ("id", DataType.VARCHAR, {"is_primary": True, "max_length": 64}),
            ("dense_vector", DataType.FLOAT_VECTOR, {"dim": 4}),
            ("sparse_vector", DataType.SPARSE_FLOAT_VECTOR, {}),
            ("tag", DataType.VARCHAR, {"max_length": 32}),
        ),
        description="integration strong read",
        metric_type="IP",
        scalar_index_fields=("tag",),
        consistency_level="Eventually",
    )


# ===========一、VectorCollection Strong 读==========
def test_strong_count_and_query_ids_on_eventually_collection() -> None:
    """验证 Eventually 集合写后立即以 Strong 执行 count 与 query_ids 读到最新数据。

    Returns:
        None；断言失败说明服务端接口不接受 Strong、写后未立即可见或
        请求并非线级 Strong（use_default_consistency=True）。
    """
    app_config, ontology_config = load_configs()
    raw = connect_milvus(app_config, ontology_config)
    client = RecordingMilvusClient(raw)
    collection_name = temp_collection_name()
    collection = VectorCollection(client, collection_name, _strong_collection_spec())
    try:
        collection.ensure()
        # 集合确为 Eventually（非集合级 Strong），验证请求级 Strong 真正生效。
        info = raw.describe_collection(collection_name)
        assert info.get("consistency_level_name") == "Eventually"
        collection.upsert(
            [
                {
                    "id": "row-1",
                    "dense_vector": [1.0, 0.0, 0.0, 0.0],
                    "sparse_vector": {1: 0.5},
                    "tag": "a",
                },
                {
                    "id": "row-2",
                    "dense_vector": [0.0, 1.0, 0.0, 0.0],
                    "sparse_vector": {2: 0.5},
                    "tag": "b",
                },
            ]
        )
        # 不 sleep：写入后立即强一致计数与主键游标分页查询（batch_size=1 触发多页）。
        assert collection.count() == 2
        ids = collection.query_ids('tag in ["a", "b"]', batch_size=1)
        assert ids == ["row-1", "row-2"]
        query_calls = client.calls_named("query")
        assert client.calls_named("query_iterator") == []
        assert all(call["consistency_level"] == "Strong" for call in query_calls)
        page_calls = [call for call in query_calls if call.get("order_by")]
        assert len(page_calls) == 3  # 2 行分 2 页 + 末页空结果确认
        assert all(call["order_by"] == ["id:asc"] for call in page_calls)
        assert all(call["limit"] == 1 for call in page_calls)
        # 线级验证：实际构造的 QueryRequest 不是 use_default_consistency=True。
        for call in page_calls:
            probe = query_request_consistency(
                call, collection_name, raw, ontology_config.DATABASE_NAME
            )
            assert probe["use_default_consistency"] is False
            assert probe["consistency_level"] == ConsistencyLevel.Strong
            assert probe["guarantee_timestamp"] == 0
        # 删除后立即强一致计数：旧数据不得残留。
        collection.delete('id == "row-2"')
        assert collection.count() == 1
        assert collection.query_ids('tag in ["a", "b"]') == ["row-1"]
    finally:
        drop_collections_quietly(raw, collection_name)
        close_quietly(raw)


def test_query_all_strong_limit_and_predicate_cursor_semantics() -> None:
    """真实 Milvus 上验证有界游标分页：limit/predicate 语义与达到上限即停止分页。

    Returns:
        None；断言失败说明 limit 未截断、predicate 顺序错误或临时集合残留。
    """
    app_config, ontology_config = load_configs()
    raw = connect_milvus(app_config, ontology_config)
    client = RecordingMilvusClient(raw)
    collection_name = temp_collection_name()
    collection = VectorCollection(client, collection_name, _strong_collection_spec())
    residue = True
    try:
        collection.ensure()
        collection.upsert(
            [
                {
                    "id": f"row-{index}",
                    "dense_vector": dense_vector(index, dim=4),
                    "sparse_vector": {index + 1: 1.0},
                    "tag": "keep" if index in (1, 3) else "drop",
                }
                for index in reversed(range(5))
            ]
        )
        limited = query_all_strong(
            client,
            collection_name,
            expression='tag in ["keep", "drop"]',
            output_fields=["id", "tag"],
            batch_size=1,
            limit=3,
        )
        assert [row["id"] for row in limited] == ["row-0", "row-1", "row-2"]
        page_calls = [call for call in client.calls_named("query") if call.get("order_by")]
        # limit=3、batch_size=1：三页各 1 条，达到上限后不再发第 4 次 query。
        assert len(page_calls) == 3
        assert all(call["limit"] == 1 for call in page_calls)
        assert all(call["order_by"] == ["id:asc"] for call in page_calls)
        assert all(call["consistency_level"] == "Strong" for call in page_calls)
        before = len(client.calls_named("query"))
        filtered = query_all_strong(
            client,
            collection_name,
            expression='tag in ["keep", "drop"]',
            output_fields=["id", "tag"],
            batch_size=2,
            limit=1,
            predicate=lambda row: row.get("tag") == "keep",
        )
        assert [row["id"] for row in filtered] == ["row-1"]
        # batch=2 首屏含 row-0、row-1，命中 row-1 达到 limit=1 即停止（仅 1 次 query）。
        assert len(client.calls_named("query")) - before == 1
        with pytest.raises(ValueError, match="limit"):
            query_all_strong(client, collection_name, batch_size=2, limit=0)
    finally:
        drop_collections_quietly(raw, collection_name)
        residue = raw.has_collection(collection_name)
        close_quietly(raw)
    assert residue is False


# ===========二、delete_stale 分批差集删除==========
def test_delete_stale_keeps_new_ids_and_deletes_old_ids_in_batches() -> None:
    """验证 delete_stale 保留新主键、按批删除旧主键且最终 count/query_ids 正确。

    Returns:
        None；断言失败说明差集计算、分批表达式或强一致读结果不符合规格。
    """
    app_config, ontology_config = load_configs()
    raw = connect_milvus(app_config, ontology_config)
    client = RecordingMilvusClient(raw)
    # 临时集合前缀以 zz_it_ 开头，项目集合名由生产命名规则派生。
    prefix = temp_collection_name()
    project_id = temp_project_id()
    store = OntologyStore(
        collection_prefix=prefix,
        database_name=ontology_config.DATABASE_NAME,
        metric_type=ontology_config.METRIC_TYPE,
        client=client,
        bm25_enabled=False,
        delete_batch_size=2,
    )
    collection_name = store.collection_name_for(project_id)
    try:
        store.ensure_collection(project_id)
        old_rows = [
            ontology_element_row(project_id, f"old-{index}", index, index + 1)
            for index in range(5)
        ]
        new_rows = [
            ontology_element_row(project_id, f"new-{index}", index + 10, index + 20)
            for index in range(2)
        ]
        store.upsert(project_id, old_rows)
        store.upsert(project_id, new_rows)
        assert store.count(project_id) == 7
        store.delete_stale(project_id, [row["id"] for row in new_rows])
        # 用同一集合的 VectorCollection 强一致读校验保留与删除结果。
        reader = VectorCollection(client, collection_name, spec=None)
        assert reader.count() == 2
        remaining = set(reader.query_ids(f'model_id == "{project_id}"'))
        assert remaining == {row["id"] for row in new_rows}
        # 5 个旧主键 + 批大小 2 = 3 次 id in [...] 删除表达式，每批不超过 2 个。
        delete_calls = [
            call["filter"]
            for call in client.calls_named("delete")
            if " and id in " in str(call.get("filter", ""))
        ]
        assert len(delete_calls) == 3
        deleted_ids: list[str] = []
        for expression in delete_calls:
            before, batch_text = expression.split(" and id in ", 1)
            assert before == f'model_id == "{project_id}"'
            batch = json.loads(batch_text)
            assert 1 <= len(batch) <= 2
            deleted_ids.extend(batch)
        assert set(deleted_ids) == {row["id"] for row in old_rows}
        # delete_stale 的差集读取走 Strong 主键游标分页 query（非 query_iterator）。
        assert client.calls_named("query_iterator") == []
        query_calls = [
            call
            for call in client.calls_named("query")
            if call.get("collection_name") == collection_name
        ]
        assert query_calls
        assert all(call["consistency_level"] == "Strong" for call in query_calls)
        page_calls = [call for call in query_calls if call.get("limit") == 2]
        assert page_calls
        assert all(call["order_by"] == ["id:asc"] for call in page_calls)
        assert len(page_calls) == 4  # 7 个旧主键按 2 条分 4 页
        for call in page_calls:
            probe = query_request_consistency(
                call, collection_name, raw, ontology_config.DATABASE_NAME
            )
            assert probe["use_default_consistency"] is False
            assert probe["consistency_level"] == ConsistencyLevel.Strong
    finally:
        drop_collections_quietly(raw, collection_name)
        close_quietly(raw)
