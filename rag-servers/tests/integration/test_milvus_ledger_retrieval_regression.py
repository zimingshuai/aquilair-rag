"""真实 Milvus 账本与检索回归：状态流转、对账、Strong 混合检索可见性。

主要 Input：真实 ``config.ini`` 连接参数、``RAG_RUN_MILVUS_INTEGRATION=1``、
随机临时账本集合 ``zz_it_ledger_*`` 与随机前缀 ``zz_it_*`` 元素集合。
主要 Output：账本 mark_syncing / replace_model / mark_failed / get_model /
list_models / list_elements 的真实读写结果、集合实际 count 与账本 element_count
对账路径验证，以及写入完成后立即执行混合检索与分路检索（均显式 Strong）
的可见性断言。
"""

import copy

import pytest
from pymilvus.client.ts_utils import ConsistencyLevel

from ingestion.ontology.indexer import OntologyIndexer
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
    temp_ledger_name,
    temp_project_id,
)
from retrieval.hybrid_search import collect_path_hits, execute_hybrid_search
from vector_store.collection import VectorCollection
from vector_store.ontology_ledger import (
    ONTOLOGY_STATUS_FAILED,
    ONTOLOGY_STATUS_INGESTED,
    ONTOLOGY_STATUS_SYNCING,
    OntologyLedger,
)
from vector_store.ontology_store import OntologyStore
from vector_store.schemas import ONTOLOGY_OUTPUT_FIELDS


pytestmark = pytest.mark.skipif(
    not integration_enabled(),
    reason=INTEGRATION_SKIP_REASON,
)


# ===========一、账本状态流转与 Strong 读==========
def test_ledger_status_lifecycle_and_strong_reads() -> None:
    """验证临时账本集合的 syncing → ingested → failed 读写与 Strong 读。

    Returns:
        None；断言失败说明账本真实写入、状态保留或 Strong 读参数不符。
    """
    app_config, ontology_config = load_configs()
    raw = connect_milvus(app_config, ontology_config)
    client = RecordingMilvusClient(raw)
    ledger_name = temp_ledger_name()
    ledger_config = copy.copy(ontology_config)
    ledger_config.LEDGER_COLLECTION_NAME = ledger_name
    ledger = OntologyLedger(config=ledger_config, client=client)
    model_id = temp_project_id()
    platform_url = "http://platform.invalid"
    try:
        # syncing：行不存在时新建，使用默认修订号/计数/哈希与空名称。
        ledger.mark_syncing(model_id, platform_url)
        syncing = ledger.get_model(model_id)
        assert syncing is not None
        assert syncing["id"] == model_id
        assert syncing["status"] == ONTOLOGY_STATUS_SYNCING
        assert syncing["platform_url"] == platform_url
        assert syncing["name"] == ""
        assert syncing["revision"] == 0
        assert syncing["element_count"] == 0
        assert syncing["content_hash"] == ""
        # replace_model：整行写入成功态；写入后不 sleep，立即 Strong 读可见。
        ledger.replace_model(
            {
                "id": model_id,
                "name": "集成测试项目",
                "platform_url": platform_url,
                "revision": 7,
                "element_count": 2,
                "content_hash": "hash-integration-7",
            }
        )
        ingested = ledger.get_model(model_id)
        assert ingested is not None
        assert ingested["status"] == ONTOLOGY_STATUS_INGESTED
        assert ingested["name"] == "集成测试项目"
        assert ingested["revision"] == 7
        assert ingested["element_count"] == 2
        assert ingested["content_hash"] == "hash-integration-7"
        assert ingested["error_msg"] == ""
        assert ingested["synced_at"]
        assert ingested["updated_at"]
        # 账本集合为 Milvus 默认 Bounded：写入后不 sleep，立即 list_models 可见。
        assert (
            raw.describe_collection(ledger_name).get("consistency_level_name")
            == "Bounded"
        )
        listed = ledger.list_models()
        assert [row["id"] for row in listed] == [model_id]
        assert listed[0]["revision"] == 7
        assert listed[0]["status"] == ONTOLOGY_STATUS_INGESTED
        list_calls = [
            call
            for call in client.calls_named("query")
            if call.get("collection_name") == ledger_name
        ]
        assert len(list_calls) == 1
        assert client.calls_named("query_iterator") == []
        probe = query_request_consistency(
            list_calls[0], ledger_name, raw, ontology_config.DATABASE_NAME
        )
        assert probe["use_default_consistency"] is False
        assert probe["consistency_level"] == ConsistencyLevel.Strong
        assert probe["guarantee_timestamp"] == 0
        # mark_failed：状态改为 failed，但保留已入库的修订号/计数/哈希/时间。
        ledger.mark_failed(model_id, platform_url, "模拟失败：平台返回 500")
        failed = ledger.get_model(model_id)
        assert failed is not None
        assert failed["status"] == ONTOLOGY_STATUS_FAILED
        assert failed["error_msg"] == "模拟失败：平台返回 500"
        assert failed["revision"] == 7
        assert failed["element_count"] == 2
        assert failed["content_hash"] == "hash-integration-7"
        assert failed["synced_at"] == ingested["synced_at"]
        # 每次 get_model 都显式传 Strong，且读取结果来自真实服务端。
        get_calls = client.calls_named("get")
        assert len(get_calls) >= 4
        assert all(call["consistency_level"] == "Strong" for call in get_calls)
    finally:
        drop_collections_quietly(raw, ledger_name)
        close_quietly(raw)


# ===========二、对账与写入后立即检索可见性==========
def test_sync_reconciliation_and_immediate_retrieval_visibility() -> None:
    """验证账本 element_count 对账，以及写入完成后立即混合/分路检索可见。

    Returns:
        None；断言失败说明对账结果、Strong 检索参数或写后可见性不符。
    """
    app_config, ontology_config = load_configs()
    raw = connect_milvus(app_config, ontology_config)
    client = RecordingMilvusClient(raw)
    prefix = temp_collection_name()
    project_id = temp_project_id()
    ledger_name = temp_ledger_name()
    ledger_config = copy.copy(ontology_config)
    ledger_config.LEDGER_COLLECTION_NAME = ledger_name
    ledger_config.COLLECTION_PREFIX = prefix
    store = OntologyStore(
        collection_prefix=prefix,
        database_name=ontology_config.DATABASE_NAME,
        metric_type=ontology_config.METRIC_TYPE,
        client=client,
        bm25_enabled=False,
        delete_batch_size=10,
    )
    ledger = OntologyLedger(config=ledger_config, client=client)
    collection_name = store.collection_name_for(project_id)
    try:
        store.ensure_collection(project_id)
        rows = [
            ontology_element_row(project_id, "new-0", 0, 1, "目标规则"),
            ontology_element_row(project_id, "new-1", 1, 2, "陪衬规则"),
        ]
        store.upsert(project_id, rows)
        ledger.mark_syncing(project_id, "http://platform.invalid")
        ledger.replace_model(
            {
                "id": project_id,
                "name": "",
                "platform_url": "http://platform.invalid",
                "revision": 1,
                "element_count": len(rows),
                "content_hash": "hash-sync-1",
            }
        )
        model_row = ledger.get_model(project_id)
        assert model_row is not None
        # 元素集合与账本集合均为默认 Bounded：写入后不 sleep，立即强一致可见。
        assert (
            raw.describe_collection(collection_name).get("consistency_level_name")
            == "Bounded"
        )
        assert raw.describe_collection(ledger_name).get("consistency_level_name") == "Bounded"
        listed_models = ledger.list_models()
        assert [row["id"] for row in listed_models] == [project_id]
        listed_elements = ledger.list_elements(
            project_id, element_type="rule", include_disabled=True
        )
        assert [row["id"] for row in listed_elements] == sorted(row["id"] for row in rows)
        reader = VectorCollection(client, collection_name, spec=None)
        assert sorted(
            reader.query_ids(f'model_id == "{project_id}"')
        ) == sorted(row["id"] for row in rows)
        strong_calls = [
            call
            for call in client.calls_named("query")
            if call.get("collection_name") in {collection_name, ledger_name}
        ]
        assert strong_calls
        assert client.calls_named("query_iterator") == []
        assert all(call["consistency_level"] == "Strong" for call in strong_calls)
        for call in strong_calls:
            probe = query_request_consistency(
                call,
                call["collection_name"],
                raw,
                ontology_config.DATABASE_NAME,
            )
            assert probe["use_default_consistency"] is False
            assert probe["consistency_level"] == ConsistencyLevel.Strong
            assert probe["guarantee_timestamp"] == 0
        # 对账路径：集合实际 count 与账本 element_count 一致 → True。
        indexer = OntologyIndexer(
            config=copy.copy(ontology_config),
            project_ids=(project_id,),
            client=object(),
            store=store,
            ledger=ledger,
        )
        assert indexer._collection_matches_ledger(project_id, model_row) is True
        # 写入完成后立即检索（不 sleep）：稠密/稀疏两路混合检索显式 Strong。
        query_dense = dense_vector(0)
        query_sparse = {1: 1.0}
        expr = f'model_id == "{project_id}" and enabled == true'
        hits = execute_hybrid_search(
            client=client,
            collection_name=collection_name,
            dense_vec=query_dense,
            sparse_vec=query_sparse,
            limit=5,
            expr=expr,
            output_fields=list(ONTOLOGY_OUTPUT_FIELDS),
            metric_type=ontology_config.METRIC_TYPE,
            fusion_strategy="rrf",
            dense_weight=1.0,
            sparse_weight=0.7,
            rrf_k=60,
        )
        assert hits
        assert hits[0]["id"] == rows[0]["id"]
        assert hits[0]["entity"]["name"] == "目标规则"
        hybrid_calls = client.calls_named("hybrid_search")
        assert hybrid_calls
        assert hybrid_calls[-1]["consistency_level"] == "Strong"
        # 分路明细：单路 search 传 Strong 不报服务端错误且能召回。
        paths = collect_path_hits(
            client=client,
            collection_name=collection_name,
            dense_vec=query_dense,
            sparse_vec=query_sparse,
            limit=5,
            expr=expr,
            metric_type=ontology_config.METRIC_TYPE,
        )
        assert set(paths) == {"dense", "sparse"}
        assert paths["dense"][0]["id"] == rows[0]["id"]
        assert paths["sparse"][0]["id"] == rows[0]["id"]
        search_calls = client.calls_named("search")
        assert len(search_calls) == 2
        assert all(call["consistency_level"] == "Strong" for call in search_calls)
        # 多写入一行后，集合实际 count 与账本 element_count 不一致 → False。
        store.upsert(
            project_id,
            [ontology_element_row(project_id, "extra", 2, 3, "多余规则")],
        )
        assert store.count(project_id) == 3
        assert indexer._collection_matches_ledger(project_id, model_row) is False
    finally:
        drop_collections_quietly(raw, collection_name, ledger_name)
        close_quietly(raw)


def test_list_elements_limit_and_keyword_bounded_on_real_milvus() -> None:
    """真实 Milvus 上验证 list_elements 的 keyword/limit 有界游标路径与清理。

    Returns:
        None；断言失败说明过滤顺序、条数截断、Strong 读或临时集合清理不符。
    """
    app_config, ontology_config = load_configs()
    raw = connect_milvus(app_config, ontology_config)
    client = RecordingMilvusClient(raw)
    prefix = temp_collection_name()
    project_id = temp_project_id()
    ledger_name = temp_ledger_name()
    ledger_config = copy.copy(ontology_config)
    ledger_config.LEDGER_COLLECTION_NAME = ledger_name
    ledger_config.COLLECTION_PREFIX = prefix
    ledger_config.LEDGER_QUERY_BATCH_SIZE = 2
    store = OntologyStore(
        collection_prefix=prefix,
        database_name=ontology_config.DATABASE_NAME,
        metric_type=ontology_config.METRIC_TYPE,
        client=client,
        bm25_enabled=False,
        delete_batch_size=10,
    )
    ledger = OntologyLedger(config=ledger_config, client=client)
    collection_name = store.collection_name_for(project_id)
    residue = True
    try:
        store.ensure_collection(project_id)
        store.upsert(
            project_id,
            [
                ontology_element_row(project_id, "k1", 0, 1, "Alpha 1"),
                ontology_element_row(project_id, "k4", 3, 4, "Alpha 4"),
                ontology_element_row(project_id, "k2", 1, 2, "beta 2"),
                ontology_element_row(project_id, "k3", 2, 3, "alpha 3"),
            ],
        )
        rows = ledger.list_elements(
            project_id,
            keyword="ALPHA",
            limit=2,
            output_fields=("id", "name"),
        )
        assert [row["name"] for row in rows] == ["Alpha 1", "alpha 3"]
        assert [row["id"] for row in rows] == sorted(row["id"] for row in rows)
        page_calls = [
            call
            for call in client.calls_named("query")
            if call.get("collection_name") == collection_name and call.get("order_by")
        ]
        # 4 行按 2 条分页：第 1 页命中 k1，第 2 页命中 k3 达到 limit 后停止。
        assert len(page_calls) == 2
        assert all(call["limit"] == 2 for call in page_calls)
        assert all(call["order_by"] == ["id:asc"] for call in page_calls)
        assert all(call["consistency_level"] == "Strong" for call in page_calls)
    finally:
        drop_collections_quietly(raw, collection_name, ledger_name)
        residue = raw.has_collection(collection_name) or raw.has_collection(ledger_name)
        close_quietly(raw)
    assert residue is False
