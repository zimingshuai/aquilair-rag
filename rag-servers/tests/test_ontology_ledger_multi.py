"""验证本体账本的多项目聚合查询：按项目集合遍历、跨项目精确查与模型行列举。

主要 Input：内存 MilvusClient 替身（见 ontology_ledger_fakes）、双项目
独立元素集合的预置行（同名/同引用码构造跨项目歧义）与模型行。
主要 Output：project_id=None 逐项目集合查询后合并、指定项目只查该项目
集合、引用码歧义报错（列出命中项目）与 list_models 全量行（账本共享、
按主键升序）的断言结果。

不连接任何真实服务；元素集合按项目物理隔离，跨项目聚合 = 每个配置项目
集合各查询一次后合并。
"""

import pytest
from pymilvus import CollectionSchema, MilvusClient

from vector_store.ontology_ledger import MODEL_OUTPUT_FIELDS, OntologyLedger, build_ledger_fields
from vector_store.schemas import build_ontology_fields
from ontology_ledger_fakes import (
    LEDGER_COLLECTION,
    MOCK_PROJECT_ID,
    OTHER_PROJECT_ID,
    FakeMilvusClient,
    build_element_row,
    build_model_row,
    element_collection,
    seed_collection,
    write_config,
)


# ===========一、测试辅助==========
def _ontology_element_schema():
    """按 ``vector_store.schemas`` 字段描述构造元素集合 Schema（MilvusClient 方式）。

    Returns:
        已填齐全部定义字段的 ``CollectionSchema``。
    """
    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
        description="ontology metadata elements (dense+sparse hybrid)",
    )
    for field_name, dtype, field_kwargs in build_ontology_fields():
        schema.add_field(field_name=field_name, datatype=dtype, **field_kwargs)
    return schema


def _make_multi_ledger(tmp_path):
    """构造双项目配置 + 内存替身客户端的被测账本。

    Args:
        tmp_path: pytest 临时目录（写配置用）。
    Returns:
        ``(ledger, client, config)`` 三元组（PROJECT_IDS = 主项目 + 第二项目）。
    """
    config = write_config(tmp_path, project_ids=f"{MOCK_PROJECT_ID},{OTHER_PROJECT_ID}")
    client = FakeMilvusClient()
    return OntologyLedger(config=config, client=client), client, config


def _seed_elements(client, project_id: str, rows=()) -> None:
    """把预置元素行写入指定项目的独立元素集合。"""
    seed_collection(
        client, element_collection(project_id), _ontology_element_schema(), list(rows)
    )


def _project_rows() -> list[dict]:
    """构造主项目集合的元素行（覆盖启用/停用，id 乱序）。"""
    return [
        build_element_row("p3", element_type="entity", enabled=True),
        build_element_row("p1", element_type="entity", enabled=True),
        build_element_row("p2", element_type="property", enabled=False),
    ]


# ===========二、跨项目聚合列举（逐项目集合查询）==========
def test_list_elements_without_project_iterates_project_collections(tmp_path) -> None:
    """验证 project_id=None 时逐配置项目集合各查询一次并合并（id 升序）。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；查询未按项目集合展开、结果漏项目或顺序不符即失败。
    """
    ledger, client, _ = _make_multi_ledger(tmp_path)
    _seed_elements(client, MOCK_PROJECT_ID, _project_rows())
    _seed_elements(
        client, OTHER_PROJECT_ID, [build_element_row("o1", model_id=OTHER_PROJECT_ID, enabled=True)]
    )
    rows = ledger.list_elements(None, include_disabled=True)
    # 两项目集合命中合并，按 id 升序（跨集合统一排序）。
    assert [row["id"] for row in rows] == ["o1", "p1", "p2", "p3"]
    # 每个项目集合各一次查询（表达式恒带该项目 model_id 子句）。
    assert [call["collection_name"] for call in client.query_calls] == [
        element_collection(MOCK_PROJECT_ID),
        element_collection(OTHER_PROJECT_ID),
    ]
    assert client.query_calls[0]["filter"] == f'model_id == "{MOCK_PROJECT_ID}"'
    assert client.query_calls[1]["filter"] == f'model_id == "{OTHER_PROJECT_ID}"'
    assert all(call["consistency_level"] == "Strong" for call in client.query_calls)
    assert client.query_iterator_calls == []


def test_list_elements_with_project_queries_only_that_collection(tmp_path) -> None:
    """验证指定 project_id 时只查该项目集合（单次查询）。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；触达其他项目集合即失败。
    """
    ledger, client, _ = _make_multi_ledger(tmp_path)
    _seed_elements(client, MOCK_PROJECT_ID, _project_rows())
    _seed_elements(
        client, OTHER_PROJECT_ID, [build_element_row("o1", model_id=OTHER_PROJECT_ID, enabled=True)]
    )
    rows = ledger.list_elements(MOCK_PROJECT_ID, include_disabled=True)
    assert [row["id"] for row in rows] == ["p1", "p2", "p3"]
    assert [call["collection_name"] for call in client.query_calls] == [
        element_collection(MOCK_PROJECT_ID)
    ]
    assert client.query_iterator_calls == []


# ===========三、跨项目精确查询（逐项目集合查询）==========
def test_get_element_without_project_cross_project_lookup(tmp_path) -> None:
    """验证 project_id=None 时逐项目集合查询：仅第二项目持有该引用码。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；集合遍历缺失或命中判断不符即失败。
    """
    ledger, client, _ = _make_multi_ledger(tmp_path)
    _seed_elements(client, MOCK_PROJECT_ID, _project_rows())
    _seed_elements(
        client, OTHER_PROJECT_ID, [build_element_row("o1", model_id=OTHER_PROJECT_ID, enabled=True)]
    )
    row = ledger.get_element(None, "o1")
    assert row["id"] == "o1"
    assert row["model_id"] == OTHER_PROJECT_ID
    # 每个项目集合各一次精确查询（项目 + 引用码两个子句）。
    assert [call["collection_name"] for call in client.query_calls] == [
        element_collection(MOCK_PROJECT_ID),
        element_collection(OTHER_PROJECT_ID),
    ]
    assert client.query_calls[-1]["filter"] == (
        f'model_id == "{OTHER_PROJECT_ID}" and ref_code == "o1"'
    )


def test_get_element_without_project_no_hit_returns_none(tmp_path) -> None:
    """验证所有项目集合都未命中时返回 None。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；空命中返回非 None 即失败。
    """
    ledger, client, _ = _make_multi_ledger(tmp_path)
    _seed_elements(client, MOCK_PROJECT_ID, _project_rows())
    _seed_elements(client, OTHER_PROJECT_ID, [build_element_row("o1")])
    assert ledger.get_element(None, "no-such-ref") is None


def test_get_element_without_project_ambiguous_raises(tmp_path) -> None:
    """验证同一引用码在多个项目集合命中时抛 ValueError 并列出项目。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；歧义未拦截或消息缺项目清单即失败。
    """
    ledger, client, _ = _make_multi_ledger(tmp_path)
    # 两项目各持有一行同引用码（id 为各集合内主键）。
    _seed_elements(client, MOCK_PROJECT_ID, [build_element_row("dup")])
    _seed_elements(client, OTHER_PROJECT_ID, [build_element_row("dup", model_id=OTHER_PROJECT_ID)])
    with pytest.raises(ValueError) as excinfo:
        ledger.get_element(None, "dup")
    message = str(excinfo.value)
    assert "多个项目" in message
    assert MOCK_PROJECT_ID in message
    assert OTHER_PROJECT_ID in message
    assert "project_id" in message


# ===========四、模型账本（共享集合，每项目一行）==========
def test_list_models_returns_all_rows_sorted(tmp_path) -> None:
    """验证 list_models 返回共享账本集合的全部项目行（按主键升序、裁剪字段）。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；行序、字段集合或空账本语义不符即失败。
    """
    ledger, client, _ = _make_multi_ledger(tmp_path)
    seed_collection(
        client,
        LEDGER_COLLECTION,
        CollectionSchema(build_ledger_fields()),
        [
            build_model_row(id=OTHER_PROJECT_ID, revision=8),
            build_model_row(),
        ],
    )
    rows = ledger.list_models()
    assert [row["id"] for row in rows] == [MOCK_PROJECT_ID, OTHER_PROJECT_ID]  # 主键升序
    assert all(set(row) == set(MODEL_OUTPUT_FIELDS) for row in rows)
    assert rows[1]["revision"] == 8
    assert client.query_calls[-1]["collection_name"] == LEDGER_COLLECTION
    assert client.query_calls[-1]["consistency_level"] == "Strong"
    assert client.query_iterator_calls == []
    # 空账本返回空列表（聚合视图语义）。
    ledger2, client2, _ = _make_multi_ledger(tmp_path)
    seed_collection(client2, LEDGER_COLLECTION, CollectionSchema(build_ledger_fields()), [])
    assert ledger2.list_models() == []


def test_list_models_reads_more_than_1000_rows_in_configured_batches(tmp_path) -> None:
    """验证 list_models 走强一致主键游标分页，超过 1000 行不截断。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；行数被 1000 截断、批大小未取自配置、非 Strong 读或顺序不符即失败。
    """
    ledger, client, config = _make_multi_ledger(tmp_path)
    #   1. 配置更小的单页批大小（单页 128 条，覆盖多页读取）。
    config.LEDGER_QUERY_BATCH_SIZE = 128
    # rows：1005 个不同项目 ID 的模型行（乱序写入，验证按 id 升序返回）。
    model_rows = [
        build_model_row(id=f"project-{index:04d}", revision=index)
        for index in reversed(range(1005))
    ]
    seed_collection(
        client,
        LEDGER_COLLECTION,
        CollectionSchema(build_ledger_fields()),
        model_rows,
    )
    rows = ledger.list_models()
    assert len(rows) == 1005
    assert [row["id"] for row in rows] == [f"project-{index:04d}" for index in range(1005)]
    assert all(set(row) == set(MODEL_OUTPUT_FIELDS) for row in rows)
    # 8 页（128 * 7 + 109），每页均显式 Strong 且按主键升序游标推进。
    assert len(client.query_calls) == 8
    assert client.query_iterator_calls == []
    assert all(call["collection_name"] == LEDGER_COLLECTION for call in client.query_calls)
    assert all(call["limit"] == 128 for call in client.query_calls)
    assert all(call["output_fields"] == list(MODEL_OUTPUT_FIELDS) for call in client.query_calls)
    assert all(call["consistency_level"] == "Strong" for call in client.query_calls)
    assert all(call["order_by"] == ["id:asc"] for call in client.query_calls)
    assert client.query_calls[0]["filter"] == ""
    assert client.query_calls[1]["filter"] == 'id > "project-0127"'
    assert client.query_calls[-1]["filter"] == 'id > "project-0895"'
