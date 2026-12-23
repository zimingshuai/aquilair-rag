"""验证有界游标分页（query_all_strong limit/predicate）与账本元素列举有界路径。

主要 Input：内存 MilvusClient 替身、乱序元素行与关键字/条数参数。
主要 Output：达到 limit 立即停止后续分页、predicate 过滤后按 id 升序、
账本列举 limit/keyword 下推与多项目合并截断的断言结果。
"""

import pytest
from pymilvus import CollectionSchema, DataType, MilvusClient

from ontology_ledger_fakes import (
    MOCK_PROJECT_ID,
    OTHER_PROJECT_ID,
    FakeMilvusClient,
    build_element_row,
    element_collection,
    seed_collection,
    write_config,
)
from vector_store.collection import query_all_strong
from vector_store.ontology_ledger import OntologyLedger
from vector_store.schemas import build_ontology_fields


# ===========一、辅助==========
def _simple_schema() -> CollectionSchema:
    """构造仅含主键与名称的最小集合 Schema。"""
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field(
        field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=64
    )
    schema.add_field(field_name="name", datatype=DataType.VARCHAR, max_length=64)
    return schema


def _element_schema() -> CollectionSchema:
    """按生产字段描述构造元素集合 Schema。"""
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    for field_name, dtype, field_kwargs in build_ontology_fields():
        schema.add_field(field_name=field_name, datatype=dtype, **field_kwargs)
    return schema


def _seed_rows(
    client: FakeMilvusClient,
    collection_name: str = "rows",
    rows: list[dict] | None = None,
) -> None:
    """向替身预置最小行集合（乱序写入以验证按主键升序返回）。"""
    payload = rows or [
        {"id": f"r{index:02d}", "name": f"name-{index}"} for index in range(5)
    ]
    seed_collection(client, collection_name, _simple_schema(), list(reversed(payload)))


def _seed_elements(
    client: FakeMilvusClient,
    project_id: str,
    rows: list[dict],
) -> None:
    """把元素行写入指定项目的独立元素集合。"""
    seed_collection(
        client, element_collection(project_id), _element_schema(), rows
    )


def _make_ledger(tmp_path, project_ids: str):
    """构造多项目配置与内存替身账本。"""
    config = write_config(tmp_path, project_ids=project_ids)
    client = FakeMilvusClient()
    return OntologyLedger(config=config, client=client), client, config


# ===========二、query_all_strong 的 limit 与 predicate==========
def test_query_all_strong_limit_stops_paging_after_reaching_limit() -> None:
    """limit 小于总量时按剩余条数收窄查询，达到 limit 立即停止后续 query。"""
    client = FakeMilvusClient()
    _seed_rows(client)
    rows = query_all_strong(
        client, "rows", output_fields=["id"], batch_size=2, limit=3
    )
    assert [row["id"] for row in rows] == ["r00", "r01", "r02"]
    assert len(client.query_calls) == 2
    assert [call["limit"] for call in client.query_calls] == [2, 1]
    assert client.query_calls[1]["filter"] == 'id > "r01"'
    assert all(call["consistency_level"] == "Strong" for call in client.query_calls)


def test_query_all_strong_limit_within_single_page() -> None:
    """limit 小于单页批大小时仅发一次 query，且服务端 limit 收窄到目标条数。"""
    client = FakeMilvusClient()
    _seed_rows(client)
    rows = query_all_strong(client, "rows", batch_size=5, limit=2)
    assert [row["id"] for row in rows] == ["r00", "r01"]
    assert len(client.query_calls) == 1
    assert client.query_calls[0]["limit"] == 2


def test_query_all_strong_predicate_filters_before_limit_and_stops() -> None:
    """predicate 在入库前过滤，命中 limit 后停止后续分页（不扫描剩余页）。"""
    client = FakeMilvusClient()
    _seed_rows(client)
    def predicate(row):
        return row["id"] in {"r01", "r03", "r04"}

    rows = query_all_strong(
        client, "rows", batch_size=2, limit=2, predicate=predicate
    )
    assert [row["id"] for row in rows] == ["r01", "r03"]
    assert len(client.query_calls) == 2
    assert [call["limit"] for call in client.query_calls] == [2, 2]


def test_query_all_strong_predicate_without_limit_scans_all_pages() -> None:
    """无 limit 时 predicate 过滤全部页，返回码保持 id 升序。"""
    client = FakeMilvusClient()
    _seed_rows(client)
    rows = query_all_strong(
        client,
        "rows",
        batch_size=2,
        predicate=lambda row: row["id"] in {"r00", "r04"},
    )
    assert [row["id"] for row in rows] == ["r00", "r04"]
    assert len(client.query_calls) == 3


def test_query_all_strong_predicate_no_match_scans_until_exhausted() -> None:
    """predicate 全部不匹配时穷尽分页后返回空列表。"""
    client = FakeMilvusClient()
    _seed_rows(client)
    rows = query_all_strong(
        client, "rows", batch_size=2, predicate=lambda row: False
    )
    assert rows == []
    assert len(client.query_calls) == 3


@pytest.mark.parametrize("bad_limit", [0, -1, True])
def test_query_all_strong_rejects_non_positive_limit(bad_limit) -> None:
    """limit 非正整数（含布尔值）时在发起查询前抛 ValueError 并点名 limit。"""
    client = FakeMilvusClient()
    _seed_rows(client)
    with pytest.raises(ValueError, match="limit"):
        query_all_strong(client, "rows", batch_size=2, limit=bad_limit)
    assert client.query_calls == []


def test_query_all_strong_rejects_non_callable_predicate() -> None:
    """predicate 非可调用对象时抛 TypeError 且不发起查询。"""
    client = FakeMilvusClient()
    _seed_rows(client)
    with pytest.raises(TypeError, match="predicate"):
        query_all_strong(client, "rows", predicate=123)
    assert client.query_calls == []


# ===========三、账本 list_elements 有界路径==========
def _main_rows() -> list[dict]:
    """主项目元素行（含大小写混合名称，id 乱序）。"""
    return [
        build_element_row("e5", name="Alpha Two"),
        build_element_row("e1", name="Alpha One"),
        build_element_row("e3", name="alphabet"),
        build_element_row("e2", name="beta"),
        build_element_row("e4", name="gamma"),
    ]


def test_list_elements_keyword_and_limit_use_bounded_pages(tmp_path) -> None:
    """keyword 下推为 predicate、limit 有界：达到 limit 后停止后续分页。"""
    ledger, client, config = _make_ledger(tmp_path, MOCK_PROJECT_ID)
    config.LEDGER_QUERY_BATCH_SIZE = 2
    _seed_elements(client, MOCK_PROJECT_ID, _main_rows())
    rows = ledger.list_elements(
        MOCK_PROJECT_ID,
        keyword="ALPHA",
        limit=2,
        output_fields=("id", "name"),
    )
    assert [row["id"] for row in rows] == ["e1", "e3"]
    assert all(set(row) == {"id", "name"} for row in rows)
    # 5 行分 3 页；命中 2 条后在第二页内立即停止，第三页不再查询。
    assert len(client.query_calls) == 2
    assert all(call["limit"] == 2 for call in client.query_calls)
    assert all(call["consistency_level"] == "Strong" for call in client.query_calls)
    assert client.query_calls[1]["filter"] == (
        f'(model_id == "{MOCK_PROJECT_ID}" and enabled == true) and id > "e2"'
    )
    assert {"name", "ref_code", "id"}.issubset(
        set(client.query_calls[0]["output_fields"])
    )


def test_list_elements_limit_only_narrows_last_page(tmp_path) -> None:
    """无 keyword 仅 limit 时按剩余条数收窄单页查询并返回最小 limit 个 id。"""
    ledger, client, config = _make_ledger(tmp_path, MOCK_PROJECT_ID)
    config.LEDGER_QUERY_BATCH_SIZE = 2
    _seed_elements(client, MOCK_PROJECT_ID, _main_rows())
    rows = ledger.list_elements(MOCK_PROJECT_ID, limit=3)
    assert [row["id"] for row in rows] == ["e1", "e2", "e3"]
    assert len(client.query_calls) == 2
    assert [call["limit"] for call in client.query_calls] == [2, 1]


@pytest.mark.parametrize("bad_limit", [0, -1, True])
def test_list_elements_rejects_non_positive_limit(tmp_path, bad_limit) -> None:
    """limit 非正整数时账本在查询前抛 ValueError。"""
    ledger, client, _ = _make_ledger(tmp_path, MOCK_PROJECT_ID)
    with pytest.raises(ValueError, match="limit"):
        ledger.list_elements(MOCK_PROJECT_ID, limit=bad_limit)
    assert client.query_calls == []


def test_list_elements_multi_project_keyword_limit_merges_then_truncates(
    tmp_path,
) -> None:
    """多项目列举时各项目最多取 limit 条，合并排序后再截断到 limit。"""
    ledger, client, config = _make_ledger(
        tmp_path, f"{MOCK_PROJECT_ID},{OTHER_PROJECT_ID}"
    )
    config.LEDGER_QUERY_BATCH_SIZE = 2
    _seed_elements(
        client,
        MOCK_PROJECT_ID,
        [
            build_element_row("m3", name="alpha-3"),
            build_element_row("m1", name="alpha-1"),
            build_element_row("m2", name="beta-2"),
            build_element_row("m4", name="alpha-4"),
        ],
    )
    _seed_elements(
        client,
        OTHER_PROJECT_ID,
        [
            build_element_row("a3", model_id=OTHER_PROJECT_ID, name="alpha-3"),
            build_element_row("a1", model_id=OTHER_PROJECT_ID, name="alpha-1"),
            build_element_row("a2", model_id=OTHER_PROJECT_ID, name="beta-2"),
        ],
    )
    rows = ledger.list_elements(
        None, keyword="alpha", limit=2, output_fields=("id", "name")
    )
    assert [row["id"] for row in rows] == ["a1", "a3"]
    # 两项目各 2 次 query（每项目都在命中第 2 条后停止），均带 Strong。
    assert len(client.query_calls) == 4
    assert all(call["consistency_level"] == "Strong" for call in client.query_calls)
    assert {call["collection_name"] for call in client.query_calls} == {
        element_collection(MOCK_PROJECT_ID),
        element_collection(OTHER_PROJECT_ID),
    }
