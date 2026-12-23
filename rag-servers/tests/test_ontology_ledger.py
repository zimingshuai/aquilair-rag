"""验证 Milvus 本体账本：集合定义、模型行读写、失败标记与元素精确查询（不连真实服务）。

主要 Input：内存 MilvusClient 替身（见 ontology_ledger_fakes）与 tmp_path
写出的最小 INI 配置（假值集合名 / 地址 / 项目 ID）。
主要 Output：字段 Schema、集合幂等创建与漂移拒绝、模型行替换与失败标记、
元素过滤表达式转义与排序、元素集合缺失报错的断言结果。
"""

from datetime import datetime

import pytest
from pymilvus import CollectionSchema, DataType, FieldSchema, MilvusClient

from vector_store.ontology_ledger import (
    ELEMENT_OUTPUT_FIELDS,
    ERROR_MSG_MAX_LENGTH,
    LEDGER_VARCHAR_LIMITS,
    ONTOLOGY_STATUS_FAILED,
    ONTOLOGY_STATUS_INGESTED,
    build_ledger_fields,
)
from vector_store.schemas import build_ontology_fields
from ontology_ledger_fakes import (
    LEDGER_COLLECTION,
    MOCK_BASE_URL,
    MOCK_PROJECT_ID,
    OTHER_PROJECT_ID,
    build_element_row,
    build_model,
    build_model_row,
    element_collection,
    make_ledger,
    seed_collection,
)


# ===========一、测试常量与辅助==========
# PROJECT_FILTER：项目隔离过滤子句（测试期望表达式前缀）。
PROJECT_FILTER = f'model_id == "{MOCK_PROJECT_ID}"'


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


def _seed_elements(client, rows=(), loaded: bool = True, collection: str | None = None) -> None:
    """把预置元素行写入替身元素集合（缺省主项目的独立集合）。"""
    seed_collection(
        client,
        collection or element_collection(MOCK_PROJECT_ID),
        _ontology_element_schema(),
        list(rows),
        loaded=loaded,
    )


def _element_rows() -> list[dict]:
    """构造覆盖启用/停用与第二项目隔离的元素行列表（id 乱序）。"""
    return [
        build_element_row("e3", element_type="entity", enabled=True),
        build_element_row("e1", element_type="entity", enabled=True),
        build_element_row("e2", element_type="property", enabled=False),
        build_element_row("e4", element_type="property", enabled=True),
        build_element_row("o1", model_id=OTHER_PROJECT_ID, element_type="entity", enabled=True),
    ]


# ===========二、账本集合定义==========
def test_build_ledger_fields_matches_spec() -> None:
    """字段名、主键、VARCHAR 字节上限与占位向量 dim=2 与规格一致。

    Returns:
        None；字段缺失、类型或长度上限不符即失败。
    """
    fields = {field.name: field for field in build_ledger_fields()}
    assert list(fields) == [
        "id",
        "name",
        "platform_url",
        "revision",
        "status",
        "element_count",
        "content_hash",
        "error_msg",
        "synced_at",
        "updated_at",
        "placeholder_vector",
    ]
    assert fields["id"].is_primary is True
    for name, limit in LEDGER_VARCHAR_LIMITS.items():
        assert fields[name].dtype == DataType.VARCHAR
        assert fields[name].params["max_length"] == limit
    assert LEDGER_VARCHAR_LIMITS == {
        "id": 64,
        "name": 512,
        "platform_url": 512,
        "status": 16,
        "content_hash": 64,
        "error_msg": 4096,
        "synced_at": 64,
        "updated_at": 64,
    }
    assert fields["revision"].dtype == DataType.INT64
    assert fields["element_count"].dtype == DataType.INT64
    assert fields["placeholder_vector"].dtype == DataType.FLOAT_VECTOR
    assert fields["placeholder_vector"].params["dim"] == 2


def test_ensure_collection_creates_with_placeholder_index_and_is_idempotent(tmp_path) -> None:
    """集合不存在时按定义创建、建占位向量索引并加载；重复调用幂等。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；建表参数、占位索引或幂等性不符即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    ledger.ensure_collection()
    assert client.has_collection(LEDGER_COLLECTION)
    create = client.create_calls[0]
    assert create["collection_name"] == LEDGER_COLLECTION
    assert create["indexes"] == [
        {
            "field_name": "placeholder_vector",
            "index_type": "FLAT",
            "index_name": "",
            "metric_type": "IP",
        }
    ]
    ledger.ensure_collection()
    assert len(client.create_calls) == 1
    assert client.load_calls == [LEDGER_COLLECTION, LEDGER_COLLECTION]
    assert client.collections[LEDGER_COLLECTION]["loaded"] is True


@pytest.mark.parametrize("drift", ["dtype", "missing", "extra"])
def test_ensure_collection_rejects_schema_drift(tmp_path, drift) -> None:
    """已存在集合字段类型漂移、缺字段或多字段时抛错并提示删除重建。

    Args:
        tmp_path: pytest 临时目录。
        drift: 漂移类型（dtype / missing / extra）。
    Returns:
        None；漂移被放行或未提示重建即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    fields = build_ledger_fields()
    if drift == "dtype":
        drifted = [
            FieldSchema(name="revision", dtype=DataType.VARCHAR, max_length=8)
            if field.name == "revision" else field
            for field in fields
        ]
    elif drift == "missing":
        drifted = [field for field in fields if field.name != "status"]
    else:
        drifted = fields + [FieldSchema(name="extra", dtype=DataType.INT64)]
    seed_collection(client, LEDGER_COLLECTION, CollectionSchema(drifted))
    with pytest.raises(RuntimeError, match="请删除集合重建"):
        ledger.ensure_collection()


# ===========三、模型行读写==========
def test_get_model_hit_and_miss(tmp_path) -> None:
    """按主键查询命中返回契约字段（不含占位向量），未命中返回 None。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；返回键集合或命中判断不符即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    seed_collection(
        client,
        LEDGER_COLLECTION,
        CollectionSchema(build_ledger_fields()),
        [build_model_row()],
    )
    row = ledger.get_model(MOCK_PROJECT_ID)
    expected = {
        key: value for key, value in build_model_row().items() if key != "placeholder_vector"
    }
    assert row == expected
    assert "placeholder_vector" not in row
    assert client.get_calls[-1]["ids"] == [MOCK_PROJECT_ID]
    assert ledger.get_model("missing-project") is None


def test_replace_model_writes_ingested_row_and_reads_back(tmp_path, caplog) -> None:
    """替换模型行写入 ingested 状态、清空失败原因、刷新同步时间与占位向量。

    Args:
        tmp_path: pytest 临时目录。
        caplog: pytest 日志捕获夹具。
    Returns:
        None；状态、时间、占位向量或读回字段不符即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    model = build_model()
    ledger.replace_model(model)
    stored = client.collections[LEDGER_COLLECTION]["rows"][MOCK_PROJECT_ID]
    assert stored["status"] == ONTOLOGY_STATUS_INGESTED
    assert stored["error_msg"] == ""
    assert stored["placeholder_vector"] == [0.0, 0.0]
    assert datetime.fromisoformat(stored["synced_at"])
    assert stored["updated_at"] == stored["synced_at"]
    assert stored["content_hash"] == model["content_hash"]
    row = ledger.get_model(MOCK_PROJECT_ID)
    assert row["status"] == ONTOLOGY_STATUS_INGESTED
    assert row["error_msg"] == ""
    assert row["revision"] == model["revision"]
    assert row["element_count"] == model["element_count"]
    assert row["synced_at"]
    assert "snapshot" not in row
    assert "====本体模型账本替换完成==" in caplog.text


@pytest.mark.parametrize(
    "missing_key",
    ["id", "name", "platform_url", "revision", "element_count", "content_hash"],
)
def test_replace_model_missing_key_raises_key_error(tmp_path, missing_key) -> None:
    """模型缺少必需键时抛 KeyError 且不触碰 Milvus。

    Args:
        tmp_path: pytest 临时目录。
        missing_key: 移除的必需键名。
    Returns:
        None；缺键未抛异常或已发生写入即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    model = build_model()
    model.pop(missing_key)
    with pytest.raises(KeyError, match=missing_key):
        ledger.replace_model(model)
    assert client.upsert_calls == []
    assert client.create_calls == []


def test_mark_failed_inserts_failed_row_when_absent(tmp_path, caplog) -> None:
    """行不存在时插入失败行（修订号 / 计数为零、名称哈希同步时间置空）。

    Args:
        tmp_path: pytest 临时目录。
        caplog: pytest 日志捕获夹具。
    Returns:
        None；失败行字段、占位向量或日志事件不符即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    ledger.mark_failed(MOCK_PROJECT_ID, MOCK_BASE_URL, "拉取失败")
    row = ledger.get_model(MOCK_PROJECT_ID)
    assert row["status"] == ONTOLOGY_STATUS_FAILED
    assert row["error_msg"] == "拉取失败"
    assert row["platform_url"] == MOCK_BASE_URL
    assert row["revision"] == 0
    assert row["element_count"] == 0
    assert row["name"] == ""
    assert row["content_hash"] == ""
    assert row["synced_at"] == ""
    assert datetime.fromisoformat(row["updated_at"])
    stored = client.collections[LEDGER_COLLECTION]["rows"][MOCK_PROJECT_ID]
    assert stored["placeholder_vector"] == [0.0, 0.0]
    assert "====本体模型账本标记失败==" in caplog.text


def test_mark_failed_preserves_existing_fields_and_truncates_error(tmp_path) -> None:
    """行存在时保留修订号 / 哈希 / 计数 / 名称 / 同步时间，失败原因截断到上限。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；原有字段被覆盖、未截断或更新时间未刷新即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    seed_collection(
        client,
        LEDGER_COLLECTION,
        CollectionSchema(build_ledger_fields()),
        [build_model_row()],
    )
    long_msg = "错" * (ERROR_MSG_MAX_LENGTH + 25)
    ledger.mark_failed(MOCK_PROJECT_ID, MOCK_BASE_URL, long_msg)
    row = ledger.get_model(MOCK_PROJECT_ID)
    original = build_model_row()
    assert row["revision"] == original["revision"]
    assert row["content_hash"] == original["content_hash"]
    assert row["element_count"] == original["element_count"]
    assert row["name"] == original["name"]
    assert row["synced_at"] == original["synced_at"]
    assert row["platform_url"] == original["platform_url"]
    assert row["status"] == ONTOLOGY_STATUS_FAILED
    assert row["error_msg"] == long_msg[:ERROR_MSG_MAX_LENGTH]
    assert len(row["error_msg"]) == ERROR_MSG_MAX_LENGTH
    assert len(row["error_msg"].encode("utf-8")) <= LEDGER_VARCHAR_LIMITS["error_msg"]
    assert datetime.fromisoformat(row["updated_at"])
    assert row["updated_at"] != original["updated_at"]


# ===========三 A、账本行删除（项目下线清理）==========
def test_delete_model_removes_row_from_ledger(tmp_path, caplog) -> None:
    """delete_model 按主键等值表达式删除账本行：行内数据随之消失。

    Args:
        tmp_path: pytest 临时目录。
        caplog: pytest 日志捕获夹具。
    Returns:
        None；删除调用未发生、表达式不符或行仍可读到即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    seed_collection(
        client,
        LEDGER_COLLECTION,
        CollectionSchema(build_ledger_fields()),
        [build_model_row()],
    )
    ledger.delete_model(MOCK_PROJECT_ID)
    # 删除调用落在共享账本集合，表达式为转义后的主键等值过滤。
    assert client.delete_calls[-1]["collection_name"] == LEDGER_COLLECTION
    assert client.delete_calls[-1]["filter"] == f'id == "{MOCK_PROJECT_ID}"'
    # 行已从替身集合移除：查询返回 None。
    assert ledger.get_model(MOCK_PROJECT_ID) is None
    assert "====本体模型账本行删除==" in caplog.text


def test_delete_model_is_idempotent_when_row_missing(tmp_path) -> None:
    """账本行不存在时 delete_model 无效果也不报错（幂等清理）。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；删除空行抛错即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    ledger.delete_model("never-synced-project")
    assert client.delete_calls[-1]["filter"] == 'id == "never-synced-project"'
    assert ledger.get_model("never-synced-project") is None


# ===========四、元素精确查询==========
@pytest.mark.parametrize(
    ("element_type", "include_disabled", "expected_ids", "expected_filter"),
    [
        (None, True, ["e1", "e2", "e3", "e4"], PROJECT_FILTER),
        ("entity", True, ["e1", "e3"], f'{PROJECT_FILTER} and element_type == "entity"'),
        (None, False, ["e1", "e3", "e4"], f"{PROJECT_FILTER} and enabled == true"),
        (
            "property",
            False,
            ["e4"],
            f'{PROJECT_FILTER} and element_type == "property" and enabled == true',
        ),
    ],
    ids=["project-only", "project-and-type", "project-and-enabled", "all-clauses"],
)
def test_list_elements_filter_combinations_sort_and_fields(
    tmp_path, element_type, include_disabled, expected_ids, expected_filter
) -> None:
    """四种过滤组合的表达式、启停过滤、id 升序与返回字段集合正确。

    Args:
        tmp_path: pytest 临时目录。
        element_type: 传入的元素类型过滤参数。
        include_disabled: 传入的是否包含停用元素参数。
        expected_ids: 期望返回的元素 ID 列表（按 id 升序）。
        expected_filter: 期望的 Milvus 过滤表达式。
    Returns:
        None；表达式、过滤结果或返回字段不符即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    _seed_elements(client, _element_rows(), loaded=False)
    rows = ledger.list_elements(
        MOCK_PROJECT_ID, element_type=element_type, include_disabled=include_disabled
    )
    assert [row["id"] for row in rows] == expected_ids
    assert all(set(row) == set(ELEMENT_OUTPUT_FIELDS) for row in rows)
    call = client.query_calls[-1]
    assert call["filter"] == expected_filter
    assert call["limit"] == 1000
    assert call["output_fields"] == list(ELEMENT_OUTPUT_FIELDS)
    assert call["consistency_level"] == "Strong"
    assert call["order_by"] == ["id:asc"]
    assert client.query_iterator_calls == []
    assert client.load_calls[-1] == element_collection(MOCK_PROJECT_ID)


def test_list_elements_escapes_special_characters(tmp_path) -> None:
    """项目 ID 与元素类型含双引号和反斜杠时表达式正确转义且查询命中。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；表达式未转义或替身无法还原匹配即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    project_id = 'proj"a\\b'
    element_type = 'type"x\\y'
    _seed_elements(
        client,
        [build_element_row("special", model_id=project_id, element_type=element_type)],
        collection=element_collection(project_id),
    )
    rows = ledger.list_elements(project_id, element_type=element_type, include_disabled=True)
    assert [row["id"] for row in rows] == ["special"]
    assert client.query_calls[-1]["filter"] == (
        'model_id == "proj\\"a\\\\b" and element_type == "type\\"x\\\\y"'
    )
    assert client.query_calls[-1]["consistency_level"] == "Strong"
    assert client.query_iterator_calls == []


def test_get_element_hit_and_miss(tmp_path) -> None:
    """按项目与引用码精确查询命中返回字段全集，未命中返回 None。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；返回字段、过滤表达式、limit 或未命中行为不符即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    _seed_elements(client, _element_rows())
    row = ledger.get_element(MOCK_PROJECT_ID, "e1")
    assert row["id"] == "e1"
    assert set(row) == set(ELEMENT_OUTPUT_FIELDS)
    call = client.query_calls[-1]
    assert call["filter"] == f'{PROJECT_FILTER} and ref_code == "e1"'
    assert call["limit"] == 2  # 取 2 条用于跨项目歧义判定
    assert call["output_fields"] == list(ELEMENT_OUTPUT_FIELDS)
    assert ledger.get_element(MOCK_PROJECT_ID, "no-such-ref") is None


@pytest.mark.parametrize("action", ["list", "get"])
def test_element_collection_missing_raises(tmp_path, action) -> None:
    """元素集合不存在时抛错且账本不创建该集合。

    Args:
        tmp_path: pytest 临时目录。
        action: 调用场景（list / get）。
    Returns:
        None；未抛错或越权创建元素集合即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    with pytest.raises(RuntimeError, match="不存在"):
        if action == "list":
            ledger.list_elements(MOCK_PROJECT_ID)
        else:
            ledger.get_element(MOCK_PROJECT_ID, "any")
    assert not client.has_collection(element_collection(MOCK_PROJECT_ID))
