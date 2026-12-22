"""验证通用 Milvus 集合底座：规格、Schema/索引构造、漂移校验与集合就绪编排。

主要 Input：最小集合规格 ``CollectionSpec`` 与记录调用轨迹的替身客户端
（不连接真实 Milvus）。
主要 Output：Schema/索引参数契约、字段与索引校验正反例、全无索引补建、
标量索引幂等补建，以及 ``ensure_collection`` 新建/已存在/加载路径的断言结果。
"""

from dataclasses import FrozenInstanceError, replace

import pytest
from pymilvus import DataType

from vector_store.collection import (
    DENSE_INDEX_TYPE,
    SCALAR_INDEX_TYPE,
    SPARSE_INDEX_TYPE,
    SPARSE_METRIC_TYPE,
    CollectionIndexMismatchError,
    CollectionSchemaMismatchError,
    CollectionSpec,
    VectorCollection,
    build_index_params,
    build_schema,
    check_indexes,
    check_schema,
    ensure_collection,
)


# ===========一、测试规格与替身==========
# SPEC：覆盖主键、双向量与单个标量索引字段的最小通用规格（假值，非生产配置）。
SPEC = CollectionSpec(
    fields=(
        ("id", DataType.VARCHAR, {"is_primary": True, "max_length": 16}),
        ("dense_vector", DataType.FLOAT_VECTOR, {"dim": 4}),
        ("sparse_vector", DataType.SPARSE_FLOAT_VECTOR, {}),
        ("tenant", DataType.VARCHAR, {"max_length": 32}),
    ),
    description="pipeline store test spec",
    metric_type="IP",
    scalar_index_fields=("tenant",),
)


def _describe_fields() -> list[dict]:
    """按 SPEC 生成 ``describe_collection`` 形状的一致字段描述列表。"""
    return [
        {
            "name": name,
            "type": dtype,
            "params": {key: value for key, value in kwargs.items() if key != "is_primary"},
        }
        for name, dtype, kwargs in SPEC.fields
    ]


def _consistent_index_details() -> dict[str, dict]:
    """构造与 SPEC 完全一致的索引详情映射（稠密/稀疏/标量）。"""
    return {
        "dense_vector": {
            "field_name": "dense_vector",
            "index_name": "dense_vector",
            "index_type": DENSE_INDEX_TYPE,
            "metric_type": SPEC.metric_type,
        },
        "sparse_vector": {
            "field_name": "sparse_vector",
            "index_name": "sparse_vector",
            "index_type": SPARSE_INDEX_TYPE,
            "metric_type": SPARSE_METRIC_TYPE,
        },
        "tenant": {
            "field_name": "tenant",
            "index_name": "tenant",
            "index_type": SCALAR_INDEX_TYPE,
        },
    }


class _FakeSchema:
    """``create_schema`` 返回的 Schema 替身：记录说明与字段三元组。"""

    def __init__(self, description: str = "") -> None:
        """保存说明文本并初始化字段调用轨迹。"""
        self.description = description
        self.fields: list[tuple] = []

    def add_field(self, field_name: str, datatype, **field_kwargs) -> None:
        """记录一次 add_field 调用的字段三元组。"""
        self.fields.append((field_name, datatype, field_kwargs))


class _FakeClient:
    """MilvusClient 替身：记录建集合/建索引/加载调用并提供字段与索引描述。"""

    def __init__(
        self,
        exists: bool = False,
        describe_fields: list[dict] | None = None,
        index_details: dict | None = None,
    ) -> None:
        """初始化存在性、描述数据与调用轨迹。"""
        self.exists = exists
        self.describe_fields = (
            describe_fields if describe_fields is not None else _describe_fields()
        )
        self.index_details: dict[str, dict] = dict(index_details or {})
        self.schema_kwargs: dict | None = None
        self.created: list[dict] = []
        self.created_indexes: list[dict] = []
        self.loaded: list[str] = []
        self.upserted: list[dict] = []

    def has_collection(self, collection_name: str) -> bool:
        """返回集合是否存在的预设状态。"""
        return self.exists

    def create_schema(self, **kwargs):
        """记录 create_schema 参数并返回 Schema 替身。"""
        self.schema_kwargs = kwargs
        return _FakeSchema(description=kwargs.get("description", ""))

    def create_collection(self, **kwargs) -> None:
        """记录建集合参数并把存在性置为 True。"""
        self.created.append(kwargs)
        self.exists = True

    def create_index(self, collection_name: str, index_params) -> None:
        """记录建索引条目并同步维护索引详情（保证重复校验幂等）。"""
        for param in index_params:
            entry = param.to_dict()
            self.created_indexes.append(entry)
            self.index_details.setdefault(
                entry["field_name"],
                {
                    "field_name": entry["field_name"],
                    "index_name": entry["field_name"],
                    "index_type": entry["index_type"],
                    "metric_type": entry.get("metric_type"),
                },
            )

    def describe_collection(self, collection_name: str) -> dict:
        """返回预置的集合字段描述列表。"""
        return {"fields": [dict(field) for field in self.describe_fields]}

    def list_indexes(self, collection_name: str, field_name: str = "") -> list[str]:
        """返回索引名列表（可按字段过滤；索引名与字段名一致）。"""
        return [
            info.get("index_name", name)
            for name, info in self.index_details.items()
            if not field_name or name == field_name
        ]

    def describe_index(self, collection_name: str, index_name: str) -> dict | None:
        """按索引名返回索引详情 dict 或 None。"""
        for name, info in self.index_details.items():
            if info.get("index_name", name) == index_name:
                return dict(info)
        return None

    def load_collection(self, collection_name: str) -> None:
        """记录加载的集合名。"""
        self.loaded.append(collection_name)

    def upsert(self, collection_name: str, data: list[dict]) -> dict:
        """记录 upsert 调用参数（不提供 insert，调用旧写入方法会直接报错）。"""
        self.upserted.append({"collection_name": collection_name, "data": list(data)})
        return {"upsert_count": len(data)}


class _ListLogger:
    """记录日志文本的轻量日志器替身（用于断言定界日志）。"""

    def __init__(self) -> None:
        """初始化日志消息列表。"""
        self.lines: list[str] = []

    def info(self, message: str, *args) -> None:
        """按 % 格式化记录一条日志文本。"""
        self.lines.append(message % args if args else message)


# ===========二、规格与构造契约==========
def test_collection_spec_defaults_and_is_frozen() -> None:
    """验证规格默认一致性级别为 None 且字段不可变。"""
    assert SPEC.fields[0][0] == "id"
    assert SPEC.description == "pipeline store test spec"
    assert SPEC.metric_type == "IP"
    assert SPEC.scalar_index_fields == ("tenant",)
    assert SPEC.consistency_level is None
    with pytest.raises(FrozenInstanceError):
        SPEC.metric_type = "COSINE"  # type: ignore[misc]


def test_build_schema_passes_description_and_fields() -> None:
    """验证 build_schema 透传固定标志位与说明，并逐字段填入定义。"""
    client = _FakeClient()
    schema = build_schema(client, SPEC)
    assert client.schema_kwargs == {
        "auto_id": False,
        "enable_dynamic_field": False,
        "description": SPEC.description,
    }
    assert schema.fields == [(name, dtype, kwargs) for name, dtype, kwargs in SPEC.fields]


def test_build_index_params_matches_fixed_contract() -> None:
    """验证索引参数固定为稠密 AUTOINDEX + 稀疏倒排 IP + 标量 INVERTED。"""
    entries = [param.to_dict() for param in build_index_params(SPEC)]
    assert [
        (entry["field_name"], entry["index_type"], entry.get("metric_type"))
        for entry in entries
    ] == [
        ("dense_vector", DENSE_INDEX_TYPE, "IP"),
        ("sparse_vector", SPARSE_INDEX_TYPE, SPARSE_METRIC_TYPE),
        ("tenant", SCALAR_INDEX_TYPE, None),
    ]


# ===========三、字段一致性校验==========
def test_check_schema_accepts_consistent_fields_and_wider_varchar() -> None:
    """验证一致字段与仅放宽 VARCHAR 长度（兼容变更）均通过校验。"""
    check_schema(SPEC, "unit_collection", _describe_fields())
    wider = _describe_fields()
    for field in wider:
        if field["name"] == "tenant":
            field["params"]["max_length"] = 64
    check_schema(SPEC, "unit_collection", wider)


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (
            lambda fields: [field for field in fields if field["name"] != "tenant"],
            "缺少",
        ),
        (
            lambda fields: fields
            + [{"name": "legacy_field", "type": DataType.INT64, "params": {}}],
            "多出",
        ),
    ],
)
def test_check_schema_rejects_missing_or_extra_field(mutate, expected) -> None:
    """验证缺字段/多字段抛字段漂移异常，消息含集合名与提示。

    Args:
        mutate: 对一致字段描述做增删改的变换函数。
        expected: 期望出现在消息中的中文关键词。
    """
    with pytest.raises(CollectionSchemaMismatchError) as exc_info:
        check_schema(SPEC, "unit_collection", mutate(_describe_fields()))
    message = str(exc_info.value)
    assert "unit_collection" in message
    assert expected in message
    assert "请删除集合重建" in message


def test_check_schema_rejects_dtype_and_dim_drift() -> None:
    """验证字段类型漂移与 dense_vector 维度漂移均被拒绝并点名。"""
    dtype_drift = _describe_fields()
    for field in dtype_drift:
        if field["name"] == "tenant":
            field["type"] = DataType.INT64
    with pytest.raises(CollectionSchemaMismatchError, match="tenant"):
        check_schema(SPEC, "unit_collection", dtype_drift)
    dim_drift = _describe_fields()
    for field in dim_drift:
        if field["name"] == "dense_vector":
            field["params"]["dim"] = 8
    with pytest.raises(CollectionSchemaMismatchError, match="dense_vector") as exc_info:
        check_schema(SPEC, "unit_collection", dim_drift)
    message = str(exc_info.value)
    assert "8" in message and "4" in message
    assert "请删除集合重建" in message


# ===========四、索引一致性校验与补建==========
def test_check_indexes_rebuilds_all_when_collection_has_no_indexes() -> None:
    """验证集合完全没有索引时补建全部索引（稠密/稀疏/标量）。"""
    client = _FakeClient(exists=True, index_details={})
    check_indexes(SPEC, client, "unit_collection")
    assert [entry["field_name"] for entry in client.created_indexes] == [
        "dense_vector",
        "sparse_vector",
        "tenant",
    ]


def test_check_indexes_rejects_dense_type_and_metric_mismatch() -> None:
    """验证稠密索引类型或度量与规格不一致时抛错并提示删除重建。"""
    for replacement in (
        {"index_type": "FLAT", "metric_type": "IP"},
        {"index_type": DENSE_INDEX_TYPE, "metric_type": "COSINE"},
    ):
        details = _consistent_index_details()
        details["dense_vector"] = {
            "field_name": "dense_vector",
            "index_name": "dense_vector",
            **replacement,
        }
        client = _FakeClient(exists=True, index_details=details)
        with pytest.raises(CollectionIndexMismatchError) as exc_info:
            check_indexes(SPEC, client, "unit_collection")
        message = str(exc_info.value)
        assert "稠密索引" in message
        assert "请删除集合重建" in message
        assert replacement["index_type"] in message or replacement["metric_type"] in message


def test_check_indexes_rejects_missing_dense_and_sparse() -> None:
    """验证稠密或稀疏向量索引缺失时抛错并点名缺失字段。"""
    for missing_field in ("dense_vector", "sparse_vector"):
        details = _consistent_index_details()
        details.pop(missing_field)
        client = _FakeClient(exists=True, index_details=details)
        with pytest.raises(CollectionIndexMismatchError, match=missing_field):
            check_indexes(SPEC, client, "unit_collection")


def test_check_indexes_rebuilds_only_missing_scalar_idempotently() -> None:
    """验证标量索引缺失时幂等补建（重复调用不重复建、不抛错）。"""
    details = _consistent_index_details()
    details.pop("tenant")
    client = _FakeClient(exists=True, index_details=details)
    check_indexes(SPEC, client, "unit_collection")
    assert client.created_indexes == [
        {
            "field_name": "tenant",
            "index_type": SCALAR_INDEX_TYPE,
            "index_name": "",
        }
    ]
    check_indexes(SPEC, client, "unit_collection")
    assert len(client.created_indexes) == 1


# ===========五、ensure_collection 三条路径==========
def test_ensure_collection_creates_collection_and_loads() -> None:
    """验证集合不存在时按规格建表（含索引）并加载，且输出定界日志。"""
    client = _FakeClient(exists=False)
    logger = _ListLogger()
    ensure_collection(client, "unit_collection", SPEC, logger=logger)
    assert len(client.created) == 1
    create_call = client.created[0]
    assert create_call["collection_name"] == "unit_collection"
    assert create_call["schema"].description == SPEC.description
    assert "consistency_level" not in create_call
    assert client.loaded == ["unit_collection"]
    assert any("====" in line for line in logger.lines)


def test_ensure_collection_passes_consistency_when_specified() -> None:
    """验证规格声明一致性级别时建集合调用一并传入。"""
    spec = replace(SPEC, consistency_level="Strong")
    client = _FakeClient(exists=False)
    ensure_collection(client, "unit_collection", spec)
    assert client.created[0]["consistency_level"] == "Strong"


def test_ensure_collection_existing_consistent_skips_rebuild_and_loads() -> None:
    """验证已存在且一致时只校验并加载，不重建集合或索引。"""
    client = _FakeClient(
        exists=True,
        describe_fields=_describe_fields(),
        index_details=_consistent_index_details(),
    )
    ensure_collection(client, "unit_collection", SPEC)
    assert client.created == []
    assert client.created_indexes == []
    assert client.loaded == ["unit_collection"]


def test_ensure_collection_existing_schema_drift_raises_without_load() -> None:
    """验证已存在但字段漂移时抛错且不执行加载。"""
    drifted = [field for field in _describe_fields() if field["name"] != "tenant"]
    client = _FakeClient(
        exists=True,
        describe_fields=drifted,
        index_details=_consistent_index_details(),
    )
    with pytest.raises(CollectionSchemaMismatchError, match="tenant"):
        ensure_collection(client, "unit_collection", SPEC)
    assert client.loaded == []


# ===========六、VectorCollection 行级写入==========
def test_vector_collection_upsert_uses_client_upsert() -> None:
    """验证 VectorCollection.upsert 走 client.upsert（同主键覆盖，不堆积重复版本）。"""
    client = _FakeClient()
    collection = VectorCollection(client, "unit_collection", SPEC)
    assert collection.upsert([]) == 0
    assert client.upserted == []
    rows = [{"id": "row-1"}]
    assert collection.upsert(rows) == 1
    assert client.upserted == [{"collection_name": "unit_collection", "data": rows}]
