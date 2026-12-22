"""验证集合底座对函数定义与额外向量索引（BM25 第三路）的支持（不连 Milvus）。

主要 Input：带 ``functions`` 与 ``extra_vector_indexes`` 的 ``CollectionSpec``
与记录调用轨迹的替身客户端。
主要 Output：Schema 追加函数、索引参数包含额外向量索引、索引校验对额外
向量索引 fail-fast、全无索引时一并补建的断言结果。
"""

import pytest
from pymilvus import DataType

from vector_store.collection import (
    BM25_METRIC_TYPE,
    CollectionIndexMismatchError,
    CollectionSpec,
    build_index_params,
    build_schema,
    check_indexes,
)


# ===========一、规格与替身==========
# SPEC：主键 + 双向量 + BM25 稀疏字段的最小规格（假值，非生产配置）。
SPEC = CollectionSpec(
    fields=(
        ("id", DataType.VARCHAR, {"is_primary": True, "max_length": 16}),
        ("dense_vector", DataType.FLOAT_VECTOR, {"dim": 4}),
        ("sparse_vector", DataType.SPARSE_FLOAT_VECTOR, {}),
        ("bm25_sparse", DataType.SPARSE_FLOAT_VECTOR, {}),
    ),
    description="bm25 spec test",
    metric_type="IP",
    scalar_index_fields=(),
    functions=("bm25-function",),
    extra_vector_indexes=(("bm25_sparse", "SPARSE_INVERTED_INDEX", BM25_METRIC_TYPE),),
)


class _Schema:
    """``create_schema`` 替身：记录字段与函数定义。"""

    def __init__(self) -> None:
        """初始化调用轨迹。"""
        self.fields: list[tuple] = []
        self.functions: list = []

    def add_field(self, field_name, datatype, **field_kwargs) -> None:
        """记录字段三元组。"""
        self.fields.append((field_name, datatype, field_kwargs))

    def add_function(self, function) -> None:
        """记录函数定义。"""
        self.functions.append(function)


class _Client:
    """MilvusClient 替身：按字段返回索引详情并记录建索引入参。"""

    def __init__(self, index_details: dict) -> None:
        """保存预设索引详情。"""
        self.index_details = index_details
        self.created: list[list[dict]] = []

    def create_schema(self, **kwargs) -> _Schema:
        """返回 Schema 替身。"""
        return _Schema()

    def list_indexes(self, collection_name: str, field_name: str = "") -> list[str]:
        """返回索引名列表（可按字段过滤；索引名与字段名一致）。"""
        return [
            info.get("index_name", name)
            for name, info in self.index_details.items()
            if not field_name or name == field_name
        ]

    def describe_index(self, collection_name: str, index_name: str) -> dict | None:
        """按索引名返回索引详情；不存在时返回 None。"""
        for info in self.index_details.values():
            if info.get("index_name", info["field_name"]) == index_name:
                return dict(info)
        return None

    def create_index(self, collection_name: str, index_params) -> None:
        """记录建索引入参（序列化为 dict）。"""
        self.created.append([param.to_dict() for param in index_params])


def _details(**overrides) -> dict:
    """构造与 SPEC 一致的索引详情（可按字段覆盖或删除）。"""
    details = {
        "dense_vector": {
            "field_name": "dense_vector", "index_name": "dense_vector",
            "index_type": "AUTOINDEX", "metric_type": "IP",
        },
        "sparse_vector": {
            "field_name": "sparse_vector", "index_name": "sparse_vector",
            "index_type": "SPARSE_INVERTED_INDEX", "metric_type": "IP",
        },
        "bm25_sparse": {
            "field_name": "bm25_sparse", "index_name": "bm25_sparse",
            "index_type": "SPARSE_INVERTED_INDEX", "metric_type": BM25_METRIC_TYPE,
        },
    }
    for field_name, value in overrides.items():
        if value is None:
            details.pop(field_name, None)
        else:
            details[field_name] = value
    return details


# ===========二、构造与校验==========
def test_build_schema_appends_functions_after_fields() -> None:
    """Schema 先按定义加字段，再追加规格里的函数定义。"""
    schema = build_schema(_Client({}), SPEC)
    assert [name for name, _, _ in schema.fields] == [
        "id", "dense_vector", "sparse_vector", "bm25_sparse",
    ]
    assert schema.functions == ["bm25-function"]


def test_build_index_params_includes_extra_vector_index() -> None:
    """索引参数在稠密/稀疏之外包含规格声明的额外向量索引（类型与度量）。"""
    entries = {
        param.to_dict()["field_name"]: param.to_dict()
        for param in build_index_params(SPEC)
    }
    assert entries["bm25_sparse"]["index_type"] == "SPARSE_INVERTED_INDEX"
    assert entries["bm25_sparse"]["metric_type"] == BM25_METRIC_TYPE


def test_check_indexes_accepts_consistent_extra_vector_index() -> None:
    """额外向量索引存在且类型/度量一致时通过，不补建任何索引。"""
    client = _Client(_details())
    check_indexes(SPEC, client, "unit_collection")
    assert client.created == []


def test_check_indexes_rejects_missing_extra_vector_index() -> None:
    """额外向量索引缺失时抛错并点名字段（拒绝服务，避免第三路检索失败）。"""
    client = _Client(_details(bm25_sparse=None))
    with pytest.raises(CollectionIndexMismatchError, match="bm25_sparse"):
        check_indexes(SPEC, client, "unit_collection")


def test_check_indexes_rejects_extra_vector_index_metric_drift() -> None:
    """额外向量索引度量漂移时抛错并给出现存与定义值。"""
    client = _Client(
        _details(
            bm25_sparse={
                "field_name": "bm25_sparse", "index_name": "bm25_sparse",
                "index_type": "SPARSE_INVERTED_INDEX", "metric_type": "IP",
            }
        )
    )
    with pytest.raises(CollectionIndexMismatchError) as exc_info:
        check_indexes(SPEC, client, "unit_collection")
    message = str(exc_info.value)
    assert "bm25_sparse" in message and BM25_METRIC_TYPE in message


def test_check_indexes_rebuilds_all_including_extra_when_none() -> None:
    """集合完全没有索引时一并补建（含额外向量索引）。"""
    client = _Client({})
    check_indexes(SPEC, client, "unit_collection")
    fields = {entry["field_name"] for entry in client.created[0]}
    assert fields == {"dense_vector", "sparse_vector", "bm25_sparse"}
