"""验证本体存储层的构造期校验与 ensure_collection 一致性防线（不连真实 Milvus）。

主要 Input：伪造的 Milvus 集合/索引/连接对象（见 ontology_store_fakes）
与存储层构造参数、漂移 Schema。
主要 Output：构造 fail-fast、集合创建、字段名称/类型/维度一致性、
索引一致性 fail-fast 与标量索引补建的验证结果。
"""

import pytest
from pymilvus import CollectionSchema, DataType, FieldSchema

from ontology.schema import SCALAR_INDEX_TYPE, build_ontology_fields
from ontology.store import (
    OntologyIndexMismatchError,
    OntologySchemaMismatchError,
    OntologyStore,
)
from ontology_store_fakes import (
    FAKE_ALIAS,
    EXPECTED_INDEXED_FIELDS,
    REQUIRED_FIELD_NAMES,
    STORE_PARAMS,
    _consistent_indexes,
    _fake_index,
    _fields_with_overrides,
    _patch_env,
)


# ===========一、构造期参数校验==========
def test_init_rejects_nprobe_greater_than_nlist() -> None:
    """验证 IVF_FLAT 下 nprobe 超过 nlist 时构造直接抛 ValueError。

    Returns:
        None；断言失败说明非法索引参数会带病进入 Milvus 环节。
    """
    params = {**STORE_PARAMS, "nprobe": STORE_PARAMS["nlist"] + 1}
    with pytest.raises(ValueError, match="nprobe"):
        OntologyStore(**params)


def test_init_rejects_unknown_index_type() -> None:
    """验证完全未知的索引类型在构造期就抛 ValueError。

    Returns:
        None；断言失败说明类型白名单校验失效。
    """
    params = {**STORE_PARAMS, "index_type": "HNSWX"}
    with pytest.raises(ValueError, match="HNSWX"):
        OntologyStore(**params)


def test_init_rejects_unknown_metric_type() -> None:
    """验证非法度量方式在构造期就抛 ValueError。

    Returns:
        None；断言失败说明度量白名单校验失效。
    """
    params = {**STORE_PARAMS, "metric_type": "DOT"}
    with pytest.raises(ValueError, match="metric_type"):
        OntologyStore(**params)


# ===========二、ensure_collection：集合创建==========
def test_ensure_collection_creates_when_missing(monkeypatch) -> None:
    """验证集合不存在时按定义建表、建四类索引并加载。

    Returns:
        None；断言失败说明建表路径的字段、索引或加载行为不符规格。
    """
    store, fake_collection, fake_utility, factory, connection = _patch_env(
        monkeypatch, exists=False
    )
    result = store.ensure_collection()
    assert result is fake_collection
    assert connection.connect_calls == 1
    #   1. 创建调用带定义 Schema 与共享别名；has_collection 同样带别名。
    assert len(factory.calls) == 1
    create_call = factory.calls[0]
    assert create_call["name"] == STORE_PARAMS["collection_name"]
    assert create_call["using"] == FAKE_ALIAS
    schema_names = {f.name for f in create_call["schema"].fields}
    assert schema_names == REQUIRED_FIELD_NAMES
    assert fake_utility.calls == [(STORE_PARAMS["collection_name"], FAKE_ALIAS)]
    #   2. 建了稠密、稀疏与两个标量索引；BOOL 字段 enabled 不建索引。
    indexed_fields = [name for name, _ in fake_collection.created_indexes]
    assert set(indexed_fields) == EXPECTED_INDEXED_FIELDS
    #   3. 稠密索引参数与构造参数一致，且集合完成加载。
    created_by_field = dict(fake_collection.created_indexes)
    dense_params = created_by_field["dense_vector"]
    assert dense_params["index_type"] == STORE_PARAMS["index_type"]
    assert dense_params["metric_type"] == STORE_PARAMS["metric_type"]
    assert dense_params["params"]["nlist"] == STORE_PARAMS["nlist"]
    assert fake_collection.loaded == 1


# ===========三、ensure_collection：字段一致性校验==========
def test_ensure_collection_missing_field_raises(monkeypatch) -> None:
    """验证集合缺少一个定义字段时抛 OntologySchemaMismatchError 并点名。

    Returns:
        None；断言失败说明字段缺失会被静默放行。
    """
    # stripped_schema：剔除 ref_code 后的 Schema（其余字段与定义一致）。
    stripped_schema = CollectionSchema(
        [f for f in build_ontology_fields() if f.name != "ref_code"]
    )
    store, _, _, _, _ = _patch_env(
        monkeypatch, exists=True, indexes=_consistent_indexes(), schema=stripped_schema
    )
    with pytest.raises(OntologySchemaMismatchError) as exc_info:
        store.ensure_collection()
    message = str(exc_info.value)
    assert "ref_code" in message
    assert "缺少" in message


def test_ensure_collection_extra_field_raises(monkeypatch) -> None:
    """验证集合多出一个未定义字段时抛 OntologySchemaMismatchError 并点名。

    Returns:
        None；断言失败说明多余字段会被静默放行。
    """
    # extra_schema：在定义字段之外追加 legacy_field 的 Schema。
    extra_schema = CollectionSchema(
        [*build_ontology_fields(), FieldSchema("legacy_field", DataType.INT64)]
    )
    store, _, _, _, _ = _patch_env(
        monkeypatch, exists=True, indexes=_consistent_indexes(), schema=extra_schema
    )
    with pytest.raises(OntologySchemaMismatchError) as exc_info:
        store.ensure_collection()
    message = str(exc_info.value)
    assert "legacy_field" in message
    assert "多出" in message


def test_ensure_collection_dtype_drift_raises(monkeypatch) -> None:
    """验证字段类型漂移时抛错，消息点名字段与现存/定义类型。

    Returns:
        None；断言失败说明类型漂移会被静默放行。
    """
    # drift_schema：把 enabled 由 BOOL 漂移为 INT64 的 Schema（其余一致）。
    drift_schema = CollectionSchema(
        _fields_with_overrides({"enabled": FieldSchema("enabled", DataType.INT64)})
    )
    store, _, _, _, _ = _patch_env(
        monkeypatch, exists=True, indexes=_consistent_indexes(), schema=drift_schema
    )
    with pytest.raises(OntologySchemaMismatchError) as exc_info:
        store.ensure_collection()
    message = str(exc_info.value)
    assert "enabled" in message
    assert "INT64" in message
    assert "BOOL" in message
    assert "请删除集合重建" in message


def test_ensure_collection_dense_dim_drift_raises(monkeypatch) -> None:
    """验证 dense_vector 的 dim 漂移时抛错，消息含现存与定义维度。

    Returns:
        None；断言失败说明维度漂移会把错误维度带进检索链路。
    """
    # drift_schema：dim 取漂移值 512（定义要求 BGE-M3 的 1024 维）。
    drift_schema = CollectionSchema(
        _fields_with_overrides(
            {"dense_vector": FieldSchema("dense_vector", DataType.FLOAT_VECTOR, dim=512)}
        )
    )
    store, _, _, _, _ = _patch_env(
        monkeypatch, exists=True, indexes=_consistent_indexes(), schema=drift_schema
    )
    with pytest.raises(OntologySchemaMismatchError) as exc_info:
        store.ensure_collection()
    message = str(exc_info.value)
    assert "dense_vector" in message
    assert "512" in message
    assert "1024" in message


def test_ensure_collection_wider_max_length_passes(monkeypatch) -> None:
    """验证仅放宽 VARCHAR max_length（兼容变更）不抛错、不重建索引。

    Returns:
        None；断言失败说明长度放宽会被误判为不一致而拒绝服务。
    """
    # wider_schema：ref_code 长度上限由 128 放宽到 256，其余与定义一致。
    wider_schema = CollectionSchema(
        _fields_with_overrides(
            {
                "ref_code": FieldSchema(
                    "ref_code", DataType.VARCHAR, max_length=256
                )
            }
        )
    )
    store, fake_collection, _, factory, _ = _patch_env(
        monkeypatch, exists=True, indexes=_consistent_indexes(), schema=wider_schema
    )
    result = store.ensure_collection()
    assert result is fake_collection
    assert fake_collection.created_indexes == []
    assert fake_collection.loaded == 0
    assert factory.calls[0]["schema"] is None


# ===========四、ensure_collection：索引一致性校验与补建==========
def test_ensure_collection_existing_consistent_skips_rebuild(monkeypatch) -> None:
    """验证集合已存在且字段与全部索引一致时不重复建索引、不重复加载。

    Returns:
        None；断言失败说明一致性路径会做多余写操作。
    """
    store, fake_collection, _, factory, _ = _patch_env(
        monkeypatch, exists=True, indexes=_consistent_indexes()
    )
    result = store.ensure_collection()
    assert result is fake_collection
    assert len(factory.calls) == 1
    assert factory.calls[0]["schema"] is None
    assert factory.calls[0]["using"] == FAKE_ALIAS
    assert fake_collection.created_indexes == []
    assert fake_collection.loaded == 0


def test_ensure_collection_index_type_mismatch_raises(monkeypatch) -> None:
    """验证稠密索引类型与配置不一致时抛错，消息含现存值与配置值。

    Returns:
        None；断言失败说明索引漂移不会阻断服务。
    """
    # stale_indexes：稠密索引类型为 HNSW、与配置 IVF_FLAT 不一致的集合。
    stale_indexes = [
        _fake_index(
            "dense_vector",
            {
                "index_type": "HNSW",
                "metric_type": STORE_PARAMS["metric_type"],
                "params": {},
            },
        )
    ]
    store, _, _, _, _ = _patch_env(monkeypatch, exists=True, indexes=stale_indexes)
    with pytest.raises(OntologyIndexMismatchError) as exc_info:
        store.ensure_collection()
    message = str(exc_info.value)
    assert "HNSW" in message
    assert STORE_PARAMS["index_type"] in message
    assert "请删除集合重建" in message


def test_ensure_collection_missing_sparse_index_raises(monkeypatch) -> None:
    """验证稀疏向量索引缺失时抛 OntologyIndexMismatchError。

    Returns:
        None；断言失败说明稀疏索引缺失会被静默放行。
    """
    store, _, _, _, _ = _patch_env(
        monkeypatch, exists=True, indexes=_consistent_indexes()[:1]
    )
    with pytest.raises(OntologyIndexMismatchError, match="sparse_vector"):
        store.ensure_collection()


def test_ensure_collection_rebuilds_only_missing_scalar_indexes(monkeypatch) -> None:
    """验证向量索引齐全但标量索引缺失（半建状态）时只补建标量索引。

    Returns:
        None；断言失败说明半建状态无法自愈或会重建向量索引。
    """
    store, fake_collection, _, _, _ = _patch_env(
        # vector_only_indexes：仅稠密 + 稀疏两个向量索引（缺标量）。
        monkeypatch,
        exists=True,
        indexes=_consistent_indexes()[:2],
    )
    result = store.ensure_collection()
    assert result is fake_collection
    # 只补建两个标量倒排索引，不触碰向量索引、不重复加载。
    assert fake_collection.created_indexes == [
        ("model_id", {"index_type": SCALAR_INDEX_TYPE}),
        ("element_type", {"index_type": SCALAR_INDEX_TYPE}),
    ]
    assert fake_collection.loaded == 0


def test_ensure_collection_without_indexes_rebuilds(monkeypatch) -> None:
    """验证集合存在但无任何索引时补建全部索引并加载。

    Returns:
        None；断言失败说明无索引集合无法恢复可用。
    """
    store, fake_collection, _, _, _ = _patch_env(monkeypatch, exists=True, indexes=())
    result = store.ensure_collection()
    assert result is fake_collection
    assert len(fake_collection.created_indexes) == 4
    assert fake_collection.loaded == 1
