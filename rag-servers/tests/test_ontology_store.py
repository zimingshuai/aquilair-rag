"""验证本体存储层的构造期校验与 ensure_collection 一致性防线（不连真实 Milvus）。

主要 Input：伪造的 MilvusClient 替身（见 ontology_store_fakes）、漂移的
字段描述与索引详情。
主要 Output：构造 fail-fast、集合创建参数（AUTOINDEX 索引）、字段名称/
类型/维度一致性、索引一致性 fail-fast 与标量索引补建的验证结果。
"""

import pytest
from pymilvus import DataType
from types import SimpleNamespace

from vector_store.collection import DENSE_INDEX_TYPE, SPARSE_INDEX_TYPE
from vector_store.schemas import (
    BM25_SPARSE_FIELD,
    BM25_TEXT_FIELD,
    SCALAR_INDEX_TYPE,
    build_ontology_fields,
)
from vector_store.ontology_store import (
    OntologyIndexMismatchError,
    OntologySchemaMismatchError,
    OntologyStore,
)
from ontology_store_fakes import (
    BM25_INDEX,
    DENSE_INDEX,
    EXPECTED_INDEXED_FIELDS,
    REQUIRED_FIELD_NAMES,
    SPARSE_INDEX,
    STORE_COLLECTION,
    STORE_PARAMS,
    STORE_PROJECT_ID,
    _consistent_index_details,
    _definition_describe_fields,
    _describe_fields_with,
    _patch_env,
)


# ===========一、构造期参数校验==========
def test_init_rejects_unknown_metric_type() -> None:
    """验证非法度量方式在构造期就抛 ValueError。

    Returns:
        None；断言失败说明度量白名单校验失效。
    """
    params = {**STORE_PARAMS, "metric_type": "DOT"}
    with pytest.raises(ValueError, match="metric_type"):
        OntologyStore(**params)


def test_init_accepts_every_metric_type() -> None:
    """验证 IP / COSINE / L2 三种度量方式均可构造。

    Returns:
        None；断言失败时由 pytest 报告被拒绝的度量方式。
    """
    for metric_type in ("IP", "COSINE", "L2"):
        store = OntologyStore(**{**STORE_PARAMS, "metric_type": metric_type})
        assert store.METRIC_TYPE == metric_type


def test_from_config_passes_fields_from_ontology_config() -> None:
    """验证 from_config 透传本体配置的 database 名、集合前缀与度量。

    Returns:
        None；配置字段未透传、构造触碰 Milvus 或融合参数属性残留即失败。
    """
    # config：本体配置替身（from_config 只访问 database 名、集合前缀与度量三项）。
    config = SimpleNamespace(
        DATABASE_NAME="ontology_db_test",
        COLLECTION_PREFIX="elements_test",
        METRIC_TYPE="IP",
    )
    store = OntologyStore.from_config(config)
    assert store.DATABASE_NAME == "ontology_db_test"
    assert store.COLLECTION_PREFIX == "elements_test"
    assert store.METRIC_TYPE == "IP"
    # 客户端惰性创建：构造阶段不触碰 Milvus。
    assert store._client is None
    # 融合参数归统一检索服务管理，存储层不再保留融合配置属性。
    for gone in ("FUSION_STRATEGY", "DENSE_WEIGHT", "SPARSE_WEIGHT", "RRF_K"):
        assert not hasattr(store, gone), gone


def test_legacy_index_tuning_attributes_removed() -> None:
    """验证索引调参时代的存储层属性已被移除。

    Returns:
        None；断言失败说明旧属性残留（调用方可能误用）。
    """
    store = OntologyStore(**STORE_PARAMS)
    for gone in (
        "INDEX_TYPE",
        "NLIST",
        "NPROBE",
        "HNSW_M",
        "HNSW_EF_CONSTRUCTION",
        "HNSW_EF",
        "get_collection",
    ):
        assert not hasattr(store, gone), gone


# ===========二、ensure_collection：集合创建==========
def test_ensure_collection_creates_when_missing() -> None:
    """验证集合不存在时按定义建表、建四类固定索引并加载。

    Returns:
        None；断言失败说明建表路径的字段、索引或加载行为不符规格。
    """
    store, fake_client = _patch_env(exists=False)
    store.ensure_collection(STORE_PROJECT_ID)
    #   1. 创建调用带集合名与定义 Schema；has_collection 先行检查。
    assert len(fake_client.created_collections) == 1
    create_call = fake_client.created_collections[0]
    assert create_call["collection_name"] == STORE_COLLECTION
    schema_names = {name for name, _, _ in create_call["schema"].fields}
    assert schema_names == REQUIRED_FIELD_NAMES
    #   2. 建了稠密、稀疏与两个标量索引；BOOL 字段 enabled 不建索引。
    indexed_fields = {entry["field_name"] for entry in fake_client.created_indexes}
    assert indexed_fields == EXPECTED_INDEXED_FIELDS
    #   3. 索引参数与固定类型一致（稠密 AUTOINDEX + 度量、稀疏倒排 + IP）。
    entries_by_field = {entry["field_name"]: entry for entry in fake_client.created_indexes}
    assert entries_by_field["dense_vector"]["index_type"] == DENSE_INDEX_TYPE
    assert entries_by_field["dense_vector"]["metric_type"] == STORE_PARAMS["metric_type"]
    assert entries_by_field["sparse_vector"]["index_type"] == SPARSE_INDEX_TYPE
    assert entries_by_field["sparse_vector"]["metric_type"] == "IP"
    assert entries_by_field[BM25_SPARSE_FIELD]["index_type"] == BM25_INDEX["index_type"]
    assert entries_by_field[BM25_SPARSE_FIELD]["metric_type"] == BM25_INDEX["metric_type"]
    for scalar_field in ("model_id", "element_type"):
        assert entries_by_field[scalar_field]["index_type"] == SCALAR_INDEX_TYPE
    #   4. 集合完成加载。
    assert fake_client.loaded == [STORE_COLLECTION]


def test_ensure_collection_builds_schema_from_definitions() -> None:
    """验证创建路径的 Schema 字段按定义逐个构造（名称/类型/参数契约）。

    Returns:
        None；断言失败说明字段描述与 MilvusClient schema 构造脱节。
    """
    store, fake_client = _patch_env(exists=False)
    store.ensure_collection(STORE_PROJECT_ID)
    schema = fake_client.created_collections[0]["schema"]
    assert schema.description == "ontology metadata elements (dense+sparse hybrid)"
    for field_name, dtype, field_kwargs in build_ontology_fields():
        assert (field_name, dtype, field_kwargs) in schema.fields


def test_ensure_collection_adds_bm25_function() -> None:
    """验证建表时写入 BM25 函数（search_text → bm25_sparse）。

    Returns:
        None；断言失败说明检索第三路依赖的函数字段没有随建表写入。
    """
    store, fake_client = _patch_env(exists=False)
    store.ensure_collection(STORE_PROJECT_ID)
    functions = fake_client.created_collections[0]["schema"].functions
    assert len(functions) == 1
    assert functions[0].input_field_names == [BM25_TEXT_FIELD]
    assert functions[0].output_field_names == [BM25_SPARSE_FIELD]


def test_ensure_collection_missing_bm25_index_raises() -> None:
    """验证现存集合缺少 BM25 稀疏索引时拒绝服务并点名字段。

    Returns:
        None；断言失败说明缺 BM25 索引会被静默放行（第三路检索会失败）。
    """
    details = _consistent_index_details()
    details.pop(BM25_SPARSE_FIELD)
    store, _ = _patch_env(exists=True, index_details=details)
    with pytest.raises(OntologyIndexMismatchError) as exc_info:
        store.ensure_collection(STORE_PROJECT_ID)
    assert BM25_SPARSE_FIELD in str(exc_info.value)


def test_spec_without_bm25_keeps_legacy_fields() -> None:
    """bm25_enabled=False 时按 13 字段旧规格建集合（无函数、无 BM25 索引）。

    Returns:
        None；断言失败说明未迁移的旧集合会被新规格拒绝服务。
    """
    store, fake_client = _patch_env(exists=False, bm25_enabled=False)
    store.ensure_collection(STORE_PROJECT_ID)
    schema = fake_client.created_collections[0]["schema"]
    assert {name for name, _, _ in schema.fields} == {
        name for name, _, _ in build_ontology_fields(bm25=False)
    }
    assert schema.functions == []
    indexed = {entry["field_name"] for entry in fake_client.created_indexes}
    assert BM25_SPARSE_FIELD not in indexed
    assert indexed == {"dense_vector", "sparse_vector", "model_id", "element_type"}


# ===========三、ensure_collection：字段一致性校验==========
def test_ensure_collection_missing_field_raises() -> None:
    """验证集合缺少一个定义字段时抛 OntologySchemaMismatchError 并点名。

    Returns:
        None；断言失败说明字段缺失会被静默放行。
    """
    # stripped_fields：剔除 ref_code 后的字段描述（其余字段与定义一致）。
    stripped_fields = [
        field for field in _definition_describe_fields() if field["name"] != "ref_code"
    ]
    store, _ = _patch_env(
        exists=True, index_details=_consistent_index_details(), describe_fields=stripped_fields
    )
    with pytest.raises(OntologySchemaMismatchError) as exc_info:
        store.ensure_collection(STORE_PROJECT_ID)
    message = str(exc_info.value)
    assert "ref_code" in message
    assert "缺少" in message


def test_ensure_collection_extra_field_raises() -> None:
    """验证集合多出一个未定义字段时抛 OntologySchemaMismatchError 并点名。

    Returns:
        None；断言失败说明多余字段会被静默放行。
    """
    # extra_fields：在定义字段之外追加 legacy_field 的字段描述。
    extra_fields = [
        *_definition_describe_fields(),
        {"name": "legacy_field", "type": DataType.INT64, "params": {}},
    ]
    store, _ = _patch_env(
        exists=True, index_details=_consistent_index_details(), describe_fields=extra_fields
    )
    with pytest.raises(OntologySchemaMismatchError) as exc_info:
        store.ensure_collection(STORE_PROJECT_ID)
    message = str(exc_info.value)
    assert "legacy_field" in message
    assert "多出" in message


def test_ensure_collection_dtype_drift_raises() -> None:
    """验证字段类型漂移时抛错，消息点名字段与现存/定义类型。

    Returns:
        None；断言失败说明类型漂移会被静默放行。
    """
    # drifted_fields：把 enabled 由 BOOL 漂移为 INT64（其余一致）。
    drifted_fields = _describe_fields_with(
        {"enabled": {"name": "enabled", "type": DataType.INT64, "params": {}}}
    )
    store, _ = _patch_env(
        exists=True, index_details=_consistent_index_details(), describe_fields=drifted_fields
    )
    with pytest.raises(OntologySchemaMismatchError) as exc_info:
        store.ensure_collection(STORE_PROJECT_ID)
    message = str(exc_info.value)
    assert "enabled" in message
    assert "INT64" in message
    assert "BOOL" in message
    assert "请删除集合重建" in message


def test_ensure_collection_dense_dim_drift_raises() -> None:
    """验证 dense_vector 的 dim 漂移时抛错，消息含现存与定义维度。

    Returns:
        None；断言失败说明维度漂移会把错误维度带进检索链路。
    """
    # drifted_fields：dim 取漂移值 512（定义要求的 1024 维）。
    drifted_fields = _describe_fields_with(
        {
            "dense_vector": {
                "name": "dense_vector",
                "type": DataType.FLOAT_VECTOR,
                "params": {"dim": 512},
            }
        }
    )
    store, _ = _patch_env(
        exists=True, index_details=_consistent_index_details(), describe_fields=drifted_fields
    )
    with pytest.raises(OntologySchemaMismatchError) as exc_info:
        store.ensure_collection(STORE_PROJECT_ID)
    message = str(exc_info.value)
    assert "dense_vector" in message
    assert "512" in message
    assert "1024" in message


def test_ensure_collection_wider_max_length_passes() -> None:
    """验证仅放宽 VARCHAR max_length（兼容变更）不抛错、不重建索引。

    Returns:
        None；断言失败说明长度放宽会被误判为不一致而拒绝服务。
    """
    # wider_fields：ref_code 长度上限由 256 放宽到 512，其余与定义一致。
    wider_fields = _describe_fields_with(
        {
            "ref_code": {
                "name": "ref_code",
                "type": DataType.VARCHAR,
                "params": {"max_length": 512},
            }
        }
    )
    store, fake_client = _patch_env(
        exists=True, index_details=_consistent_index_details(), describe_fields=wider_fields
    )
    store.ensure_collection(STORE_PROJECT_ID)
    assert fake_client.created_collections == []
    assert fake_client.created_indexes == []
    assert fake_client.loaded == [STORE_COLLECTION]


# ===========四、ensure_collection：索引一致性校验与补建==========
def test_ensure_collection_existing_consistent_skips_rebuild() -> None:
    """验证集合已存在且字段与全部索引一致时不重复建索引、不重复建集合。

    Returns:
        None；断言失败说明一致性路径会做多余写操作。
    """
    store, fake_client = _patch_env(exists=True, index_details=_consistent_index_details())
    store.ensure_collection(STORE_PROJECT_ID)
    assert fake_client.created_collections == []
    assert fake_client.created_indexes == []
    # load 幂等：一致性路径仍然完成加载。
    assert fake_client.loaded == [STORE_COLLECTION]


def test_ensure_collection_dense_index_type_mismatch_raises() -> None:
    """验证稠密索引类型与固定配置不一致时抛错，消息含现存值与配置值。

    Returns:
        None；断言失败说明索引漂移不会阻断服务（如旧 FLAT 索引未重建）。
    """
    # stale_details：稠密索引类型为 FLAT（旧集合遗留）的索引详情。
    stale_details = {
        "dense_vector": {
            "field_name": "dense_vector",
            "index_name": "dense_vector",
            "index_type": "FLAT",
            "metric_type": STORE_PARAMS["metric_type"],
        },
        "sparse_vector": dict(SPARSE_INDEX, field_name="sparse_vector", index_name="sparse_vector"),
    }
    store, _ = _patch_env(exists=True, index_details=stale_details)
    with pytest.raises(OntologyIndexMismatchError) as exc_info:
        store.ensure_collection(STORE_PROJECT_ID)
    message = str(exc_info.value)
    assert "FLAT" in message
    assert DENSE_INDEX_TYPE in message
    assert "请删除集合重建" in message


def test_ensure_collection_dense_metric_mismatch_raises() -> None:
    """验证稠密索引度量与配置不一致时抛错。

    Returns:
        None；断言失败说明度量漂移不会阻断服务。
    """
    # stale_details：稠密索引度量 COSINE、与配置 IP 不一致。
    stale_details = {
        "dense_vector": {
            "field_name": "dense_vector",
            "index_name": "dense_vector",
            "index_type": DENSE_INDEX_TYPE,
            "metric_type": "COSINE",
        },
        "sparse_vector": dict(SPARSE_INDEX, field_name="sparse_vector", index_name="sparse_vector"),
    }
    store, _ = _patch_env(exists=True, index_details=stale_details)
    with pytest.raises(OntologyIndexMismatchError, match="COSINE"):
        store.ensure_collection(STORE_PROJECT_ID)


def test_ensure_collection_missing_dense_index_raises() -> None:
    """验证集合有索引但缺稠密索引时抛 OntologyIndexMismatchError。

    Returns:
        None；断言失败说明稠密索引缺失会被静默放行。
    """
    # sparse_only：仅稀疏索引的索引详情（缺稠密与标量）。
    sparse_only = {
        "sparse_vector": dict(SPARSE_INDEX, field_name="sparse_vector", index_name="sparse_vector")
    }
    store, _ = _patch_env(exists=True, index_details=sparse_only)
    with pytest.raises(OntologyIndexMismatchError, match="dense_vector"):
        store.ensure_collection(STORE_PROJECT_ID)


def test_ensure_collection_missing_sparse_index_raises() -> None:
    """验证稀疏向量索引缺失时抛 OntologyIndexMismatchError。

    Returns:
        None；断言失败说明稀疏索引缺失会被静默放行。
    """
    # dense_only：仅稠密索引的索引详情（缺稀疏与标量）。
    dense_only = {
        "dense_vector": dict(DENSE_INDEX, field_name="dense_vector", index_name="dense_vector")
    }
    store, _ = _patch_env(exists=True, index_details=dense_only)
    with pytest.raises(OntologyIndexMismatchError, match="sparse_vector"):
        store.ensure_collection(STORE_PROJECT_ID)


def test_ensure_collection_rebuilds_only_missing_scalar_indexes() -> None:
    """验证向量索引齐全但标量索引缺失（半建状态）时只补建标量索引。

    Returns:
        None；断言失败说明半建状态无法自愈或会重建向量索引。
    """
    # vector_only：仅稠密 + 稀疏 + BM25 三个向量索引（缺标量）。
    vector_only = {
        "dense_vector": dict(DENSE_INDEX, field_name="dense_vector", index_name="dense_vector"),
        "sparse_vector": dict(SPARSE_INDEX, field_name="sparse_vector", index_name="sparse_vector"),
        BM25_SPARSE_FIELD: dict(
            BM25_INDEX, field_name=BM25_SPARSE_FIELD, index_name=BM25_SPARSE_FIELD
        ),
    }
    store, fake_client = _patch_env(exists=True, index_details=vector_only)
    store.ensure_collection(STORE_PROJECT_ID)
    # 只补建两个标量倒排索引，不触碰向量索引、不重复建集合。
    assert [entry["field_name"] for entry in fake_client.created_indexes] == [
        "model_id",
        "element_type",
    ]
    assert all(entry["index_type"] == SCALAR_INDEX_TYPE for entry in fake_client.created_indexes)


def test_ensure_collection_without_indexes_rebuilds_all() -> None:
    """验证集合存在但无任何索引时补建全部索引并加载。

    Returns:
        None；断言失败说明无索引集合无法恢复可用。
    """
    store, fake_client = _patch_env(exists=True, index_details=None)
    store.ensure_collection(STORE_PROJECT_ID)
    assert {entry["field_name"] for entry in fake_client.created_indexes} == (
        EXPECTED_INDEXED_FIELDS
    )
    assert fake_client.loaded == [STORE_COLLECTION]


def test_ensure_collection_scalar_index_consistency_not_fail_fast() -> None:
    """验证标量索引参数与 SCALAR_INDEX_TYPE 的固定契约（INVERTED）。

    Returns:
        None；断言失败说明标量索引类型与 schema 常量脱节。
    """
    store, fake_client = _patch_env(exists=True, index_details=None)
    store.ensure_collection(STORE_PROJECT_ID)
    # details：补建后各字段的索引详情（list/describe 视角一致）。
    details = fake_client.index_details
    assert details["model_id"]["index_type"] == SCALAR_INDEX_TYPE
    assert details["element_type"]["index_type"] == SCALAR_INDEX_TYPE
