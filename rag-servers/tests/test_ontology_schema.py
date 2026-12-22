"""验证本体元数据集合的字段定义、集合命名与常量（纯结构断言，不连 Milvus）。

主要 Input：``vector_store.schemas`` 的字段描述构造函数、集合命名函数与模块常量。
主要 Output：字段名顺序、类型、长度、主键、输出字段白名单与按项目独立
集合名派生规则的验证结果。
"""

import pytest
from pymilvus import DataType, MilvusClient

from vector_store.collection import BM25_METRIC_TYPE, DENSE_DIM
from vector_store.schemas import (
    BM25_ANALYZER,
    BM25_INDEX_TYPE,
    BM25_SPARSE_FIELD,
    BM25_TEXT_FIELD,
    DEFINITION_FIELDS,
    ELEMENT_TYPE_MAX_LENGTH,
    ELEMENT_TYPES,
    HASH_MAX_LENGTH,
    ID_MAX_LENGTH,
    MODEL_ID_MAX_LENGTH,
    NAME_MAX_LENGTH,
    ONTOLOGY_BM25_INDEXES,
    ONTOLOGY_OUTPUT_FIELDS,
    REF_CODE_MAX_LENGTH,
    SEARCH_TEXT_MAX_LENGTH,
    build_ontology_fields,
    build_ontology_functions,
    project_collection_name,
)


# ===========一、期望字段表==========
# EXPECTED_FIELDS：与规格表格逐一对应的（字段名, DataType）期望列表，
# 顺序即建表顺序；VARCHAR 长度与主键、维度由后续用例单独核对。
EXPECTED_FIELDS = [
    ("id", DataType.VARCHAR),
    ("dense_vector", DataType.FLOAT_VECTOR),
    ("sparse_vector", DataType.SPARSE_FLOAT_VECTOR),
    ("element_type", DataType.VARCHAR),
    ("ref_code", DataType.VARCHAR),
    ("name", DataType.VARCHAR),
    ("enabled", DataType.BOOL),
    ("model_id", DataType.VARCHAR),
    ("parent_id", DataType.VARCHAR),
    ("search_text", DataType.VARCHAR),
    ("payload", DataType.JSON),
    ("content_hash", DataType.VARCHAR),
    ("timestamp", DataType.INT64),
    ("bm25_sparse", DataType.SPARSE_FLOAT_VECTOR),
]
# EXPECTED_VARCHAR_LENGTHS：VARCHAR 字段名 → 长度上限常量的期望映射。
EXPECTED_VARCHAR_LENGTHS = {
    "id": ID_MAX_LENGTH,
    "element_type": ELEMENT_TYPE_MAX_LENGTH,
    "ref_code": REF_CODE_MAX_LENGTH,
    "name": NAME_MAX_LENGTH,
    "model_id": MODEL_ID_MAX_LENGTH,
    "parent_id": ID_MAX_LENGTH,
    "search_text": SEARCH_TEXT_MAX_LENGTH,
    "content_hash": HASH_MAX_LENGTH,
}


# ===========二、字段描述断言==========
def _fields_by_name() -> dict:
    """把字段描述列表转成字段名 → (dtype, kwargs) 的映射。

    Returns:
        字段名到（类型, add_field 附加参数）的映射。
    """
    return {name: (dtype, kwargs) for name, dtype, kwargs in build_ontology_fields()}


def test_field_names_and_order_match_spec() -> None:
    """验证字段名与顺序与规格表格完全一致（14 个字段）。

    Returns:
        None；断言失败时由 pytest 报告不一致的字段或顺序。
    """
    fields = build_ontology_fields()
    assert [(name, dtype) for name, dtype, _ in fields] == EXPECTED_FIELDS


def test_id_is_primary_key() -> None:
    """验证 ``id`` 字段是主键。

    Returns:
        None；断言失败说明主键定义丢失。
    """
    first_name, _, first_kwargs = build_ontology_fields()[0]
    assert first_name == "id"
    assert first_kwargs.get("is_primary") is True


def test_dense_vector_dim_matches_bge_m3() -> None:
    """验证稠密向量维度等于 ``DENSE_DIM``（单一事实源，不重复定义）。

    Returns:
        None；断言失败说明维度与共享常量脱钩。
    """
    _, dense_kwargs = _fields_by_name()["dense_vector"]
    assert dense_kwargs["dim"] == DENSE_DIM


def test_varchar_max_lengths_match_constants() -> None:
    """验证各 VARCHAR 字段的 ``max_length`` 等于对应模块常量。

    Returns:
        None；断言失败时由 pytest 报告长度与常量不符的字段。
    """
    fields_by_name = _fields_by_name()
    for name, expected_length in EXPECTED_VARCHAR_LENGTHS.items():
        assert fields_by_name[name][1]["max_length"] == expected_length, name


def test_payload_is_json_type() -> None:
    """验证 ``payload`` 字段的类型是 ``DataType.JSON``。

    Returns:
        None；断言失败说明载荷类型被误定义为其他类型。
    """
    payload_dtype, _ = _fields_by_name()["payload"]
    assert payload_dtype == DataType.JSON


def test_fields_feed_milvus_schema() -> None:
    """验证字段描述与 BM25 函数可直接经 MilvusClient.create_schema 构造成功。

    Returns:
        None；构造失败说明描述形式与 MilvusClient 接口不兼容。
    """
    fields = build_ontology_fields()
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    for field_name, dtype, field_kwargs in fields:
        schema.add_field(field_name=field_name, datatype=dtype, **field_kwargs)
    for function in build_ontology_functions():
        schema.add_function(function)
    assert [field.name for field in schema.fields] == [name for name, _, _ in fields]
    primary_fields = [field for field in schema.fields if field.is_primary]
    assert [field.name for field in primary_fields] == ["id"]
    assert [function.name for function in schema.functions] == [
        function.name for function in build_ontology_functions()
    ]


# ===========三、BM25 函数与索引定义==========
def test_search_text_enables_analyzer_for_bm25() -> None:
    """验证 search_text 开启分词器（作为 BM25 函数输入）。

    Returns:
        None；断言失败说明 BM25 输入字段没有分词器。
    """
    _, search_kwargs = _fields_by_name()[BM25_TEXT_FIELD]
    assert search_kwargs["enable_analyzer"] is True
    assert search_kwargs["analyzer_params"] == {"type": BM25_ANALYZER}


def test_bm25_function_and_index_definition() -> None:
    """验证 BM25 函数输入/输出字段与索引三元组（字段名、类型、度量）。

    Returns:
        None；断言失败说明函数或索引定义与检索第三路脱节。
    """
    functions = build_ontology_functions()
    assert len(functions) == 1
    function = functions[0]
    assert function.input_field_names == [BM25_TEXT_FIELD]
    assert function.output_field_names == [BM25_SPARSE_FIELD]
    assert ONTOLOGY_BM25_INDEXES == (
        (BM25_SPARSE_FIELD, BM25_INDEX_TYPE, BM25_METRIC_TYPE),
    )


def test_fields_without_bm25_match_legacy_spec() -> None:
    """bm25=False 时返回 13 字段旧规格：search_text 不开分词器、无 bm25_sparse。

    Returns:
        None；断言失败说明未迁移的旧集合会被新规格拒绝服务。
    """
    fields = build_ontology_fields(bm25=False)
    assert [(name, dtype) for name, dtype, _ in fields] == EXPECTED_FIELDS[:-1]
    search_kwargs = {name: kwargs for name, _, kwargs in fields}[BM25_TEXT_FIELD]
    assert "enable_analyzer" not in search_kwargs
    assert "analyzer_params" not in search_kwargs


# ===========四、按项目集合命名==========
def test_project_collection_name_normalizes_uuid() -> None:
    """验证 UUID 项目 ID 的 ``-`` 被替换为 ``_`` 后与前缀拼接。

    Returns:
        None；命名规则与规格示例不符即失败。
    """
    # project_id：带连字符的 UUID 形态项目 ID（假值）。
    project_id = "01a19ac6-4c5f-7000-8c2d-4cfe7158ca8f"
    assert project_collection_name("elements", project_id) == (
        "elements_01a19ac6_4c5f_7000_8c2d_4cfe7158ca8f"
    )


def test_project_collection_name_keeps_legal_characters() -> None:
    """验证已合规字符（字母/数字/下划线）原样保留。

    Returns:
        None；合法字符被误替换即失败。
    """
    assert project_collection_name("prefix", "abc_XYZ_012") == "prefix_abc_XYZ_012"


@pytest.mark.parametrize(
    "project_id",
    ['proj"quote', "proj\\\\slash", "proj space", "项目", ""],
    ids=["quote", "backslash", "space", "chinese", "empty"],
)
def test_project_collection_name_replaces_or_rejects_illegal(project_id) -> None:
    """验证非法字符被替换为下划线后仍满足集合名约束（空 ID 同样可派生）。

    Args:
        project_id: 含非法字符（或空）的项目 ID。
    Returns:
        None；派生结果含集合名约束外字符即失败。
    """
    import re

    name = project_collection_name("elements", project_id)
    assert name.startswith("elements_")
    assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)


def test_project_collection_name_rejects_illegal_prefix() -> None:
    """验证前缀不合规（数字开头）导致派生结果非法时抛 ValueError。

    Returns:
        None；非法派生结果未被拦截即失败。
    """
    with pytest.raises(ValueError, match="非法"):
        project_collection_name("1elements", "00000000-0000-0000-0000-000000000000")


def test_project_collection_name_rejects_empty_prefix() -> None:
    """验证空前缀派生出 ``_<规范化项目ID>``（下划线开头）同样被拒绝。

    Returns:
        None；空前缀被静默接受即失败。
    """
    with pytest.raises(ValueError, match="非法"):
        project_collection_name("", "00000000-0000-0000-0000-000000000000")


# ===========五、常量契约断言==========
def test_output_fields_are_defined_and_exclude_vectors() -> None:
    """验证输出字段白名单每个名字都在字段列表里，且不含编码用文本与向量。

    Returns:
        None；断言失败说明命中返回字段与集合结构脱节。
    """
    names = {name for name, _, _ in build_ontology_fields()}
    for output_field in ONTOLOGY_OUTPUT_FIELDS:
        assert output_field in names, output_field
    assert "search_text" not in ONTOLOGY_OUTPUT_FIELDS
    assert "dense_vector" not in ONTOLOGY_OUTPUT_FIELDS
    assert "sparse_vector" not in ONTOLOGY_OUTPUT_FIELDS
    assert BM25_SPARSE_FIELD not in ONTOLOGY_OUTPUT_FIELDS


def test_definition_fields_cover_all_business_columns() -> None:
    """验证定义字段元组恰好等于字段表中除结构字段外的全部业务字段。

    Returns:
        None；断言失败说明校验基准与建表字段不一致。
    """
    names = [name for name, _, _ in build_ontology_fields()]
    business_names = [
        name
        for name in names
        if name not in ("id", "dense_vector", "sparse_vector", BM25_SPARSE_FIELD, "timestamp")
    ]
    assert list(DEFINITION_FIELDS) == business_names


def test_element_types_seven_unique_values() -> None:
    """验证元素类型全集含 7 个类型且无重复。

    Returns:
        None；断言失败说明类型全集与规格不符。
    """
    assert len(ELEMENT_TYPES) == 7
    assert len(set(ELEMENT_TYPES)) == 7
    assert set(ELEMENT_TYPES) == {
        "entity",
        "property",
        "relation",
        "rule",
        "action",
        "algorithm",
        "function",
    }
