"""验证本体元数据集合的字段定义、集合命名与常量（纯结构断言，不连 Milvus）。

主要 Input：``ontology.schema`` 的字段描述构造函数、集合命名函数与模块常量。
主要 Output：字段名顺序、类型、长度、主键、输出字段白名单与按项目独立
集合名派生规则的验证结果。
"""

import pytest
from pymilvus import DataType, MilvusClient

from core.vector_schema import DENSE_DIM
from ontology.schema import (
    CONTENT_MAX_LENGTH,
    DEFINITION_FIELDS,
    ELEMENT_TYPE_MAX_LENGTH,
    ELEMENT_TYPES,
    HASH_MAX_LENGTH,
    ID_MAX_LENGTH,
    MODEL_ID_MAX_LENGTH,
    NAME_MAX_LENGTH,
    ONTOLOGY_OUTPUT_FIELDS,
    REF_CODE_MAX_LENGTH,
    SEARCH_TEXT_MAX_LENGTH,
    build_ontology_fields,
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
    ("content", DataType.VARCHAR),
    ("payload", DataType.JSON),
    ("content_hash", DataType.VARCHAR),
    ("timestamp", DataType.INT64),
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
    "content": CONTENT_MAX_LENGTH,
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
    """验证字段描述可直接经 MilvusClient.create_schema 构造成功。

    Returns:
        None；构造失败说明描述形式与 MilvusClient 接口不兼容。
    """
    fields = build_ontology_fields()
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    for field_name, dtype, field_kwargs in fields:
        schema.add_field(field_name=field_name, datatype=dtype, **field_kwargs)
    assert [field.name for field in schema.fields] == [name for name, _, _ in fields]
    primary_fields = [field for field in schema.fields if field.is_primary]
    assert [field.name for field in primary_fields] == ["id"]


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


def test_definition_fields_cover_all_business_columns() -> None:
    """验证定义字段元组恰好等于字段表中除结构字段外的全部业务字段。

    Returns:
        None；断言失败说明校验基准与建表字段不一致。
    """
    names = [name for name, _, _ in build_ontology_fields()]
    business_names = [
        name
        for name in names
        if name not in ("id", "dense_vector", "sparse_vector", "timestamp")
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
