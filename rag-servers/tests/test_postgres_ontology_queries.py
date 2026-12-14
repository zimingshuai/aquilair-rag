"""验证本体账本查询路径：模型查询、元素列举/精确查询与类型计数（不连真实库）。

主要 Input：共享伪造替身（见 postgres_ontology_fakes）与预置查询结果行。
主要 Output：列举 SQL 拼接顺序、参数元组与查询结果转换形态的断言记录。
"""

import pytest
from psycopg2.extras import RealDictCursor

from postgres_ontology_fakes import (
    ELEMENT_ID_A,
    ELEMENT_ID_B,
    ELEMENT_TYPE_ENTITY,
    ELEMENT_TYPE_PROPERTY,
    MODEL_ID,
    MODEL_REVISION,
    REF_CODE_B,
    FakeCursor,
    build_ledger,
)
from storage import postgres_schema


# ===========一、元素列举==========
@pytest.mark.parametrize(
    ("element_type", "include_disabled", "filter_fragments", "expected_params"),
    [
        (None, True, [], (MODEL_ID,)),
        (
            ELEMENT_TYPE_ENTITY, True,
            [postgres_schema.ELEMENT_TYPE_FILTER_SQL],
            (MODEL_ID, ELEMENT_TYPE_ENTITY),
        ),
        (
            None, False,
            [postgres_schema.ENABLED_ONLY_FILTER_SQL],
            (MODEL_ID,),
        ),
        (
            ELEMENT_TYPE_ENTITY, False,
            [
                postgres_schema.ELEMENT_TYPE_FILTER_SQL,
                postgres_schema.ENABLED_ONLY_FILTER_SQL,
            ],
            (MODEL_ID, ELEMENT_TYPE_ENTITY),
        ),
    ],
    ids=["no-filter", "type-only", "enabled-only", "type-and-enabled"],
)
def test_list_elements_builds_sql_by_filters(
    element_type, include_disabled, filter_fragments, expected_params
) -> None:
    """验证四种过滤组合下列举 SQL 与参数的拼接顺序。

    Args:
        element_type: 传入的元素类型过滤参数。
        include_disabled: 传入的是否包含停用元素参数。
        filter_fragments: 预期追加的过滤片段序列。
        expected_params: 预期的 SQL 参数元组。
    Returns:
        None；拼接 SQL 或参数顺序不符即失败。
    """
    preset_row = {"id": ELEMENT_ID_A, "enabled": True}
    cursor = FakeCursor(rows=[preset_row])
    ledger, connection, _ = build_ledger(cursor)

    result = ledger.list_elements(MODEL_ID, element_type, include_disabled)

    assert len(cursor.executed) == 1
    statement, params = cursor.executed[0]
    # 最终 SQL = 基础列举语句按顺序拼接过滤片段
    expected_sql = postgres_schema.LIST_ONTOLOGY_ELEMENTS_SQL + "".join(filter_fragments)
    assert statement == expected_sql
    assert params == expected_params
    assert result == [preset_row]
    assert connection.cursor_kwargs == {"cursor_factory": RealDictCursor}


# ===========二、模型查询==========
def test_get_model_returns_row_or_none() -> None:
    """验证模型查询有行时返回字典、无行时返回 None。

    Returns:
        None；返回形态或查询 SQL 不符即失败。
    """
    preset_row = {"id": MODEL_ID, "revision": MODEL_REVISION}
    cursor = FakeCursor(rows=[preset_row])
    ledger, _, _ = build_ledger(cursor)

    assert ledger.get_model(MODEL_ID) == preset_row
    assert cursor.executed[0][0] is postgres_schema.GET_ONTOLOGY_MODEL_SQL
    assert cursor.executed[0][1] == (MODEL_ID,)

    empty_cursor = FakeCursor(rows=[])
    empty_ledger, _, _ = build_ledger(empty_cursor)

    assert empty_ledger.get_model(MODEL_ID) is None
    assert empty_cursor.executed[0][0] is postgres_schema.GET_ONTOLOGY_MODEL_SQL


# ===========三、元素精确查询==========
def test_get_element_returns_row_or_none() -> None:
    """验证按引用码查询元素有行时返回字典、无行时返回 None。

    Returns:
        None；返回形态或查询 SQL 与参数不符即失败。
    """
    preset_row = {"id": ELEMENT_ID_B, "ref_code": REF_CODE_B}
    cursor = FakeCursor(rows=[preset_row])
    ledger, _, _ = build_ledger(cursor)

    assert ledger.get_element(MODEL_ID, REF_CODE_B) == preset_row
    assert cursor.executed[0][0] is postgres_schema.GET_ONTOLOGY_ELEMENT_SQL
    assert cursor.executed[0][1] == (MODEL_ID, REF_CODE_B)

    empty_cursor = FakeCursor(rows=[])
    empty_ledger, _, _ = build_ledger(empty_cursor)

    assert empty_ledger.get_element(MODEL_ID, REF_CODE_B) is None
    assert empty_cursor.executed[0][0] is postgres_schema.GET_ONTOLOGY_ELEMENT_SQL


# ===========四、类型计数==========
def test_count_elements_by_type_converts_rows_to_mapping() -> None:
    """验证按类型计数查询把游标行转换成类型到数量的映射。

    Returns:
        None；映射转换或查询 SQL 不符即失败。
    """
    cursor = FakeCursor(
        rows=[
            {"element_type": ELEMENT_TYPE_ENTITY, "total": 3},
            {"element_type": ELEMENT_TYPE_PROPERTY, "total": 7},
        ]
    )
    ledger, _, _ = build_ledger(cursor)

    assert ledger.count_elements_by_type(MODEL_ID) == {
        ELEMENT_TYPE_ENTITY: 3,
        ELEMENT_TYPE_PROPERTY: 7,
    }
    count_sql = postgres_schema.COUNT_ONTOLOGY_ELEMENTS_BY_TYPE_SQL
    assert cursor.executed[0][0] is count_sql
    assert cursor.executed[0][1] == (MODEL_ID,)
