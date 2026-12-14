"""验证本体账本写入路径：SQL 结构契约、整库替换事务与失败标记（不连真实库）。

主要 Input：共享伪造替身（见 postgres_ontology_fakes）与建表/写入 SQL 文本。
主要 Output：INSERT 列顺序契约、元素参数行序列化、事务回滚与失败截断的断言记录。
"""

import json
import re
from datetime import datetime

import pytest

import storage.postgres_ontology as ontology_mod
from postgres_ontology_fakes import (
    CONTENT_A,
    CONTENT_B,
    ELEMENT_COUNT,
    ELEMENT_HASH_A,
    ELEMENT_HASH_B,
    ELEMENT_ID_A,
    ELEMENT_ID_B,
    ELEMENT_NAME_A,
    ELEMENT_TYPE_ENTITY,
    ELEMENT_TYPE_PROPERTY,
    ERROR_MSG_LIMIT,
    ERROR_MSG_OVER_LONG,
    FAIL_MESSAGE,
    MODEL_HASH,
    MODEL_ID,
    MODEL_NAME,
    MODEL_REVISION,
    MODEL_SNAPSHOT,
    ONTOLOGY_STATUS_INGESTED,
    PAYLOAD_A,
    PAYLOAD_B,
    PLATFORM_URL,
    REF_CODE_A,
    SEARCH_TEXT_A,
    SEARCH_TEXT_B,
    FakeCursor,
    build_elements,
    build_ledger,
    build_model,
)
from storage import postgres_schema


# ===========一、SQL 结构契约==========
def _extract_table_columns(create_sql: str, table_name: str) -> list[tuple[str, str]]:
    """从建表 SQL 文本中解析指定表的列定义清单。

    Args:
        create_sql: 幂等建表 SQL 文本。
        table_name: 目标表名。
    Returns:
        ``(列名, 去掉行内注释与行尾逗号后的列定义)`` 列表，顺序与语句一致。
    """
    #   1. 截取目标表的 CREATE TABLE 语句体（语句体以缩进四格的 ``);`` 收尾）
    statement_match = re.search(
        rf"CREATE TABLE IF NOT EXISTS {table_name}\s*\((.*?)\n    \);",
        create_sql,
        re.S,
    )
    assert statement_match is not None, f"建表 SQL 中未找到表 {table_name}"
    columns: list[tuple[str, str]] = []
    for raw_line in statement_match.group(1).splitlines():
        #   2. 剥离行内注释；整行注释或续行剥空后跳过
        line = raw_line.split("--")[0].strip()
        if not line:
            continue
        #   3. 列名取行首标识符，列定义去掉行尾逗号
        column_name, _, definition = line.partition(" ")
        columns.append((column_name, definition.strip().rstrip(",").strip()))
    return columns


def test_create_ontology_tables_sql_covers_tables_and_indexes() -> None:
    """验证建表 SQL 覆盖两张表与两个索引并以分号收尾。

    Returns:
        None；缺少表/索引定义或未以分号结尾即失败。
    """
    sql = postgres_schema.CREATE_ONTOLOGY_TABLES_SQL

    assert "ontology_model" in sql
    assert "ontology_element" in sql
    assert "idx_ontology_element_model_type" in sql
    assert "idx_ontology_element_model_ref" in sql
    assert sql.strip().endswith(";")


def test_ontology_element_text_columns_declared() -> None:
    """验证 search_text/content 两列存在、类型 TEXT NOT NULL 且位置正确。

    Returns:
        None；缺列、类型不符或位置不在 parent_id 与 payload 之间即失败。
    """
    columns = _extract_table_columns(
        postgres_schema.CREATE_ONTOLOGY_TABLES_SQL, "ontology_element"
    )
    column_map = dict(columns)
    column_names = [name for name, _ in columns]

    #   1. 两列均存在且约束为 TEXT NOT NULL
    assert column_map.get("search_text") == "TEXT NOT NULL"
    assert column_map.get("content") == "TEXT NOT NULL"
    #   2. 列位置：parent_id 之后、payload 之前
    assert column_names.index("parent_id") < column_names.index("search_text")
    assert column_names.index("search_text") < column_names.index("content")
    assert column_names.index("content") < column_names.index("payload")


def test_insert_columns_match_create_columns() -> None:
    """验证 INSERT 列清单与建表列顺序逐列一致（解析语句文本比对）。

    Returns:
        None；列清单缺失两列或顺序与建表语句不符即失败。
    """
    create_names = [
        name
        for name, _ in _extract_table_columns(
            postgres_schema.CREATE_ONTOLOGY_TABLES_SQL, "ontology_element"
        )
    ]
    # writable_names：建表列去掉 created_at（该列由数据库默认值填充，不随 INSERT 写入）。
    writable_names = [name for name in create_names if name != "created_at"]
    # insert_match：INSERT 语句中括号内的列清单文本
    insert_match = re.search(
        r"INSERT INTO ontology_element\s*\((.*?)\)\s*VALUES",
        postgres_schema.INSERT_ONTOLOGY_ELEMENTS_SQL,
        re.S,
    )
    assert insert_match is not None, "INSERT 语句缺少列清单"
    insert_names = [part.strip() for part in insert_match.group(1).split(",")]

    #   1. 列顺序与建表语句逐列一致（仅差默认值列 created_at）
    assert insert_names == writable_names
    #   2. 两列均在列清单中
    assert "search_text" in insert_names
    assert "content" in insert_names


# ===========二、整库替换==========
def test_replace_model_runs_upsert_delete_insert_in_order(monkeypatch) -> None:
    """验证单事务内依次执行模型 upsert、旧元素删除与元素批量插入。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；语句顺序、参数序列化或事务行为不符即失败。
    """
    # batch_calls：记录 execute_values 的 (语句序号, SQL, 参数行)。
    batch_calls: list[tuple[int, str, list[tuple]]] = []

    def fake_execute_values(cursor, statement, values, **kwargs) -> None:
        """记录 execute_values 调用并推进语句序号。"""
        cursor.sequence += 1
        batch_calls.append((cursor.sequence, statement, list(values)))

    monkeypatch.setattr(
        ontology_mod, "execute_values", fake_execute_values, raising=True
    )
    cursor = FakeCursor()
    ledger, connection, client = build_ledger(cursor)

    ledger.replace_model(build_model(), build_elements())

    #   1. 语句顺序：模型 upsert → 删除旧元素 → 批量插入（批量在最后）
    assert len(cursor.executed) == 2
    assert len(batch_calls) == 1
    assert cursor.executed[0][0] is postgres_schema.UPSERT_ONTOLOGY_MODEL_SQL
    assert cursor.executed[1][0] is postgres_schema.DELETE_ONTOLOGY_ELEMENTS_SQL
    assert batch_calls[0][1] is postgres_schema.INSERT_ONTOLOGY_ELEMENTS_SQL
    assert batch_calls[0][0] == cursor.sequence == 3

    #   2. 模型参数：状态固定 ingested、快照已序列化、同步时间为 datetime
    upsert_params = cursor.executed[0][1]
    assert upsert_params[0] == MODEL_ID
    assert upsert_params[1] == MODEL_NAME
    assert upsert_params[2] == PLATFORM_URL
    assert upsert_params[3] == MODEL_REVISION
    assert upsert_params[4] == ONTOLOGY_STATUS_INGESTED
    assert upsert_params[5] == ELEMENT_COUNT
    assert upsert_params[6] == json.dumps(MODEL_SNAPSHOT, ensure_ascii=False)
    assert upsert_params[7] == MODEL_HASH
    assert upsert_params[8] is None
    assert isinstance(upsert_params[9], datetime)

    #   3. 元素行：行数一致、字段顺序与 INSERT 列顺序逐列对齐、payload 已序列化
    element_rows = batch_calls[0][2]
    assert len(element_rows) == ELEMENT_COUNT
    assert element_rows[0] == (
        ELEMENT_ID_A,
        MODEL_ID,
        ELEMENT_TYPE_ENTITY,
        REF_CODE_A,
        ELEMENT_NAME_A,
        True,
        ELEMENT_ID_A,
        SEARCH_TEXT_A,
        CONTENT_A,
        json.dumps(PAYLOAD_A, ensure_ascii=False),
        ELEMENT_HASH_A,
    )
    assert element_rows[1][0] == ELEMENT_ID_B
    assert element_rows[1][5] is False
    assert element_rows[1][6] == ELEMENT_ID_A  # 属性元素的父是所属实体元素
    assert element_rows[1][7] == SEARCH_TEXT_B
    assert element_rows[1][8] == CONTENT_B
    assert element_rows[1][9] == json.dumps(PAYLOAD_B, ensure_ascii=False)
    assert element_rows[1][10] == ELEMENT_HASH_B

    #   4. 事务行为：借出非自动提交连接，仅提交、未回滚
    assert client.borrowed_autocommit == [False]
    assert connection.commit_count == 1
    assert connection.rollback_count == 0


def test_replace_model_rolls_back_and_reraises_on_failure(monkeypatch) -> None:
    """验证删除旧元素抛错时回滚、不提交且异常原样上抛。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；未回滚、已提交或异常被吞即失败。
    """
    # batch_calls：execute_values 调用记录（本用例必须保持为空）。
    batch_calls: list = []
    monkeypatch.setattr(
        ontology_mod, "execute_values",
        lambda *args, **kwargs: batch_calls.append(args), raising=True,
    )
    cursor = FakeCursor(
        fail_statement=postgres_schema.DELETE_ONTOLOGY_ELEMENTS_SQL,
        fail_error=RuntimeError(FAIL_MESSAGE),
    )
    ledger, connection, _ = build_ledger(cursor)

    with pytest.raises(RuntimeError, match=FAIL_MESSAGE):
        ledger.replace_model(build_model(), build_elements())

    assert connection.rollback_count == 1
    assert connection.commit_count == 0
    assert batch_calls == []  # 批量插入未被执行
    assert len(cursor.executed) == 1  # 仅模型 upsert 成功记录


def test_replace_model_with_empty_elements_skips_batch(monkeypatch) -> None:
    """验证空元素列表时不调用 execute_values 且事务仍提交。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；空列表触发批量插入或未提交即失败。
    """
    batch_calls: list = []
    monkeypatch.setattr(
        ontology_mod, "execute_values",
        lambda *args, **kwargs: batch_calls.append(args), raising=True,
    )
    cursor = FakeCursor()
    ledger, connection, _ = build_ledger(cursor)

    ledger.replace_model(build_model(), [])

    assert batch_calls == []
    assert len(cursor.executed) == 2  # 仅模型 upsert 与删除旧元素两条
    assert connection.commit_count == 1
    assert connection.rollback_count == 0


@pytest.mark.parametrize("missing_key", ["search_text", "content"])
def test_replace_model_raises_key_error_when_text_key_missing(monkeypatch, missing_key):
    """验证元素缺 search_text/content 键时抛 KeyError（不兜底空串）。

    Args:
        monkeypatch: pytest 属性替换工具。
        missing_key: 移除的必需键名。
    Returns:
        None；缺键未抛异常或批量插入仍被执行即失败。
    """
    # batch_calls：execute_values 调用记录（缺键时必须保持为空）。
    batch_calls: list = []
    monkeypatch.setattr(
        ontology_mod, "execute_values",
        lambda *args, **kwargs: batch_calls.append(args), raising=True,
    )
    # incomplete_element：删除指定必需键后的残缺元素字典。
    incomplete_element = build_elements()[0]
    incomplete_element.pop(missing_key)
    cursor = FakeCursor()
    ledger, connection, _ = build_ledger(cursor)

    with pytest.raises(KeyError, match=missing_key):
        ledger.replace_model(build_model(), [incomplete_element])

    assert batch_calls == []  # 组装失败时批量插入不得执行
    assert connection.commit_count == 0
    assert connection.rollback_count == 0


# ===========三、失败标记==========
def test_mark_failed_writes_truncated_error_and_commits() -> None:
    """验证失败标记写入截断后的错误信息并提交事务。

    Returns:
        None；错误信息未截断到上限或未提交即失败。
    """
    cursor = FakeCursor()
    ledger, connection, _ = build_ledger(cursor)

    ledger.mark_failed(MODEL_ID, PLATFORM_URL, ERROR_MSG_OVER_LONG)

    assert len(cursor.executed) == 1
    statement, params = cursor.executed[0]
    assert statement is postgres_schema.MARK_ONTOLOGY_MODEL_FAILED_SQL
    assert params[0] == MODEL_ID
    assert params[1] == PLATFORM_URL
    assert params[2] == ERROR_MSG_OVER_LONG[:ERROR_MSG_LIMIT]
    assert len(params[2]) == ERROR_MSG_LIMIT
    assert connection.commit_count == 1
    assert connection.rollback_count == 0
