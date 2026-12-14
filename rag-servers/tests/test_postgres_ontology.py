"""验证本体元数据账本的读写封装与建表 Schema。

主要 Input：伪造的账本客户端、连接、游标与本体模型/元素夹具数据。
主要 Output：账本 SQL 执行顺序、参数序列化与查询结果转换的断言记录。
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime

import pytest
from psycopg2.extras import RealDictCursor

import storage.postgres_ontology as ontology_mod
from storage import postgres_schema


# ===========一、测试常量==========
# MODEL_ID：测试用本体项目 ID（非真实业务值）。
MODEL_ID = "model-001"
# MODEL_NAME：测试用项目名称。
MODEL_NAME = "供应链本体"
# PLATFORM_URL：测试用平台接口根地址标识（非真实 URL）。
PLATFORM_URL = "platform-url-sample"
# MODEL_REVISION：测试用工作区修订号。
MODEL_REVISION = 42
# ELEMENT_COUNT：测试用元素数量（与夹具元素列表长度一致）。
ELEMENT_COUNT = 2
# MODEL_HASH：测试用快照内容哈希。
MODEL_HASH = "hash-model-001"
# MODEL_SNAPSHOT：测试用工作区模型原始响应（模拟接口 data 部分）。
MODEL_SNAPSHOT = {"entities": [{"refCode": "a"}]}
# ELEMENT_TYPE_ENTITY / ELEMENT_TYPE_PROPERTY：测试用元素类型（实体/属性）。
ELEMENT_TYPE_ENTITY = "entity"
ELEMENT_TYPE_PROPERTY = "property"
# REF_CODE_A / REF_CODE_B：测试用平台稳定引用标识。
REF_CODE_A = "ref-a"
REF_CODE_B = "ref-b"
# ELEMENT_ID_A / ELEMENT_ID_B：按 ``<项目ID>:<类型>:<引用码>`` 构造的元素 ID。
ELEMENT_ID_A = f"{MODEL_ID}:{ELEMENT_TYPE_ENTITY}:{REF_CODE_A}"
ELEMENT_ID_B = f"{MODEL_ID}:{ELEMENT_TYPE_PROPERTY}:{REF_CODE_B}"
# ELEMENT_NAME_A / ELEMENT_NAME_B：测试用元素名称。
ELEMENT_NAME_A = "物料实体"
ELEMENT_NAME_B = "物料编码属性"
# PAYLOAD_A / PAYLOAD_B：测试用结构化载荷。
PAYLOAD_A = {"fields": ["code", "name"]}
PAYLOAD_B = {"fieldType": "string"}
# ELEMENT_HASH_A / ELEMENT_HASH_B：测试用载荷哈希。
ELEMENT_HASH_A = "hash-element-a"
ELEMENT_HASH_B = "hash-element-b"
# ONTOLOGY_STATUS_INGESTED：规格规定的成功入库状态值。
ONTOLOGY_STATUS_INGESTED = "ingested"
# ERROR_MSG_LIMIT：规格规定的失败原因入库上限（字符数）。
ERROR_MSG_LIMIT = 1000
# ERROR_MSG_OVER_LONG：超出上限的错误文本（验证截断）。
ERROR_MSG_OVER_LONG = "错" * (ERROR_MSG_LIMIT + 5)
# FAIL_MESSAGE：注入游标的失败异常文本。
FAIL_MESSAGE = "游标执行失败"


# ===========二、测试替身==========
class FakeCursor:
    """模拟 PostgreSQL 游标并记录执行的 SQL。

    Input：预置查询行与可选的失败注入点。
    Return：提供 execute、fetchone、fetchall 与上下文管理能力。
    """

    def __init__(
        self, rows: list[dict] | None = None,
        fail_statement: str | None = None, fail_error: Exception | None = None,
    ) -> None:
        """初始化游标记录与失败注入点。

        Args:
            rows: fetchone/fetchall 返回的预置行。
            fail_statement: 命中时抛错的 SQL 文本。
            fail_error: 注入的异常实例。
        Returns:
            None。
        """
        self.rows = rows or []
        self.fail_statement = fail_statement
        self.fail_error = fail_error
        # executed：每次 execute 记录的 (SQL, 参数) 序列。
        self.executed: list[tuple[str, tuple]] = []
        # sequence：语句序号（execute_values 替身同样推进，用于验证执行顺序）。
        self.sequence = 0

    def __enter__(self) -> "FakeCursor":
        """进入游标上下文。"""
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """退出游标上下文。"""
        return None

    def execute(self, statement: str, params: tuple | None = None) -> None:
        """记录 SQL 执行；命中失败注入点时抛出预置异常。

        Args:
            statement: SQL 文本。
            params: SQL 参数。
        Raises:
            Exception: 语句命中失败注入点时抛出。
        """
        if self.fail_error is not None and statement == self.fail_statement:
            raise self.fail_error
        self.sequence += 1
        self.executed.append((statement, params if params is not None else ()))

    def fetchone(self) -> dict | None:
        """返回预置首行；无行时返回 None。"""
        return self.rows[0] if self.rows else None

    def fetchall(self) -> list[dict]:
        """返回全部预置行。"""
        return self.rows


class FakeConnection:
    """模拟连接池借出的 PostgreSQL 连接。

    Input：关联的伪造游标。
    Return：提供 cursor、commit、rollback 与调用计数。
    """

    def __init__(self, cursor: FakeCursor) -> None:
        """初始化连接状态。

        Args:
            cursor: 创建游标时返回的伪造游标。
        Returns:
            None。
        """
        self.cursor_instance = cursor
        # cursor_kwargs：最近一次 cursor() 收到的关键字参数。
        self.cursor_kwargs: dict = {}
        self.commit_count = 0
        self.rollback_count = 0

    def cursor(self, **kwargs) -> FakeCursor:
        """返回伪造游标并记录 cursor_factory 等参数。"""
        self.cursor_kwargs = kwargs
        return self.cursor_instance

    def commit(self) -> None:
        """记录事务提交。"""
        self.commit_count += 1

    def rollback(self) -> None:
        """记录事务回滚。"""
        self.rollback_count += 1


class FakeClient:
    """模拟 PostgresClient 的连接借出入口。

    Input：预置的伪造连接。
    Return：以上下文管理器形式借出连接并记录借出参数。
    """

    def __init__(self, connection: FakeConnection) -> None:
        """初始化借出记录。

        Args:
            connection: 每次借出返回的伪造连接。
        Returns:
            None。
        """
        self.connection_instance = connection
        # borrowed_autocommit：每次借出连接时传入的 autocommit 参数。
        self.borrowed_autocommit: list[bool] = []

    @contextmanager
    def connection(self, autocommit: bool = False) -> Iterator[FakeConnection]:
        """借出伪造连接。

        Args:
            autocommit: 是否为本次操作启用自动提交。
        Yields:
            预置的伪造连接。
        """
        self.borrowed_autocommit.append(autocommit)
        yield self.connection_instance


# ===========三、测试夹具==========
def build_ledger(cursor: FakeCursor) -> tuple[ontology_mod.OntologyLedger, FakeConnection, FakeClient]:
    """构造接入伪造连接的被测账本。

    Args:
        cursor: 连接创建游标时返回的伪造游标。
    Returns:
        被测账本实例、伪造连接与伪造客户端。
    """
    connection = FakeConnection(cursor)
    client = FakeClient(connection)
    return ontology_mod.OntologyLedger(client=client), connection, client


def build_model() -> dict:
    """构造满足账本写入契约的本体模型数据。"""
    return {
        "id": MODEL_ID,
        "name": MODEL_NAME,
        "platform_url": PLATFORM_URL,
        "revision": MODEL_REVISION,
        "element_count": ELEMENT_COUNT,
        "snapshot": MODEL_SNAPSHOT,
        "content_hash": MODEL_HASH,
    }


def build_elements() -> list[dict]:
    """构造满足账本写入契约的元素列表（覆盖启用/停用两种状态）。"""
    return [
        {
            "id": ELEMENT_ID_A,
            "model_id": MODEL_ID,
            "element_type": ELEMENT_TYPE_ENTITY,
            "ref_code": REF_CODE_A,
            "name": ELEMENT_NAME_A,
            "enabled": True,
            "parent_id": ELEMENT_ID_A,
            "payload": PAYLOAD_A,
            "content_hash": ELEMENT_HASH_A,
        },
        {
            "id": ELEMENT_ID_B,
            "model_id": MODEL_ID,
            "element_type": ELEMENT_TYPE_PROPERTY,
            "ref_code": REF_CODE_B,
            "name": ELEMENT_NAME_B,
            "enabled": False,
            "parent_id": ELEMENT_ID_A,
            "payload": PAYLOAD_B,
            "content_hash": ELEMENT_HASH_B,
        },
    ]


# ===========四、整库替换==========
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

    #   3. 元素行：行数一致、字段顺序正确、payload 已序列化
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
        json.dumps(PAYLOAD_A, ensure_ascii=False),
        ELEMENT_HASH_A,
    )
    assert element_rows[1][0] == ELEMENT_ID_B
    assert element_rows[1][5] is False
    assert element_rows[1][6] == ELEMENT_ID_A  # 属性元素的父是所属实体元素
    assert element_rows[1][7] == json.dumps(PAYLOAD_B, ensure_ascii=False)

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


# ===========五、失败标记与元素查询==========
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


# ===========六、建表 Schema==========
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
