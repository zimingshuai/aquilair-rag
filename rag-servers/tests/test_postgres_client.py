"""验证 PostgreSQL 账本连接池与分块映射批量写入。

主要 Input：伪造的连接池、连接和分块映射数据。
主要 Output：连接借还次数与 execute_values 的批量调用记录。
"""

import storage.postgres_client as postgres_mod


# ===========一、测试替身==========
class FakeCursor:
    """模拟 PostgreSQL 游标并记录执行的 SQL。

    Input：预置查询结果。
    Return：提供 execute、fetchall 与上下文管理能力。
    """

    def __init__(self, rows: list[tuple[str, ...]] | None = None) -> None:
        """初始化游标调用记录。

        Args:
            rows: fetchall 返回的预置行数据。
        Returns:
            None。
        """
        self.rows = rows or []
        self.executed: list[tuple[str, tuple]] = []

    def __enter__(self) -> "FakeCursor":
        """进入游标上下文。

        Returns:
            当前伪造游标。
        """
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """退出游标上下文。

        Args:
            exc_type: 异常类型。
            exc_value: 异常实例。
            traceback: 异常调用栈。
        Returns:
            None。
        """
        return None

    def execute(self, statement: str, params: tuple) -> None:
        """记录单条 SQL 执行。

        Args:
            statement: SQL 文本。
            params: SQL 参数。
        Returns:
            None。
        """
        self.executed.append((statement, params))

    def fetchall(self) -> list[tuple[str, ...]]:
        """返回预置查询行。

        Returns:
            分块标识查询结果。
        """
        return self.rows


class FakeConnection:
    """模拟连接池借出的 PostgreSQL 连接。

    Input：关联的伪造游标。
    Return：提供 cursor、commit 和连接状态。
    """

    def __init__(self, cursor: FakeCursor) -> None:
        """初始化连接状态。

        Args:
            cursor: 此连接创建时返回的伪造游标。
        Returns:
            None。
        """
        self.cursor_instance = cursor
        self.autocommit = False
        self.closed = False
        self.commit_count = 0

    def cursor(self, **kwargs) -> FakeCursor:
        """返回伪造游标。

        Args:
            kwargs: 兼容 cursor_factory 等关键字参数。
        Returns:
            关联的伪造游标。
        """
        return self.cursor_instance

    def commit(self) -> None:
        """记录事务提交。

        Returns:
            None。
        """
        self.commit_count += 1


class FakeConnectionPool:
    """模拟线程安全连接池并记录连接借还。

    Input：连接池上下限和 DSN。
    Return：重复借出同一伪造连接，记录归还行为。
    """

    instances: list["FakeConnectionPool"] = []

    def __init__(self, minconn: int, maxconn: int, dsn: str) -> None:
        """初始化伪造连接池。

        Args:
            minconn: 最小连接数。
            maxconn: 最大连接数。
            dsn: PostgreSQL 连接字符串。
        Returns:
            None。
        """
        self.minconn = minconn
        self.maxconn = maxconn
        self.dsn = dsn
        self.connection = FakeConnection(FakeCursor(rows=[("chunk-a",)]))
        self.get_count = 0
        self.returned: list[tuple[FakeConnection, bool]] = []
        FakeConnectionPool.instances.append(self)

    def getconn(self) -> FakeConnection:
        """借出伪造连接。

        Returns:
            伪造 PostgreSQL 连接。
        """
        self.get_count += 1
        return self.connection

    def putconn(self, connection: FakeConnection, close: bool = False) -> None:
        """记录连接归还。

        Args:
            connection: 待归还连接。
            close: 是否因连接已断开而关闭。
        Returns:
            None。
        """
        self.returned.append((connection, close))


# ===========二、连接池==========
def test_client_reuses_pool_and_returns_connections(monkeypatch) -> None:
    """验证多个账本查询共用连接池并归还连接。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；重复建池或未归还连接即失败。
    """
    FakeConnectionPool.instances.clear()
    monkeypatch.setattr(
        postgres_mod,
        "ThreadedConnectionPool",
        FakeConnectionPool,
        raising=False,
    )
    monkeypatch.setattr(
        postgres_mod.psycopg2,
        "connect",
        lambda dsn: (_ for _ in ()).throw(AssertionError("不应直接新建连接")),
    )
    client = postgres_mod.PostgresClient(dsn="dbname=test")

    assert client.get_chunk_ids_by_doc("doc-1") == ["chunk-a"]
    assert client.get_chunk_ids_by_doc("doc-2") == ["chunk-a"]

    assert len(FakeConnectionPool.instances) == 1
    pool = FakeConnectionPool.instances[0]
    assert (pool.minconn, pool.maxconn, pool.dsn) == (1, 10, "dbname=test")
    assert pool.get_count == 2
    assert pool.returned == [(pool.connection, False), (pool.connection, False)]


# ===========三、批量分块映射==========
def test_insert_chunk_maps_uses_single_batch_statement(monkeypatch) -> None:
    """验证多条分块映射通过一次 execute_values 和一次提交写入。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；逐条执行或多次提交即失败。
    """
    FakeConnectionPool.instances.clear()
    batch_calls: list[tuple[FakeCursor, str, list[tuple]]] = []
    monkeypatch.setattr(
        postgres_mod,
        "ThreadedConnectionPool",
        FakeConnectionPool,
        raising=False,
    )
    monkeypatch.setattr(
        postgres_mod,
        "execute_values",
        lambda cursor, statement, values, page_size: batch_calls.append(
            (cursor, statement, list(values))
        ),
        raising=False,
    )
    client = postgres_mod.PostgresClient(dsn="dbname=test")
    mappings = [
        (f"chunk-{index}", "parent-1", "doc-1", "kb-a", None) for index in range(898)
    ]

    client.insert_chunk_maps(mappings)

    pool = FakeConnectionPool.instances[0]
    assert len(batch_calls) == 1
    assert batch_calls[0][2] == mappings
    assert pool.connection.commit_count == 1
    assert pool.returned == [(pool.connection, False)]
