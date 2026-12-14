"""本体账本测试的共享常量、替身与装配助手。

主要 Input：无（纯定义模块），由本体账本各测试文件导入使用。
主要 Output：测试常量、伪造游标/连接/客户端替身与模型/元素夹具装配函数。
"""

from collections.abc import Iterator
from contextlib import contextmanager

import storage.postgres_ontology as ontology_mod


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
# SEARCH_TEXT_A / SEARCH_TEXT_B：测试用送编码的检索文本。
SEARCH_TEXT_A = "物料实体检索文本"
SEARCH_TEXT_B = "物料编码属性检索文本"
# CONTENT_A / CONTENT_B：测试用返回与重排用的可读全文。
CONTENT_A = "物料实体可读全文"
CONTENT_B = "物料编码属性可读全文"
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


# ===========三、装配助手==========
def build_ledger(
    cursor: FakeCursor,
) -> tuple[ontology_mod.OntologyLedger, FakeConnection, FakeClient]:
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
            "search_text": SEARCH_TEXT_A,
            "content": CONTENT_A,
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
            "search_text": SEARCH_TEXT_B,
            "content": CONTENT_B,
            "payload": PAYLOAD_B,
            "content_hash": ELEMENT_HASH_B,
        },
    ]
