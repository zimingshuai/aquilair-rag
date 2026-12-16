"""验证通用 Milvus 账本基类：占位向量、惰性客户端、集合就绪与字段校验。

主要 Input：记录调用轨迹的替身客户端、最小账本子类与漂移字段描述
（不连接真实 Milvus）。
主要 Output：占位向量定义、钩子默认值、惰性创建与注入复用、建集合参数
（索引/一致性/描述）、字段校验正反例与行裁剪白名单的断言结果。
"""

import pytest
from pymilvus import DataType, FieldSchema

import vector_store.ledger as ledger_module
from vector_store.ledger import (
    PLACEHOLDER_COLLECTION_DESCRIPTION,
    PLACEHOLDER_INDEX_TYPE,
    PLACEHOLDER_METRIC_TYPE,
    PLACEHOLDER_VECTOR_DIM,
    PLACEHOLDER_VECTOR_FIELD,
    MilvusLedgerBase,
    build_placeholder_field,
)
from vector_store.collection import SCALAR_INDEX_TYPE


# ===========一、测试替身与子类==========
def _definition_describe_fields() -> list[dict]:
    """按最小账本子类定义生成一致的 ``describe_collection`` 字段描述。"""
    return [
        {"name": "id", "type": DataType.VARCHAR, "params": {"max_length": 16}},
        {"name": "tenant", "type": DataType.VARCHAR, "params": {"max_length": 16}},
        {
            "name": PLACEHOLDER_VECTOR_FIELD,
            "type": DataType.FLOAT_VECTOR,
            "params": {"dim": PLACEHOLDER_VECTOR_DIM},
        },
    ]


class _DemoLedger(MilvusLedgerBase):
    """最小账本子类：字段定义固定为 id + tenant + 占位向量，可选覆盖钩子。"""

    def __init__(
        self,
        client=None,
        timeout: int | None = None,
        scalar_fields: tuple[str, ...] | None = None,
        consistency: str | None = None,
    ) -> None:
        """保存钩子配置并调用基类初始化（不连接 Milvus）。"""
        self._scalar_fields = scalar_fields
        self._consistency = consistency
        super().__init__(
            collection_name="demo_ledger",
            database="demo_db",
            host="127.0.0.1",
            port=19530,
            client=client,
            timeout=timeout,
            logger=_ListLogger(),
        )

    def _fields_definition(self) -> list[FieldSchema]:
        """返回最小账本字段列表（含占位向量）。"""
        return [
            FieldSchema(
                name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=16
            ),
            FieldSchema(name="tenant", dtype=DataType.VARCHAR, max_length=16),
            build_placeholder_field(),
        ]

    def _ledger_scalar_index_fields(self) -> tuple[str, ...]:
        """返回覆盖的标量索引字段；未覆盖时沿用基类默认空元组。"""
        if self._scalar_fields is None:
            return super()._ledger_scalar_index_fields()
        return self._scalar_fields

    def _ledger_consistency_level(self) -> str | None:
        """返回覆盖的一致性级别；未覆盖时沿用基类默认 None。"""
        if self._consistency is None:
            return super()._ledger_consistency_level()
        return self._consistency


class _ListLogger:
    """记录日志文本的轻量日志器替身。"""

    def __init__(self) -> None:
        """初始化日志消息列表。"""
        self.lines: list[str] = []

    def info(self, message: str, *args) -> None:
        """按 % 格式化记录一条日志文本。"""
        self.lines.append(message % args if args else message)


class _FakeClient:
    """MilvusClient 替身：记录建集合/加载调用并提供字段描述。"""

    def __init__(self, exists: bool = False, describe_fields: list[dict] | None = None):
        """初始化存在性、字段描述与调用轨迹。"""
        self.exists = exists
        self.describe_fields = (
            describe_fields if describe_fields is not None else _definition_describe_fields()
        )
        self.create_calls: list[dict] = []
        self.loaded: list[str] = []

    def has_collection(self, collection_name: str) -> bool:
        """返回集合存在性预设值。"""
        return self.exists

    def create_collection(self, **kwargs) -> None:
        """记录建集合参数并把存在性置为 True。"""
        self.create_calls.append(kwargs)
        self.exists = True

    def describe_collection(self, collection_name: str) -> dict:
        """返回预置的字段描述列表。"""
        return {"fields": [dict(field) for field in self.describe_fields]}

    def load_collection(self, collection_name: str) -> None:
        """记录加载的集合名。"""
        self.loaded.append(collection_name)


# ===========二、占位向量与钩子默认值==========
def test_placeholder_constants_and_field_definition() -> None:
    """验证占位向量常量取值与 2 维 FLOAT_VECTOR 字段定义。"""
    assert PLACEHOLDER_VECTOR_FIELD == "placeholder_vector"
    assert PLACEHOLDER_VECTOR_DIM == 2
    assert PLACEHOLDER_INDEX_TYPE == "FLAT"
    assert PLACEHOLDER_METRIC_TYPE == "IP"
    assert PLACEHOLDER_COLLECTION_DESCRIPTION == "ledger (placeholder vector only)"
    field = build_placeholder_field()
    assert field.name == PLACEHOLDER_VECTOR_FIELD
    assert field.dtype == DataType.FLOAT_VECTOR
    assert field.params["dim"] == 2


def test_base_hooks_default_and_abstract_field_definition() -> None:
    """验证基类钩子默认值与未实现字段定义钩子时抛 NotImplementedError。"""
    base = MilvusLedgerBase("c", "db", "127.0.0.1", 19530)
    assert base._ledger_scalar_index_fields() == ()
    assert base._ledger_consistency_level() is None
    with pytest.raises(NotImplementedError):
        base._fields_definition()


# ===========三、客户端获取==========
def test_get_client_reuses_injected_client(monkeypatch) -> None:
    """验证注入替身时直接复用且不构造真实 MilvusClient。"""
    client = _FakeClient()

    def forbidden(**kwargs):
        """若被调用说明注入替身未被优先复用。"""
        raise AssertionError(f"不应构造真实客户端: {kwargs}")

    monkeypatch.setattr(ledger_module, "MilvusClient", forbidden)
    assert _DemoLedger(client=client)._get_client() is client


def test_get_client_lazily_creates_once(monkeypatch) -> None:
    """验证未注入时按连接参数惰性创建一次客户端（未配 timeout 时不传）。"""
    created: list[dict] = []
    sentinel = object()

    def fake_milvus_client(**kwargs):
        """记录构造参数并返回哨兵客户端。"""
        created.append(kwargs)
        return sentinel

    monkeypatch.setattr(ledger_module, "MilvusClient", fake_milvus_client)
    ledger = _DemoLedger()
    assert ledger._get_client() is sentinel
    assert ledger._get_client() is sentinel
    assert created == [{"uri": "http://127.0.0.1:19530", "db_name": "demo_db"}]


def test_get_client_passes_timeout_when_configured(monkeypatch) -> None:
    """验证配置 timeout 时客户端构造参数携带 timeout。"""
    created: list[dict] = []
    monkeypatch.setattr(
        ledger_module,
        "MilvusClient",
        lambda **kwargs: created.append(kwargs) or object(),
    )
    _DemoLedger(timeout=7)._get_client()
    assert created[0]["timeout"] == 7


# ===========四、集合就绪与字段校验==========
def test_ensure_collection_creates_indexes_consistency_and_is_idempotent() -> None:
    """验证不存在时按定义建集合、建占位/标量索引、传一致性并加载。"""
    client = _FakeClient(exists=False)
    ledger = _DemoLedger(client=client, scalar_fields=("tenant",), consistency="Strong")
    ledger.ensure_collection()
    create_call = client.create_calls[0]
    assert create_call["collection_name"] == "demo_ledger"
    schema = create_call["schema"]
    assert schema.description == PLACEHOLDER_COLLECTION_DESCRIPTION
    assert [field.name for field in schema.fields] == ["id", "tenant", PLACEHOLDER_VECTOR_FIELD]
    entries = [param.to_dict() for param in create_call["index_params"]]
    assert [
        (entry["field_name"], entry["index_type"], entry.get("metric_type"))
        for entry in entries
    ] == [
        (PLACEHOLDER_VECTOR_FIELD, PLACEHOLDER_INDEX_TYPE, PLACEHOLDER_METRIC_TYPE),
        ("tenant", SCALAR_INDEX_TYPE, None),
    ]
    assert create_call["consistency_level"] == "Strong"
    assert client.loaded == ["demo_ledger"]
    ledger.ensure_collection()
    assert len(client.create_calls) == 1
    assert client.loaded == ["demo_ledger", "demo_ledger"]


def test_ensure_collection_default_hooks_skip_consistency_and_scalar() -> None:
    """验证默认钩子下只建占位向量索引且不传 consistency_level。"""
    client = _FakeClient(exists=False)
    _DemoLedger(client=client).ensure_collection()
    create_call = client.create_calls[0]
    assert "consistency_level" not in create_call
    entries = [param.to_dict() for param in create_call["index_params"]]
    assert [entry["field_name"] for entry in entries] == [PLACEHOLDER_VECTOR_FIELD]


@pytest.mark.parametrize("drift", ["missing", "extra", "dtype", "dim"])
def test_ensure_collection_rejects_schema_drift(drift) -> None:
    """验证已存在集合字段缺失/多出/类型漂移/维度漂移均抛 RuntimeError。

    Args:
        drift: 漂移类型。
    """
    fields = _definition_describe_fields()
    if drift == "missing":
        fields = [field for field in fields if field["name"] != "tenant"]
    elif drift == "extra":
        fields = fields + [{"name": "extra", "type": DataType.INT64, "params": {}}]
    elif drift == "dtype":
        fields[0]["type"] = DataType.INT64
    else:
        fields[2]["params"]["dim"] = 4
    client = _FakeClient(exists=True, describe_fields=fields)
    with pytest.raises(RuntimeError, match="请删除集合重建"):
        _DemoLedger(client=client).ensure_collection()
    assert client.loaded == []


def test_check_schema_fields_positive_and_dim_drift_message() -> None:
    """验证字段校验正例通过，维度漂移消息点名现/定义维度。"""
    ledger = _DemoLedger(client=_FakeClient())
    ledger._check_schema_fields("demo_ledger", _definition_describe_fields())
    drifted = _definition_describe_fields()
    drifted[2]["params"]["dim"] = 4
    with pytest.raises(RuntimeError) as exc_info:
        ledger._check_schema_fields("demo_ledger", drifted)
    message = str(exc_info.value)
    assert PLACEHOLDER_VECTOR_FIELD in message
    assert "4" in message and "2" in message
    assert "请删除集合重建" in message


# ===========五、行裁剪==========
def test_project_row_whitelists_fields_and_fills_missing() -> None:
    """验证 _project_row 仅保留白名单字段，缺失字段返回 None。"""
    row = {"id": "row-1", "extra": "ignored", "tenant": "t1"}
    assert MilvusLedgerBase._project_row(row, ("id", "missing")) == {
        "id": "row-1",
        "missing": None,
    }
    assert _DemoLedger()._project_row(row, ("tenant",)) == {"tenant": "t1"}
