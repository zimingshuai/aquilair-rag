"""本体存储层测试的共享替身模块：伪集合/索引/连接与装配助手（不连 Milvus）。

主要 Input：预设的存在性、索引状态与存储层构造参数。
主要 Output：可被 test_ontology_store / test_ontology_store_io 复用的
替身对象、调用轨迹与装配函数。

替身统一以调用轨迹（建索引、加载、写入、删除、连接别名）暴露给断言，
所有 ``Collection`` / ``utility.has_collection`` 调用的别名可被检查。
"""

from types import SimpleNamespace

from pymilvus import CollectionSchema

from ontology.schema import (
    DEFINITION_FIELDS,
    SCALAR_INDEXED_FIELDS,
    SCALAR_INDEX_TYPE,
    build_ontology_fields,
)
from ontology.store import OntologyStore


# ===========一、共享常量==========
# STORE_PARAMS：IVF_FLAT 家族的存储层构造参数（替身环境示例值，非生产配置；
# hnsw_* 仅 HNSW 家族携带，IVF_FLAT 下传 None）。
STORE_PARAMS = {
    "collection_name": "ontology_elements_test",
    "index_type": "IVF_FLAT",
    "metric_type": "IP",
    "nlist": 128,
    "nprobe": 16,
    "hnsw_m": None,
    "hnsw_ef_construction": None,
    "hnsw_ef": None,
    "fusion_strategy": "rrf",
    "dense_weight": 0.7,
    "sparse_weight": 0.3,
    "rrf_k": 60,
}
# FAKE_ALIAS：替身连接别名（断言所有 Collection / utility 调用都带它）。
FAKE_ALIAS = "ontology_test_alias"
# REQUIRED_FIELD_NAMES：期望集合字段全集（结构字段 + 业务定义字段）。
REQUIRED_FIELD_NAMES = {"id", "dense_vector", "sparse_vector", "timestamp", *DEFINITION_FIELDS}
# EXPECTED_INDEXED_FIELDS：建表时应建索引的字段全集（BOOL 字段 enabled 不建）。
EXPECTED_INDEXED_FIELDS = {"dense_vector", "sparse_vector", *SCALAR_INDEXED_FIELDS}
# EXECUTE_PARAMS：``execute_hybrid_search`` 位置参数名表（与其签名顺序一致）。
EXECUTE_PARAMS = (
    "collection",
    "dense_vec",
    "sparse_vec",
    "limit",
    "expr",
    "output_fields",
    "metric_type",
    "dense_param",
    "fusion_strategy",
    "dense_weight",
    "sparse_weight",
    "rrf_k",
)


# ===========二、测试替身==========
def _fake_index(field_name: str, params: dict) -> SimpleNamespace:
    """构造最小 Milvus 索引对象替身（暴露 field_name / index_name / params）。

    Args:
        field_name: 索引所在字段名。
        params: 索引参数字典。
    Returns:
        带三个被消费属性的 SimpleNamespace 对象。
    """
    return SimpleNamespace(
        field_name=field_name, index_name=f"{field_name}_idx", params=params
    )


class _FakeCollection:
    """最小 Milvus 集合替身：记录索引、加载、写入、删除与刷新轨迹。

    Input:
        schema: 集合 Schema（已存在场景供字段校验）；indexes: 现存索引列表。
    Return:
        记录 ``created_indexes`` / ``loaded`` / ``inserted`` / ``flushed`` /
        ``deleted`` 调用轨迹供断言。
    """

    def __init__(self, schema=None, indexes=()) -> None:
        """初始化集合状态与调用轨迹。

        Args:
            schema: 集合 Schema 对象（创建路径由工厂注入）。
            indexes: 现存索引对象列表。
        Returns:
            None。
        """
        self.name = None
        self.using = None
        self.schema = schema
        self.indexes = list(indexes)
        self.created_indexes: list[tuple[str, dict]] = []
        self.loaded = 0
        self.inserted: list[list[dict]] = []
        self.flushed = 0
        self.deleted: list[str] = []

    def create_index(self, field_name: str, params: dict) -> None:
        """记录建索引调用并同步维护索引列表。

        Args:
            field_name: 索引所在字段名。
            params: 索引参数字典。
        Returns:
            None。
        """
        self.created_indexes.append((field_name, params))
        self.indexes.append(_fake_index(field_name, params))

    def load(self) -> None:
        """记录加载次数。

        Returns:
            None。
        """
        self.loaded += 1

    def insert(self, rows: list[dict]):
        """记录写入的行集合。

        Args:
            rows: 待写入的元素字典列表。
        Returns:
            朴素结果对象（本层不消费写入返回值）。
        """
        self.inserted.append(rows)
        return object()

    def flush(self) -> None:
        """记录刷新次数。

        Returns:
            None。
        """
        self.flushed += 1

    def delete(self, expression: str):
        """记录删除表达式。

        Args:
            expression: Milvus 删除表达式。
        Returns:
            朴素结果对象（本层不消费删除返回值）。
        """
        self.deleted.append(expression)
        return object()


class _CollectionFactory:
    """``Collection`` 替身工厂：记录每次构造调用并返回同一个伪集合。

    Input:
        fake_collection: 统一返回的伪集合对象。
    Return:
        以 ``calls`` 列表记录 (name, schema, using) 构造轨迹。
    """

    def __init__(self, fake_collection: _FakeCollection) -> None:
        """绑定统一返回的伪集合。

        Args:
            fake_collection: 统一返回的伪集合对象。
        Returns:
            None。
        """
        self.fake_collection = fake_collection
        self.calls: list[dict] = []

    def __call__(self, name: str, schema=None, using: str | None = None, **kwargs):
        """记录构造参数并返回伪集合。

        Args:
            name: 集合名。
            schema: 集合 Schema（仅创建路径携带）。
            using: 连接别名。
            **kwargs: 其余未使用的构造参数。
        Returns:
            预设的伪集合对象。
        """
        self.calls.append({"name": name, "schema": schema, "using": using})
        self.fake_collection.name = name
        if schema is not None:
            self.fake_collection.schema = schema
        self.fake_collection.using = using
        return self.fake_collection


class _FakeUtility:
    """``utility`` 模块替身：记录 has_collection 调用并返回预设存在性。

    Input:
        exists: 集合是否存在。
    Return:
        ``calls`` 列表记录 (collection_name, using) 供别名断言。
    """

    def __init__(self, exists: bool) -> None:
        """记录预设存在性。

        Args:
            exists: ``has_collection`` 应返回的布尔值。
        Returns:
            None。
        """
        self.exists = exists
        self.calls: list[tuple[str, str]] = []

    def has_collection(self, name: str, using: str = "default", **kwargs) -> bool:
        """记录调用参数并返回预设存在性。

        Args:
            name: 集合名。
            using: 连接别名。
            **kwargs: 其余未使用的调用参数。
        Returns:
            初始化时预设的存在性布尔值。
        """
        self.calls.append((name, using))
        return self.exists


class _FakeConnection:
    """``vector_store`` 替身：仅暴露 alias 与 connect()（幂等复用断言用）。

    Input:
        alias: 替身连接别名。
    Return:
        记录 connect 调用次数 ``connect_calls``。
    """

    def __init__(self, alias: str) -> None:
        """记录替身别名。

        Args:
            alias: 替身连接别名。
        Returns:
            None。
        """
        self.alias = alias
        self.connect_calls = 0

    def connect(self) -> str:
        """模拟幂等连接并计数。

        Returns:
            替身连接别名。
        """
        self.connect_calls += 1
        return self.alias


# ===========三、装配助手==========
def _consistent_indexes() -> list:
    """构造与 STORE_PARAMS 及标量定义完全一致的齐全索引替身。

    Returns:
        四个索引对象（稠密 IVF_FLAT、稀疏 IP、model_id 与 element_type
        的倒排索引）。
    """
    return [
        _fake_index(
            "dense_vector",
            {
                "index_type": STORE_PARAMS["index_type"],
                "metric_type": STORE_PARAMS["metric_type"],
                "params": {"nlist": STORE_PARAMS["nlist"]},
            },
        ),
        _fake_index(
            "sparse_vector",
            {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "IP"},
        ),
        *[
            _fake_index(field_name, {"index_type": SCALAR_INDEX_TYPE})
            for field_name in SCALAR_INDEXED_FIELDS
        ],
    ]


def _fields_with_overrides(replacements: dict) -> list:
    """按名字把定义字段列表中的字段替换为漂移版本（构造漂移 Schema 用）。

    Args:
        replacements: 字段名 → 替换后的 FieldSchema 映射（未提及的字段
            保持定义原样）。
    Returns:
        替换后的字段列表（顺序与定义一致，``id`` 主键保留）。
    """
    return [replacements.get(field.name, field) for field in build_ontology_fields()]


def _patch_env(monkeypatch, exists: bool, indexes=(), schema=None) -> tuple:
    """装配替身环境并返回各替身对象与存储层实例。

    Args:
        monkeypatch: pytest 属性替换工具。
        exists: ``has_collection`` 预设结果。
        indexes: 现存集合携带的索引列表。
        schema: 现存集合的 Schema；None 时用定义字段构造。
    Returns:
        五元组（store, fake_collection, fake_utility, factory, fake_connection）。
    """
    if schema is None:
        schema = CollectionSchema(build_ontology_fields())
    fake_collection = _FakeCollection(schema=schema, indexes=indexes)
    factory = _CollectionFactory(fake_collection)
    fake_utility = _FakeUtility(exists)
    fake_connection = _FakeConnection(FAKE_ALIAS)
    monkeypatch.setattr("ontology.store.Collection", factory)
    monkeypatch.setattr("ontology.store.utility", fake_utility)
    monkeypatch.setattr("ontology.store.vector_store", fake_connection)
    store = OntologyStore(**STORE_PARAMS)
    return store, fake_collection, fake_utility, factory, fake_connection
