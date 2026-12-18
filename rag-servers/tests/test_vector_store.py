"""验证向量存储层的 MilvusClient 行为（不连真实 Milvus）。

主要 Input：伪造的 MilvusClient 替身与配置。
主要 Output：连接幂等、建集合参数（AUTOINDEX/稀疏/标量索引）、写入删除
与转义、计数的验证结果。

覆盖口径：迁移后 ``create_collection_if_not_exists`` 以固定索引建表
（稠密 AUTOINDEX + metric_type、稀疏 SPARSE_INVERTED_INDEX + IP、
knowledge_id/doc_id 标量 INVERTED）；doc_id 删除表达式完成安全转义。
"""

import json
from dataclasses import replace

from pymilvus import DataType

import vector_store.collections as vs_mod
import vector_store.collection as pipeline_store_mod
from vector_store.collections import VectorStore
from vector_store.schemas import build_chunk_fields


# ===========一、测试替身==========
class _FakeSchema:
    """记录 add_field 调用的 Schema 替身。

    Input:
        description: 集合说明文本。
    Return:
        暴露 ``fields`` 调用轨迹供断言。
    """

    def __init__(self, description: str = "") -> None:
        """记录说明文本。

        Args:
            description: 集合说明文本。
        Returns:
            None。
        """
        self.description = description
        self.fields: list[tuple] = []

    def add_field(self, field_name: str, datatype, **field_kwargs) -> None:
        """记录字段三元组。

        Args:
            field_name: 字段名。
            datatype: 字段类型。
            field_kwargs: 附加参数（is_primary/max_length/dim）。
        Returns:
            None。
        """
        self.fields.append((field_name, datatype, field_kwargs))


class _FakeClient:
    """最小 MilvusClient 替身，记录建集合与读写调用。

    Input:
        exists: 集合是否已存在。
    Return:
        记录 ``created``/``loaded``/``inserted``/``deleted``/``queried``
        调用轨迹供断言。
    """

    def __init__(self, exists: bool = False) -> None:
        """初始化集合存在性与调用轨迹。

        Args:
            exists: ``has_collection`` 返回值。
        Returns:
            None。
        """
        self._exists = exists
        self.created: dict | None = None
        self.loaded: list[str] = []
        self.inserted: dict | None = None
        self.deleted: list[str] = []
        self.queried: dict | None = None
        # count_rows：query 的 count(*) 返回值。
        self.count_rows = 7
        # metric_type：现存索引的稠密度量（缺失校验用例默认 IP）。
        self.metric_type = "IP"

    def describe_collection(self, collection_name: str) -> dict:
        """按定义返回集合字段描述（每项含 name/type/params，供字段校验）。"""
        return {
            "fields": [
                {
                    "name": name,
                    "type": dtype,
                    "params": {
                        key: value
                        for key, value in kwargs.items()
                        if key != "is_primary"
                    },
                }
                for name, dtype, kwargs in build_chunk_fields()
            ]
        }

    def _index_details(self) -> dict[str, dict]:
        """构造与固定索引口径一致的索引详情（稠密/稀疏/两个标量）。"""
        return {
            "dense_vector": {
                "field_name": "dense_vector",
                "index_type": "AUTOINDEX",
                "metric_type": self.metric_type,
            },
            "sparse_vector": {
                "field_name": "sparse_vector",
                "index_type": "SPARSE_INVERTED_INDEX",
                "metric_type": "IP",
            },
            "knowledge_id": {
                "field_name": "knowledge_id",
                "index_type": "INVERTED",
            },
            "doc_id": {"field_name": "doc_id", "index_type": "INVERTED"},
        }

    def list_indexes(self, collection_name: str, field_name: str = "") -> list[str]:
        """返回现存索引名列表（可按字段过滤；索引名与字段名一致）。"""
        names = list(self._index_details())
        return [name for name in names if not field_name or name == field_name]

    def describe_index(self, collection_name: str, index_name: str) -> dict:
        """按索引名返回索引详情。"""
        return self._index_details()[index_name]

    def has_collection(self, collection_name: str) -> bool:
        """返回集合存在性。

        Args:
            collection_name: 集合名。
        Returns:
            初始化时注入的存在性布尔值。
        """
        return self._exists

    def create_schema(self, **kwargs):
        """构造 Schema 替身。

        Args:
            kwargs: create_schema 关键字参数（auto_id 等）。
        Returns:
            ``_FakeSchema`` 实例。
        """
        return _FakeSchema(description=kwargs.get("description", ""))

    def create_collection(self, collection_name: str, schema, index_params) -> None:
        """记录建集合参数。

        Args:
            collection_name: 集合名。
            schema: Schema 对象。
            index_params: 索引参数对象。
        Returns:
            None。
        """
        self.created = {
            "collection_name": collection_name,
            "schema": schema,
            "index_params": index_params,
        }

    def load_collection(self, collection_name: str) -> None:
        """记录加载的集合名。

        Args:
            collection_name: 集合名。
        Returns:
            None。
        """
        self.loaded.append(collection_name)

    def insert(self, collection_name: str, data: list[dict]) -> dict:
        """记录写入数据并返回主键。

        Args:
            collection_name: 集合名。
            data: 分块行列表。
        Returns:
            与 MilvusClient.insert 同构的响应字典。
        """
        self.inserted = {"collection_name": collection_name, "rows": data}
        return {"insert_count": len(data), "ids": [row["id"] for row in data]}

    def delete(self, collection_name: str, filter: str):
        """记录删除表达式。

        Args:
            collection_name: 集合名。
            filter: 过滤表达式。
        Returns:
            与 MilvusClient.delete 同构的响应字典。
        """
        self.deleted.append(filter)
        return {"delete_count": 1}

    def query(self, collection_name: str, filter: str, output_fields: list) -> list[dict]:
        """记录查询参数并返回计数行。

        Args:
            collection_name: 集合名。
            filter: 过滤表达式。
            output_fields: 输出字段列表。
        Returns:
            count(*) 单行结果。
        """
        self.queried = {
            "collection_name": collection_name,
            "filter": filter,
            "output_fields": output_fields,
        }
        return [{"count(*)": self.count_rows}]


class _FakeIndexParams:
    """记录 add_index 调用的 IndexParams 替身。

    Return:
        暴露 ``entries`` 调用轨迹供断言。
    """

    def __init__(self) -> None:
        """初始化空调用轨迹。

        Returns:
            None。
        """
        self.entries: list[dict] = []

    def add_index(self, field_name: str, **kwargs) -> None:
        """记录索引条目。

        Args:
            field_name: 索引目标字段。
            kwargs: index_type/metric_type 等参数。
        Returns:
            None。
        """
        self.entries.append({"field_name": field_name, **kwargs})


def _store(monkeypatch, client: _FakeClient, metric_type: str = "IP") -> VectorStore:
    """构造绑定伪客户端的存储层实例。

    Args:
        monkeypatch: pytest 属性替换工具。
        client: 注入的伪 MilvusClient。
        metric_type: 覆盖的度量方式。
    Returns:
        ``_client`` 已指向伪客户端、IndexParams 已替换为记录替身的
        ``VectorStore``。
    """
    store = VectorStore()
    store.metric_type = metric_type
    store.spec = replace(store.spec, metric_type=metric_type)
    client.metric_type = metric_type
    store._client = client
    monkeypatch.setattr(pipeline_store_mod, "IndexParams", _FakeIndexParams)
    return store


# ===========二、连接与集合生命周期==========
def test_connect_is_idempotent(monkeypatch) -> None:
    """验证重复 connect 复用同一客户端实例。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；断言失败说明连接未幂等。
    """
    store = VectorStore()
    # built：记录 MilvusClient 构造次数与连接参数。
    built: list[dict] = []
    monkeypatch.setattr(
        vs_mod,
        "MilvusClient",
        lambda **kwargs: built.append(kwargs) or _FakeClient(),
    )
    first = store.connect()
    second = store.connect()
    assert first is second
    assert built == [
        {
            "uri": f"http://{store.host}:{store.port}",
            "db_name": store.db_name,
        }
    ]


def test_create_collection_builds_schema_and_indexes(monkeypatch) -> None:
    """验证新建集合的字段契约与固定索引配置。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；断言失败说明建表结构或索引类型偏离设计。
    """
    client = _FakeClient(exists=False)
    store = _store(monkeypatch, client, metric_type="IP")
    store.create_collection_if_not_exists()

    # 字段契约：13 个字段、主键 id、稠密 1024 维。
    schema = client.created["schema"]
    field_names = [name for name, _, _ in schema.fields]
    assert field_names == [
        "id",
        "dense_vector",
        "sparse_vector",
        "text",
        "parent_id",
        "parent_content",
        "knowledge_id",
        "doc_id",
        "object_key",
        "content_hash",
        "source",
        "title",
        "timestamp",
    ]
    primary = schema.fields[0]
    assert primary[2]["is_primary"] is True
    assert schema.fields[1][2]["dim"] == 1024
    assert schema.fields[1][1] == DataType.FLOAT_VECTOR

    # 索引配置：稠密 AUTOINDEX+IP、稀疏 SPARSE_INVERTED_INDEX+IP、标量 INVERTED。
    entries = client.created["index_params"].entries
    assert entries == [
        {"field_name": "dense_vector", "index_type": "AUTOINDEX", "metric_type": "IP"},
        {
            "field_name": "sparse_vector",
            "index_type": "SPARSE_INVERTED_INDEX",
            "metric_type": "IP",
        },
        {"field_name": "knowledge_id", "index_type": "INVERTED"},
        {"field_name": "doc_id", "index_type": "INVERTED"},
    ]
    # 新建后必须加载集合。
    assert client.loaded == ["chunks"]


def test_existing_collection_only_loads(monkeypatch) -> None:
    """验证集合已存在时不重建、只确保加载。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；断言失败说明存量集合会被误重建。
    """
    client = _FakeClient(exists=True)
    store = _store(monkeypatch, client)
    store.create_collection_if_not_exists()
    assert client.created is None
    assert client.loaded == ["chunks"]


# ===========三、写入与删除==========
def test_insert_chunks_returns_primary_keys(monkeypatch) -> None:
    """验证写入返回主键列表，空输入直接返回空列表。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；断言失败说明写入契约破坏。
    """
    client = _FakeClient()
    store = _store(monkeypatch, client)
    rows = [{"id": "c1", "text": "文本"}, {"id": "c2", "text": "文本二"}]
    assert store.insert_chunks(rows) == ["c1", "c2"]
    assert client.inserted["collection_name"] == "chunks"
    assert store.insert_chunks([]) == []
    assert client.inserted["rows"] == rows


def test_delete_by_doc_id_escapes_expression(monkeypatch) -> None:
    """验证 doc_id 的引号与反斜杠被安全转义进表达式。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；断言失败说明表达式可被注入破坏。
    """
    client = _FakeClient()
    store = _store(monkeypatch, client)
    store.delete_by_doc_id('doc"1\\x')
    assert client.deleted == ['doc_id == "doc\\"1\\\\x"']


def test_delete_by_ids_uses_json_array(monkeypatch) -> None:
    """验证按主键删除使用 JSON 数组表达式，空输入不触发调用。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；断言失败说明删除表达式构造错误。
    """
    client = _FakeClient()
    store = _store(monkeypatch, client)
    store.delete_by_ids(["c1", "c2"])
    assert client.deleted == [f"id in {json.dumps(['c1', 'c2'])}"]
    store.delete_by_ids([])
    assert len(client.deleted) == 1


def test_delete_stale_by_doc_keeps_new_ids(monkeypatch) -> None:
    """验证文档旧分块清理保留新主键，无新主键时删除全部分块。"""
    client = _FakeClient()
    store = _store(monkeypatch, client)
    store.delete_stale_by_doc("doc-1", ["c1", "c2"])
    assert client.deleted == [
        f'doc_id == "doc-1" and id not in {json.dumps(["c1", "c2"])}'
    ]
    store.delete_stale_by_doc("doc-1", [])
    assert client.deleted[-1] == 'doc_id == "doc-1"'


def test_count_queries_count_star(monkeypatch) -> None:
    """验证计数走服务端 count(*) 且不触发 flush。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；断言失败说明计数口径偏离设计。
    """
    client = _FakeClient()
    store = _store(monkeypatch, client)
    assert store.count() == 7
    assert client.queried["output_fields"] == ["count(*)"]


def test_dense_index_follows_metric_type(monkeypatch) -> None:
    """验证稠密索引 metric 随配置变化（AUTOINDEX 类型固定）。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；断言失败说明 metric_type 配置未生效。
    """
    client = _FakeClient(exists=False)
    store = _store(monkeypatch, client, metric_type="COSINE")
    store.create_collection_if_not_exists()
    dense_entry = client.created["index_params"].entries[0]
    assert dense_entry == {
        "field_name": "dense_vector",
        "index_type": "AUTOINDEX",
        "metric_type": "COSINE",
    }


# ===========四、模块级回归==========
def test_flush_and_legacy_api_removed() -> None:
    """验证索引调参时代的公开成员已被移除。

    Returns:
        None；断言失败说明旧接口残留（调用方可能误用）。
    """
    for gone in (
        "flush",
        "get_collection",
        "rebuild_dense_index",
        "check_index_freshness",
        "effective_dense_index",
        "_rollback_dense_index",
    ):
        assert not hasattr(VectorStore, gone)


def test_module_compiles_with_standalone_import() -> None:
    """验证模块导入即成功（单例构造不连 Milvus）。

    Returns:
        None；断言失败说明模块级副作用破坏导入。
    """
    assert isinstance(vs_mod.vector_store, VectorStore)
    assert vs_mod.vector_store._client is None
    # alias 属性已删除：客户端统一经 get_client() 惰性获取（无别名机制）。
    assert not hasattr(vs_mod.vector_store, "alias")


def test_singleton_uses_project_config() -> None:
    """验证包级单例从 config.ini 读取默认集合名与度量方式。

    Returns:
        None；断言失败说明单例未走统一配置。
    """
    singleton = vs_mod.vector_store
    assert singleton.collection_name == "chunks"
    assert singleton.metric_type == "IP"
