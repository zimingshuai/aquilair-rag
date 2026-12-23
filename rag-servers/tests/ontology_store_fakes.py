"""本体存储层测试的共享替身模块：伪 MilvusClient 与装配助手（不连 Milvus）。

主要 Input：预设的存在性、字段描述、索引详情与存储层构造参数。
主要 Output：可被 test_ontology_store / test_ontology_store_io 复用的
替身客户端、调用轨迹与装配函数。

替身统一以调用轨迹（建集合、建索引、加载、写入、删除）暴露给断言；
``OntologyStore`` 经构造参数注入伪客户端，全部交互走 MilvusClient
接口形状（describe_collection 返回 dict、list_indexes 按字段过滤、
describe_index 返回索引详情 dict），不触碰真实连接与别名。
"""

import copy


from vector_store.collection import BM25_METRIC_TYPE
from vector_store.schemas import (
    BM25_INDEX_TYPE,
    BM25_SPARSE_FIELD,
    SCALAR_INDEXED_FIELDS,
    SCALAR_INDEX_TYPE,
    build_ontology_fields,
    project_collection_name,
)
from vector_store.ontology_store import OntologyStore


# ===========一、共享常量==========
# STORE_PARAMS：存储层构造参数（替身环境示例值，非生产配置；集合只给前缀，
# 实际集合名经 collection_name_for 按项目派生）。
STORE_PARAMS = {
    "collection_prefix": "ontology_elements_test",
    "database_name": "ontology_db_test",
    "metric_type": "IP",
}
# STORE_PROJECT_ID：store 层测试用的本体项目 ID（全零 UUID 假值）。
STORE_PROJECT_ID = "00000000-0000-0000-0000-000000000000"
# STORE_COLLECTION：STORE_PROJECT_ID 对应的项目集合名（生产同一来源派生）。
STORE_COLLECTION = project_collection_name(STORE_PARAMS["collection_prefix"], STORE_PROJECT_ID)
# REQUIRED_FIELD_NAMES：期望集合字段全集（直接由字段定义派生，含 BM25 输出字段）。
REQUIRED_FIELD_NAMES = {name for name, _, _ in build_ontology_fields()}
# EXPECTED_INDEXED_FIELDS：建表时应建索引的字段全集（BOOL 字段 enabled 不建）。
EXPECTED_INDEXED_FIELDS = {
    "dense_vector", "sparse_vector", BM25_SPARSE_FIELD, *SCALAR_INDEXED_FIELDS,
}
# DENSE_INDEX / SPARSE_INDEX / BM25_INDEX / SCALAR_INDEX：固定索引参数期望（断言用）。
DENSE_INDEX = {"index_type": "AUTOINDEX", "metric_type": "IP"}
SPARSE_INDEX = {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "IP"}
BM25_INDEX = {"index_type": BM25_INDEX_TYPE, "metric_type": BM25_METRIC_TYPE}
SCALAR_INDEX = {"index_type": SCALAR_INDEX_TYPE}


# ===========二、测试替身==========
def _definition_describe_fields() -> list[dict]:
    """按定义生成 ``describe_collection`` 形状的字段描述（与字段契约一致）。

    Returns:
        字段描述列表，每项 ``{"name", "type", "params"}``；``type`` 为
        DataType 枚举，``params`` 含 dim / max_length（is_primary 除外）。
    """
    fields = []
    for field_name, dtype, field_kwargs in build_ontology_fields():
        # params：主键标记由 describe 顶层携带，不进 params（对齐真实形状）。
        params = {key: value for key, value in field_kwargs.items() if key != "is_primary"}
        fields.append({"name": field_name, "type": dtype, "params": params})
    return fields


def _describe_fields_with(replacements: dict) -> list[dict]:
    """按名字把定义字段描述中的字段替换为漂移版本（构造漂移基准用）。

    Args:
        replacements: 字段名 → 替换后的字段描述 dict（未提及的字段保持
            定义原样）。
    Returns:
        替换后的字段描述列表（顺序与定义一致）。
    """
    return [replacements.get(field["name"], field) for field in _definition_describe_fields()]


class _FakeSchema:
    """``create_schema`` 返回的 Schema 替身：记录 add_field 与 add_function 调用。

    Input:
        description: 集合说明文本。
    Return:
        暴露 ``fields``（(field_name, datatype, kwargs) 三元组）与
        ``functions``（函数定义对象）调用轨迹。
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
        self.functions: list = []

    def add_field(self, field_name: str, datatype, **field_kwargs) -> None:
        """记录字段三元组。

        Args:
            field_name: 字段名。
            datatype: 字段类型（DataType 枚举）。
            field_kwargs: 附加参数（is_primary/max_length/dim/分词器等）。
        Returns:
            None。
        """
        self.fields.append((field_name, datatype, field_kwargs))

    def add_function(self, function) -> None:
        """记录函数定义（如 BM25）。

        Args:
            function: pymilvus ``Function`` 对象。
        Returns:
            None。
        """
        self.functions.append(function)


class FakeMilvusClient:
    """最小 MilvusClient 替身：记录建集合/建索引/加载/写入/删除调用并返回预设结果。

    Input:
        exists: ``has_collection`` 预设结果；describe_fields:
        ``describe_collection`` 预设字段描述；index_details: 字段名 →
        索引详情 dict（无键表示该字段无索引）；query_rows: ``query``
        预设返回行。
    Return:
        以 ``created_collections`` / ``created_indexes`` / ``loaded`` /
        ``upserted`` / ``deleted`` / ``queried`` 调用轨迹供断言。
    """

    def __init__(
        self,
        exists: bool = False,
        describe_fields: list[dict] | None = None,
        index_details: dict | None = None,
        query_rows: list[dict] | None = None,
    ) -> None:
        """初始化预设状态与调用轨迹。

        Args:
            exists: ``has_collection`` 返回值。
            describe_fields: 字段描述列表；None 时用定义字段生成。
            index_details: 字段名 → 索引详情映射；None 时为空。
            query_rows: ``query`` 返回的预设行；None 时为空列表。
        Returns:
            None。
        """
        self._exists = exists
        self.describe_fields = (
            describe_fields if describe_fields is not None else _definition_describe_fields()
        )
        # index_details：字段名 → 索引详情 dict（describe_index 形状）。
        self.index_details: dict[str, dict] = dict(index_details or {})
        # 调用轨迹：建集合参数 / 建索引条目 / 加载与写入删除记录。
        self.created_collections: list[dict] = []
        self.created_indexes: list[dict] = []
        self.loaded: list[str] = []
        self.upserted: list[list[dict]] = []
        self.deleted: list[str] = []
        self.dropped: list[str] = []
        self.query_rows = list(query_rows or [])
        self.queried: dict | None = None
        self.query_iterator_calls: list[dict] = []

    def has_collection(self, collection_name: str) -> bool:
        """返回集合存在性。

        Args:
            collection_name: 集合名。
        Returns:
            初始化时注入的存在性布尔值。
        """
        return self._exists

    def create_schema(self, auto_id: bool, enable_dynamic_field: bool, description=None):
        """构造 Schema 替身。

        Args:
            auto_id: 主键是否自增。
            enable_dynamic_field: 是否开启动态字段。
            description: 集合说明文本。
        Returns:
            ``_FakeSchema`` 实例。
        """
        return _FakeSchema(description=description or "")

    def create_collection(self, collection_name: str, schema, index_params) -> None:
        """记录建集合参数并把集合标记为已存在（索引随建表一并提交）。

        Args:
            collection_name: 集合名。
            schema: Schema 对象。
            index_params: 索引参数对象（IndexParams）。
        Returns:
            None。
        """
        self.created_collections.append(
            {
                "collection_name": collection_name,
                "schema": schema,
                "index_params": index_params,
            }
        )
        self._exists = True
        self._record_index_params(index_params)

    def create_index(self, collection_name: str, index_params) -> None:
        """记录建索引条目并同步维护索引详情（list/describe 可见）。

        Args:
            collection_name: 集合名。
            index_params: ``IndexParams``（IndexParam 的 list）。
        Returns:
            None。
        """
        self._record_index_params(index_params)

    def _record_index_params(self, index_params) -> None:
        """把 IndexParams 各条目落进调用轨迹与索引详情。

        Args:
            index_params: ``IndexParams``（IndexParam 的 list）。
        Returns:
            None。
        """
        for param in index_params:
            # entry：IndexParam 序列化（字段名 / 类型 / 度量与附加配置）。
            entry = param.to_dict()
            self.created_indexes.append(entry)
            self.index_details.setdefault(
                entry["field_name"],
                {
                    "field_name": entry["field_name"],
                    "index_name": entry["field_name"],
                    "index_type": entry["index_type"],
                    "metric_type": entry.get("metric_type"),
                },
            )

    def list_indexes(self, collection_name: str, field_name: str = "") -> list[str]:
        """返回索引名列表（可按字段过滤；索引名与字段名一致）。

        Args:
            collection_name: 集合名。
            field_name: 过滤字段名；空串返回全部。
        Returns:
            索引名字符串列表。
        """
        names = []
        for fname, info in self.index_details.items():
            if field_name and fname != field_name:
                continue
            names.append(info.get("index_name", fname))
        return names

    def describe_collection(self, collection_name: str) -> dict:
        """返回预设集合描述（fields 为字段描述列表）。

        Args:
            collection_name: 集合名。
        Returns:
            含 ``fields`` 键的集合描述 dict（字段项含 name/type/params）。
        """
        return {"fields": [copy.deepcopy(field) for field in self.describe_fields]}

    def describe_index(self, collection_name: str, index_name: str) -> dict | None:
        """按索引名返回索引详情；不存在时返回 ``None``。

        Args:
            collection_name: 集合名。
            index_name: 索引名。
        Returns:
            索引详情 dict（含 field_name / index_type / metric_type）。
        """
        for info in self.index_details.values():
            if info.get("index_name", info["field_name"]) == index_name:
                return dict(info)
        return None

    def load_collection(self, collection_name: str) -> None:
        """记录加载的集合名。

        Args:
            collection_name: 集合名。
        Returns:
            None。
        """
        self.loaded.append(collection_name)

    def upsert(self, collection_name: str, data: list[dict]) -> dict:
        """记录 upsert 的行集合（不提供 ``insert``，调用旧写入方法会直接报错）。

        Args:
            collection_name: 集合名。
            data: 待写入的元素字典列表。
        Returns:
            MilvusClient 形状的写入结果（``ids`` 为主键列表）。
        """
        self.upserted.append(list(data))
        return {"ids": [row.get("id") for row in data]}

    def delete(self, collection_name: str, filter: str) -> dict:
        """记录删除表达式。

        Args:
            collection_name: 集合名。
            filter: Milvus 删除表达式。
        Returns:
            MilvusClient 形状的删除结果（本层不消费）。
        """
        self.deleted.append(filter)
        return {}

    def drop_collection(self, collection_name: str) -> None:
        """记录删除的集合并把存在性置为 False（幂等清理用例）。

        Args:
            collection_name: 集合名。
        Returns:
            None。
        """
        self.dropped.append(collection_name)
        self._exists = False

    def query(self, collection_name: str, filter: str = "", output_fields=None, **kwargs):
        """记录查询参数并返回预设行。

        Args:
            collection_name: 集合名。
            filter: Milvus 过滤表达式。
            output_fields: 返回字段列表。
            kwargs: 其余未使用的查询参数。
        Returns:
            初始化时注入的预设行列表。
        """
        self.queried = {
            "collection_name": collection_name,
            "filter": filter,
            "output_fields": output_fields,
        }
        return list(self.query_rows)

    def query_iterator(
        self,
        collection_name: str,
        batch_size: int = 1000,
        filter: str = "",
        output_fields=None,
        **kwargs,
    ):
        """返回按预设 query_rows 分批产出的查询迭代器替身。"""
        self.query_iterator_calls.append(
            {
                "collection_name": collection_name,
                "batch_size": batch_size,
                "filter": filter,
                "output_fields": output_fields,
                "kwargs": kwargs,
            }
        )

        class _Iterator:
            def __init__(self, rows, size):
                self._rows = list(rows)
                self._size = size
                self._offset = 0
                self.closed = False

            def next(self):
                batch = self._rows[self._offset:self._offset + self._size]
                self._offset += len(batch)
                return batch

            def close(self):
                self.closed = True

        return _Iterator(self.query_rows, batch_size)


# ===========三、索引详情装配==========
def _consistent_index_details() -> dict:
    """构造与固定索引完全一致的齐全索引详情替身。

    Returns:
        字段名 → 索引详情映射（稠密 AUTOINDEX/IP、稀疏倒排/IP、
        model_id 与 element_type 的倒排索引）。
    """
    details = {}
    for field_name, params in (
        ("dense_vector", DENSE_INDEX),
        ("sparse_vector", SPARSE_INDEX),
        (BM25_SPARSE_FIELD, BM25_INDEX),
        *[(name, SCALAR_INDEX) for name in SCALAR_INDEXED_FIELDS],
    ):
        details[field_name] = {
            "field_name": field_name,
            "index_name": field_name,
            "index_type": params["index_type"],
            "metric_type": params.get("metric_type"),
        }
    return details


def _patch_env(
    exists: bool,
    index_details: dict | None = None,
    describe_fields: list[dict] | None = None,
    bm25_enabled: bool = True,
) -> tuple:
    """装配替身环境并返回存储层实例与伪客户端。

    Args:
        exists: ``has_collection`` 预设结果。
        index_details: 现存集合携带的索引详情；None 时为空（无索引）。
        describe_fields: 现存集合的字段描述；None 时用定义字段生成。
        bm25_enabled: 存储层是否按含 BM25 的规格建集合（显式注入，不依赖 config.ini）。
    Returns:
        二元组（store, fake_client）：store 经构造参数注入伪客户端。
    """
    fake_client = FakeMilvusClient(
        exists=exists,
        describe_fields=describe_fields,
        index_details=index_details,
    )
    store = OntologyStore(**STORE_PARAMS, client=fake_client, bm25_enabled=bm25_enabled)
    return store, fake_client
