"""本体 Milvus 账本测试的共享常量、MilvusClient 替身与装配助手（不连真实服务）。

主要 Input：预置的集合 Schema、元素行与模型行。
主要 Output：内存集合替身（支持创建 / 描述 / 加载 / 查询 / 迭代 / upsert /
get / delete）与测试配置、模型 / 元素夹具。

替身只模拟 Milvus 的存储与标量过滤原语（记录调用参数 + 执行集合内的
过滤读写），不做任何业务判断；集合缺失或未加载时按 Milvus 语义抛错。
元素集合按项目独立：常量只给前缀，集合名经 ``element_collection``
（生产同一来源 ``project_collection_name``）按项目派生。
"""

import copy
import re

from pymilvus import CollectionSchema

from base.config import OntologyConfig
from vector_store.ontology_ledger import OntologyLedger
from vector_store.schemas import project_collection_name
from milvus_filter_parser import parse_filter


# ===========一、测试常量==========
# MOCK_BASE_URL / MOCK_PROJECT_ID：测试用假值（非真实服务与真实项目）。
MOCK_BASE_URL = "https://ontology-mock.example.com/metadata"
MOCK_PROJECT_ID = "00000000-0000-0000-0000-000000000000"
# LEDGER_COLLECTION：测试用账本集合名（账本共享，假值经配置注入）。
LEDGER_COLLECTION = "test-ontology-ledger"
# ELEMENT_COLLECTION_PREFIX：测试用元素集合名前缀（集合按项目独立）。
ELEMENT_COLLECTION_PREFIX = "test_ontology_elements"
# MOCK_DATABASE_NAME：测试用本体 Milvus database 名（假值，经配置注入）。
MOCK_DATABASE_NAME = "ontology_db_test"
# OTHER_PROJECT_ID：隔离用第二个本体项目 ID（假值）。
OTHER_PROJECT_ID = "11111111-1111-1111-1111-111111111111"


def element_collection(project_id: str = MOCK_PROJECT_ID) -> str:
    """按前缀与项目 ID 派生该项目的元素集合名（与生产命名单一来源一致）。

    Args:
        project_id: 本体项目 ID（假值）。
    Returns:
        该项目独立的元素集合名（如 ``test_ontology_elements_00000000_...``）。
    """
    return project_collection_name(ELEMENT_COLLECTION_PREFIX, project_id)


# ===========二、MilvusClient 替身==========
# _CURSOR_CLAUSE：分页游标条件（末尾 ``<字段> > "<值>"``，可经 and 连接）。
_CURSOR_CLAUSE = re.compile(r'(?:^|\band\b)\s*([A-Za-z_]\w*)\s*>\s*"((?:\\.|[^"])*)"\s*$')


def _unescape_quoted(value: str) -> str:
    """按表达式转义规则还原双引号字符串字面量。"""
    return re.sub(r"\\(.)", r"\1", value)

class _FakeQueryIterator:
    """查询迭代器替身：按批返回预置命中行并记录关闭状态。"""

    def __init__(self, rows: list[dict], batch_size: int) -> None:
        """保存待返回行与批大小。

        Args:
            rows: 已过滤并裁剪字段的结果行列表。
            batch_size: 每批返回条数。
        Returns:
            None。
        """
        self._rows = rows
        self._batch_size = batch_size
        self._offset = 0
        self.closed = False

    def next(self) -> list[dict]:
        """返回下一批结果行；耗尽后返回空列表。

        Returns:
            本批结果行列表。
        """
        batch = self._rows[self._offset:self._offset + self._batch_size]
        self._offset += len(batch)
        return batch

    def close(self) -> None:
        """记录迭代器已关闭。

        Returns:
            None。
        """
        self.closed = True


class FakeMilvusClient:
    """MilvusClient 内存替身：以集合为单位保存字段、索引与行数据。

    Input: 无（空客户端，集合由创建或预置注入）。
    Return: 记录调用参数（create_calls / load_calls / upsert_calls /
        query_calls / query_iterator_calls / get_calls）并提供集合读写能力。
    """

    def __init__(self) -> None:
        """初始化空集合表与调用记录。"""
        self.collections: dict[str, dict] = {}
        self.create_calls: list[dict] = []
        self.has_collection_calls: list[str] = []
        self.load_calls: list[str] = []
        self.upsert_calls: list[dict] = []
        self.query_calls: list[dict] = []
        self.query_iterator_calls: list[dict] = []
        self.get_calls: list[dict] = []
        self.delete_calls: list[dict] = []

    def has_collection(self, collection_name: str, **kwargs) -> bool:
        """返回集合是否已存在并记录存在性检查调用。"""
        self.has_collection_calls.append(collection_name)
        return collection_name in self.collections

    def create_collection(
        self, collection_name: str, schema: CollectionSchema, index_params=None, **kwargs
    ) -> None:
        """按给定 Schema 与索引参数创建集合（记录创建参数）。"""
        if collection_name in self.collections:
            raise RuntimeError(f"collection already exists: {collection_name}")
        fields = list(schema.fields)
        primary = next((field.name for field in fields if field.is_primary), None)
        indexes = [param.to_dict() for param in index_params] if index_params else []
        self.collections[collection_name] = {
            "fields": fields,
            "description": schema.description,
            "indexes": indexes,
            "loaded": False,
            "rows": {},
            "primary": primary,
        }
        self.create_calls.append(
            {
                "collection_name": collection_name,
                "schema": schema,
                "field_names": [field.name for field in fields],
                "indexes": indexes,
            }
        )


    def describe_collection(self, collection_name: str, **kwargs) -> dict:
        """按 Milvus 结构返回集合字段描述（name / type / params 等）。"""
        collection = self._require_collection(collection_name)
        fields = [
            {
                "name": field.name,
                "type": field.dtype,
                "params": dict(field.params),
                "is_primary": field.is_primary,
            }
            for field in collection["fields"]
        ]
        return {
            "collection_name": collection_name,
            "description": collection["description"],
            "fields": fields,
        }

    def load_collection(self, collection_name: str, **kwargs) -> None:
        """标记集合为已加载并记录加载调用。"""
        collection = self._require_collection(collection_name)
        collection["loaded"] = True
        self.load_calls.append(collection_name)

    def upsert(self, collection_name: str, data, **kwargs) -> dict:
        """按主键写入或覆盖行（整行替换语义），记录写入参数。"""
        collection = self._require_collection(collection_name)
        rows = data if isinstance(data, list) else [data]
        primary = collection["primary"]
        for row in rows:
            if primary not in row:
                raise KeyError(f"row missing primary key {primary!r}")
            collection["rows"][row[primary]] = copy.deepcopy(row)
        self.upsert_calls.append(
            {"collection_name": collection_name, "rows": copy.deepcopy(rows)}
        )
        return {"upsert_count": len(rows)}

    def get(self, collection_name: str, ids, output_fields=None, **kwargs) -> list[dict]:
        """按主键查询行并按 output_fields 裁剪返回字段。"""
        collection = self._require_loaded(collection_name)
        id_list = ids if isinstance(ids, list) else [ids]
        self.get_calls.append(
            {
                "collection_name": collection_name,
                "ids": list(id_list),
                "output_fields": output_fields,
            }
        )
        rows = [collection["rows"][item] for item in id_list if item in collection["rows"]]
        return [_project_row(row, output_fields) for row in rows]

    def query(
        self,
        collection_name: str,
        filter: str = "",
        output_fields=None,
        ids=None,
        limit=None,
        offset=None,
        order_by=None,
        consistency_level=None,
        **kwargs,
    ) -> list[dict]:
        """执行标量过滤、排序与 offset/limit 分页查询，记录查询参数。"""
        collection = self._require_loaded(collection_name)
        self.query_calls.append(
            {
                "collection_name": collection_name,
                "filter": filter,
                "output_fields": output_fields,
                "limit": limit,
                "offset": offset,
                "order_by": order_by,
                "consistency_level": consistency_level,
                "kwargs": kwargs,
            }
        )
        rows = self._filter_rows(collection, filter, ids)
        rows = self._sort_rows(rows, order_by)
        if offset:
            rows = rows[offset:]
        if limit is not None:
            rows = rows[:limit]
        return [_project_row(row, output_fields) for row in rows]

    def query_iterator(
        self,
        collection_name: str,
        batch_size: int = 1000,
        filter: str = "",
        output_fields=None,
        **kwargs,
    ) -> _FakeQueryIterator:
        """构造标量过滤查询迭代器，记录批大小、过滤表达式与输出字段。"""
        collection = self._require_loaded(collection_name)
        self.query_iterator_calls.append(
            {
                "collection_name": collection_name,
                "batch_size": batch_size,
                "filter": filter,
                "output_fields": output_fields,
                "kwargs": kwargs,
            }
        )
        rows = self._filter_rows(collection, filter)
        projected = [_project_row(row, output_fields) for row in rows]
        return _FakeQueryIterator(projected, batch_size)

    @staticmethod
    def _filter_rows(collection: dict, expression: str, ids=None) -> list[dict]:
        """按过滤表达式（含主键游标范围）与可选主键集合筛选集合行。

        Args:
            collection: 替身集合状态 dict（``rows`` 为主键 → 行）。
            expression: Milvus 标量过滤表达式（空串表示不过滤），支持
                等值条件 ``and`` 连接与末尾 ``<字段> > "<值>"`` 游标条件。
            ids: 可选主键过滤列表。
        Returns:
            命中行列表（写入顺序；游标范围作用于 id 字段）。
        """
        # cursor_match：末尾主键游标条件（生产分页辅助生成的严格大于子句）。
        cursor_match = _CURSOR_CLAUSE.search(expression or "")
        cursor_value = None
        body = expression or ""
        if cursor_match:
            cursor_value = _unescape_quoted(cursor_match.group(2))
            body = expression[: cursor_match.start()].strip()
            if body.startswith("(") and body.endswith(")"):
                body = body[1:-1].strip()
        # conditions：解析出的等值条件（解析器见 milvus_filter_parser）。
        conditions = parse_filter(body) if body else []
        id_list = None if ids is None else (ids if isinstance(ids, list) else [ids])
        rows = []
        for primary_key, row in collection["rows"].items():
            if id_list is not None and primary_key not in id_list:
                continue
            if cursor_value is not None and not str(row.get("id", "")) > cursor_value:
                continue
            if all(row.get(field) == value for field, value in conditions):
                rows.append(row)
        return rows

    @staticmethod
    def _sort_rows(rows: list[dict], order_by) -> list[dict]:
        """按 ``field:asc|desc`` 列表稳定排序（空列表保持原顺序）。"""
        result = list(rows)
        for item in reversed(list(order_by or [])):
            field, _, direction = str(item).partition(":")
            result.sort(
                key=lambda row: row.get(field),
                reverse=direction.lower() == "desc",
            )
        return result

    def delete(self, collection_name: str, filter: str = "", **kwargs) -> dict:
        """按过滤表达式删除集合并内匹配行（记录删除参数）。

        Args:
            collection_name: 集合名。
            filter: Milvus 删除过滤表达式（仅支持等值条件形态）。
            kwargs: 其余未使用的删除参数。
        Returns:
            MilvusClient 形状的删除结果。
        """
        collection = self._require_collection(collection_name)
        matched = self._filter_rows(collection, filter)
        for row in matched:
            collection["rows"].pop(row[collection["primary"]], None)
        self.delete_calls.append({"collection_name": collection_name, "filter": filter})
        return {}

    def _require_collection(self, collection_name: str) -> dict:
        """获取集合状态，不存在时按 Milvus 语义抛错。"""
        if collection_name not in self.collections:
            raise RuntimeError(f"collection not found: {collection_name}")
        return self.collections[collection_name]

    def _require_loaded(self, collection_name: str) -> dict:
        """获取已加载集合状态，集合不存在或未加载时抛错。"""
        collection = self._require_collection(collection_name)
        if not collection["loaded"]:
            raise RuntimeError(f"collection not loaded: {collection_name}")
        return collection


def _project_row(row: dict, output_fields) -> dict:
    """按 output_fields 裁剪返回行；未指定时返回整行深拷贝。"""
    if not output_fields or list(output_fields) == ["*"]:
        return copy.deepcopy(row)
    return {field: copy.deepcopy(row[field]) for field in output_fields if field in row}


# ===========三、装配助手==========
def write_config(
    tmp_path,
    project_id: str = MOCK_PROJECT_ID,
    project_ids: str | None = None,
) -> OntologyConfig:
    """写出临时 INI 并返回本体配置（集合前缀、平台地址与项目 ID 均为假值）。

    Args:
        tmp_path: pytest 临时目录。
        project_id: ``project_id``（旧键，单项目）行取值（可含特殊字符测
            转义）；``project_ids`` 非 None 时不写旧键。
        project_ids: ``project_ids``（新键，逗号分隔）行取值；None 时写
            旧键 ``project_id``。
    Returns:
        读取临时配置的 ``OntologyConfig`` 实例。
    """
    text = "[logger]\nlog_file = logs/app.log\n[ontology]\n"
    text += f"database_name = {MOCK_DATABASE_NAME}\n"
    text += f"platform_base_url = {MOCK_BASE_URL}\n"
    if project_ids is not None:
        text += f"project_ids = {project_ids}\n"
    else:
        text += f"project_id = {project_id}\n"
    text += "indexed_element_types = rule,action,function\n"
    text += f"collection_prefix = {ELEMENT_COLLECTION_PREFIX}\n"
    text += f"ledger_collection_name = {LEDGER_COLLECTION}\n"
    path = tmp_path / "config.ini"
    path.write_text(text, encoding="utf-8")
    return OntologyConfig(str(path))


def make_ledger(tmp_path, project_id: str = MOCK_PROJECT_ID):
    """构造注入内存替身客户端的被测账本与配置。

    Args:
        tmp_path: pytest 临时目录（写配置用）。
        project_id: 配置里的项目 ID（假值）。
    Returns:
        ``(ledger, client, config)`` 三元组。
    """
    config = write_config(tmp_path, project_id=project_id)
    client = FakeMilvusClient()
    return OntologyLedger(config=config, client=client), client, config


def seed_collection(
    client: FakeMilvusClient,
    collection_name: str,
    schema: CollectionSchema,
    rows: list[dict] | None = None,
    loaded: bool = True,
) -> None:
    """向替身直接预置一个集合（不记录创建 / 加载调用）。

    Args:
        client: 替身客户端。
        collection_name: 集合名。
        schema: 集合 Schema。
        rows: 预置元素行列表。
        loaded: 是否直接置为已加载。
    Returns:
        None。
    """
    fields = list(schema.fields)
    primary = next((field.name for field in fields if field.is_primary), None)
    stored = {row[primary]: copy.deepcopy(row) for row in rows or []}
    client.collections[collection_name] = {
        "fields": fields,
        "description": schema.description,
        "indexes": [],
        "loaded": loaded,
        "rows": stored,
        "primary": primary,
    }


def build_model(**overrides) -> dict:
    """构造满足 replace_model 契约的模型数据。

    Args:
        **overrides: 字段覆盖值。
    Returns:
        模型数据字典（id / name / platform_url / revision / element_count / content_hash）。
    """
    model = {
        "id": MOCK_PROJECT_ID,
        "name": "供应链本体",
        "platform_url": MOCK_BASE_URL,
        "revision": 42,
        "element_count": 2,
        "content_hash": "hash-model-001",
    }
    model.update(overrides)
    return model


def build_model_row(**overrides) -> dict:
    """构造完整的模型账本行（含占位向量，供 get_model / mark_failed 预置）。

    Args:
        **overrides: 字段覆盖值。
    Returns:
        含全部账本集合字段的行字典。
    """
    row = {
        "id": MOCK_PROJECT_ID,
        "name": "供应链本体",
        "platform_url": MOCK_BASE_URL,
        "revision": 42,
        "status": "ingested",
        "element_count": 2,
        "content_hash": "hash-model-001",
        "error_msg": "",
        "synced_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "placeholder_vector": [0.0, 0.0],
    }
    row.update(overrides)
    return row


def build_element_row(element_id: str, **overrides) -> dict:
    """构造元素集合的一行（字段与元素集合 Schema 对齐）。

    Args:
        element_id: 元素 ID（主键，同时派生默认值）。
        **overrides: 字段覆盖值。
    Returns:
        元素行字典（含检索文本、载荷与时间戳）。
    """
    row = {
        "id": element_id,
        "model_id": MOCK_PROJECT_ID,
        "element_type": "entity",
        "ref_code": element_id,
        "name": f"元素_{element_id}",
        "enabled": True,
        "parent_id": element_id,
        "search_text": f"检索文本_{element_id}",
        "payload": {"ref": element_id},
        "content_hash": f"hash_{element_id}",
        "timestamp": 1700000000,
    }
    row.update(overrides)
    return row
