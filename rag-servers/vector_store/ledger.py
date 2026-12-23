"""通用 Milvus 占位向量账本基类：集合生命周期与字段一致性校验。

主要 Input：账本集合名、Milvus 连接参数（database / host / port / 可选
timeout）、可选注入客户端与日志记录器；子类提供的字段定义与标量索引钩子。
主要 Output：可复用的账本集合就绪能力（惰性建客户端、建集合、字段漂移
校验、加载集合）与按输出白名单裁剪行的静态方法。

设计约束（Milvus 事实限制）：Milvus 集合必须至少有一个向量字段——账本集合
的 ``placeholder_vector`` 仅用于满足该约束，永不用于检索，写入时固定
``[0.0, 0.0]`` 并建 FLAT + IP 索引（稠密向量维度服务端要求 2~32768）。
"""

import threading
from typing import Any

from base.dotenv_guard import block_dotenv_autoload as _block_dotenv_autoload  # noqa: F401
from pymilvus import CollectionSchema, DataType, FieldSchema, MilvusClient
from pymilvus.milvus_client.index import IndexParams

from base.create_logger import logger as default_logger
from vector_store.collection import SCALAR_INDEX_TYPE


# ===========一、模块常量==========
# PLACEHOLDER_*：占位向量字段——仅满足「集合必须至少有一个向量字段」约束。
PLACEHOLDER_VECTOR_FIELD = "placeholder_vector"
PLACEHOLDER_VECTOR_DIM = 2
PLACEHOLDER_INDEX_TYPE = "FLAT"
PLACEHOLDER_METRIC_TYPE = "IP"
# PLACEHOLDER_COLLECTION_DESCRIPTION：账本集合说明文本（建集合时写入）。
PLACEHOLDER_COLLECTION_DESCRIPTION = "ledger (placeholder vector only)"
# LEDGER_READ_CONSISTENCY_LEVEL：账本读操作一致性级别（写后立即可读，避免轮询/对账读旧值）。
LEDGER_READ_CONSISTENCY_LEVEL = "Strong"


# ===========二、占位向量字段构造==========
def build_placeholder_field() -> FieldSchema:
    """构造账本集合的占位向量字段定义（2 维 FLOAT_VECTOR）。

    Returns:
        名为 ``placeholder_vector``、维度固定 2 的 ``FieldSchema``。
    """
    return FieldSchema(
        name=PLACEHOLDER_VECTOR_FIELD,
        dtype=DataType.FLOAT_VECTOR,
        dim=PLACEHOLDER_VECTOR_DIM,
    )


# ===========三、占位向量账本基类==========
class MilvusLedgerBase:
    """Milvus 占位向量账本的公共基类（集合生命周期与字段校验）。

    Input:
        collection_name: 账本集合名。
        database: Milvus database 名（连接目标库）。
        host: Milvus 主机地址。
        port: Milvus 服务端口。
        client: 可选注入的 MilvusClient 替身；None 时首次使用惰性创建。
        timeout: 可选客户端超时秒数；None 时构造客户端不传 timeout。
        logger: 可选日志记录器；None 时使用项目默认日志器。
    Return:
        子类通过 ``ensure_collection`` 获得幂等建集合/校验/加载能力，并
        实现 ``_fields_definition`` 等钩子声明本账本的字段与索引规格。
    """

    def __init__(
        self,
        collection_name: str,
        database: str,
        host: str,
        port: int,
        client: Any | None = None,
        timeout: int | None = None,
        logger: Any | None = None,
    ) -> None:
        """保存连接参数与注入客户端（不预先连接 Milvus）。

        Args:
            collection_name: 账本集合名。
            database: Milvus database 名。
            host: Milvus 主机地址。
            port: Milvus 服务端口。
            client: 可选注入的 MilvusClient 替身；None 表示惰性创建。
            timeout: 可选客户端超时秒数；None 表示不传 timeout。
            logger: 可选日志记录器；None 时使用项目默认日志器。
        Returns:
            None。
        """
        # collection_name：账本集合名（子类对外仍可经该属性读取）。
        self.collection_name = collection_name
        # _database / _host / _port / _timeout：惰性创建客户端所需连接参数。
        self._database = database
        self._host = host
        self._port = port
        self._timeout = timeout
        # _client：注入的 Milvus 客户端或测试替身；None 表示尚未创建。
        self._client = client
        # _client_lock：并发首次使用时惰性创建客户端的互斥锁。
        self._client_lock = threading.Lock()
        # logger：日志记录器（默认取项目统一日志器）。
        self.logger = logger if logger is not None else default_logger

    def _get_client(self) -> Any:
        """获取 Milvus 客户端（注入优先，缺省按连接参数惰性创建）。

        Returns:
            注入的客户端替身或真实 ``MilvusClient`` 实例。
        Raises:
            Exception: 客户端创建失败时透传客户端异常。
        """
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    # client_kwargs：连接参数（timeout 仅在显式配置时传入）。
                    client_kwargs: dict[str, Any] = {
                        "uri": f"http://{self._host}:{self._port}",
                        "db_name": self._database,
                    }
                    if self._timeout is not None:
                        client_kwargs["timeout"] = self._timeout
                    self._client = MilvusClient(**client_kwargs)
        return self._client

    def _fields_definition(self) -> list[FieldSchema]:
        """返回本账本集合的完整字段定义列表（含占位向量字段）。

        Returns:
            字段定义列表（顺序即建表顺序）。
        Raises:
            NotImplementedError: 子类未实现该抽象钩子时抛出。
        """
        raise NotImplementedError("子类必须实现 _fields_definition 返回账本字段列表")

    def _ledger_scalar_index_fields(self) -> tuple[str, ...]:
        """返回本账本需要建标量倒排索引的字段名元组（默认无）。

        Returns:
            标量索引字段名元组。
        """
        return ()

    def _ledger_consistency_level(self) -> str | None:
        """返回本账本集合的显式一致性级别（默认 None 表示用 Milvus 默认）。

        Returns:
            一致性级别字符串或 None。
        """
        return None

    def ensure_collection(self) -> None:
        """确保账本集合存在且字段与定义一致，并加载集合（幂等）。

        集合不存在时按子类字段定义建表，并以占位向量 FLAT+IP 索引与
        子类声明的标量倒排索引一并创建；已存在时校验字段名、dtype 与
        FLOAT_VECTOR 维度；最后加载集合（load 幂等）。

        Returns:
            None。
        Raises:
            RuntimeError: 现存集合字段名集合、字段 dtype 或向量维度与
                定义不一致时抛出（提示删除集合重建）。
            Exception: Milvus 查询、建集合、建索引或加载失败时透传。
        """
        client = self._get_client()
        if not client.has_collection(self.collection_name):
            #   1. 集合不存在：构造索引参数与 Schema 后一次建表。
            index_params = IndexParams()
            index_params.add_index(
                field_name=PLACEHOLDER_VECTOR_FIELD,
                index_type=PLACEHOLDER_INDEX_TYPE,
                metric_type=PLACEHOLDER_METRIC_TYPE,
            )
            for field_name in self._ledger_scalar_index_fields():
                index_params.add_index(
                    field_name=field_name, index_type=SCALAR_INDEX_TYPE
                )
            schema = CollectionSchema(
                self._fields_definition(),
                description=PLACEHOLDER_COLLECTION_DESCRIPTION,
            )
            create_kwargs: dict[str, Any] = {
                "collection_name": self.collection_name,
                "schema": schema,
                "index_params": index_params,
            }
            consistency_level = self._ledger_consistency_level()
            if consistency_level is not None:
                create_kwargs["consistency_level"] = consistency_level
            client.create_collection(**create_kwargs)
            self.logger.info("====Milvus 账本集合创建完成==: %s", self.collection_name)
        else:
            #   2. 集合已存在：以 describe_collection 返回字段为基准校验。
            info = client.describe_collection(self.collection_name)
            self._check_schema_fields(self.collection_name, info.get("fields", []))
        #   3. 加载集合（幂等：已加载时服务端直接返回）。
        client.load_collection(self.collection_name)
        self.logger.info("====Milvus 账本集合准备完成==: %s", self.collection_name)

    def _check_schema_fields(
        self, collection_name: str, existing_fields: list[dict]
    ) -> None:
        """校验现存账本集合字段名、dtype 与向量维度与定义一致。

        Args:
            collection_name: 账本集合名（用于错误消息定位）。
            existing_fields: ``describe_collection`` 返回的字段描述列表。
        Returns:
            None。
        Raises:
            RuntimeError: 缺少字段、多出字段、字段 dtype 漂移或
                FLOAT_VECTOR 维度漂移时抛出（提示删除集合重建）。
        """
        # existing_by_name：现存字段名 → 字段描述 dict。
        existing_by_name = {field["name"]: field for field in existing_fields}
        # expected_fields：账本定义字段列表（校验基准）。
        expected_fields = self._fields_definition()
        expected_names = [field.name for field in expected_fields]
        missing = sorted(set(expected_names) - existing_by_name.keys())
        extra = sorted(existing_by_name.keys() - set(expected_names))
        if missing or extra:
            raise RuntimeError(
                f"Milvus 账本集合 {collection_name} 字段与定义不一致："
                f"缺少的字段={missing}，多出的字段={extra}；请删除集合重建"
            )
        for definition in expected_fields:
            existing_field = existing_by_name[definition.name]
            existing_type = existing_field["type"]
            if existing_type != definition.dtype:
                raise RuntimeError(
                    f"Milvus 账本集合 {collection_name} 字段 {definition.name} "
                    f"类型与定义不一致（现存 {getattr(existing_type, 'name', existing_type)}，"
                    f"定义 {definition.dtype.name}）；请删除集合重建"
                )
            if definition.dtype != DataType.FLOAT_VECTOR:
                continue
            # 向量字段额外校验维度与定义一致（账本占位向量固定 2 维）。
            expected_dim = getattr(definition, "dim", None)
            if expected_dim is None:
                expected_dim = definition.params.get("dim")
            existing_dim = (existing_field.get("params") or {}).get("dim")
            if existing_dim != expected_dim:
                raise RuntimeError(
                    f"Milvus 账本集合 {collection_name} 字段 {definition.name} "
                    f"维度与定义不一致（现存 dim={existing_dim}，定义 "
                    f"dim={expected_dim}）；请删除集合重建"
                )

    @staticmethod
    def _project_row(row: dict, fields: tuple[str, ...]) -> dict:
        """按输出字段白名单裁剪一行结果（只保留契约字段）。

        Args:
            row: Milvus 查询返回的原始行字典。
            fields: 需要保留的输出字段元组。
        Returns:
            仅含白名单字段的新字典。
        """
        return {field: row.get(field) for field in fields}


# ===========四、模块调试入口==========
if __name__ == "__main__":
    # demo_ledger：最小子类实例（用于观察占位向量定义与字段校验行为，不连服务）。
    class _DemoLedger(MilvusLedgerBase):
        """最小账本子类：仅用于模块自验的字段定义。"""

        def _fields_definition(self) -> list[FieldSchema]:
            return [
                FieldSchema(
                    name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=16
                ),
                build_placeholder_field(),
            ]

    demo_ledger = _DemoLedger(
        collection_name="demo_ledger",
        database="demo_db",
        host="127.0.0.1",
        port=19530,
    )
    demo_fields = [
        {"name": "id", "type": DataType.VARCHAR, "params": {"max_length": 16}},
        {
            "name": PLACEHOLDER_VECTOR_FIELD,
            "type": DataType.FLOAT_VECTOR,
            "params": {"dim": PLACEHOLDER_VECTOR_DIM},
        },
    ]
    demo_ledger._check_schema_fields("demo_ledger", demo_fields)
    projected = demo_ledger._project_row(
        {"id": "row-1", "extra": "ignored"},
        ("id", "placeholder_vector"),
    )
    print(projected)
