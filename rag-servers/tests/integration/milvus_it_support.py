"""真实 Milvus 集成测试公共辅助：配置解析、连接、调用记录与临时命名。

主要 Input：环境变量 ``RAG_RUN_MILVUS_INTEGRATION`` /
``RAG_INTEGRATION_CONFIG_FILE``，以及真实 ``config.ini`` 中的 Milvus 连接参数
与本体配置（database 名、度量方式等）。
主要 Output：指向真实 Milvus 的 ``MilvusClient`` 与调用记录代理、随机
``zz_it_*`` 临时集合名、本体元素临时行构造与资源清理函数。

``tests/conftest.py`` 会把 ``RAG_CONFIG_FILE`` 改写为测试伪造配置；开启集成
测试时优先读 ``RAG_INTEGRATION_CONFIG_FILE``，其次读未被改写的
``RAG_CONFIG_FILE``，最后回退项目根目录真实的 ``config.ini``。
"""

import hashlib
import os
import uuid

from base.config import Config, OntologyConfig
from base.config_constants import (
    CONFIG_FILE_ENV,
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
)
from pymilvus import MilvusClient
from vector_store.collection import DENSE_DIM


# ===========一、配置与跳过条件==========
# TEST_CONFIG_PATH：tests/conftest.py 注入的伪造测试配置绝对路径（用于识别改写）。
TEST_CONFIG_PATH = os.path.abspath(
    os.path.join(PROJECT_ROOT, "tests", "config.test.ini")
)
# INTEGRATION_SKIP_REASON：未开启真实 Milvus 集成回归时的跳过说明。
INTEGRATION_SKIP_REASON = (
    "需要 RAG_RUN_MILVUS_INTEGRATION=1 且可通过 config.ini / "
    "RAG_INTEGRATION_CONFIG_FILE 访问真实 Milvus"
)


def integration_enabled() -> bool:
    """判断是否显式开启真实 Milvus 集成回归。

    Returns:
        环境变量 ``RAG_RUN_MILVUS_INTEGRATION`` 等于 ``"1"`` 时返回 True。
    """
    return os.getenv("RAG_RUN_MILVUS_INTEGRATION") == "1"


def resolve_config_path() -> str:
    """解析集成测试使用的真实配置文件路径。

    Returns:
        优先 ``RAG_INTEGRATION_CONFIG_FILE``；其次未被 conftest 改写的
        ``RAG_CONFIG_FILE``；否则回退项目根目录真实 ``config.ini``。
    """
    explicit = os.getenv("RAG_INTEGRATION_CONFIG_FILE", "").strip()
    if explicit:
        return explicit
    env_path = os.getenv(CONFIG_FILE_ENV, "").strip()
    if env_path and os.path.abspath(env_path) != TEST_CONFIG_PATH:
        return env_path
    return DEFAULT_CONFIG_PATH


def load_configs() -> tuple[Config, OntologyConfig]:
    """按解析出的真实配置文件构造服务配置与本体配置。

    Returns:
        二元组 ``(Config, OntologyConfig)``，字段全部来自真实配置文件。
    Raises:
        ValueError: 配置文件校验不通过时透传构造异常。
    """
    config_path = resolve_config_path()
    return Config(config_file=config_path), OntologyConfig(config_file=config_path)


def connect_milvus(config: Config, ontology_config: OntologyConfig) -> MilvusClient:
    """连接真实 Milvus 的目标 database。

    Args:
        config: 服务配置（取 Milvus 主机与端口）。
        ontology_config: 本体配置（取目标 database 名）。
    Returns:
        已连接的 ``MilvusClient``。
    """
    return MilvusClient(
        uri=f"http://{config.MILVUS_HOST}:{config.MILVUS_PORT}",
        db_name=ontology_config.DATABASE_NAME,
        timeout=10,
    )


def close_quietly(client) -> None:
    """关闭客户端（忽略关闭阶段异常，避免掩盖测试主失败）。

    Args:
        client: 待关闭的客户端对象。
    Returns:
        None。
    """
    close = getattr(client, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


# ===========二、调用记录代理==========
class RecordingMilvusClient:
    """代理真实 ``MilvusClient`` 并记录读/写调用的完整关键字参数。

    Input:
        inner: 真实 ``MilvusClient`` 实例。
    Return:
        所有未显式包装的方法经 ``__getattr__`` 透传；``query`` /
        ``query_iterator`` / ``hybrid_search`` / ``search`` / ``get`` /
        ``upsert`` / ``delete`` 调用记录到 ``calls`` 列表后透传执行。
    """

    def __init__(self, inner) -> None:
        """保存真实客户端并初始化调用记录。

        Args:
            inner: 真实 ``MilvusClient`` 实例。
        Returns:
            None。
        """
        self._inner = inner
        self.calls: list[dict] = []

    def __getattr__(self, name: str):
        """把未包装的属性/方法访问透传给真实客户端。

        Args:
            name: 属性或方法名。
        Returns:
            真实客户端上的同名属性或绑定方法。
        """
        return getattr(self._inner, name)

    def _record(self, method_name: str, kwargs: dict) -> None:
        """记录一次方法调用（方法名 + 全部关键字参数）。

        Args:
            method_name: 被调用的客户端方法名。
            kwargs: 调用关键字参数字典。
        Returns:
            None。
        """
        self.calls.append({"name": method_name, **kwargs})

    def query(self, **kwargs):
        """记录并透传 ``query`` 调用。"""
        self._record("query", kwargs)
        return self._inner.query(**kwargs)

    def query_iterator(self, **kwargs):
        """记录并透传 ``query_iterator`` 调用。"""
        self._record("query_iterator", kwargs)
        return self._inner.query_iterator(**kwargs)

    def hybrid_search(self, **kwargs):
        """记录并透传 ``hybrid_search`` 调用。"""
        self._record("hybrid_search", kwargs)
        return self._inner.hybrid_search(**kwargs)

    def search(self, **kwargs):
        """记录并透传 ``search`` 调用。"""
        self._record("search", kwargs)
        return self._inner.search(**kwargs)

    def get(self, **kwargs):
        """记录并透传 ``get`` 调用。"""
        self._record("get", kwargs)
        return self._inner.get(**kwargs)

    def upsert(self, **kwargs):
        """记录并透传 ``upsert`` 调用。"""
        self._record("upsert", kwargs)
        return self._inner.upsert(**kwargs)

    def delete(self, **kwargs):
        """记录并透传 ``delete`` 调用。"""
        self._record("delete", kwargs)
        return self._inner.delete(**kwargs)

    def calls_named(self, method_name: str) -> list[dict]:
        """返回指定方法名的全部已记录调用。

        Args:
            method_name: 客户端方法名。
        Returns:
            该方法的调用记录列表（按调用先后顺序）。
        """
        return [call for call in self.calls if call["name"] == method_name]


# ===========三、临时命名与测试数据==========
def temp_collection_name() -> str:
    """生成随机 ``zz_it_*`` 临时集合名。

    Returns:
        形如 ``zz_it_<12位十六进制>`` 的临时集合名。
    """
    return f"zz_it_{uuid.uuid4().hex[:12]}"


def temp_ledger_name() -> str:
    """生成随机 ``zz_it_ledger_*`` 临时账本集合名。

    Returns:
        形如 ``zz_it_ledger_<12位十六进制>`` 的临时账本集合名。
    """
    return f"zz_it_ledger_{uuid.uuid4().hex[:12]}"


def temp_project_id() -> str:
    """生成测试用随机项目 ID（不作为生产项目写入任何配置）。

    Returns:
        形如 ``it_project_<12位十六进制>`` 的随机项目 ID。
    """
    return f"it_project_{uuid.uuid4().hex[:12]}"


def dense_vector(marker: int, dim: int = DENSE_DIM) -> list[float]:
    """构造仅一个维度为 1 的确定性稠密向量。

    Args:
        marker: 置 1 的维度下标（按维度取模）。
        dim: 稠密向量维度；默认与集合规格 ``DENSE_DIM`` 一致。
    Returns:
        长度为 ``dim`` 的稠密向量列表。
    """
    vector = [0.0] * dim
    vector[marker % dim] = 1.0
    return vector


def ontology_element_row(
    project_id: str,
    key: str,
    marker: int,
    sparse_token: int,
    name: str | None = None,
) -> dict:
    """构造一行满足本体元素集合契约（13 字段无 BM25 规格）的测试行。

    Args:
        project_id: 所属项目 ID（写入 model_id）。
        key: 元素引用码（同时参与主键拼接）。
        marker: 稠密向量置 1 维度下标。
        sparse_token: 稀疏向量词元索引（值为 1.0）。
        name: 元素名称；缺省使用 ``元素-<key>``。
    Returns:
        可直接交给 ``OntologyStore.upsert`` 的完整元素行字典。
    """
    element_id = f"{project_id}:rule:{key}"
    label = name or f"元素-{key}"
    return {
        "id": element_id,
        "dense_vector": dense_vector(marker),
        "sparse_vector": {sparse_token: 1.0},
        "element_type": "rule",
        "ref_code": key,
        "name": label,
        "enabled": True,
        "model_id": project_id,
        "parent_id": element_id,
        "search_text": f"规则：{label}（{key}）",
        "payload": {"refCode": key, "name": label},
        "content_hash": hashlib.sha256(element_id.encode("utf-8")).hexdigest(),
        "timestamp": 1_700_000_000,
    }


def query_request_consistency(
    call: dict,
    collection_name: str,
    client,
    db_name: str = "",
) -> dict:
    """按 pymilvus 真实请求构造还原一次 query 调用的线级一致性字段。

    Args:
        call: ``RecordingMilvusClient`` 记录的 query 调用字典（含 ``name``）。
        collection_name: 目标集合名（用于一致性时间戳解析）。
        client: 真实 Milvus 客户端（或记录代理，读取连接 server_address）。
        db_name: Milvus database 名（用于一致性时间戳缓存键）。
    Returns:
        含 ``use_default_consistency`` / ``consistency_level`` /
        ``guarantee_timestamp`` 的请求字段字典（来自实际生成的 QueryRequest）。
    """
    from pymilvus.client import ts_utils
    from pymilvus.client.prepare import Prepare

    query_kwargs = dict(call)
    query_kwargs.pop("name", None)
    collection = query_kwargs.pop("collection_name", collection_name)
    expression = query_kwargs.pop("filter", "")
    output_fields = query_kwargs.pop("output_fields", None)
    partition_names = query_kwargs.pop("partition_names", None)
    inner = getattr(client, "_inner", client)
    connection = inner._get_connection()
    use_default = ts_utils.construct_guarantee_ts(
        collection,
        query_kwargs,
        getattr(connection, "server_address", ""),
        db_name,
    )
    request = Prepare.query_request(
        collection,
        expression,
        output_fields,
        partition_names,
        use_default_consistency=use_default,
        **query_kwargs,
    )
    return {
        "use_default_consistency": request.use_default_consistency,
        "consistency_level": request.consistency_level,
        "guarantee_timestamp": request.guarantee_timestamp,
    }


def drop_collections_quietly(client, *names: str) -> None:
    """尽力删除多个临时集合（用于 finally 清理，逐集合忽略异常）。

    Args:
        client: 真实 ``MilvusClient`` 实例。
        names: 待删除的临时集合名。
    Returns:
        None。
    """
    for name in names:
        if not name:
            continue
        try:
            if client.has_collection(name):
                client.drop_collection(name)
        except Exception:
            pass
