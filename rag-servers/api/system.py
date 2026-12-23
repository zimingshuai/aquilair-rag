"""系统总览端点：Milvus 本体库的集合摘要与本体账本项目统计。

主要 Input：管理后台的 ``GET /api/system/overview`` 请求（经统一管理鉴权）。
主要 Output：统一信封 ``{"milvus": {host, port, databases}, "ontology":
{projects}}``——列出本体 database 下各集合（字段 / 索引 / 行数），并逐项目
汇总同步状态、入库元素数与修订号。

职责边界：本模块只读取与组装总览视图，不修改任何存储；Milvus 摘要经
``MilvusClient`` 只读查询，项目统计委托 ``vector_store/ontology_ledger``
（``list_models``）。连接/查询失败记录中文定界日志并返回 500 信封，不吞
异常返回半截数据。
"""

import threading
from collections.abc import Callable
from typing import Any

from base.dotenv_guard import block_dotenv_autoload as _block_dotenv_autoload  # noqa: F401
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pymilvus import DataType, MilvusClient

from api.envelope import error, ok
from base.config import shared_config, shared_ontology_config
from base.create_logger import logger
from base.token_expiry import token_expiry_status
from vector_store.collection import MILVUS_READ_CONSISTENCY_LEVEL
from vector_store.ontology_ledger import OntologyLedger


# ===========一、模块常量与可替换依赖==========
# config / ontology_config：共享配置实例（热加载后原地刷新）。
config = shared_config()
ontology_config = shared_ontology_config()
# _ledger：本体账本单例（首次使用时构造；None 表示未构造）。
_ledger: OntologyLedger | None = None
# _ledger_lock：账本单例首次构造的互斥锁（双重检查锁，避免并发重复构造）。
_ledger_lock = threading.Lock()


def _get_milvus_client(
    host: str, port: int, db_name: str, timeout: float | None = None
) -> Any:
    """按连接参数构造 MilvusClient（测试替换本函数注入替身）。

    Args:
        host: Milvus 主机地址（来自 ``Config.MILVUS_HOST``）。
        port: Milvus 端口（来自 ``Config.MILVUS_PORT``）。
        db_name: 目标 database 名（本体库配置）。
        timeout: 客户端连接与请求超时（秒）；None 表示用 MilvusClient 默认值。
    Returns:
        已绑定目标 database 的 ``MilvusClient``（或替身）。
    """
    return MilvusClient(uri=f"http://{host}:{port}", db_name=db_name, timeout=timeout)


def _get_ledger() -> OntologyLedger:
    """获取本体账本单例（双重检查锁，测试替换本函数注入替身）。

    Returns:
        ``OntologyLedger`` 单例。
    """
    global _ledger
    if _ledger is None:
        with _ledger_lock:
            if _ledger is None:
                _ledger = OntologyLedger()
    return _ledger


# ===========二、Milvus 集合摘要==========
def _dtype_name(dtype: Any) -> str:
    """把 DataType 枚举或整数编码转换为可读类型名。

    Args:
        dtype: 字段类型（``DataType`` 枚举或其整数值）。
    Returns:
        类型名称字符串（如 ``VARCHAR`` / ``FLOAT_VECTOR``）。
    """
    name = getattr(dtype, "name", None)
    if name is not None:
        return str(name)
    try:
        return DataType(dtype).name
    except ValueError:
        return str(dtype)


def _describe_indexes(client: Any, collection_name: str) -> list[dict]:
    """读取集合全部索引的字段名、索引类型与度量类型。

    Args:
        client: MilvusClient 或测试替身。
        collection_name: 目标集合名。
    Returns:
        索引摘要字典列表（``field_name/index_type/metric_type``）。
    """
    summaries: list[dict] = []
    for index_name in client.list_indexes(collection_name):
        # index_info：单索引描述（含字段名、索引类型与度量类型）。
        index_info = client.describe_index(collection_name, index_name)
        summaries.append(
            {
                "field_name": index_info.get("field_name"),
                "index_type": index_info.get("index_type"),
                "metric_type": index_info.get("metric_type"),
            }
        )
    return summaries


def _describe_collection(client: Any, collection_name: str) -> dict:
    """读取单个集合的字段、索引与行数摘要。

    Args:
        client: MilvusClient 或测试替身。
        collection_name: 目标集合名。
    Returns:
        ``{name, row_count, fields, indexes}``；字段项含
        ``name/type/max_length/dim``，索引项见 ``_describe_indexes``。
    """
    collection_info = client.describe_collection(collection_name)
    fields: list[dict] = []
    for field in collection_info.get("fields", []):
        # params：字段附加参数（VARCHAR 长度、向量维度等）。
        params = field.get("params") or {}
        fields.append(
            {
                "name": field.get("name"),
                "type": _dtype_name(field.get("type")),
                "max_length": params.get("max_length"),
                "dim": params.get("dim"),
            }
        )
    # 先确保目标集合已加载：未加载集合执行 query(count(*)) 会失败，
    # 加载异常直接上抛由总览端点返回 500 信封并记录中文日志。
    try:
        client.load_collection(collection_name)
    except Exception:
        logger.exception(
            "====系统总览集合加载失败==: 集合 %s 加载失败，无法执行 count(*)",
            collection_name,
        )
        raise
    # rows：服务端 count(*) 强一致计数结果（不受未 compaction 旧版本影响）。
    rows = client.query(
        collection_name=collection_name,
        filter="",
        output_fields=["count(*)"],
        consistency_level=MILVUS_READ_CONSISTENCY_LEVEL,
    )
    # row_count：count(*) 返回值（可能为字符串，统一转 int；无行记 0）。
    row_count = int(rows[0].get("count(*)") or 0) if rows else 0
    return {
        "name": collection_name,
        "row_count": row_count,
        "fields": fields,
        "indexes": _describe_indexes(client, collection_name),
    }


def _database_overview(host: str, port: int, db_name: str) -> dict:
    """汇总单个 database 下全部集合的摘要。

    Args:
        host: Milvus 主机地址。
        port: Milvus 端口。
        db_name: 目标 database 名。
    Returns:
        ``{name, collections}``（collections 逐集合摘要）。
    """
    client = _get_milvus_client(
        host, port, db_name, timeout=ontology_config.TIMEOUT_SECONDS
    )
    try:
        collections = [
            _describe_collection(client, collection_name)
            for collection_name in client.list_collections()
        ]
    finally:
        # 关闭每次总览查询创建的客户端连接，避免长生命周期进程连接泄漏。
        close = getattr(client, "close", None)
        if callable(close):
            close()
    return {"name": db_name, "collections": collections}


# ===========三、本体账本项目统计==========
def _projects_overview(ledger: Any) -> dict:
    """汇总全部本体项目的同步状态、入库元素数与修订号。

    Args:
        ledger: 本体账本实例（或测试替身）。
    Returns:
        ``{projects: [{project_id, status, element_count, revision, error,
        synced_at}]}``。
    """
    projects: list[dict] = []
    for row in ledger.list_models():
        projects.append(
            {
                "project_id": str(row.get("id") or ""),
                "status": str(row.get("status") or ""),
                "element_count": int(row.get("element_count") or 0),
                "revision": int(row.get("revision") or 0),
                "error": str(row.get("error_msg") or ""),
                "synced_at": row.get("synced_at"),
            }
        )
    return {"projects": projects}


# ===========四、路由装配与端点==========
def create_system_router(require_admin: Callable[[], None]) -> APIRouter:
    """构建系统总览路由并统一挂载管理鉴权依赖。

    Args:
        require_admin: 管理鉴权 FastAPI 依赖（来自 ``api.admin``）。
    Returns:
        已挂 ``GET /api/system/overview`` 的路由器（由 ``create_admin_app`` 装配）。
    """
    # router：端点统一携带鉴权依赖的管理路由器。
    router = APIRouter(dependencies=[Depends(require_admin)])

    @router.get("/api/system/overview", response_model=None)
    def get_system_overview() -> dict | JSONResponse:
        """查看 Milvus 本体库集合摘要与本体项目同步统计。

        Returns:
            成功信封携带 ``{milvus: {host, port, databases}, ontology:
            {projects}}``；Milvus 连接或查询失败返回 500 信封。
        """
        try:
            host = config.MILVUS_HOST
            port = int(config.MILVUS_PORT)
            # database：本体知识库所在的 Milvus database。
            database = _database_overview(host, port, ontology_config.DATABASE_NAME)
            ontology = _projects_overview(_get_ledger())
        except Exception:
            logger.exception("====系统总览查询失败==: Milvus 总览数据获取异常")
            return error(500, "系统总览查询失败，请检查 Milvus 可用性")
        return ok(
            {
                "milvus": {"host": host, "port": port, "databases": [database]},
                "ontology": {
                    **ontology,
                    "metadata_token": token_expiry_status(
                        getattr(ontology_config, "API_TOKEN", ""),
                        int(getattr(ontology_config, "TOKEN_EXPIRY_WARN_SECONDS", 0)),
                    ),
                },
            }
        )

    return router
