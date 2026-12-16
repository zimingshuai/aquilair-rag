"""系统总览端点：Milvus 两个 database 的集合摘要与文档账本知识库统计。

主要 Input：管理后台的 ``GET /api/system/overview`` 请求（经统一管理鉴权）。
主要 Output：§8.3 成功信封 ``{"milvus": {host, port, databases}, "documents":
{knowledge_bases}}``——逐 database 列出集合（字段 / 索引 / 行数），逐知识库
汇总文档总数与各状态计数。

职责边界：本模块只读取与组装总览视图，不修改任何存储；Milvus 摘要经
``MilvusClient`` 只读查询，文档统计委托 ``sources.documents.document_ledger``
（``list_knowledge_bases`` + ``get_documents_by_kb``）。连接/查询失败记录
中文定界日志并返回 500 信封，不吞异常返回半截数据。
"""

from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pymilvus import DataType, MilvusClient

from api.envelope import error, ok
from base.config import Config
from base.create_logger import logger
from sources.ontology.config import OntologyConfig
from sources.documents.document_ledger import document_ledger


# ===========一、模块常量==========
# config / ontology_config：全局配置单例（导入期即 fail-fast 校验配置）。
config = Config()
ontology_config = OntologyConfig()
# OVERVIEW_DOCUMENT_STATUSES：总览文档状态计数键全集（缺省计数补 0）。
OVERVIEW_DOCUMENT_STATUSES = ("pending", "ingested", "failed", "deleted")


# ===========二、可替换依赖获取==========
def _get_milvus_client(host: str, port: int, db_name: str) -> Any:
    """按连接参数构造 MilvusClient（测试替换本函数注入替身）。

    Args:
        host: Milvus 主机地址（来自 ``Config.MILVUS_HOST``）。
        port: Milvus 端口（来自 ``Config.MILVUS_PORT``）。
        db_name: 目标 database 名（文档库或本体库配置）。
    Returns:
        已绑定目标 database 的 ``MilvusClient``（或替身）。
    """
    return MilvusClient(uri=f"http://{host}:{port}", db_name=db_name)


def _get_document_ledger():
    """获取文档账本单例（测试替换本函数注入替身）。

    Returns:
        ``DocumentLedger`` 单例。
    """
    return document_ledger


# ===========三、Milvus 集合摘要==========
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
    # stats：集合统计信息（row_count 可能为字符串，统一转 int）。
    stats = client.get_collection_stats(collection_name) or {}
    return {
        "name": collection_name,
        "row_count": int(stats.get("row_count", 0)),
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
    client = _get_milvus_client(host, port, db_name)
    collections = [
        _describe_collection(client, collection_name)
        for collection_name in client.list_collections()
    ]
    return {"name": db_name, "collections": collections}


# ===========四、文档账本总览==========
def _documents_overview(ledger: Any) -> dict:
    """汇总全部知识库的文档总数与各状态计数。

    Args:
        ledger: 文档账本实例（或测试替身）。
    Returns:
        ``{knowledge_bases: [{knowledge_id, description, document_count,
        by_status}]}``；by_status 键全集为 ``OVERVIEW_DOCUMENT_STATUSES``。
    """
    knowledge_bases: list[dict] = []
    for knowledge_base in ledger.list_knowledge_bases():
        kb_id = knowledge_base.get("knowledge_id") or knowledge_base.get("id")
        documents = ledger.get_documents_by_kb(kb_id)
        by_status = {status: 0 for status in OVERVIEW_DOCUMENT_STATUSES}
        for document in documents:
            status = document.get("status")
            if status in by_status:
                by_status[status] += 1
        knowledge_bases.append(
            {
                "knowledge_id": kb_id,
                "description": knowledge_base.get("description", ""),
                "document_count": len(documents),
                "by_status": by_status,
            }
        )
    return {"knowledge_bases": knowledge_bases}


# ===========五、路由装配与端点==========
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
        """查看 Milvus 两库集合摘要与文档知识库统计。

        Returns:
            成功信封携带 ``{milvus: {host, port, databases}, documents:
            {knowledge_bases}}``；Milvus 连接或查询失败返回 500 信封。
        """
        try:
            host = config.MILVUS_HOST
            port = int(config.MILVUS_PORT)
            # database_names：文档库与本体库两个配置的 database 名。
            database_names = (
                config.MILVUS_DATABASE_NAME,
                ontology_config.DATABASE_NAME,
            )
            databases = [
                _database_overview(host, port, db_name)
                for db_name in database_names
            ]
            documents = _documents_overview(_get_document_ledger())
        except Exception:
            logger.exception("====系统总览查询失败==: Milvus 总览数据获取异常")
            return error(500, "系统总览查询失败，请检查 Milvus 可用性")
        return ok(
            {
                "milvus": {"host": host, "port": port, "databases": databases},
                "documents": documents,
            }
        )

    return router
