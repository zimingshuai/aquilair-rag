"""本体元数据管理端点：触发同步、查询模型状态与列举/查询单个元素。

主要 Input：管理后台的 HTTP 请求——本体同步触发（可选 force）、模型状态
查询（可选 include_snapshot）、元素列举（类型 / 关键字 / 停用开关 / 条数
上限）与单元素引用码。
主要 Output：§8.3 统一信封——同步触发回执、本体模型行、精简元素列表与
元素全量账本行。

职责边界：本模块只做鉴权透传、参数校验、信封组装与编排委托——本体同步
的唯一写入链路是 ``ontology/indexer.py``（拉取→校验→编码→写 Milvus→写
账本），管理接口只投递同步意图并立即返回；模型与元素读取全部委托
``storage/postgres_ontology`` 账本。查询失败返回明确错误码并记日志，
不吞异常返回空数据冒充成功。

并发模型：全部端点为同步 ``def``（FastAPI 自动放入线程池）。触发式同步
把 ``OntologyIndexer.sync`` 放进后台守护线程后立即返回，进度经模型状态
端点轮询；``_ONTOLOGY_SYNC_LOCK`` 保证本进程至多一轮触发式同步——后台
线程里拿不到 indexer 实例锁时异常传不回 HTTP 调用方，因此路由层先用
本模块锁做非阻塞判定，重复触发直接 409。
"""

import threading
from collections.abc import Callable

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from api.envelope import error, ok
from base.create_logger import logger
from ontology.config import OntologyConfig
from ontology.indexer import OntologyIndexer
from ontology.schema import ELEMENT_TYPES
from storage.postgres_ontology import OntologyLedger


# ===========一、模块常量==========
# ontology_config：本体配置单例（导入期即 fail-fast 校验 config.ini [ontology] 段）。
ontology_config = OntologyConfig()
# _ONTOLOGY_SYNC_LOCK：本进程触发式同步互斥锁（非阻塞获取，防重复触发双跑）。
_ONTOLOGY_SYNC_LOCK = threading.Lock()
# MAX_LIST_LIMIT：元素列举单次返回条数上限（管理面防御上限，防响应过大）。
MAX_LIST_LIMIT = 200
# DEFAULT_LIST_LIMIT：元素列举默认返回条数。
DEFAULT_LIST_LIMIT = 50
# LIST_ELEMENT_FIELDS：元素列举返回的精简字段——可读全文与结构化载荷走
# 详情端点获取，避免列表响应过大。
LIST_ELEMENT_FIELDS = ("id", "element_type", "ref_code", "name", "enabled", "parent_id")


# ===========二、依赖惰性构造==========
# _ledger / _indexer：首次使用时构造并缓存的账本与编排器实例（None 表示未构造）。
_ledger: OntologyLedger | None = None
_indexer: OntologyIndexer | None = None


def _get_ledger() -> OntologyLedger:
    """获取本体账本单例（首次调用构造；测试替换本函数注入替身）。

    Returns:
        ``OntologyLedger`` 实例。
    """
    global _ledger
    if _ledger is None:
        _ledger = OntologyLedger()
    return _ledger


def _get_indexer() -> OntologyIndexer:
    """获取本体同步编排器单例（首次调用构造；测试替换本函数注入替身）。

    Returns:
        ``OntologyIndexer`` 实例。
    """
    global _indexer
    if _indexer is None:
        _indexer = OntologyIndexer(ontology_config)
    return _indexer


# ===========三、请求模型==========
class OntologySyncRequest(BaseModel):
    """POST /api/ontology/sync 请求体：同步触发参数（整体可省略）。"""

    # force：True 时跳过快照哈希变更检测，强制重建入库。
    force: bool = False


# ===========四、路由装配与端点==========
def create_ontology_router(require_admin: Callable[[], None]) -> APIRouter:
    """构建本体管理路由并统一挂载管理鉴权依赖。

    Args:
        require_admin: 管理鉴权 FastAPI 依赖（来自 ``api.admin``，内部读取
            其模块级密钥变量）。
    Returns:
        已挂四个本体端点的路由器（由 ``create_admin_app`` 装配进应用）。
    """
    # router：全部端点统一携带鉴权依赖的管理路由器。
    router = APIRouter(dependencies=[Depends(require_admin)])

    @router.post("/api/ontology/sync", response_model=None)
    def trigger_ontology_sync(
        payload: OntologySyncRequest | None = None,
    ) -> dict | JSONResponse:
        """触发一轮本体元数据同步（后台执行，立即返回）。

        本体同步是分钟级任务：本端点把 ``OntologyIndexer.sync`` 放进后台
        守护线程后立即返回，结果经 ``GET /api/ontology/model`` 轮询。本
        进程同一时刻至多一轮触发式同步，重复触发返回 409。

        Args:
            payload: 可选请求体 ``{"force": bool}``；省略时按 False 处理。
        Returns:
            成功信封携带 ``{model_id, force, sync_triggered}``；已有一轮
            同步在执行返回 409。
        """
        # force：是否强制重建（请求体省略时按 False 处理）。
        force = payload.force if payload is not None else False
        #   1. 非阻塞获取互斥锁：拿不到说明已有一轮触发式同步在执行。
        if not _ONTOLOGY_SYNC_LOCK.acquire(blocking=False):
            return error(409, "已有一轮本体同步在执行，请稍后再触发")

        def _run() -> None:
            """后台执行一轮本体同步并保证释放互斥锁（异常只进日志）。"""
            try:
                counters = _get_indexer().sync(force=force)
                logger.info(
                    "====触发式本体同步完成==: 项目 %s，统计 %s",
                    ontology_config.PROJECT_ID,
                    counters,
                )
            except Exception:
                logger.exception(
                    "====触发式本体同步失败==: 项目 %s", ontology_config.PROJECT_ID
                )
            finally:
                _ONTOLOGY_SYNC_LOCK.release()

        #   2. 投递后台线程：indexer 自带失败记账与实例锁，此处只投递意图。
        threading.Thread(target=_run, daemon=True, name="ontology-sync").start()
        return ok(
            {
                "model_id": ontology_config.PROJECT_ID,
                "force": force,
                "sync_triggered": True,
            },
            message="本体同步已在后台启动，可轮询模型状态端点获取进度",
        )

    @router.get("/api/ontology/model", response_model=None)
    def get_ontology_model(include_snapshot: bool = False) -> dict | JSONResponse:
        """查询本体模型的最新同步状态。

        Args:
            include_snapshot: True 时随信封返回工作区原始快照（体积较大）。
        Returns:
            成功信封携带模型账本行；尚未同步返回 404；账本查询失败 500。
        """
        try:
            model_row = _get_ledger().get_model(ontology_config.PROJECT_ID)
        except Exception:
            logger.exception(
                "====本体模型状态查询失败==: 项目 %s", ontology_config.PROJECT_ID
            )
            return error(500, "本体模型状态查询失败，请检查 PostgreSQL 可用性")
        if model_row is None:
            return error(404, "本体模型尚未同步")
        if not include_snapshot:
            # 快照体积大且默认不需要：从返回字典剔除（账本行为查询新副本）。
            model_row.pop("snapshot", None)
        return ok(model_row)

    @router.get("/api/ontology/elements", response_model=None)
    def list_ontology_elements(
        element_type: str | None = None,
        keyword: str | None = None,
        include_disabled: bool = False,
        limit: int = DEFAULT_LIST_LIMIT,
    ) -> dict | JSONResponse:
        """列举本体元素（精简字段，可按类型与关键字过滤）。

        Args:
            element_type: 可选元素类型过滤（须为 ``ELEMENT_TYPES`` 之一）。
            keyword: 可选关键字；名称或引用码包含该关键字（不区分大小写）
                的元素才会返回。
            include_disabled: 是否包含停用元素；默认仅返回启用元素。
            limit: 返回条数上限，1~``MAX_LIST_LIMIT``。
        Returns:
            成功信封携带 ``{model_id, total, elements}``（total 为返回条
            数）；参数非法 400；账本查询失败 500。
        """
        #   1. 参数校验：元素类型须在全集内，条数须在防御上限内。
        if element_type is not None and element_type not in ELEMENT_TYPES:
            return error(400, f"element_type 非法，可选：{', '.join(ELEMENT_TYPES)}")
        if limit < 1 or limit > MAX_LIST_LIMIT:
            return error(400, f"limit 必须在 1~{MAX_LIST_LIMIT} 之间")
        try:
            elements = _get_ledger().list_elements(
                ontology_config.PROJECT_ID,
                element_type=element_type,
                include_disabled=include_disabled,
            )
            #   2. 关键字过滤：名称或引用码包含关键字（不区分大小写）。
            needle = keyword.strip().lower() if keyword else ""
            if needle:
                elements = [
                    item
                    for item in elements
                    if needle in str(item.get("name") or "").lower()
                    or needle in str(item.get("ref_code") or "").lower()
                ]
            #   3. 截断到条数上限并裁剪为精简字段（列表不带全文与载荷）。
            trimmed = elements[:limit]
            summary = [
                {field: item[field] for field in LIST_ELEMENT_FIELDS}
                for item in trimmed
            ]
        except Exception:
            logger.exception(
                "====本体元素列表查询失败==: 项目 %s", ontology_config.PROJECT_ID
            )
            return error(500, "本体元素列表查询失败，请检查 PostgreSQL 可用性")
        return ok(
            {
                "model_id": ontology_config.PROJECT_ID,
                "total": len(summary),
                "elements": summary,
            }
        )

    @router.get("/api/ontology/elements/{ref_code}", response_model=None)
    def get_ontology_element(ref_code: str) -> dict | JSONResponse:
        """按引用码查询单个本体元素的全量账本行。

        Args:
            ref_code: 平台稳定引用标识（先去首尾空白再查询）。
        Returns:
            成功信封携带完整账本行（含可读全文与结构化载荷）；不存在 404；
            账本查询失败 500。
        """
        try:
            # ref_code 进路径可能带空白：去首尾后再作为精确查询键。
            element = _get_ledger().get_element(
                ontology_config.PROJECT_ID, ref_code.strip()
            )
        except Exception:
            logger.exception(
                "====本体元素详情查询失败==: 项目 %s，引用码 %s",
                ontology_config.PROJECT_ID,
                ref_code,
            )
            return error(500, "本体元素详情查询失败，请检查 PostgreSQL 可用性")
        if element is None:
            return error(404, f"本体元素不存在: {ref_code}")
        return ok(element)

    return router
