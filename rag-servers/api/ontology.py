"""本体元数据管理端点：触发同步、注册新项目、查询模型状态、列举/查询单个元素与项目下线清理。

主要 Input：管理后台的 HTTP 请求——本体同步触发（可选 force）、新项目
注册（项目 ID 与 force）、模型状态查询（支持全部项目聚合或单项目过滤）、
元素列举（类型 / 关键字 / 项目 / 停用开关 / 条数上限）、单元素引用码
（可带项目限定）与已移除项目的清理删除。
主要 Output：统一信封——同步触发回执、新项目注册回执（写配置 + 后台
同步该项目）、本体模型账本行（聚合列表或单项目行）、精简元素列表
（带来源项目 model_id）、元素全量账本行与项目清理回执（集合删除 +
账本行删除）。

职责边界：本模块只做鉴权透传、参数校验、信封组装与编排委托——本体
同步的唯一写入链路是 ``ingestion/ontology/indexer.py``（逐项目：拉取→校验→编码
→写 Milvus→写账本），管理接口只投递同步意图并立即返回；模型与元素
读取全部委托 ``vector_store/ontology_ledger`` 账本（Milvus）；项目下线清理委托
``vector_store/collections``（drop 该项目元素集合）与账本 ``delete_model``。查询
失败返回明确错误码并记日志，不吞异常返回空数据冒充成功。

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

from api import v1_catalog
from api.envelope import error, ok
from api.ontology_project_validation import validate_new_project_id
from base.create_logger import bind_request_id, get_request_id, logger
from base.config import (
    append_project_id_to_config,
    config_reload_lock,
    register_reload_callback,
    reload_ontology_config_atomic,
    shared_config,
    shared_ontology_config,
)
from base.metrics import observe_job
from ingestion.ontology.indexer import OntologyIndexer
from vector_store.ontology_ledger import OntologyLedger
from vector_store.ontology_store import OntologyStore


# ===========一、模块常量==========
# config：应用共享配置（元素列举默认条数与上限读取 config.ini [app] 配置）。
config = shared_config()
# ontology_config：进程内共享本体配置（导入期即 fail-fast 校验 config.ini [ontology] 段）。
ontology_config = shared_ontology_config()
# _ONTOLOGY_SYNC_LOCK：本进程触发式同步互斥锁（非阻塞获取，防重复触发双跑）。
_ONTOLOGY_SYNC_LOCK = threading.Lock()
# _LAZY_INIT_LOCK：账本/编排器/存储层懒构造互斥锁（避免并发首次请求重复构造客户端）。
_LAZY_INIT_LOCK = threading.Lock()
# MAX_LIST_LIMIT：元素列举单次返回条数上限（读取 [app] elements_list_max_limit）。
MAX_LIST_LIMIT = config.ELEMENTS_LIST_MAX_LIMIT
# DEFAULT_LIST_LIMIT：元素列举默认返回条数（读取 [app] elements_list_default_limit）。
DEFAULT_LIST_LIMIT = config.ELEMENTS_LIST_DEFAULT_LIMIT


def _apply_ontology_api_config(conf) -> None:
    """配置热加载后刷新元素列举条数上限快照。

    Args:
        conf: 刷新后的共享配置实例。
    Returns:
        None。
    """
    global MAX_LIST_LIMIT, DEFAULT_LIST_LIMIT
    MAX_LIST_LIMIT = conf.ELEMENTS_LIST_MAX_LIMIT
    DEFAULT_LIST_LIMIT = conf.ELEMENTS_LIST_DEFAULT_LIMIT


register_reload_callback(_apply_ontology_api_config)
# LIST_ELEMENT_FIELDS：元素列举返回的精简字段——model_id 标注来源项目
# （多项目部署下区分来源），结构化载荷走详情端点获取，
# 避免列表响应过大。
LIST_ELEMENT_FIELDS = (
    "id",
    "model_id",
    "element_type",
    "ref_code",
    "name",
    "enabled",
    "parent_id",
)


# ===========二、依赖惰性构造==========
# _ledger / _indexer / _store：首次使用时构造并缓存的账本、编排器与
# 存储层实例（None 表示未构造）。
_ledger: OntologyLedger | None = None
_indexer: OntologyIndexer | None = None
_store: OntologyStore | None = None


def _get_ledger() -> OntologyLedger:
    """获取本体账本单例（首次调用构造；测试替换本函数注入替身）。

    Returns:
        ``OntologyLedger`` 实例。
    """
    global _ledger
    if _ledger is None:
        with _LAZY_INIT_LOCK:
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
        with _LAZY_INIT_LOCK:
            if _indexer is None:
                _indexer = OntologyIndexer(ontology_config)
    return _indexer


def _get_store() -> OntologyStore:
    """获取本体存储层单例（首次调用构造；测试替换本函数注入替身）。

    与索引/检索编排共用 ``OntologyStore.from_config`` 统一构造入口；
    仅项目下线清理端点（drop 元素集合）使用，import 期不构造、不连 Milvus。

    Returns:
        ``OntologyStore`` 实例。
    """
    global _store
    if _store is None:
        with _LAZY_INIT_LOCK:
            if _store is None:
                _store = OntologyStore.from_config(ontology_config)
    return _store


# ===========三、请求模型==========
class OntologySyncRequest(BaseModel):
    """POST /api/ontology/sync 请求体：同步触发参数（整体可省略）。"""

    # force：True 时跳过快照哈希变更检测，强制重建入库。
    force: bool = False


class OntologyProjectRegisterRequest(BaseModel):
    """POST /api/ontology/projects 请求体：新项目注册参数。"""

    # project_id：待注册的本体项目 ID（必填）。
    project_id: str
    # force：True 时该项目的同步跳过快照哈希变更检测，强制重建入库。
    force: bool = False


# ===========四、路由装配与端点==========
def create_ontology_router(require_admin: Callable[[], None]) -> APIRouter:
    """构建本体管理路由并统一挂载管理鉴权依赖。

    Args:
        require_admin: 管理鉴权 FastAPI 依赖（来自 ``api.admin``，内部读取
            其模块级密钥变量）。
    Returns:
        已挂五个本体端点的路由器（由 ``create_admin_app`` 装配进应用）。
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
        request_id = get_request_id()

        def _run() -> None:
            """后台执行一轮本体同步（全部配置项目）并保证释放互斥锁（异常只进日志）。"""
            bind_request_id(request_id)
            try:
                summary = _get_indexer().sync(force=force)
                logger.info(
                    "====触发式本体同步完成==: 成功 %s 个项目，失败 %s 个，汇总 %s",
                    len(summary.get("results", [])),
                    len(summary.get("failures", {})),
                    summary,
                )
                observe_job(
                    "ontology",
                    "error" if summary.get("failures") else "success",
                )
            except Exception:
                observe_job("ontology", "error")
                logger.exception("====触发式本体同步失败==: 配置项目 %s", ontology_config.PROJECT_IDS)
            finally:
                v1_catalog.invalidate_catalog_cache()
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

    @router.post("/api/ontology/projects", response_model=None)
    def register_ontology_project(
        payload: OntologyProjectRegisterRequest,
    ) -> dict | JSONResponse:
        """注册新本体项目并后台触发该项目同步（写 config.ini + 刷新共享配置）。

        Args:
            payload: 请求体 ``{"project_id": str, "force": bool}``。
        Returns:
            成功信封携带 ``{project_id, registered, force, sync_triggered}``；
            参数非法 400；项目已配置或已有同步在执行 409；写配置失败 500。
        """
        # project_id：去首尾空白后的新项目 ID。
        project_id = payload.project_id.strip()
        # force：是否强制重建（透传给该项目同步）。
        force = payload.force
        #   1. 参数校验：非空、无逗号与空白、长度、字符集与集合名冲突。
        violation = validate_new_project_id(
            project_id,
            ontology_config.COLLECTION_PREFIX,
            tuple(ontology_config.PROJECT_IDS),
        )
        if violation is not None:
            return error(*violation)
        #   2. 非阻塞获取同步锁：拿不到说明已有同步在执行（不写配置）。
        if not _ONTOLOGY_SYNC_LOCK.acquire(blocking=False):
            return error(409, "已有一轮本体同步在执行，请稍后再触发")
        #   3. 持配置重载锁写 config.ini 并原子刷新共享本体配置（失败释放锁返回 500）。
        try:
            with config_reload_lock():
                append_project_id_to_config(project_id, ontology_config.CONFIG_FILE)
                reload_ontology_config_atomic(ontology_config, logger)
        except Exception as exc:
            _ONTOLOGY_SYNC_LOCK.release()
            logger.exception("====新项目注册失败==: 项目 %s", project_id)
            return error(500, f"新项目注册失败：{exc}")
        v1_catalog.invalidate_catalog_cache()
        request_id = get_request_id()

        def _run() -> None:
            """后台同步新注册项目并保证释放互斥锁（异常只进日志）。"""
            bind_request_id(request_id)
            try:
                summary = _get_indexer().sync(force=force, project_ids=(project_id,))
                logger.info(
                    "====新项目注册同步完成==: 项目 %s，成功 %s 个项目，失败 %s 个，汇总 %s",
                    project_id,
                    len(summary.get("results", [])),
                    len(summary.get("failures", {})),
                    summary,
                )
                observe_job(
                    "ontology",
                    "error" if summary.get("failures") else "success",
                )
            except Exception:
                observe_job("ontology", "error")
                logger.exception("====新项目注册同步失败==: 项目 %s", project_id)
            finally:
                v1_catalog.invalidate_catalog_cache()
                _ONTOLOGY_SYNC_LOCK.release()

        #   4. 投递后台线程：立即返回注册回执，进度经模型状态端点轮询。
        threading.Thread(target=_run, daemon=True, name="ontology-project-sync").start()
        return ok(
            {
                "project_id": project_id,
                "registered": True,
                "force": force,
                "sync_triggered": True,
            },
            message="新项目已注册并已在后台启动同步，可轮询模型状态端点获取进度",
        )

    @router.get("/api/ontology/model", response_model=None)
    def get_ontology_model(project_id: str | None = None) -> dict | JSONResponse:
        """查询本体模型的最新同步状态（全部配置项目聚合或单项目过滤）。

        Args:
            project_id: 可选项目过滤；须在配置项目列表内（非法 400）。
                未提供时返回全部项目账本行（可为空列表），提供时单项目
                语义与旧版一致（无账本行返回 404）。
        Returns:
            未提供 project_id：成功信封携带 ``{projects: [账本行...], count}``；
            提供 project_id：成功信封携带单个账本行；尚未同步 404；
            账本查询失败 500。
        """
        if project_id is not None and project_id not in ontology_config.PROJECT_IDS:
            return error(
                400,
                f"project_id={project_id!r} 非法，可选：{', '.join(ontology_config.PROJECT_IDS)}",
            )
        try:
            if project_id is not None:
                model_row = _get_ledger().get_model(project_id)
            else:
                model_rows = _get_ledger().list_models()
        except Exception:
            logger.exception("====本体模型状态查询失败==: 配置项目 %s", ontology_config.PROJECT_IDS)
            return error(500, "本体模型状态查询失败，请检查 Milvus 可用性")
        if project_id is not None:
            if model_row is None:
                return error(404, f"本体模型尚未同步: {project_id}")
            return ok(model_row)
        # 聚合视图：全部项目账本行按主键升序（空列表表示尚无任何项目同步）。
        return ok({"projects": model_rows, "count": len(model_rows)})

    @router.get("/api/ontology/elements", response_model=None)
    def list_ontology_elements(
        element_type: str | None = None,
        keyword: str | None = None,
        include_disabled: bool = False,
        limit: int = DEFAULT_LIST_LIMIT,
        project_id: str | None = None,
    ) -> dict | JSONResponse:
        """列举本体元素（精简字段，可按类型、项目与关键字过滤）。

        Args:
            element_type: 可选元素类型过滤（须为 ``INDEXED_ELEMENT_TYPES``
                之一，即已入库类型；未入库类型 400）。
            keyword: 可选关键字；名称或引用码包含该关键字（不区分大小写）
                的元素才会返回。
            include_disabled: 是否包含停用元素；默认仅返回启用元素。
            limit: 返回条数上限，1~``MAX_LIST_LIMIT``。
            project_id: 可选项目过滤（须在配置项目列表内，非法 400）；
                未提供时列举全部配置项目。
        Returns:
            成功信封携带 ``{model_id, total, elements}``（total 为返回条
            数；model_id 为指定的项目或主项目；elements 每项带 model_id
            标注来源项目）；参数非法 400；账本查询失败 500。
        """
        #   1. 参数校验：元素类型须在已入库类型内、项目须在配置列表内，
        #      条数须在防御上限内。
        if (
            element_type is not None
            and element_type not in ontology_config.INDEXED_ELEMENT_TYPES
        ):
            return error(
                400,
                f"element_type={element_type!r} 未入库，可选："
                f"{', '.join(ontology_config.INDEXED_ELEMENT_TYPES)}",
            )
        if project_id is not None and project_id not in ontology_config.PROJECT_IDS:
            return error(
                400,
                f"project_id={project_id!r} 非法，可选：{', '.join(ontology_config.PROJECT_IDS)}",
            )
        if limit < 1 or limit > MAX_LIST_LIMIT:
            return error(400, f"limit 必须在 1~{MAX_LIST_LIMIT} 之间")
        try:
            # 关键字过滤、条数截断与精简字段下推到账本查询（避免拉取大 payload）。
            elements = _get_ledger().list_elements(
                project_id,
                element_type=element_type,
                include_disabled=include_disabled,
                keyword=keyword,
                limit=limit,
                output_fields=LIST_ELEMENT_FIELDS,
            )
            summary = [
                {field: item.get(field) for field in LIST_ELEMENT_FIELDS}
                for item in elements
            ]
        except Exception:
            logger.exception(
                "====本体元素列表查询失败==: 项目 %s", project_id or ontology_config.PROJECT_ID
            )
            return error(500, "本体元素列表查询失败，请检查 Milvus 可用性")
        return ok(
            {
                "model_id": project_id or ontology_config.PROJECT_ID,
                "total": len(summary),
                "elements": summary,
            }
        )

    @router.get("/api/ontology/elements/{ref_code}", response_model=None)
    def get_ontology_element(
        ref_code: str, project_id: str | None = None
    ) -> dict | JSONResponse:
        """按引用码查询单个本体元素的全量账本行（可带项目限定）。

        Args:
            ref_code: 平台稳定引用标识（先去首尾空白再查询）。
            project_id: 可选项目过滤（须在配置项目列表内，非法 400）；
                未提供时跨全部配置项目查询，引用码命中多个项目时 400
                （消息列出命中的项目，需带 project_id 重试）。
        Returns:
            成功信封携带完整账本行（含结构化载荷）；不存在
            404；引用码歧义或参数非法 400；账本查询失败 500。
        """
        if project_id is not None and project_id not in ontology_config.PROJECT_IDS:
            return error(
                400,
                f"project_id={project_id!r} 非法，可选：{', '.join(ontology_config.PROJECT_IDS)}",
            )
        try:
            # ref_code 进路径可能带空白：去首尾后再作为精确查询键。
            element = _get_ledger().get_element(project_id, ref_code.strip())
        except ValueError as exc:
            # 账本对跨项目歧义引用码抛 ValueError：按参数问题返回 400。
            logger.warning("====本体元素详情引用码歧义==: 引用码 %s，原因 %s", ref_code, exc)
            return error(400, str(exc))
        except Exception:
            logger.exception(
                "====本体元素详情查询失败==: 项目 %s，引用码 %s",
                project_id or ontology_config.PROJECT_ID,
                ref_code,
            )
            return error(500, "本体元素详情查询失败，请检查 Milvus 可用性")
        if element is None:
            return error(404, f"本体元素不存在: {ref_code}")
        return ok(element)

    @router.delete("/api/ontology/projects/{project_id}", response_model=None)
    def delete_ontology_project(project_id: str) -> dict | JSONResponse:
        """下线项目清理：删除该项目的元素集合与账本模型行（幂等）。

        只允许清理已从配置 ``project_ids`` 移除的项目——项目仍在配置内
        时返回 409（先改 config.ini 再清理），防止误删在用项目。元素集合
        按项目独立，删除经存储层 ``drop_collection``；账本行删除经账本
        ``delete_model``。集合或账本行本就不存在时同样返回成功（幂等）。

        Args:
            project_id: 待清理的本体项目 ID（路径参数）。
        Returns:
            成功信封携带 ``{project_id, dropped_collection, ledger_deleted}``；
            项目仍在配置内 409；Milvus 操作失败 500。
        """
        #   1. 在用项目保护：仍出现在配置列表内的项目一律拒绝清理。
        if project_id in ontology_config.PROJECT_IDS:
            return error(
                409,
                f"项目 {project_id!r} 仍在配置 project_ids 内，"
                "请先从 config.ini [ontology] project_ids 移除后再清理",
            )
        try:
            # dropped_collection：该项目元素集合是否实际删除（False = 本就不存在）。
            dropped = _get_store().drop_collection(project_id)
            _get_ledger().delete_model(project_id)
        except Exception:
            logger.exception("====本体项目清理失败==: 项目 %s", project_id)
            return error(500, "本体项目清理失败，请检查 Milvus 可用性")
        finally:
            v1_catalog.invalidate_catalog_cache()
        logger.info(
            "====本体项目清理完成==: 项目 %s，集合删除=%s", project_id, dropped
        )
        return ok(
            {
                "project_id": project_id,
                "dropped_collection": dropped,
                "ledger_deleted": True,
            },
            message="本体项目已清理（元素集合与账本模型行已删除，集合不存在时幂等跳过）",
        )

    return router
