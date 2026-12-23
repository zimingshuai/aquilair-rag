"""本体元数据同步编排：按项目拉取工作区模型并全量入库的可重试链路。

主要 Input：``OntologyConfig`` 配置（``PROJECT_IDS`` 支持多个本体项目）
与可注入的协作组件——平台客户端（``MetadataClient``）、Milvus 存储层
（``OntologyStore``）、Milvus 账本（``OntologyLedger``）、双向量编码
客户端、单元化函数（``ModelIndex -> list[dict]``）与入库元素类型集合
（缺省取配置 ``INDEXED_ELEMENT_TYPES``）。
主要 Output：单轮同步的汇总字典——各项目独立统计（修订号、元素数、
分类型计数、警告与同步时间）与失败项目清单；单项目部署失败时账本行
标记 failed 并原样抛出异常，多项目部署下单项目失败只记账并继续其余项目。

链路（每项目独立执行）：拉取 → 快照哈希变更检测（内容未变跳过，画布
坐标 ``position`` 不参与哈希）→ 模型校验（对完整工作区模型做，引用
完整性需要看全量）→ 单元化（只构建 ``indexed_element_types`` 内的
类型）→ 契约校验 → 该项目集合就绪（元素集合按项目独立）→ 分批编码
→ 写 Milvus（先 upsert 新行覆盖同主键，再删除不在新主键集合内的旧行）→ 写账本
（整行替换模型行，账本共享、每项目一行）。任何环节失败都先按当前项目
``mark_failed`` 再原样抛出，不降级、不吞异常、不在失败后继续写本项目；
``mark_failed`` 自身失败只记日志，绝不覆盖原始异常。项目移除后的集合
清理不走本链路（由管理端点 / 人工 drop）。
"""

import threading
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone

from base.create_logger import logger
from base.metrics import observe_ontology_sync
from vector_store.embedding_client import EmbeddingClient, embedding_client
from base.config import OntologyConfig
from ingestion.ontology.element_contract import validate_elements
from ingestion.ontology.elements import build_elements
from vector_store.ontology_ledger import ONTOLOGY_STATUS_INGESTED, OntologyLedger
from ingestion.ontology.metadata_client import MetadataClient
from ingestion.ontology.model import ModelIndex
from ingestion.ontology.snapshot_hash import compute_snapshot_hash
from ingestion.ontology.sync_state import mark_failed, mark_finished, mark_started
from ingestion.ontology.sync_state import mark_write_started
from vector_store.ontology_store import OntologyStore
from ingestion.ontology.validate import validate_model


# ===========一、异常定义==========
class OntologyValidationError(ValueError):
    """工作区模型校验不通过时抛出。

    Attributes:
        errors: ``validate_model`` 返回的完整错误列表。
    """

    def __init__(self, message: str, errors: list[str]) -> None:
        """保存完整错误列表并按 ValueError 语义初始化。

        Args:
            message: 面向日志与账本失败标记的描述（含错误预览）。
            errors: 完整校验错误列表。
        Returns:
            None。
        """
        super().__init__(message)
        self.errors = errors


class OntologySyncBusyError(RuntimeError):
    """已有一轮同步在执行时抛出（同步串行执行，不允许并发重入）。"""


# ===========二、同步编排==========
class OntologyIndexer:
    """本体元数据同步编排器：把各配置项目的工作区模型全量写入 Milvus 与账本。

    Input:
        ``OntologyConfig`` 配置（``PROJECT_IDS`` 为待同步项目列表），及
        可注入的 project_ids（覆盖配置）、indexed_element_types（覆盖
        入库元素类型）、client（平台客户端）、store（Milvus 存储层）、
        ledger（Milvus 账本）、embedder（双向量编码客户端）与 builder
        （单元化函数）。
    Return:
        ``sync(force, project_ids=None)`` 返回本轮目标项目的汇总字典
        （``projects``/``results``/``failures`` 等，见方法说明）；单项目
        部署下失败时账本标记 failed 并原样抛出异常，多项目部署下单项目
        失败记账并继续其余项目。
    """

    def __init__(
        self,
        config: OntologyConfig,
        project_ids: tuple[str, ...] | None = None,
        client: MetadataClient | None = None,
        store: OntologyStore | None = None,
        ledger: OntologyLedger | None = None,
        embedder: EmbeddingClient | None = None,
        builder: Callable[[ModelIndex, tuple[str, ...]], list[dict]] | None = None,
        indexed_element_types: tuple[str, ...] | None = None,
    ) -> None:
        """装配配置与协作组件（缺省取既有单例与统一构造入口）。

        Args:
            config: 本体配置（项目 ID 列表、平台地址与编码批大小来源）。
            project_ids: 覆盖用的项目 ID 列表；None 时取 ``config.PROJECT_IDS``
                （注入用于测试与单项目定向同步）。
            client: 平台客户端；缺省构造 ``MetadataClient(config)``。
            store: Milvus 存储层；缺省按 ``OntologyStore.from_config(config)``
                构造（与检索编排共用统一构造入口）。
            ledger: Milvus 账本；缺省构造 ``OntologyLedger()``。
            embedder: 双向量编码客户端；缺省取项目包级单例。
            builder: 单元化函数（``(ModelIndex, tuple[str, ...]) -> list[dict]``，
                第二参数为入库元素类型集合）；缺省取
                ``ingestion.ontology.elements.build_elements``。
            indexed_element_types: 覆盖用的入库元素类型集合；None 时取
                ``config.INDEXED_ELEMENT_TYPES``（注入用于测试与定向同步）。
        Returns:
            None。
        """
        self.config = config
        # _project_ids_override：构造注入的项目列表覆盖（None 表示动态跟随配置）。
        self._project_ids_override = tuple(project_ids) if project_ids else None
        # _indexed_element_types_override：构造注入的入库类型覆盖（None 表示跟随配置）。
        self._indexed_element_types_override = (
            tuple(indexed_element_types) if indexed_element_types is not None else None
        )
        # 协作组件：平台拉取、Milvus 存储、Milvus 账本与双向量编码。
        self.client = client or MetadataClient(config)
        self.store = store or OntologyStore.from_config(config)
        self.ledger = ledger or OntologyLedger()
        self.embedder = embedder or embedding_client
        # builder：单元化函数——注入则用注入值，缺省取单元化模块的构建入口。
        self.builder = builder if builder is not None else build_elements
        # _sync_lock：同步互斥锁（非阻塞获取，保证同一实例串行同步）。
        self._sync_lock = threading.Lock()
        self.logger = logger

    @property
    def platform_url(self) -> str:
        """平台接口根地址（动态读取配置，热加载后生效）。"""
        return self.config.PLATFORM_BASE_URL

    @property
    def indexed_element_types(self) -> tuple[str, ...]:
        """当前生效的入库元素类型（构造覆盖优先，否则动态读取配置）。"""
        if self._indexed_element_types_override is not None:
            return self._indexed_element_types_override
        return tuple(self.config.INDEXED_ELEMENT_TYPES)

    @property
    def project_ids(self) -> tuple[str, ...]:
        """当前生效的项目 ID 列表（构造覆盖优先，否则动态读取配置）。"""
        return self._project_ids_override or tuple(self.config.PROJECT_IDS)

    @property
    def project_id(self) -> str:
        """当前主项目 ID（当前生效列表首项）。"""
        return self.project_ids[0]

    # ===========三 1、同步入口==========
    def sync(
        self,
        force: bool = False,
        project_ids: tuple[str, ...] | None = None,
    ) -> dict:
        """执行一轮同步：逐项目拉取 → 变更检测 → 校验 → 编码入库 → 记账。

        Args:
            force: True 时跳过内容哈希变更检测，强制重建入库。
            project_ids: 本轮显式指定的目标项目列表（非空时优先于构造
                覆盖与配置列表；用于单项目定向同步）。
        Returns:
            汇总字典：
            - ``model_id``：本轮目标首项项目 ID（兼容单项目读取）；
            - ``skipped``：全部项目都因内容未变跳过时 True；
            - ``projects``：项目 ID -> 成功统计字典（键为 ``model_id``/
              ``revision``/``skipped``/``element_count``/``counts_by_type``/
              ``warnings``/``synced_at``）；
            - ``results``：成功统计列表（按本轮目标项目顺序）；
            - ``failures``：项目 ID -> 失败原因文本（含异常类型名）。
        Raises:
            OntologySyncBusyError: 已有一轮同步在执行时抛出。
            OntologyValidationError: 模型校验不通过时抛出（单目标）。
            ValueError: 单元化元素行契约不满足时抛出（单目标）。
            Exception: 拉取、查询账本、集合准备、编码或写入失败时原样
                抛出（账本已标记失败；仅本轮目标长度为 1 时抛出——多目标
                下单项目失败记录进 ``failures`` 并继续其余项目）。
        """
        #   1. 并发保护：非阻塞获取锁，拿不到说明已有一轮同步在执行。
        if not self._sync_lock.acquire(blocking=False):
            raise OntologySyncBusyError("已有一轮本体同步在执行，请等待当前同步完成后再触发")
        try:
            # targets：本轮目标项目（显式非空入参优先，其次构造覆盖 / 配置）。
            targets = tuple(project_ids) if project_ids else self.project_ids
            return self._run_sync(force, targets)
        finally:
            self._sync_lock.release()

    def _run_sync(self, force: bool, targets: tuple[str, ...]) -> dict:
        """在持有同步锁的前提下逐项目执行同步链路并汇总结果。

        多目标下单项目失败只记失败原因并继续其余目标（互不影响）；
        单目标下失败原样重抛（与既有行为一致）。

        Args:
            force: True 时跳过变更检测强制重建。
            targets: 本轮目标项目 ID 列表（非空）。
        Returns:
            汇总字典（字段见 ``sync`` 的 Returns 说明）。
        Raises:
            Exception: 本轮目标只有一个且失败时原样重抛首个异常。
        """
        # projects：项目 ID -> 成功统计；failures：项目 ID -> 失败异常。
        projects: dict[str, dict] = {}
        failures: dict[str, Exception] = {}
        for project_id in targets:
            sync_started = time.perf_counter()
            # 同步状态注册：整个 _sync_one（含跳过分支）期间注册为 active；
            # 成功/跳过才释放，异常按阶段标记失败（写入阶段失败转 blocked）。
            mark_started(project_id)
            try:
                projects[project_id] = self._sync_one(project_id, force)
                observe_ontology_sync("success", time.perf_counter() - sync_started)
            except Exception as exc:
                observe_ontology_sync("error", time.perf_counter() - sync_started)
                failures[project_id] = exc
                mark_failed(project_id)
                self.logger.error(
                    "====本体同步项目失败==: 项目 %s，原因 %s", project_id, exc
                )
            else:
                mark_finished(project_id)
        #   1. 单目标保持既有语义：失败原样抛出（调用方按异常处置）。
        if failures and len(targets) == 1:
            raise next(iter(failures.values()))
        # results：成功统计按本轮目标顺序排列；skipped：全部目标都跳过（且无失败）。
        results = [projects[pid] for pid in targets if pid in projects]
        skipped = bool(results) and not failures and all(r["skipped"] for r in results)
        return {
            "model_id": targets[0],
            "skipped": skipped,
            "projects": projects,
            "results": results,
            "failures": {pid: f"{type(exc).__name__}: {exc}" for pid, exc in failures.items()},
        }

    def _sync_one(self, project_id: str, force: bool) -> dict:
        """对单个项目执行整条同步链路（步骤见模块 docstring）。

        Args:
            project_id: 当前同步的本体项目 ID（元素行、旧行清理与账本行都以
                它为键，绝不使用全局首项）。
            force: True 时跳过变更检测强制重建。
        Returns:
            该项目的同步统计字典（字段见 ``sync`` Returns 的 projects 项）。
        Raises:
            Exception: 各环节失败时先按本项目 ``mark_failed`` 再原样抛出。
        """
        #   2. 拉取工作区模型：任何异常先标记失败再原样抛出。
        try:
            data = self.client.fetch_workspace_model(project_id=project_id)
        except Exception as exc:
            self._mark_failed(project_id, f"拉取工作区模型失败：{exc}")
            raise
        self._log_progress(project_id, "拉取完成", 1, 6)
        #   3. 快照哈希：剔除画布坐标后作为变更检测基准。
        content_hash = compute_snapshot_hash(data)
        #   4. 变更检测：非强制、账本行已入库、哈希一致且集合实际元素数与账本一致时跳过。
        if not force:
            existing = self._fetch_ledger_model(project_id)
            if self._unchanged(existing, content_hash):
                if self._collection_matches_ledger(project_id, existing):
                    return self._skipped_result(project_id, existing)
                self.logger.warning(
                    "====本体同步跳过前对账失败，改为重建入库==: 项目 %s，"
                    "账本记录元素 %s 个，但集合实际计数不一致",
                    project_id,
                    existing.get("element_count", 0),
                )
        #   5. 标记同步中（进程中途崩溃后状态保持 syncing，下次不会误跳过）。
        try:
            self.ledger.mark_syncing(project_id, self.platform_url)
        except Exception as exc:
            self._mark_failed(project_id, f"更新账本同步中状态失败：{exc}")
            raise
        #   6. 建索引并校验模型：校验不通过拒绝入库；步骤意外异常同样先标记再抛出。
        try:
            model = ModelIndex(data, project_id)
            result = validate_model(model)
        except Exception as exc:
            self._mark_failed(project_id, f"本体模型索引与校验失败：{exc}")
            raise
        if not result.ok:
            raise self._validation_failure(project_id, result)
        self._log_progress(project_id, "校验完成", 2, 6)
        #   6. 单元化（只构建入库类型）→ 契约校验：单元化缺陷不能写坏库。
        try:
            elements = self.builder(model, self.indexed_element_types)
            validate_elements(elements, project_id)
        except Exception as exc:
            self._mark_failed(project_id, f"本体元素单元化失败：{exc}")
            raise
        #   7. 集合就绪：按项目独立集合建表/校验，字段 / 索引不一致时存储层抛错拒绝服务。
        try:
            self.store.ensure_collection(project_id)
        except Exception as exc:
            self._mark_failed(project_id, f"本体元数据集合准备失败：{exc}")
            raise
        #   8. 分批编码：按配置批大小切批，逐批编码并校验返回数量。
        dense_vectors, sparse_vectors = self._encode_batches(elements, project_id)
        self._log_progress(project_id, "编码完成", 3, 6)
        #   10. 写 Milvus：先 upsert 新行（同主键覆盖，不堆积物理重复版本），
        #      再按批删除不在新主键内的旧行——避免「先删后写」窗口内检索为空
        #      或半成品；清理失败标记后重试。
        rows = self._build_rows(elements, dense_vectors, sparse_vectors)
        # 进入写入阶段：此后任何失败都转 blocked，禁止检索暴露新旧混合行。
        mark_write_started(project_id)
        try:
            self.store.upsert(project_id, rows)
            self._log_progress(project_id, "写入完成", 4, 6)
            self.store.delete_stale(project_id, [row["id"] for row in rows])
            self._log_progress(project_id, "清理完成", 5, 6)
        except Exception as exc:
            self._mark_failed(project_id, f"本体元素写入/清理 Milvus 失败：{exc}")
            raise
        #   10. 写账本：整行写入模型行（元素行已在上一步写入元素集合）。
        model_row = {
            "id": project_id,                   # 本体项目 ID
            "name": "",                         # 接口不返回项目名，写空串（账本字段不接受空值）
            "platform_url": self.platform_url,  # 平台接口根地址
            "revision": model.revision,         # 工作区修订号
            "element_count": len(elements),     # 元素数量
            "content_hash": content_hash,       # 快照内容哈希
        }
        try:
            self.ledger.replace_model(model_row)
            self._log_progress(project_id, "账本完成", 6, 6)
        except Exception as exc:
            self._mark_failed(project_id, f"本体账本写入失败：{exc}")
            raise
        #   11. 成功：统计分类型计数并返回统计字典。
        counts_by_type = dict(Counter(element["element_type"] for element in elements))
        self.logger.info(
            "====本体同步完成==: 项目 %s，修订号 %s，元素 %s 个，各类型 %s，强制=%s",
            project_id,
            model.revision,
            len(elements),
            counts_by_type,
            force,
        )
        return {
            "model_id": project_id,
            "revision": model.revision,
            "skipped": False,
            "element_count": len(elements),
            "counts_by_type": counts_by_type,
            "warnings": list(result.warnings),
            "synced_at": datetime.now(timezone.utc).isoformat(),
        }

    # ===========三 2、内部辅助==========
    def _fetch_ledger_model(self, project_id: str) -> dict | None:
        """查询账本中的模型行；查询失败先标记失败再原样抛出。

        Args:
            project_id: 本体项目 ID（账本每项目一行）。
        Returns:
            账本模型行字典；无记录时 None。
        Raises:
            Exception: 账本查询失败时原样抛出。
        """
        try:
            return self.ledger.get_model(project_id)
        except Exception as exc:
            self._mark_failed(project_id, f"查询本体账本模型行失败：{exc}")
            raise

    def _collection_matches_ledger(
        self, project_id: str, existing: dict
    ) -> bool:
        """校验项目元素集合实际元素数是否与账本记录一致（跳过前对账）。

        Args:
            project_id: 本体项目 ID。
            existing: 账本模型行（element_count 为上次成功入库数）。
        Returns:
            实际计数与账本 element_count 一致返回 True；集合缺失、查询失败
            或计数不一致返回 False（由调用方改为重建入库）。
        """
        expected_count = int(existing.get("element_count") or 0)
        try:
            actual_count = int(self.store.count(project_id))
        except Exception as exc:
            self.logger.warning(
                "====本体集合计数校验失败==: 项目 %s，%s",
                project_id,
                exc,
            )
            return False
        return actual_count == expected_count

    @staticmethod
    def _unchanged(existing: dict | None, content_hash: str) -> bool:
        """判断账本行是否表示「内容未变且已成功入库」。

        Args:
            existing: 账本模型行（None 表示无记录）。
            content_hash: 本次拉取模型的快照哈希。
        Returns:
            行存在、状态为已入库且哈希一致时 True。
        """
        return (
            existing is not None
            and existing.get("status") == ONTOLOGY_STATUS_INGESTED
            and existing.get("content_hash") == content_hash
        )

    def _skipped_result(self, project_id: str, existing: dict) -> dict:
        """构造跳过分支的统计字典并记跳过日志。

        Args:
            project_id: 本体项目 ID。
            existing: 账本模型行（revision 据此上报）。
        Returns:
            ``skipped=True`` 的统计字典（元素数为 0、不携带警告与时间）。
        """
        # skipped_revision：账本行记录的修订号（跳过时据此上报）。
        skipped_revision = int(existing.get("revision") or 0)
        self.logger.info(
            "====本体同步跳过==: 项目 %s 内容未变，账本修订号 %s",
            project_id,
            skipped_revision,
        )
        return {
            "model_id": project_id,
            "revision": skipped_revision,
            "skipped": True,
            "element_count": int(existing.get("element_count") or 0),
            "counts_by_type": {},
            "warnings": [],
            "synced_at": None,
        }

    def _validation_failure(self, project_id: str, result) -> OntologyValidationError:
        """构造校验失败异常并先把失败原因写入账本（由调用方抛出）。

        Args:
            project_id: 本体项目 ID（失败标记归属项目）。
            result: ``validate_model`` 的校验结果（ok 为假）。
        Returns:
            携带完整错误列表的 ``OntologyValidationError``。
        """
        # preview_count：错误详情预览条数（读取 [ontology] validation_error_preview_count）。
        preview_count = self.config.VALIDATION_ERROR_PREVIEW_COUNT
        # preview：前若干条错误详情（超出部分只报总数）。
        preview = result.errors[:preview_count]
        detail = "；".join(preview)
        if len(result.errors) > preview_count:
            detail += f"（等共 {len(result.errors)} 条错误）"
        message = f"模型校验失败，拒绝入库：{detail}"
        self._mark_failed(project_id, message)
        return OntologyValidationError(message, result.errors)

    def _encode_batches(self, elements: list[dict], project_id: str) -> tuple[list, list]:
        """按配置批大小分批编码检索文本并按元素顺序拼接向量。

        Args:
            elements: 已通过契约校验的元素列表（可为空，空时不调编码）。
            project_id: 本体项目 ID（编码失败标记归属项目）。
        Returns:
            (稠密向量列表, 稀疏向量列表)，与元素逐条对应。
        Raises:
            RuntimeError: 某批返回条数与送编码数量不符时抛出。
            Exception: 编码服务调用失败时原样抛出（已标记失败）。
        """
        # search_texts：全部送编码的检索文本（顺序与元素一致）。
        search_texts = [element["search_text"] for element in elements]
        dense_vectors: list = []
        sparse_vectors: list = []
        # batch_size：每批送编码的元素条数（取自 [ontology] encode_batch_size）。
        batch_size = self.config.ENCODE_BATCH_SIZE
        total_batches = (len(search_texts) + batch_size - 1) // batch_size
        for batch_index, start in enumerate(
            range(0, len(search_texts), batch_size), start=1
        ):
            batch_texts = search_texts[start:start + batch_size]
            try:
                batch_dense, batch_sparse = self.embedder.encode(batch_texts)
            except Exception as exc:
                self._mark_failed(
                    project_id,
                    f"本体元素编码失败（自第 {start} 条起共 {len(batch_texts)} 条）：{exc}",
                )
                raise
            if len(batch_dense) != len(batch_texts) or len(batch_sparse) != len(batch_texts):
                message = (
                    f"双向量编码返回数量与送编码数量不符：自第 {start} 条起共 "
                    f"{len(batch_texts)} 条，返回稠密 {len(batch_dense)} 条、"
                    f"稀疏 {len(batch_sparse)} 条"
                )
                self._mark_failed(project_id, message)
                raise RuntimeError(message)
            dense_vectors.extend(batch_dense)
            sparse_vectors.extend(batch_sparse)
            self._log_progress(project_id, "编码批次", batch_index, total_batches)
        return dense_vectors, sparse_vectors

    def _log_progress(self, project_id: str, stage: str, step: int, total: int) -> None:
        """记录同步阶段进度日志（事件名定界，含项目、阶段与序号/总数）。

        Args:
            project_id: 当前同步的本体项目 ID。
            stage: 中文阶段名（如拉取完成、编码批次）。
            step: 当前阶段序号（从 1 起）。
            total: 阶段总数。
        Returns:
            None。
        """
        self.logger.info("====本体同步进度==: 项目 %s，阶段 %s（%s/%s）", project_id, stage, step, total)

    @staticmethod
    def _build_rows(elements: list[dict], dense_vectors: list, sparse_vectors: list) -> list[dict]:
        """组装 Milvus 行：元素字典 + 双向量 + 写入时间戳。

        Args:
            elements: 元素字典列表。
            dense_vectors: 与元素逐条对应的稠密向量列表。
            sparse_vectors: 与元素逐条对应的稀疏向量列表（``{词元索引: 权重}``）。
        Returns:
            可直接写入 ``OntologyStore.upsert`` 的行列表。
        """
        # timestamp：本轮全部行共用的写入时间戳（Unix 秒，整数）。
        timestamp = int(time.time())
        rows = []
        for index, element in enumerate(elements):
            rows.append({
                **element,
                "dense_vector": dense_vectors[index],    # 检索文本稠密向量
                "sparse_vector": sparse_vectors[index],  # 检索文本稀疏向量
                "timestamp": timestamp,                  # 写入时间戳
            })
        return rows

    def _mark_failed(self, project_id: str, message: str) -> None:
        """把失败原因写入账本失败标记（自身失败只记日志，不覆盖原异常）。

        Milvus 不可用时 ``mark_failed`` 会抛异常；此处捕获后记 error
        日志，调用方随后的 ``raise`` 仍抛出原始异常。

        Args:
            project_id: 本体项目 ID（多项目部署下只标记当前失败项目）。
            message: 失败原因描述（不含令牌与密钥）。
        Returns:
            None。
        """
        try:
            self.ledger.mark_failed(project_id, self.platform_url, message)
        except Exception as mark_exc:
            self.logger.error(
                "====本体同步失败标记写入账本失败==: 项目 %s，标记失败原因：%s",
                project_id,
                mark_exc,
            )
