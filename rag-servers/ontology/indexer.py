"""本体元数据同步编排：拉取工作区模型并全量入库的可重试链路。

主要 Input：``OntologyConfig`` 配置与可注入的协作组件——平台客户端
（``MetadataClient``）、Milvus 存储层（``OntologyStore``）、PostgreSQL
账本（``OntologyLedger``）、双向量编码客户端与单元化函数
（``ModelIndex -> list[dict]``）。
主要 Output：单轮同步的统计字典（修订号、元素数、分类型计数、警告与
同步时间）；失败时账本行标记 failed 并原样抛出异常。

链路：拉取 → 快照哈希变更检测（内容未变跳过，画布坐标 ``position``
不参与哈希）→ 模型校验 → 单元化 → 契约校验 → 集合就绪 → 分批编码 →
写 Milvus（先删旧再插新）→ 写账本（单事务整库替换）。任何环节失败都
先 ``mark_failed`` 再原样抛出，不降级、不吞异常、不在失败后继续写入；
``mark_failed`` 自身失败只记日志，绝不覆盖原始异常。
"""

import hashlib
import json
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone

from base.create_logger import logger
from core.embedding_client import EmbeddingClient, embedding_client
from ontology.config import OntologyConfig
from ontology.metadata_client import MetadataClient
from ontology.model import ModelIndex
from ontology.schema import ELEMENT_TYPES
from ontology.store import OntologyStore
from ontology.validate import validate_model
from storage.postgres_ontology import ONTOLOGY_STATUS_INGESTED, OntologyLedger


# ===========一、模块常量与异常==========
# VALIDATION_ERROR_PREVIEW_COUNT：校验失败消息中展开错误详情的最大条数
# （超出部分只报总数，避免异常文本过长；具名常量，不写魔法数值）。
VALIDATION_ERROR_PREVIEW_COUNT = 5
# REQUIRED_ELEMENT_KEYS：单元化元素行的必需键全集（契约校验基准，
# 与账本 replace_model 与 Milvus 行所需的业务字段一致）。
REQUIRED_ELEMENT_KEYS = (
    "id",
    "model_id",
    "element_type",
    "ref_code",
    "name",
    "enabled",
    "parent_id",
    "search_text",
    "content",
    "payload",
    "content_hash",
)
# STRING_ELEMENT_KEYS：契约上必须为字符串的元素字段（id 单独要求非空）。
STRING_ELEMENT_KEYS = ("name", "parent_id", "search_text", "content", "content_hash")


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
    """已有一轮同步在执行时抛出（同步按项目串行，不允许并发重入）。"""


# ===========二、快照哈希与元素契约校验==========
def _strip_position(value: object) -> object:
    """递归剔除字典中的 ``position`` 键（画布坐标），不修改入参。

    Args:
        value: 任意嵌套结构（dict / list / 标量）。
    Returns:
        剔除 ``position`` 后的新结构；标量原样返回。
    """
    if isinstance(value, dict):
        return {
            key: _strip_position(item)
            for key, item in value.items()
            if key != "position"
        }
    if isinstance(value, list):
        return [_strip_position(item) for item in value]
    return value


def compute_snapshot_hash(data: dict) -> str:
    """计算工作区模型快照的内容哈希（变更检测依据）。

    先递归剔除所有字典中的 ``position`` 键——画布坐标只反映布局拖动，
    不应触发重建；再对剩余结构做规范化 JSON（``ensure_ascii=False``、
    键排序、紧凑分隔符、不可序列化对象取 ``str``）后取 sha256。

    Args:
        data: 工作区模型原始 dict（纯函数，不做修改）。
    Returns:
        sha256 十六进制摘要文本。
    """
    # normalized：剔除坐标后的规范化 JSON 文本；default=str 容忍不可序列化对象。
    normalized = json.dumps(
        _strip_position(data),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def validate_elements(elements: list[dict], model_id: str) -> None:
    """校验单元化元素行的入库契约（单元化模块的缺陷不能写坏库）。

    纯函数：不修改入参；任一元素不满足契约立即抛 ``ValueError`` 并点名
    元素序号、元素 ID 与违规字段。

    Args:
        elements: 单元化产出的元素字典列表。
        model_id: 本体项目 ID（每行的 ``model_id`` 必须与之一致）。
    Returns:
        None。
    Raises:
        ValueError: 任一元素缺必需键、id 非空字符串约束被破坏或全列表
            重复、model_id 不符、元素类型非法、字符串字段类型错误、
            enabled 非布尔或 payload 非字典时抛出。
    """
    # seen_ids：已登记的元素 id -> 首次出现的序号（重复检测）。
    seen_ids: dict[str, int] = {}
    for index, element in enumerate(elements):
        # position_text：出错时定位到元素序号与元素 ID 的消息前缀。
        position_text = f"第 {index + 1} 个元素（id={element.get('id')!r}）"
        missing = [key for key in REQUIRED_ELEMENT_KEYS if key not in element]
        if missing:
            raise ValueError(f"{position_text}缺少必需键：{missing}")
        #   1. id：必须为非空字符串且全列表唯一。
        element_id = element["id"]
        if not isinstance(element_id, str) or not element_id.strip():
            raise ValueError(
                f"第 {index + 1} 个元素：id 必须为非空字符串，实际为 {element_id!r}"
            )
        if element_id in seen_ids:
            raise ValueError(
                f"第 {index + 1} 个元素：id 重复：{element_id!r}"
                f"（首次出现在第 {seen_ids[element_id] + 1} 个）"
            )
        seen_ids[element_id] = index
        #   2. model_id 必须与本次同步的项目一致。
        if element["model_id"] != model_id:
            raise ValueError(
                f"{position_text}：model_id={element['model_id']!r} 与项目 {model_id!r} 不符"
            )
        #   3. element_type 必须在元素类型全集内。
        if element["element_type"] not in ELEMENT_TYPES:
            raise ValueError(
                f"{position_text}：element_type={element['element_type']!r} 非法，"
                f"可选：{ELEMENT_TYPES}"
            )
        #   4. 字符串字段类型检查。
        for key in STRING_ELEMENT_KEYS:
            if not isinstance(element[key], str):
                raise ValueError(
                    f"{position_text}：{key} 必须为字符串，实际为 {element[key]!r}"
                )
        #   5. enabled 必须是布尔值。
        if not isinstance(element["enabled"], bool):
            raise ValueError(
                f"{position_text}：enabled 必须为布尔值，实际为 {element['enabled']!r}"
            )
        #   6. payload 必须是字典。
        if not isinstance(element["payload"], dict):
            raise ValueError(
                f"{position_text}：payload 必须为字典，实际为 {element['payload']!r}"
            )


# ===========三、同步编排==========
class OntologyIndexer:
    """本体元数据同步编排器：把工作区模型全量写入 Milvus 与账本。

    Input:
        ``OntologyConfig`` 配置，及可注入的 client（平台客户端）、store
        （Milvus 存储层）、ledger（PostgreSQL 账本）、embedder（双向量
        编码客户端）与 builder（单元化函数）。
    Return:
        ``sync(force)`` 返回单轮同步统计字典；失败时账本标记 failed 并
        原样抛出异常。
    """

    def __init__(
        self,
        config: OntologyConfig,
        client: MetadataClient | None = None,
        store: OntologyStore | None = None,
        ledger: OntologyLedger | None = None,
        embedder: EmbeddingClient | None = None,
        builder: Callable[[ModelIndex], list[dict]] | None = None,
    ) -> None:
        """装配配置与协作组件（缺省取既有单例与统一构造入口）。

        ``builder`` 缺省值在本构造函数内部延迟导入
        ``ontology.elements.build_elements``，而不是模块顶层导入：单元化
        模块可能在本模块之后才完成实现（并行开发），顶层导入会让
        ``ontology.elements`` 尚不存在时 ``import ontology.indexer`` 直接
        失败；构造函数内导入把依赖推迟到真正构造缺省编排器的时刻，且
        注入替身的调用方（如测试）完全不触发该导入。

        Args:
            config: 本体配置（项目 ID、平台地址与编码批大小来源）。
            client: 平台客户端；缺省构造 ``MetadataClient(config)``。
            store: Milvus 存储层；缺省按 ``OntologyStore.from_config(config)``
                构造（与检索编排共用统一构造入口）。
            ledger: PostgreSQL 账本；缺省构造 ``OntologyLedger()``。
            embedder: 双向量编码客户端；缺省取项目包级单例。
            builder: 单元化函数（``ModelIndex -> list[dict]``）；缺省延迟
                导入 ``ontology.elements.build_elements``。
        Returns:
            None。
        """
        self.config = config
        # project_id / platform_url：构造时固化的项目 ID 与平台地址，
        # 账本写入与失败标记全程使用，不随 config 事后变动。
        self.project_id = config.PROJECT_ID
        self.platform_url = config.PLATFORM_BASE_URL
        # 协作组件：平台拉取、Milvus 存储、PostgreSQL 账本与双向量编码。
        self.client = client or MetadataClient(config)
        self.store = store or OntologyStore.from_config(config)
        self.ledger = ledger or OntologyLedger()
        self.embedder = embedder or embedding_client
        if builder is not None:
            # builder：注入的单元化函数（替身路径不触发 elements 导入）。
            self.builder = builder
        else:
            # 缺省 builder：构造函数内部延迟导入（原因见本方法 docstring）。
            from ontology.elements import build_elements

            self.builder = build_elements
        # _sync_lock：同步互斥锁（非阻塞获取，保证同一实例串行同步）。
        self._sync_lock = threading.Lock()
        self.logger = logger

    # ===========三 1、同步入口==========
    def sync(self, force: bool = False) -> dict:
        """执行一轮同步：拉取 → 变更检测 → 校验 → 编码入库 → 记账。

        Args:
            force: True 时跳过内容哈希变更检测，强制重建入库。
        Returns:
            统计字典：``model_id``（项目 ID）、``revision``（工作区修订
            号，跳过时取账本行）、``skipped``（内容未变而跳过）、
            ``element_count``（写入元素数，跳过时 0）、``counts_by_type``
            （元素类型 -> 数量，跳过时空字典）、``warnings``（模型校验
            警告）、``synced_at``（ISO 时间，跳过时 None）。
        Raises:
            OntologySyncBusyError: 已有一轮同步在执行时抛出。
            OntologyValidationError: 模型校验不通过时抛出。
            ValueError: 单元化元素行契约不满足时抛出。
            Exception: 拉取、查询账本、集合准备、编码或写入失败时原样
                抛出（账本已标记失败）。
        """
        #   1. 并发保护：非阻塞获取锁，拿不到说明已有一轮同步在执行。
        if not self._sync_lock.acquire(blocking=False):
            raise OntologySyncBusyError(
                "已有一轮本体同步在执行，请等待当前同步完成后再触发"
            )
        try:
            return self._run_sync(force)
        finally:
            self._sync_lock.release()

    def _run_sync(self, force: bool) -> dict:
        """在持有同步锁的前提下执行整条同步链路（步骤见模块 docstring）。

        Args:
            force: True 时跳过变更检测强制重建。
        Returns:
            同步统计字典（字段见 ``sync`` 的 Returns 说明）。
        Raises:
            Exception: 各环节失败时先 ``mark_failed`` 再原样抛出。
        """
        #   2. 拉取工作区模型：任何异常先标记失败再原样抛出。
        try:
            data = self.client.fetch_workspace_model()
        except Exception as exc:
            self._mark_failed(f"拉取工作区模型失败：{exc}")
            raise
        #   3. 快照哈希：剔除画布坐标后作为变更检测基准。
        content_hash = compute_snapshot_hash(data)
        #   4. 变更检测：非强制、账本行已入库且哈希一致时跳过。
        if not force:
            existing = self._fetch_ledger_model()
            if self._unchanged(existing, content_hash):
                return self._skipped_result(existing)
        #   5. 建索引并校验模型：校验不通过拒绝入库；步骤意外异常同样先标记再抛出。
        try:
            model = ModelIndex(data, self.project_id)
            result = validate_model(model)
        except Exception as exc:
            self._mark_failed(f"本体模型索引与校验失败：{exc}")
            raise
        if not result.ok:
            raise self._validation_failure(result)
        #   6. 单元化 + 契约校验：单元化缺陷不能写坏库。
        try:
            elements = self.builder(model)
            validate_elements(elements, self.project_id)
        except Exception as exc:
            self._mark_failed(f"本体元素单元化失败：{exc}")
            raise
        #   7. 集合就绪：字段 / 索引不一致时存储层抛错拒绝服务。
        try:
            self.store.ensure_collection()
        except Exception as exc:
            self._mark_failed(f"本体元数据集合准备失败：{exc}")
            raise
        #   8. 分批编码：按配置批大小切批，逐批编码并校验返回数量。
        dense_vectors, sparse_vectors = self._encode_batches(elements)
        #   9. 写 Milvus：先删旧再插新（全量替换语义）。
        rows = self._build_rows(elements, dense_vectors, sparse_vectors)
        try:
            self.store.delete_by_model(self.project_id)
            self.store.insert(rows)
        except Exception as exc:
            self._mark_failed(f"本体元素写入 Milvus 失败：{exc}")
            raise
        #   10. 写账本：单事务整库替换模型行与元素行。
        model_row = {
            "id": self.project_id,              # 本体项目 ID
            "name": None,                       # 接口不返回项目名，置空
            "platform_url": self.platform_url,  # 平台接口根地址
            "revision": model.revision,         # 工作区修订号
            "element_count": len(elements),     # 元素数量
            "snapshot": data,                   # 工作区原始响应
            "content_hash": content_hash,       # 快照内容哈希
        }
        try:
            self.ledger.replace_model(model_row, elements)
        except Exception as exc:
            self._mark_failed(f"本体账本写入失败：{exc}")
            raise
        #   11. 成功：统计分类型计数并返回统计字典。
        counts_by_type: dict[str, int] = {}
        for element in elements:
            counts_by_type[element["element_type"]] = (
                counts_by_type.get(element["element_type"], 0) + 1
            )
        self.logger.info(
            "====本体同步完成==: 项目 %s，修订号 %s，元素 %s 个，各类型 %s，强制=%s",
            self.project_id,
            model.revision,
            len(elements),
            counts_by_type,
            force,
        )
        return {
            "model_id": self.project_id,
            "revision": model.revision,
            "skipped": False,
            "element_count": len(elements),
            "counts_by_type": counts_by_type,
            "warnings": list(result.warnings),
            "synced_at": datetime.now(timezone.utc).isoformat(),
        }

    # ===========三 2、内部辅助==========
    def _fetch_ledger_model(self) -> dict | None:
        """查询账本中的模型行；查询失败先标记失败再原样抛出。

        Returns:
            账本模型行字典；无记录时 None。
        Raises:
            Exception: 账本查询失败时原样抛出。
        """
        try:
            return self.ledger.get_model(self.project_id)
        except Exception as exc:
            self._mark_failed(f"查询本体账本模型行失败：{exc}")
            raise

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

    def _skipped_result(self, existing: dict) -> dict:
        """构造跳过分支的统计字典并记跳过日志。

        Args:
            existing: 账本模型行（revision 据此上报）。
        Returns:
            ``skipped=True`` 的统计字典（元素数为 0、不携带警告与时间）。
        """
        # skipped_revision：账本行记录的修订号（跳过时据此上报）。
        skipped_revision = int(existing.get("revision") or 0)
        self.logger.info(
            "====本体同步跳过==: 项目 %s 内容未变，账本修订号 %s",
            self.project_id,
            skipped_revision,
        )
        return {
            "model_id": self.project_id,
            "revision": skipped_revision,
            "skipped": True,
            "element_count": 0,
            "counts_by_type": {},
            "warnings": [],
            "synced_at": None,
        }

    def _validation_failure(self, result) -> OntologyValidationError:
        """构造校验失败异常并先把失败原因写入账本（由调用方抛出）。

        Args:
            result: ``validate_model`` 的校验结果（ok 为假）。
        Returns:
            携带完整错误列表的 ``OntologyValidationError``。
        """
        # preview：前若干条错误详情（条数取具名常量，超出部分只报总数）。
        preview = result.errors[:VALIDATION_ERROR_PREVIEW_COUNT]
        detail = "；".join(preview)
        if len(result.errors) > VALIDATION_ERROR_PREVIEW_COUNT:
            detail += f"（等共 {len(result.errors)} 条错误）"
        message = f"模型校验失败，拒绝入库：{detail}"
        self._mark_failed(message)
        return OntologyValidationError(message, result.errors)

    def _encode_batches(self, elements: list[dict]) -> tuple[list, list]:
        """按配置批大小分批编码检索文本并按元素顺序拼接向量。

        Args:
            elements: 已通过契约校验的元素列表（可为空，空时不调编码）。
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
        for start in range(0, len(search_texts), batch_size):
            batch_texts = search_texts[start:start + batch_size]
            try:
                batch_dense, batch_sparse = self.embedder.encode(batch_texts)
            except Exception as exc:
                self._mark_failed(
                    f"本体元素编码失败（自第 {start} 条起共 {len(batch_texts)} 条）：{exc}"
                )
                raise
            if len(batch_dense) != len(batch_texts) or len(batch_sparse) != len(batch_texts):
                message = (
                    f"双向量编码返回数量与送编码数量不符：自第 {start} 条起共 "
                    f"{len(batch_texts)} 条，返回稠密 {len(batch_dense)} 条、"
                    f"稀疏 {len(batch_sparse)} 条"
                )
                self._mark_failed(message)
                raise RuntimeError(message)
            dense_vectors.extend(batch_dense)
            sparse_vectors.extend(batch_sparse)
        return dense_vectors, sparse_vectors

    @staticmethod
    def _build_rows(
        elements: list[dict], dense_vectors: list, sparse_vectors: list
    ) -> list[dict]:
        """组装 Milvus 行：元素字典 + 双向量 + 写入时间戳。

        Args:
            elements: 元素字典列表。
            dense_vectors: 与元素逐条对应的稠密向量列表。
            sparse_vectors: 与元素逐条对应的稀疏向量列表（``{词元索引: 权重}``）。
        Returns:
            可直接写入 ``OntologyStore.insert`` 的行列表。
        """
        # timestamp：本轮全部行共用的写入时间戳（Unix 秒，整数）。
        timestamp = int(time.time())
        return [
            {
                **element,
                "dense_vector": dense_vectors[index],    # 检索文本稠密向量
                "sparse_vector": sparse_vectors[index],  # 检索文本稀疏向量
                "timestamp": timestamp,                  # 写入时间戳
            }
            for index, element in enumerate(elements)
        ]

    def _mark_failed(self, message: str) -> None:
        """把失败原因写入账本失败标记（自身失败只记日志，不覆盖原异常）。

        PostgreSQL 不可用时 ``mark_failed`` 会抛异常；此处捕获后记 error
        日志，调用方随后的 ``raise`` 仍抛出原始异常。

        Args:
            message: 失败原因描述（不含令牌与密钥）。
        Returns:
            None。
        """
        try:
            self.ledger.mark_failed(self.project_id, self.platform_url, message)
        except Exception as mark_exc:
            self.logger.error(
                "====本体同步失败标记写入账本失败==: 项目 %s，标记失败原因：%s",
                self.project_id,
                mark_exc,
            )
