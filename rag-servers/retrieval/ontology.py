"""本体检索模块：语义检索编排、精确列举/取元素与共享查询服务入口。

主要 Input：检索查询（元素类型、项目、分数阈值等可选参数）、列举过滤
条件、平台引用码与 HTTP 入口的查询参数。
主要 Output：按融合分归一化排序后的本体元素 records 列表、账本精简
列举结果、单元素详情（或 None）与 ``{model_id, query, count, elements}``
共享服务返回字典。

本模块合并原编排层（OntologyRetriever）与查询服务（HTTP 检索端点
共用入口）：编码与混合检索委托 ``retrieval.service``，元素集合
定位与客户端委托 ``vector_store.collections.OntologyStore``，精确查询委托
``vector_store.ontology_ledger.OntologyLedger``。语义检索面向单个项目
（缺省默认项目；显式 ``project_id`` 须在配置列表内）；精确列举与单元素
查询保留「None = 全部配置项目」的管理面语义。仅接受配置
``INDEXED_ELEMENT_TYPES`` 内的类型。分数口径为融合分归一化
（``fusion_normalized``）；编码与向量检索失败原样抛出。
"""

from base.create_logger import logger
from retrieval.hybrid_search import normalize_scores
from retrieval.service import MAX_TOP_K, SCORE_SOURCE_FUSION, RetrievalService, RetrievalTarget
from retrieval.service import retrieval_service as retrieval_service_instance
from retrieval.trace import current_trace, finish_trace, start_trace
from retrieval.validation import normalize_element_types, validate_project_id
from base.config import OntologyConfig
from vector_store.collections import OntologyStore
from vector_store.embedding_client import EmbeddingClient
from vector_store.filters import escape_expr, json_list
from vector_store.ontology_ledger import OntologyLedger
from vector_store.schemas import ONTOLOGY_OUTPUT_FIELDS


# ===========一、编排常量==========
# LOG_QUERY_PREVIEW_CHARS：检索完成日志中查询预览的最大字符数（超长截断）。
LOG_QUERY_PREVIEW_CHARS = 30


# ===========二、检索编排==========
class OntologyRetriever:
    """面向 Agent 的本体元数据检索编排器。

    Input:
        ``OntologyConfig`` 配置实例，及可注入的 store（Milvus 存储层）、
        embedder（双向量编码客户端）与 ledger（Milvus 账本）；缺省取项目
        既有单例或按既有方式构造，检索统一委托 ``retrieval.service``。
    Return:
        ``search(...)`` 返回按融合分归一化排序后的本体元素 records
        列表；``list_elements(...)`` 返回账本精简列举；
        ``get_element(...)`` 返回账本单元素详情（不存在时 None）。
    """

    def __init__(
        self,
        config: OntologyConfig,
        store: OntologyStore | None = None,
        embedder: EmbeddingClient | None = None,
        ledger: OntologyLedger | None = None,
    ) -> None:
        """装配配置与协作组件（缺省单例/既有方式构造，测试可全量替身）。

        Args:
            config: 本体检索配置（含项目 ID 列表、默认检索项目与检索调参项）。
            store: Milvus 存储层；缺省按 ``OntologyConfig`` 构造
                ``OntologyStore``。
            embedder: 双向量编码客户端；传入时构造带该编码器的统一检索
                服务，缺省复用统一检索服务包级单例。
            ledger: 本体账本；缺省按既有方式构造 ``OntologyLedger``。
        Returns:
            None。
        """
        self.config = config
        # project_ids：全部配置项目（元素集合按项目独立；精确列举的聚合
        # 范围与集合预初始化都遍历它，构造时固化）。
        self.project_ids = tuple(config.PROJECT_IDS)
        # project_id：主项目 ID（首个；兼容单项目语义的引用入口）。
        self.project_id = config.PROJECT_ID
        # default_project_id：语义检索缺省目标项目（显式传 project_id 时以
        # 显式值为准；构造时固化）。
        self.default_project_id = config.DEFAULT_PROJECT_ID
        self.logger = logger
        # 协作组件：Milvus 存储层、统一检索服务与 Milvus 账本。
        self.store = store or self._build_store(config)
        # retrieval_service：统一检索服务（编码+混合检索统一由它完成）；
        # 注入 embedder 时构造独立实例，否则复用包级单例。
        self.retrieval_service = (
            RetrievalService(embedder=embedder)
            if embedder is not None
            else retrieval_service_instance
        )
        self.ledger = ledger or OntologyLedger()
        # _collection_ready：集合初始化标记（本进程只执行一次）。
        self._collection_ready = False

    # ===========二 1、语义检索==========
    def search(
        self,
        query: str,
        top_k: int | None = None,
        element_types: list[str] | tuple[str, ...] | None = None,
        include_disabled: bool = False,
        score_threshold: float | None = None,
        project_id: str | None = None,
    ) -> list[dict]:
        """语义检索本体元素：编码 → 混合召回 → 融合分归一化裁剪。

        Args:
            query: 检索查询（去空白后为空即报错）。
            top_k: 返回条数；缺省取 ``config.RETRIEVAL_K``，必须为正整数。
            element_types: 可选元素类型过滤，每项须在
                ``config.INDEXED_ELEMENT_TYPES``（已入库类型）内。
            include_disabled: 是否包含停用元素；默认仅检索启用元素。
            score_threshold: 可选分数阈值（0~1），低于阈值的记录被丢弃。
            project_id: 可选目标项目；None 时检索默认项目，非 None 时须在
                ``config.PROJECT_IDS`` 内。本体检索只查单个项目。
        Returns:
            records 列表，每项含 ``element_id``/``element_type``/``ref_code``/
            ``model_id``/``name``/``enabled``/``parent_id``/``score``/
            ``score_source``/``payload``，按分数降序。
        Raises:
            ValueError: 查询为空、元素类型未入库、project_id 不在配置列表、
                top_k 或阈值非法时抛出。
            RuntimeError: 双向量编码失败时透传（不吞，链路不静默降级）。
            Exception: Milvus 检索失败时透传统一检索服务异常。
        """
        #   1. 参数校验：非法输入直接报错，不静默修正。
        if query is None or not str(query).strip():
            raise ValueError("查询不可为空（去空白后为空串）")
        trimmed_query = str(query).strip()
        # target_project：目标项目（显式 project_id 优先，缺省取默认项目）。
        target_project = project_id if project_id is not None else self.default_project_id
        self._check_project_id(target_project)
        if element_types is not None:
            invalid_types = [
                t for t in element_types if t not in self.config.INDEXED_ELEMENT_TYPES
            ]
            if invalid_types:
                raise ValueError(
                    f"element_types 含未入库类型: {invalid_types}，"
                    f"可选：{list(self.config.INDEXED_ELEMENT_TYPES)}"
                )
        final_k = top_k if top_k is not None else self.config.RETRIEVAL_K
        if not isinstance(final_k, int) or isinstance(final_k, bool) or final_k <= 0:
            raise ValueError(f"top_k={final_k!r} 必须为正整数")
        if score_threshold is not None and (
            not isinstance(score_threshold, (int, float))
            or isinstance(score_threshold, bool)
            or not (0 <= score_threshold <= 1)
        ):
            raise ValueError(f"score_threshold={score_threshold!r} 必须落在 0~1")

        #   2. 集合就绪（本进程只执行一次，覆盖全部配置项目）→ 构造目标
        #      集合检索目标 → 统一检索服务完成编码与混合召回。
        self._ensure_collection()
        target = RetrievalTarget(
            client=self.store.get_client(),
            collection_name=self.store.collection_name_for(target_project),
            output_fields=tuple(ONTOLOGY_OUTPUT_FIELDS),
            metric_type=self.config.METRIC_TYPE,
            group_by_field=None,
        )
        hits = self.retrieval_service.retrieve(
            trimmed_query,
            target,
            limit=final_k * self.config.RECALL_RATIO,
            expr=self._build_expr(element_types, include_disabled, target_project),
        )

        #   3. 融合分归一化 → 阈值过滤与 top_k 截断。
        records = self._score_and_build(hits, final_k, score_threshold)
        self.logger.info(
            "====本体检索完成==: query=%s, 召回 %s → 返回 %s 条",
            trimmed_query[:LOG_QUERY_PREVIEW_CHARS],
            len(hits),
            len(records),
        )
        return records

    # ===========二 2、精确列举==========
    def list_elements(
        self,
        element_type: str | None = None,
        include_disabled: bool = False,
        keyword: str | None = None,
        limit: int | None = None,
        project_id: str | None = None,
    ) -> list[dict]:
        """按条件精确列举本体元素（元素集合就绪后委托账本标量查询）。

        Args:
            element_type: 可选元素类型过滤；非 None 时须在
                ``config.INDEXED_ELEMENT_TYPES``（已入库类型）内。
            include_disabled: 是否包含停用元素；默认仅返回启用元素。
            keyword: 可选关键字；非空时按名称或引用码不区分大小写包含过滤。
            limit: 可选返回条数上限；非 None 时必须为正整数。
            project_id: 可选项目过滤；None 时列举全部配置项目。
        Returns:
            精简字段列表：``id``/``model_id``/``element_type``/``ref_code``/
            ``name``/``enabled``/``parent_id``。
        Raises:
            ValueError: 元素类型未入库、project_id 或 limit 非法时抛出。
            Exception: 元素集合准备或账本查询失败时透传。
        """
        if element_type is not None and element_type not in self.config.INDEXED_ELEMENT_TYPES:
            raise ValueError(
                f"element_type={element_type!r} 未入库，可选："
                f"{list(self.config.INDEXED_ELEMENT_TYPES)}"
            )
        self._check_project_id(project_id)
        if limit is not None and (
            not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0
        ):
            raise ValueError(f"limit={limit!r} 必须为正整数")
        self._ensure_collection()
        rows = self.ledger.list_elements(
            project_id,
            element_type=element_type,
            include_disabled=include_disabled,
        )
        if keyword and keyword.strip():
            # needle：小写关键字（名称与引用码都不区分大小写匹配）。
            needle = keyword.strip().lower()
            rows = [
                row
                for row in rows
                if needle in str(row.get("name") or "").lower()
                or needle in str(row.get("ref_code") or "").lower()
            ]
        if limit is not None:
            rows = rows[:limit]
        return [
            {
                "id": row.get("id"),
                "model_id": row.get("model_id"),
                "element_type": row.get("element_type"),
                "ref_code": row.get("ref_code"),
                "name": row.get("name"),
                "enabled": row.get("enabled"),
                "parent_id": row.get("parent_id"),
            }
            for row in rows
        ]

    # ===========二 3、单元素查询==========
    def get_element(self, ref_code: str, project_id: str | None = None) -> dict | None:
        """按引用码精确取单个元素（账本行原样透传，不裁剪字段）。

        Args:
            ref_code: 平台稳定引用标识（去空白后为空即报错）。
            project_id: 可选项目过滤；None 时跨全部配置项目查询。
        Returns:
            账本元素行字典；不存在时返回 ``None``。
        Raises:
            ValueError: 引用码为空或 project_id 不在配置列表时抛出；
                跨项目查询命中多个项目时透传账本歧义错误。
            Exception: 元素集合准备或账本查询失败时透传。
        """
        if ref_code is None or not str(ref_code).strip():
            raise ValueError("ref_code 不可为空（去空白后为空串）")
        self._check_project_id(project_id)
        self._ensure_collection()
        return self.ledger.get_element(project_id, str(ref_code).strip())

    # ===========二 4、内部辅助==========
    def _check_project_id(self, project_id: str | None) -> None:
        """校验项目过滤参数在配置的项目列表内（None 表示不过滤，直接放行）。

        Args:
            project_id: 调用方传入的项目 ID。
        Returns:
            None。
        Raises:
            ValueError: 非 None 且不在 ``config.PROJECT_IDS`` 内时抛出。
        """
        if project_id is not None and project_id not in self.project_ids:
            raise ValueError(
                f"project_id={project_id!r} 不在本体配置项目内，可选：{self.project_ids}"
            )

    @staticmethod
    def _build_store(config: OntologyConfig) -> OntologyStore:
        """按本体配置构造存储层（委托统一构造入口）。

        Args:
            config: 本体检索配置（集合名与索引参数）。
        Returns:
            注入全部参数的 ``OntologyStore`` 实例。
        """
        return OntologyStore.from_config(config)

    def _ensure_collection(self) -> None:
        """确保全部配置项目的元素集合已初始化（本进程只执行一次，失败透传）。

        Returns:
            None。
        Raises:
            Exception: 任一项目集合准备失败时透传存储层异常。
        """
        if self._collection_ready:
            return
        for project_id in self.project_ids:
            self.store.ensure_collection(project_id)
        self._collection_ready = True

    def _build_expr(
        self,
        element_types: list[str] | tuple[str, ...] | None,
        include_disabled: bool,
        project_id: str,
    ) -> str:
        """构造项目隔离 + 类型过滤 + 启用状态的 Milvus 过滤表达式。

        Args:
            element_types: 可选元素类型列表；非空时用 ``json_list`` 序列化。
            include_disabled: True 时不追加启用状态条件。
            project_id: 目标项目（检索只查单项目集合，项目子句恒为等值）。
        Returns:
            以 ``and`` 连接的条件表达式（未启用的段自动省略）。
        """
        clauses = [f'model_id == "{escape_expr(project_id)}"']
        if element_types:
            clauses.append(f"element_type in {json_list(list(element_types))}")
        if not include_disabled:
            clauses.append("enabled == true")
        return " and ".join(clauses)

    def _score_and_build(
        self,
        hits: list[dict],
        top_k: int,
        score_threshold: float | None,
    ) -> list[dict]:
        """按归一化融合分排序并组装最终 records。

        Args:
            hits: 混合检索命中列表（入库类型 parent_id 均为自身，无分组语义）。
            top_k: 返回条数上限。
            score_threshold: 可选分数阈值（0~1）。
        Returns:
            records 列表；``score_source`` 恒为 ``fusion_normalized``。
        """
        if not hits:
            trace = current_trace()
            if trace is not None:
                trace.add_stage(
                    "final",
                    top_k=top_k,
                    threshold=score_threshold,
                    returned=0,
                    kept=[],
                    dropped_threshold=[],
                    dropped_top_k=[],
                )
            self.logger.warning("====本体检索没有命中任何元素，返回空结果==")
            return []
        scores = normalize_scores([float(hit.get("score") or 0.0) for hit in hits])
        paired = sorted(zip(hits, scores), key=lambda pair: pair[1], reverse=True)
        records = []
        trace = current_trace()
        kept: list[dict] = []
        dropped_threshold: list[dict] = []
        dropped_top_k: list[dict] = []
        for hit, score in paired:
            if len(records) >= top_k:
                dropped_top_k.append(
                    {"element_id": hit.get("id"), "score": round(score, 4)}
                )
                continue
            # 逐条过滤（不 break）：低分候选跳过后仍继续看后续候选。
            if score_threshold is not None and score < score_threshold:
                dropped_threshold.append(
                    {"element_id": hit.get("id"), "score": round(score, 4)}
                )
                continue
            kept.append({"element_id": hit.get("id"), "score": round(score, 4)})
            entity = hit.get("entity") or {}
            records.append(
                {
                    "element_id": hit.get("id"),
                    "model_id": entity.get("model_id", ""),
                    "element_type": entity.get("element_type", ""),
                    "ref_code": entity.get("ref_code", ""),
                    "name": entity.get("name", ""),
                    "enabled": entity.get("enabled", False),
                    "parent_id": entity.get("parent_id", ""),
                    "score": round(score, 4),
                    "score_source": SCORE_SOURCE_FUSION,
                    "payload": entity.get("payload") or {},
                }
            )
        if trace is not None:
            trace.add_stage(
                "final",
                top_k=top_k,
                threshold=score_threshold,
                returned=len(records),
                kept=kept,
                dropped_threshold=dropped_threshold,
                dropped_top_k=dropped_top_k,
            )
        return records


# ===========三、本体检索共享服务==========
# ontology_config：本体配置单例（导入期即 fail-fast 校验 config.ini [ontology] 段）。
ontology_config = OntologyConfig()
# _ontology_retriever：懒构造的本体检索器缓存——import 期不构造、不连接任何
# 服务，首次经 _get_ontology_retriever 构建后进程内复用。
_ontology_retriever = None


def _get_ontology_retriever():
    """取本体检索器单例（首次调用构造并缓存，懒就绪）。

    测试通过替换本函数注入替身（不触碰真实 Milvus/本体平台）。

    Returns:
        ``OntologyRetriever`` 单例（以模块级 ``ontology_config`` 构造）。
    """
    global _ontology_retriever
    if _ontology_retriever is None:
        _ontology_retriever = OntologyRetriever(ontology_config)
    return _ontology_retriever


def search_ontology(
    query: str,
    top_k: int | None = None,
    element_type: str | list[str] | None = None,
    score_threshold: float = 0.0,
    include_disabled: bool = False,
    project_id: str | None = None,
) -> dict:
    """执行本体检索：校验与钳制参数 → 委托本体检索编排层。

    Args:
        query: 检索查询文本（去空白后送检索器）。
        top_k: 返回条数（钳制 1~MAX_TOP_K；None 取配置 ``RETRIEVAL_K``）。
        element_type: 可选元素类型过滤（单值或列表，须为已入库类型）。
        score_threshold: 相关度阈值（钳制 0~1；0 视为不过滤）。
        include_disabled: 是否包含已停用元素。
        project_id: 可选目标项目（须在配置项目内）；None 检索默认项目。
    Returns:
        ``{model_id, query, count, elements}``；model_id 为指定的项目或
        默认项目（未指定时）。
    Raises:
        ValueError: 查询为空、元素类型未入库或项目 ID 非法时抛出。
        Exception: 本体检索器编码或 Milvus 查询失败时透传。
    """
    if not query or not query.strip():
        raise ValueError("query 不能为空")
    element_types = normalize_element_types(
        element_type, ontology_config.INDEXED_ELEMENT_TYPES
    )
    validate_project_id(project_id, ontology_config.PROJECT_IDS)
    resolved_top_k = ontology_config.RETRIEVAL_K if top_k is None else int(top_k)
    final_top_k = min(max(resolved_top_k, 1), MAX_TOP_K)
    threshold = min(max(float(score_threshold or 0.0), 0.0), 1.0)
    resolved_project_id = project_id or ontology_config.DEFAULT_PROJECT_ID
    trace = start_trace(
        query,
        "ontology",
        project_id=resolved_project_id,
        top_k=final_top_k,
        element_type=element_types,
        include_disabled=include_disabled,
        score_threshold=threshold,
    )
    try:
        records = _get_ontology_retriever().search(
            query.strip(),
            top_k=final_top_k,
            element_types=element_types,
            include_disabled=include_disabled,
            score_threshold=threshold if threshold > 0 else None,
            project_id=project_id,
        )
        return {
            "model_id": resolved_project_id,
            "query": query,
            "count": len(records),
            "elements": records,
        }
    except Exception as exc:
        trace.set_error(exc)
        raise
    finally:
        finish_trace(trace)
