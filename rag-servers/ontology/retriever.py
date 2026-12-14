"""本体检索编排：语义检索、精确列举与单元素查询的统一门面。

主要 Input：检索查询（含元素类型过滤、分数阈值等可选参数）、列举过滤
条件与平台引用码。
主要 Output：去重重排后的本体元素 records 列表、账本精简列举结果与
单元素详情（或 None）。

职责边界：本模块是编排层，只回答「怎么过滤、怎么去重、怎么打分」；
双向量编码、混合检索力学与重排协议委托 ``core`` 既有组件，元素行的
存取委托 ``ontology/store.py``（Milvus）与 ``storage/postgres_ontology.py``
（PostgreSQL 账本）。分数口径与 ``core/rag_system.py`` 一致：重排成功
取重排分（``rerank``），重排失败回退融合分归一化（``fusion_normalized``）
且链路不中断；编码与向量检索失败则原样抛出。
"""

from base.config import Config
from base.create_logger import logger
from core.embedding_client import EmbeddingClient, embedding_client
from core.filters import escape_expr
from core.hybrid_search import normalize_scores
from core.rag_system import SCORE_SOURCE_FUSION, SCORE_SOURCE_RERANK
from core.searcher import Searcher, searcher as reranker_instance
from core.vector_schema import json_list
from ontology.config import OntologyConfig
from ontology.schema import ELEMENT_TYPES
from ontology.store import OntologyStore
from storage.postgres_ontology import OntologyLedger


# ===========一、编排常量==========
# LOG_QUERY_PREVIEW_CHARS：检索完成日志中查询预览的最大字符数（超长截断）。
LOG_QUERY_PREVIEW_CHARS = 30


# ===========二、检索编排==========
class OntologyRetriever:
    """面向 Agent 的本体元数据检索编排器。

    Input:
        ``OntologyConfig`` 配置实例，及可注入的 store（Milvus 存储层）、
        embedder（双向量编码客户端）、reranker（重排打分器）与 ledger
        （PostgreSQL 账本）；缺省取项目既有单例或按既有方式构造。
    Return:
        ``search(...)`` 返回去重重排后的本体元素 records 列表；
        ``list_elements(...)`` 返回账本精简列举；``get_element(...)``
        返回账本单元素详情（不存在时 None）。
    """

    def __init__(
        self,
        config: OntologyConfig,
        store: OntologyStore | None = None,
        embedder: EmbeddingClient | None = None,
        reranker: Searcher | None = None,
        ledger: OntologyLedger | None = None,
    ) -> None:
        """装配配置与协作组件（缺省单例/既有方式构造，测试可全量替身）。

        Args:
            config: 本体检索配置（含项目 ID、集合名与检索调参项）。
            store: Milvus 存储层；缺省按 ``OntologyConfig`` + 全局
                ``[retrieval]`` 融合参数构造 ``OntologyStore``。
            embedder: 双向量编码客户端；缺省取项目包级单例。
            reranker: 重排打分器；缺省取文档库检索器单例（复用其
                ``rerank_scores`` 的 TEI 调用与失败降级语义）。
            ledger: 本体账本；缺省按既有方式构造 ``OntologyLedger``。
        Returns:
            None。
        """
        self.config = config
        # project_id：检索过滤与账本查询都限定本项目（构造时固化）。
        self.project_id = config.PROJECT_ID
        self.logger = logger
        # 协作组件：Milvus 存储层、双向量编码、重排打分与 PostgreSQL 账本。
        self.store = store or self._build_store(config)
        self.embedder = embedder or embedding_client
        self.reranker = reranker or reranker_instance
        self.ledger = ledger or OntologyLedger()
        # _collection_ready：集合初始化标记（本进程只执行一次，
        # 对齐 mcp_server._milvus_ready 的懒就绪写法）。
        self._collection_ready = False

    # ===========二 1、语义检索==========
    def search(
        self,
        query: str,
        top_k: int | None = None,
        element_types: list[str] | tuple[str, ...] | None = None,
        include_disabled: bool = False,
        score_threshold: float | None = None,
    ) -> list[dict]:
        """语义检索本体元素：编码 → 混合召回 → 父块去重 → 重排 → 裁剪。

        Args:
            query: 检索查询（去空白后为空即报错）。
            top_k: 返回条数；缺省取 ``config.RETRIEVAL_K``，必须为正整数。
            element_types: 可选元素类型过滤，每项须在 ``ELEMENT_TYPES`` 内。
            include_disabled: 是否包含停用元素；默认仅检索启用元素。
            score_threshold: 可选分数阈值（0~1），低于阈值的记录被丢弃。
        Returns:
            records 列表，每项含 ``element_id``/``element_type``/``ref_code``/
            ``name``/``enabled``/``parent_id``/``score``/``score_source``/
            ``content``/``payload``，按分数降序。
        Raises:
            ValueError: 查询为空、元素类型非法、top_k 或阈值非法时抛出。
            RuntimeError: 双向量编码失败时透传（不吞，链路不静默降级）。
            Exception: Milvus 检索失败时透传存储层异常。
        """
        #   1. 参数校验：非法输入直接报错，不静默修正。
        if query is None or not str(query).strip():
            raise ValueError("查询不可为空（去空白后为空串）")
        trimmed_query = str(query).strip()  # 实际送编码与日志的查询文本
        if element_types is not None:
            # invalid_types：不在元素类型全集内的非法取值（点名报错）。
            invalid_types = [t for t in element_types if t not in ELEMENT_TYPES]
            if invalid_types:
                raise ValueError(
                    f"element_types 含非法取值: {invalid_types}，可选：{ELEMENT_TYPES}"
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

        #   2. 编码查询：取稠密与稀疏向量（失败直接抛出，不吞）。
        dense_vectors, sparse_vectors = self.embedder.encode([trimmed_query])

        #   3. 集合就绪（本进程只执行一次）后混合检索，召回量按 top_k 放大。
        recall_limit = final_k * self.config.RECALL_RATIO
        self._ensure_collection()
        hits = self.store.search(
            dense_vectors[0],
            sparse_vectors[0],
            limit=recall_limit,
            expr=self._build_expr(element_types, include_disabled),
        )

        #   4. 父块去重 → 重排/归一化 → 阈值过滤与 top_k 截断。
        deduped = self._dedupe_by_parent(hits)
        records, used_rerank = self._score_and_build(
            trimmed_query, deduped, final_k, score_threshold
        )
        self.logger.info(
            "====本体检索完成==: query=%s, 召回 %s → 去重 %s → 返回 %s 条, 重排=%s",
            trimmed_query[:LOG_QUERY_PREVIEW_CHARS],
            len(hits),
            len(deduped),
            len(records),
            used_rerank,
        )
        return records

    # ===========二 2、精确列举==========
    def list_elements(
        self,
        element_type: str | None = None,
        include_disabled: bool = False,
        keyword: str | None = None,
        limit: int | None = None,
    ) -> list[dict]:
        """按条件精确列举本体元素（委托账本查询，不触碰向量库）。

        Args:
            element_type: 可选元素类型过滤；非 None 时须在 ``ELEMENT_TYPES`` 内。
            include_disabled: 是否包含停用元素；默认仅返回启用元素。
            keyword: 可选关键字；非空时按「名称或引用码包含关键字
                （不区分大小写）」过滤。
            limit: 可选返回条数上限；非 None 时必须为正整数。
        Returns:
            精简字段列表：``id``/``element_type``/``ref_code``/``name``/
            ``enabled``/``parent_id``。
        Raises:
            ValueError: 元素类型或 limit 非法时抛出。
        """
        if element_type is not None and element_type not in ELEMENT_TYPES:
            raise ValueError(f"element_type={element_type!r} 非法，可选：{ELEMENT_TYPES}")
        if limit is not None and (
            not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0
        ):
            raise ValueError(f"limit={limit!r} 必须为正整数")
        rows = self.ledger.list_elements(
            self.project_id,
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
                "element_type": row.get("element_type"),
                "ref_code": row.get("ref_code"),
                "name": row.get("name"),
                "enabled": row.get("enabled"),
                "parent_id": row.get("parent_id"),
            }
            for row in rows
        ]

    # ===========二 3、单元素查询==========
    def get_element(self, ref_code: str) -> dict | None:
        """按引用码精确取单个元素（账本行原样透传，不裁剪字段）。

        Args:
            ref_code: 平台稳定引用标识（去空白后为空即报错）。
        Returns:
            账本元素行字典；不存在时返回 ``None``。
        Raises:
            ValueError: 引用码为空时抛出。
        """
        if ref_code is None or not str(ref_code).strip():
            raise ValueError("ref_code 不可为空（去空白后为空串）")
        return self.ledger.get_element(self.project_id, str(ref_code).strip())

    # ===========二 4、内部辅助==========
    @staticmethod
    def _build_store(config: OntologyConfig) -> OntologyStore:
        """按本体配置与全局融合参数构造存储层（缺省构造路径）。

        Args:
            config: 本体检索配置（集合名与索引参数）。
        Returns:
            注入全部参数的 ``OntologyStore`` 实例。
        """
        # conf：全局配置；融合四参数（策略/权重/k）取自 [retrieval] 段。
        conf = Config()
        return OntologyStore(
            collection_name=config.COLLECTION_NAME,
            index_type=config.DENSE_INDEX_TYPE,
            metric_type=config.METRIC_TYPE,
            nlist=config.NLIST,
            nprobe=config.NPROBE,
            hnsw_m=config.HNSW_M,
            hnsw_ef_construction=config.HNSW_EF_CONSTRUCTION,
            hnsw_ef=config.HNSW_EF,
            fusion_strategy=conf.FUSION_STRATEGY,
            dense_weight=conf.DENSE_WEIGHT,
            sparse_weight=conf.SPARSE_WEIGHT,
            rrf_k=conf.RRF_K,
        )

    def _ensure_collection(self) -> None:
        """确保本体元数据集合已初始化（本进程只执行一次，失败透传）。

        Returns:
            None。
        Raises:
            Exception: 集合准备失败时透传存储层异常。
        """
        if self._collection_ready:
            return
        self.store.ensure_collection()
        self._collection_ready = True

    def _build_expr(
        self,
        element_types: list[str] | tuple[str, ...] | None,
        include_disabled: bool,
    ) -> str:
        """构造项目隔离 + 类型过滤 + 启用状态的 Milvus 过滤表达式。

        Args:
            element_types: 可选元素类型列表；非空时用 ``json_list`` 序列化。
            include_disabled: True 时不追加启用状态条件。
        Returns:
            以 ``and`` 连接的三段表达式（未启用的段自动省略）。
        """
        clauses = [f'model_id == "{escape_expr(self.project_id)}"']
        if element_types:
            clauses.append(f"element_type in {json_list(list(element_types))}")
        if not include_disabled:
            clauses.append("enabled == true")
        return " and ".join(clauses)

    def _dedupe_by_parent(self, hits: list[dict]) -> list[dict]:
        """命中按分数降序遍历，同一 parent_id 只保留分数最高的一个。

        属性单元的 ``parent_id`` 是所属实体单元 ID，其余元素等于自身 ID，
        因此去重效果是同一实体下只留最相关的一个命中（对齐
        ``core/searcher.py`` 的父块去重语义）。

        Args:
            hits: 混合检索命中列表（``id``/``score``/``entity`` 字典）。
        Returns:
            保持分数降序的去重命中列表。
        """
        ordered = sorted(
            hits, key=lambda hit: float(hit.get("score") or 0.0), reverse=True
        )
        kept: list[dict] = []
        seen_parent_ids: set[str] = set()
        for hit in ordered:
            entity = hit.get("entity") or {}
            # parent_id：属性为所属实体 ID，其余为自身 ID；主键缺失兜底。
            parent_id = entity.get("parent_id") or str(hit.get("id"))
            if parent_id in seen_parent_ids:
                continue
            seen_parent_ids.add(parent_id)
            kept.append(hit)
        return kept

    def _score_and_build(
        self,
        query: str,
        deduped: list[dict],
        top_k: int,
        score_threshold: float | None,
    ) -> tuple[list[dict], bool]:
        """对去重候选重排或归一化融合分，组装最终 records。

        Args:
            query: 用户原始查询（重排基准）。
            deduped: 去重后的命中列表。
            top_k: 返回条数上限。
            score_threshold: 可选分数阈值（0~1）。
        Returns:
            ``(records, 是否实际使用重排分)`` 二元组。重排失败时回退
            融合分归一化（链路不中断），``score_source`` 与
            ``core/rag_system.py`` 的取值口径一致。
        """
        if not deduped:
            self.logger.warning("====本体检索没有命中任何元素，返回空结果==")
            return [], False
        scores = None
        if self.config.RERANK_ENABLED:
            try:
                # rerank_candidates：重排器契约要求候选带 ``content`` 字段。
                scores = self.reranker.rerank_scores(
                    query,
                    [{"content": (hit.get("entity") or {}).get("content", "")} for hit in deduped],
                )
            except Exception as exc:
                self.logger.warning("====本体重排失败，回退融合分==: %s", exc)
                scores = None
        if scores is not None:
            score_source = SCORE_SOURCE_RERANK
            used_rerank = True
        else:
            # 降级路径：融合分线性压到 0~1（保序，最高分记 1.0）。
            scores = normalize_scores([float(hit.get("score") or 0.0) for hit in deduped])
            score_source = SCORE_SOURCE_FUSION
            used_rerank = False
        # 重排分序可能与融合序不同：按分数重新配对降序。
        paired = sorted(zip(deduped, scores), key=lambda pair: pair[1], reverse=True)
        records = []
        for hit, score in paired:
            if len(records) >= top_k:
                break
            # 逐条过滤（不 break）：低分候选跳过后仍继续看后续候选。
            if score_threshold is not None and score < score_threshold:
                continue
            entity = hit.get("entity") or {}
            records.append(
                {
                    "element_id": hit.get("id"),
                    "element_type": entity.get("element_type", ""),
                    "ref_code": entity.get("ref_code", ""),
                    "name": entity.get("name", ""),
                    "enabled": entity.get("enabled", False),
                    "parent_id": entity.get("parent_id", ""),
                    "score": round(score, 4),
                    "score_source": score_source,
                    "content": entity.get("content", ""),
                    "payload": entity.get("payload") or {},
                }
            )
        return records, used_rerank
