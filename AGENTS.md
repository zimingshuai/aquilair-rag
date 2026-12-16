# 项目规则与关键上下文

> 本文件是 Aquilair-dify-RAG 项目的项目级规则文件。新会话开始时请先阅读本文件，再动手。
> 本文件只记决策与边界（2026-12-15 与代码现状同步）；模块进度、配置速查、已知问题以 `rag-servers/README.md` 为准。

## 1. 参考项目（原项目基础代码）

本项目的 `rag-servers` 是对早期参考项目的重构/迁移，参考项目的基础代码位于：

```
D:\Learning_materials\LLM_code\integrated_qa_system
```

关键对应关系（核心模块已全部补齐，勿再按「待写」理解）：

| 参考项目路径 | 说明 | 在 rag-servers 的对应 |
| --- | --- | --- |
| `rag_qa/core/document_processor.py` | 文档加载/切分/父子块 | `sources/documents/document_processor.py`（✅ 完成：LangChain 加载器 + 普通字典父子块 + 语义/Markdown 结构/递归切分路由；LlamaIndex 中转已移除） |
| `rag_qa/core/vector_store.py` | Milvus 存储 + 混合检索（参考项目含重排，本项目重排层已去掉） | 拆分为三模块（✅ 完成）：`sources/documents/vector_store.py`（纯存储，MilvusClient：连接/建表 AUTOINDEX+标量索引/写删）+ `sources/documents/searcher.py`（文档库结果后处理：父块去重与溯源元数据）+ `sources/documents/vector_schema.py`（Schema 字段描述/分块标识/文本哈希）；查询编码与混合检索统一在 `pipeline/retriever.py` |
| `rag_qa/core/rag_system.py` | 检索编排 | `sources/documents/rag_system.py`（✅ 完成；差异：答案生成归调用方智能体，本服务只检索；过滤契约 + 统一检索调用 + records 组装） |
| `rag_qa/core/strategy_selector.py` / `query_classifier.py` / `prompts.py` | 检索策略选择/查询分类/提示词 | 不做查询处理层：不迁移策略选择/查询改写，服务边界为数据层 + 检索层；仅保留 `pipeline/llm_client.py` 供评估裁判使用 |
| `rag_qa/edu_document_loaders/` | 加载器（PDF/Word/PPT/图片 OCR） | `sources/documents/edu_document_loaders/`（已复用；OCR 统一走 `edu_vlm_ocr.py` 豆包视觉） |
| `rag_qa/edu_text_spliter/` | 切分器（中文递归/模型切分） | `sources/documents/edu_text_spliter/`（已复用；另加 `edu_markdown_structure_splitter.py` 结构切分） |
| `rag_qa/rag_evaluate/ragas_evaluate.py` | RAGAS 评估 | ✅ 已迁移：`rag_evaluate/` 四模块（eval_records 契约 / langchain_bridge 适配 / ragas_evaluator 执行+报告 / eval_jobs 作业+落盘），admin `POST /api/eval` + `GET /api/eval/{id}` 后台作业。ragas 锁 0.2 线 + langchain 家族 0.3 线约束（详见 README「1d) RAGAS 评估」） |
| `mysql_qa/` | MySQL + BM25 问答（旧方案） | 不迁移，仅参考 |

## 2. 当前架构（分层与入口）

> **定位（2026-12-15 用户明确）**：RAG 的核心是**本体知识库**，且**只入规则、动作、函数**（业务定义复杂、数量多）供语义检索取得完整信息；**实体、属性、关系不入 RAG**（精确查询/清单走数据库或平台）；RAG 只做知识补充、不做枚举清单。文档库（供应链国标 PDF）是另一类资料、不是核心。评估与改造优先照顾本体检索。

```
api/admin.py（管理接口 :8001，含 api/ontology.py 本体端点、api/system.py 总览、api/search.py HTTP 检索端点）、mcp_server.py（MCP 门面 :8800）
        ↓                                                        ↓
sources/documents/query_service.py   文档库共享检索服务        sources/ontology/query_service.py   本体共享检索服务
（校验/钳制/返回组装）                                        （校验/钳制/返回组装）
        ↓                                                        ↓
sources/documents/rag_system.py      文档库检索编排：过滤 → 统一检索 → records 组装
sources/ontology/retriever.py        本体检索编排：过滤 → 统一检索 → 融合分排序
        ↓                                                        ↓
pipeline/retriever.py   统一检索服务：查询编码 → 混合检索（稠密+稀疏）→ 过滤 → 融合排序（共享常量 MAX_TOP_K / SCORE_SOURCE_FUSION）
        ↓                                                        ↓
pipeline/hybrid_search.py   共享混合检索执行与融合分归一化（供统一检索服务调用）
sources/documents/searcher.py  文档库父块去重与溯源元数据（文档库编排后处理）
        ↓                                 ↓
pipeline/store.py       通用 Milvus 集合底座（Schema/索引构造、字段/索引漂移校验、集合就绪；文档库与本体元素集合共用；共享常量 DENSE_DIM / SPARSE_METRIC_TYPE）
pipeline/ledger.py      通用 Milvus 占位向量账本基类（惰性客户端、建集合、字段/维度校验；两类账本共用）
        ↓                                 ↓
pipeline/embedding_client.py        pipeline/filters.py（过滤翻译与 json_list）
sources/documents/vector_store.py（文档库集合，纯存储，MilvusClient）
sources/ontology/ledger.py          sources/ontology/store.py（本体集合存储层，MilvusClient；提供项目集合名与客户端获取）
sources/documents/（minio_client、document_ledger 文档库账本、doc_ids）
base/hashing.py         SHA-1 哈希单一实现（MinIO 内容哈希 / 文件哈希 / 分块文本哈希）

sources/ontology/indexer.py     本体同步编排（逐 PROJECT_IDS 项目）：平台接口拉取 → 变更检测 → 校验 → 单元化（sources/ontology/elements.py）
                        → 分批编码 → 写 Milvus → 写 Milvus 账本（全量替换，无事务：失败先标记再抛出）
```

- **通用层在 `pipeline/` 包**：`pipeline/store.py`（`CollectionSpec`、`build_schema`、`build_index_params`、`check_schema`、`check_indexes`、`ensure_collection`，共享常量 `DENSE_DIM` / `SPARSE_METRIC_TYPE`；`sources/documents/vector_store.py` 与 `sources/ontology/store.py` 共用，本体集合异常为底座异常的子类）；`pipeline/ledger.py`（`MilvusLedgerBase`：惰性客户端、占位向量字段构造、建集合、字段/维度一致性校验；`sources/documents/document_ledger.py` 与 `sources/ontology/ledger.py` 继承）；`pipeline/retriever.py`（统一检索服务与共享编排常量 `MAX_TOP_K` / `SCORE_SOURCE_FUSION`）；`pipeline/hybrid_search.py`（混合检索执行与融合分归一化）；`pipeline/filters.py`（过滤白名单、`build_expr`、`escape_expr` 与 `json_list`）；`pipeline/embedding_client.py`（双向量编码客户端）；`pipeline/llm_client.py`（评估裁判通用 LLM 客户端）。数据源实现分别在 `sources/documents/` 与 `sources/ontology/`，两数据源互不 import。
- **检索服务经共享查询服务模块提供，MCP 工具与 admin HTTP 检索端点共用同一实现**：共享模块 `sources/documents/query_service.py`（文档库 `search_knowledge`）与 `sources/ontology/query_service.py`（本体 `search_ontology`），`MAX_TOP_K` 唯一定义在 `pipeline/retriever.py`；MCP 门面（`mcp_server.py`，5 工具）——本体知识库 1 个（核心：`search_ontology`，语义检索规则/动作/函数，可选 `element_type`（只接受已入库类型）与 `project_id`（可选项目 ID 见工具说明）；缺省只查 `default_project_id`；返回含 `payload` 完整定义与 `name`/`ref_code`/`element_type` 等标识字段）+ 文档库 4 个（`search_knowledge` / `list_documents` / `get_document_status` / `health`）；admin HTTP 检索端点 `POST /api/search/knowledge` 与 `POST /api/search/ontology`（挂管理鉴权）。本体标量查询工具已撤（`list_ontology_elements`/`get_ontology_element` 不在 MCP 工具面；元素列举/详情只在管理端点 `/api/ontology/elements` 供运维）。Dify `/retrieval` 外部知识库协议层已于 2026-08-27 撤除，连带清理了 `[app] port/api_key` 与 `RAG_API_KEY`。系统总览 `GET /api/system/overview` 只读查看 Milvus 两库集合摘要与文档知识库统计（`sources/documents/document_ledger.list_knowledge_bases`）。
- 三个入口进程：`mcp_server.py`（stdio/sse/streamable-http）、`api/admin.py`（知识库/文档运维 + 本体元数据运维 + HTTP 检索入口 `POST /api/search/*` + 系统总览 `GET /api/system/overview`，鉴权密钥 `RAG_ADMIN_API_KEY`，为空 fail-closed；信封与鉴权判定在 `api/envelope.py`）、`sources/documents/sync_service.py`（30s 轮询 + admin 触发式同步）。本体元数据没有轮询同步，只经 `POST /api/ontology/sync` 触发（逐项目同步）。
- 测试：`uv run pytest`（全绿；全部用替身，不连真实服务）。

## 3. 已确定的关键技术决策

- **向量库**：Milvus standalone v3.0.7（`192.168.1.150:19530`；2026-12-14 由 v2.4.17 全新替换），配套 SDK pymilvus 3.0.4（`pyproject.toml` 约束 `>=3.0.4`；已全迁 `MilvusClient`，不再锁 `<3.1` 上界）；**两个 Milvus database**：`aquilair_data_rag`（本体知识库：每个项目独立集合 `elements_<项目ID规范化>`，如 `elements_01a19ac6_4c5f_7000_8c2d_4cfe7158ca8f`（不同本体物理隔离，不混检），共享模型账本 `ledger` 每项目一行）+ `text_rag`（文档库：`chunks` 文档分块 + `ledger` 文档账本，文档行与知识库行用 `kind` 区分）。全部读写检索统一走 `MilvusClient`；集合建表、字段/索引漂移校验与集合就绪在共享底座 `pipeline/store.py`；稠密索引固定 `AUTOINDEX`（度量 `metric_type` 可配，默认 IP）、稀疏 `SPARSE_INVERTED_INDEX + IP`、`knowledge_id`/`doc_id`（文档库）与 `model_id`/`element_type`（本体）标量 `INVERTED`；文档库检索按 `parent_id` 用 Milvus 服务端 `group_by_field` 分组（每父块 1 条）；无 ORM、无索引调参项（`[retrieval]` 里 dense_index_type/ivf_*/pq_*/hnsw_*/index_mismatch_action 等已删）。
- **原始文件存储**：MinIO（`192.168.1.150:19000`，桶 `rag-docs`，对象键 `{knowledge_id}/{doc_id}/{文件名}`）。
- **账本（2026-12-15 迁到 Milvus，PostgreSQL 已整体移除）**：文档库账本 `sources/documents/document_ledger.py`（`text_rag` 库 `ledger` 集合，`kind=document` 每文档一行、`kind=knowledge` 每知识库一行）与本体账本 `sources/ontology/ledger.py`（`aquilair_data_rag` 库 `ledger` 集合，每项目一行），两者继承 `pipeline/ledger.py` 的 `MilvusLedgerBase`（惰性客户端、建集合、字段/维度一致性校验）。Milvus 3.0.7 约束：集合必须带向量字段（账本一律带 2 维占位向量 `placeholder_vector`，固定 `[0.0, 0.0]`，FLAT+IP）；VARCHAR 按 UTF-8 字节计长度且不接受空值（缺失写空串）；没有事务、外键、主键外唯一约束——靠顺序写、失败标记、幂等覆盖、`upsert(partial_update=True)` 只写变更字段保证一致。账本读操作传 `consistency_level="Strong"`。`chunk_map` 已取消（分块信息在 `chunks` 字段里）；`storage/postgres_*`、`psycopg2-binary`、`[postgres]` 配置已删除（150 的 `rag_meta` 库三张空表未删，共享实例由负责人决定）。`stable_doc_id` 在 `sources/documents/doc_ids.py`。文档账本 `list_knowledge_bases` 列举 `kind == "knowledge"` 行供系统总览统计。本体账本不存快照原文，只存快照哈希（`content_hash`）做变更检测。
- **Embedding**：火山方舟 `doubao-embedding-vision-251215`（`https://ark.cn-beijing.volces.com/api/v3`，arkruntime SDK 多模态向量接口 `client.multimodal_embeddings.create`，稠密 1024 + 稀疏恒开；一次请求只处理一条文本、同时返回该条的稠密+稀疏向量，批量逐条并发 `max_workers`；客户端 L2 归一化后写入）。文档库与本体检索共用 `pipeline/embedding_client.py`；单条查询编码走 LRU 缓存（`[embedding] query_cache_size`，默认 256，0=禁用；批量写入不缓存）。**没有重排层**（2026-12-15 去掉）：排序由 Milvus 混合检索融合分决定（默认 `rrf`（k=60）/ `weighted` 可配），归一化后 `score_source` 恒为 `fusion_normalized`。查询编码与混合检索统一由 `pipeline/retriever.py` 执行，查询编码失败直接抛错（不静默返回空结果）。
- **文档分块**：`sources/documents/document_processor.py` 用普通 dict 承载父子块（`parent_id`/`parent_content`；原 LlamaIndex 节点中转层已移除，`llama-index-core` 已从依赖移除）；三层父块切分（Markdown 结构 → 语义模型 → 递归）与子块递归切分保留；`base/hashing.py` 是 SHA-1 哈希单一实现（MinIO 内容哈希、文件哈希、分块文本哈希）。
- **评估裁判 LLM**：火山方舟 GLM-5.2（接入点 `ep-20260831174701-9mmz8`），独立配置在 `config.ini [eval] llm_*`（base_url/api_key 留空回退复用 `[llm]` 解析值）；`pipeline/llm_client.py` 为通用 LLM 客户端（评估裁判缺省回退，OpenAI 兼容 `/chat/completions`，API Key 缺省回退账号级 `RAG_ARK_API_KEY`）。检索链路不做查询处理层，无 LLM 策略选择或查询改写。
- **默认知识库 ID**：`kb-supplychain-001`。
- **同步机制**：MinIO→Milvus 增量同步（`sources/documents/sync_service.py`）——变更检测比对 MinIO ETag 指纹（存在文档账本行的 `etag` 字段，零下载）；入库前幂等清理（设计文档 §5.4）；单文档失败标 `failed` 下轮自动重试，`pending` 同样纳入重试（覆盖进程硬退出的恢复）；整库重建走 admin `/reindex` 的 etag 哨兵 `__reindex__`，复用同步管线零新增代码。文档状态机语义与旧 PG 账本一致（`upsert_document` 已存在时不重置 status/created_at；标记/更新 etag/删除行不存在静默返回）。
- **OCR**：不绕过；**豆包视觉模型（火山方舟）是唯一 OCR 引擎**——PDF 毒化页整页转写、Word/PPT 内嵌图、独立图片全部走 `sources/documents/edu_document_loaders/edu_vlm_ocr.py`；RapidOCR/onnxruntime 已从依赖移除（旧决策「onnxruntime 锁 1.19.2」作废）；识别失败不回退，标记 failed 由同步链路重试。
- **依赖管理**：uv 项目（`pyproject.toml` + `uv.lock`，`.python-version` 锚 3.12，torch 2.5.1+cpu 走官方 CPU 源）；向量模型走火山方舟 SDK `arkruntime`；PostgreSQL 驱动与 `llama-index-core` 已移除；`base/hashing.py` 统一哈希实现；日常命令全部 `uv run`，见 README「快速开始」。
- **本体知识库（核心）**（2026-12-14 新增、2026-12-15 真实联调通过，`rag-servers/sources/ontology/` 包；配置速查见 README「1e」）：
  - **数据源**是本体管理平台的工作区模型接口 `getWorkspaceModel`（不是导出的 yaml）。平台根地址与**项目 ID 列表**（`[ontology] project_ids`，逗号分隔，支持多个项目；旧键 `project_id` 单值兼容）配在 `config.ini [ontology]`，是必填业务值、代码无默认值；接口令牌在 `.env RAG_METADATA_API_TOKEN`（登录态 JWT，12 小时左右过期，过期需换），配置期不校验，同步时缺失即鉴权失败。
  - **入库范围**（用户 2026-12-15 确认）：**只入规则（rule）、动作（action）、函数（function）**——由 `[ontology] indexed_element_types`（必填，可入库三类 `INDEXABLE_ELEMENT_TYPES` 内校验）配置驱动；**实体、属性、关系、算法不入 RAG**（精确查询/清单走数据库或平台）。同步仍解析并校验完整工作区模型（引用完整性看全量），单元化只构建配置内的类型。真实库约 96 行（规则 59 + 动作 22 + 函数 15）。
  - **检索单元**：标识 `<项目ID>:<元素类型>:<引用码>`（每元素一个单元、不切分，`parent_id` 为自身）。编码文本由 `sources/ontology/flatten.py` 通用 JSON 扁平化渲染：收集全部字符串叶子（引用码替换为名称、去重保序、按 UTF-8 字节截断，`position` / `*EditorMode` / 顶层 `id` 不收集）；结构化定义原样经 `payload`（完整定义 + 反向关联）交付智能体，不渲染可读全文，元素集合无 `content` 字段（13 字段）。停用元素照常入库，默认检索过滤。
  - **存储**（物理隔离）：本体独立 database `[ontology] database_name = aquilair_data_rag`；**每个项目一个独立元素集合** `elements_<项目ID规范化>`（前缀 `[ontology] collection_prefix = elements`，项目 ID 的 `-` → `_`，命名单一来源 `sources.ontology.schema.project_collection_name`；稠密 `AUTOINDEX` + config 度量（IP）、稀疏 `SPARSE_INVERTED_INDEX + IP`、`model_id`/`element_type` 标量 INVERTED；字段或索引与定义/配置不一致时拒绝服务并提示删除集合重建）+ 共享 Milvus 账本集合 `ledger`（每项目一行：修订号、状态、快照哈希 `content_hash`、错误信息，不存快照原文）。两者都带 2 维占位向量；元素集合里存编码文本与结构化载荷（`element_count` 记实际入库数）；管理端点的元素列举/详情走元素集合标量查询、不依赖账本（`OntologyLedger`：指定 `project_id` 查对应项目集合；不传时遍历全部配置项目集合，`ref_code` 重复报歧义）。Milvus VARCHAR 长度上限按 **UTF-8 字节**计、不接受空值。
  - **同步**（`sources/ontology/indexer.py`）：逐 `PROJECT_IDS` 项目执行，各自 `ensure_collection(project_id)`（缺失则创建该项目集合）→ 删除旧 → 插入新 → 写账本行；全量替换；账本行的 `content_hash` 做变更检测（画布坐标 `position` 不参与，拖动元素不触发重建）；引用完整性校验的错误拒绝入库、警告只知会；单项目失败只在项目账本标记失败并继续其它项目（单项目部署失败仍原样抛出）；编码按 `[ontology] encode_batch_size` 分批（每批条数，豆包逐条请求并发 8）。元素契约校验在 `sources/ontology/element_contract.py`。账本集合与元素集合均经 `MilvusClient` 访问，读操作强一致。
  - **检索**：查询编码与混合检索委托统一检索服务 `pipeline/retriever.py`（融合参数与文档库共用 `[retrieval]` 段，默认 `rrf`）；**默认只查单个项目**——不传 `project_id` 用 `[ontology] default_project_id`（缺省取 `project_ids` 首项），传 `project_id` 才进对应项目的集合（不再默认跨项目全量检索，不同本体不会互相混入）；`element_type` 校验只接受已入库类型；不再按父元素分组（这三类 `parent_id` 为自身）；按融合分排序归一化（`score_source` 恒为 `fusion_normalized`，无重排层）。**MCP 只有 `search_ontology`**（`list_ontology_elements` / `get_ontology_element` 已撤；工具说明动态列出默认项目与可选项目 ID）；管理端点 `/api/ontology/*` 保留并带 `project_id`；`/api/ontology/model` 返回 `{projects, count}`；`DELETE /api/ontology/projects/{project_id}` 仅清理已移出 `project_ids` 的项目（删其元素集合 + 账本行，在用项目 409）。

## 4. 已知缺口（改到相关文件时优先考虑）

- **账本无事务/外键/唯一约束**（Milvus 3.0.7 实测）：一致性靠顺序写、失败标记、幂等覆盖（同主键 upsert）与 `upsert(partial_update=True)` 只写变更字段保证；本体同步逐项目执行、单项目失败先标记失败再继续；文档状态机语义与旧 PG 账本一致。
- 过程溯源（两路召回明细/阈值淘汰名单）仅有汇总日志，尚不可查——评估与改造方案见 `References/检索链路可溯源性评估.md`；本体检索同样只有汇总日志。
- 改 `tests/test_ontology_indexer.py`（298 纯代码行）、`tests/test_admin_api.py`（298）、`sources/ontology/validate.py`（296）、`tests/document_ledger_fakes.py`（292）、`tests/test_ontology_api.py`（291）、`sources/ontology/ledger.py`（290）、`sources/documents/document_ledger.py`（286）之前先拆分，贴近单文件 300 行上限。
- 分块自适应（单父块短文档降级为通用单层）与分段摘要增强（摘要行）方案已在对话中给出、**尚未实施**（文档库增强，优先级低于核心本体检索；需要时再排）。

## 5. 关键文档索引

- `rag-servers/README.md` — 模块进度清单 + 配置速查表（改哪个文件、哪个字段），**最准**
- `rag-servers/pipeline/`（`retriever.py` 统一检索服务与共享编排常量、`store.py` 通用 Milvus 集合底座与共享常量、`ledger.py` 占位向量账本基类、`hybrid_search.py` 混合检索力学、`filters.py` 过滤翻译与 `json_list`、`embedding_client.py` 向量编码、`llm_client.py` 评估裁判 LLM 客户端）— 文档库与本体共用的通用层
- `References/RAG设计文档.md` — 总体设计（架构、数据模型 §4、入库 §5、检索 §6、父子块 §7、管理接口 §8）
- `References/RAG存储组件部署记录.md` — Milvus / MinIO / PostgreSQL / Attu（Milvus 可视化）部署与连接参数（PostgreSQL 已不被本项目使用，见第 3 节）
- `References/embedding、rerank模型部署记录.md` — 历史部署记录（2026-12-15 起项目改用火山方舟豆包向量、无重排；所记 BGE 三个容器已不存在，内容过时）
- `References/volcengine-mcp-server知识库调研.md` — MCP 门面的工具面依据（§4）
- `References/检索链路可溯源性评估.md` — 检索过程溯源现状与改造方案
- `References/RAG评估测试体系构建设计.md` — 评估体系分层设计（数据集三代理构造 / Recall@K 确定性指标 / 裁判可信度 / 回归门禁路线图）
- `References/Nessie 部署记录.md` — 同机 MinIO/PostgreSQL 实例背景

## 6. 约定

- 不要绕过 OCR 做「纯文本提取捷径」——PDF 加载必须走带毒化检测与 VLM 兜底的 `OCRPDFLoader`。
- 运行参数只改 `rag-servers/config.ini`，密钥只改 `.env`；`base/config.py` 只在新增字段时改动；代码内仅保留两类常量：字段白名单（如 `FILTERABLE_FIELDS`）与 Milvus 事实性约束（如 `Config` 的枚举校验 `VALID_*`、集合字段/索引常量）。
- 任何切分/OCR/索引环节失败必须降级到可用性最高的路径，链路不中断——新增代码沿用该约定（参考 `document_processor` 现有回退写法）。**写入链路不适用**：本体同步任一步失败都先写失败标记再原样抛出，不得吞异常或带着半成品继续写。
- 本服务只检索，答案生成归调用方智能体；经 MCP 协议（`mcp_server.py`）与 admin HTTP 检索端点（`POST /api/search/*`）对外提供检索，两者共用共享查询服务模块；不引入答案生成类提示词与流程。
- 单文件纯代码行 ≤300（口径由 `tests/test_code_standards.py` 固化），文件头必须写明「主要 Input / 主要 Output」docstring。
- 本体集合结构的单一事实源是 `sources/ontology/schema.py`；元素类型全集 `ELEMENT_TYPES` 定义在 `sources/ontology/model.py`，其余位置一律引用、不得另写一份。测试超限时把替身与辅助拆到独立模块（如 `tests/*_fakes.py`），不得靠压缩行宽换行数。
- 涉及 Milvus/MinIO 的实际连接参数，以 `References/RAG存储组件部署记录.md` 和 `rag-servers/config.ini` 为准。
