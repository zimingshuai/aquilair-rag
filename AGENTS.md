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
| `rag_qa/core/document_processor.py` | 文档加载/切分/父子块 | `ingestion/document_processor.py`（✅ 完成：LangChain 加载器 + 普通字典父子块 + 语义/Markdown 结构/递归切分路由；LlamaIndex 中转已移除） |
| `rag_qa/core/vector_store.py` | Milvus 存储 + 混合检索（参考项目含重排，本项目重排层已去掉） | 拆分为三模块（✅ 完成）：`vector_store/collections.py`（纯存储，MilvusClient：连接/建表 AUTOINDEX+标量索引/写删）+ `retrieval/knowledge.py`（文档库结果后处理：父块去重与溯源元数据）+ `vector_store/schemas.py`（Schema 字段描述/分块标识/文本哈希）；查询编码与混合检索统一在 `retrieval/service.py` |
| `rag_qa/core/rag_system.py` | 检索编排 | `retrieval/knowledge.py`（✅ 完成；差异：答案生成归调用方智能体，本服务只检索；过滤契约 + 统一检索调用 + records 组装） |
| `rag_qa/core/strategy_selector.py` / `query_classifier.py` / `prompts.py` | 检索策略选择/查询分类/提示词 | 不做查询处理层：不迁移策略选择/查询改写，服务边界为数据层 + 检索层；仅保留 `base/llm_client.py` 供评估裁判使用 |
| `rag_qa/edu_document_loaders/` | 加载器（PDF/Word/PPT/图片 OCR） | `ingestion/edu_document_loaders/`（已复用；OCR 统一走 `edu_vlm_ocr.py` 豆包视觉） |
| `rag_qa/edu_text_spliter/` | 切分器（中文递归/模型切分） | `ingestion/edu_text_spliter/`（已复用；另加 `edu_markdown_structure_splitter.py` 结构切分） |
| `rag_qa/rag_evaluate/ragas_evaluate.py` | RAGAS 评估 | ✅ 已迁移：`rag_evaluate/` 四模块（eval_records 契约 / langchain_bridge 适配 / ragas_evaluator 执行+报告 / eval_jobs 作业+落盘），admin `POST /api/eval` + `GET /api/eval/{id}` 后台作业。ragas 锁 0.2 线 + langchain 家族 0.3 线约束（详见 README「1c) RAGAS 评估」） |
| `mysql_qa/` | MySQL + BM25 问答（旧方案） | 不迁移，仅参考 |

## 2. 当前架构（分层与入口）

> **定位（2026-12-15 用户明确）**：RAG 的核心是**本体知识库**，且**只入规则、动作、函数**（业务定义复杂、数量多）供语义检索取得完整信息；**实体、属性、关系不入 RAG**（精确查询/清单走数据库或平台）；RAG 只做知识补充、不做枚举清单。文档库（供应链国标 PDF）是另一类资料、不是核心。评估与改造优先照顾本体检索。

```
api/admin.py（FastAPI 应用装配 :8001）/api/v1*.py（v1 查询接口：知识库目录、统一检索、按条目取详情）+ api/ontology.py 本体端点 + api/system.py 总览
        ↓                                                        ↓
retrieval/knowledge.py   文档库共享检索服务 + 编排          retrieval/ontology.py   本体共享检索服务 + 编排
（search_knowledge / RAGSystem / 父块去重）                （search_ontology / OntologyRetriever / 精确列举）
        ↓                                                        ↓
retrieval/service.py   统一检索服务：查询编码 → 混合检索（稠密+稀疏）→ 过滤 → 融合排序（共享常量 MAX_TOP_K / SCORE_SOURCE_FUSION）
        ↓
retrieval/hybrid_search.py   共享混合检索执行与融合分归一化（供统一检索服务调用）
        ↓
vector_store/collections.py   薄适配入口：VectorStore（文档库集合）/ OntologyStore（本体按项目集合）
        ↓
vector_store/collection.py    通用 Milvus 集合底座（CollectionSpec / ensure_collection）+ VectorCollection（唯一行级 insert/delete/count/drop 实现）
        ↓
vector_store/schemas.py       两套集合 Schema / 输出字段 / 字段长度 / 集合命名单一事实源
vector_store/ledger.py        通用 Milvus 占位向量账本基类
vector_store/document_ledger.py / ontology_ledger.py   文档库账本 / 本体模型账本（继承基类）
vector_store/embedding_client.py / filters.py          双向量编码 / 过滤翻译与 json_list
base/config.py                配置（Config + 再导出 OntologyConfig；实现拆分见 base/config_constants.py 与 base/ontology_config.py）
base/llm_client.py            评估裁判通用 LLM 客户端
base/hashing.py               SHA-1 哈希单一实现（MinIO 内容哈希 / 文件哈希 / 分块文本哈希）

ingestion/                    ① 文档处理模块（MinIO 文档：document_processor/minio_client/doc_ids/pdf_flag/sync_service/sync_helpers + edu_* 加载器/切分器）
ingestion/ontology/           接口 JSON 数据处理（metadata_client/model/validate/operands/elements/flatten/element_payload/element_contract/indexer）
                              本体同步编排（逐 PROJECT_IDS 项目）：平台接口拉取 → 变更检测 → 校验 → 单元化 → 分批编码 → 写 Milvus → 写 Milvus 账本
```
- **按功能分三大模块（数据源差异只在薄适配入口）**：`ingestion/`（文档处理：MinIO 文档与接口 JSON 的解析/清洗/单元化/同步）、`vector_store/`（向量存储：集合底座与 `VectorCollection`、两套集合薄适配、Schema、账本、编码、过滤）、`retrieval/`（查询检索：统一检索服务、混合检索、文档库与本体检索/共享查询服务）。顶层包为 `base/`、`ingestion/`、`vector_store/`、`retrieval/`、`api/`、`rag_evaluate/` 与 `tests/`；`OntologyConfig` 由 `base/config.py` 统一再导出（实现位于 `base/ontology_config.py`，共享常量在 `base/config_constants.py`）。
- **检索服务经共享查询服务模块提供，v1 查询接口与直接调用共用同一实现**：共享模块 `retrieval/knowledge.py`（文档库 `search_knowledge`）与 `retrieval/ontology.py`（本体 `search_ontology`），`MAX_TOP_K` 唯一定义在 `retrieval/service.py`；对外检索只经 v1 查询接口提供（默认端口 8001）：知识库目录 `GET /v1/knowledge-bases`、统一检索 `POST /v1/retrieval/search`（知识库规范 ID：文档库 `documents:<知识库ID>`、本体库 `ontology:<项目ID>`；`knowledge_ids` 必填（至少 1 项，不设默认项目，不传返回 422）；本体检索规则/动作/函数，可按 `filters.element_types`（只接受已入库类型）过滤；返回带 `payload` 完整定义）、按条目取详情 `POST /v1/retrieval/fetch`。查询接口按调用方的 API Key 鉴权（环境变量 `RAG_API_KEYS`，只存哈希，每把 Key 可限定知识库范围与每分钟请求上限；未配置时只接受 `RAG_ADMIN_API_KEY`）。管理接口 `/api/*` 用 `RAG_ADMIN_API_KEY`：文档状态查询 `GET /api/kb/{kb_id}/documents` 与 `GET /api/kb/{kb_id}/documents/{doc_id}`、健康检查 `GET /healthz`/`GET /readyz`、Prometheus 指标 `GET /metrics`（管理鉴权）；元素列举/详情只在管理端点 `/api/ontology/elements` 供运维。系统总览 `GET /api/system/overview` 只读查看 Milvus 两库集合摘要与文档知识库统计（`vector_store/document_ledger.py` 的 `list_knowledge_bases`）。
- 两个入口进程：`api/admin.py`（知识库/文档运维 + 本体元数据运维 + v1 查询接口 + 系统总览 `GET /api/system/overview`；管理密钥 `RAG_ADMIN_API_KEY`，查询接口按调用方 API Key（`RAG_API_KEYS`，未配置时兼容管理密钥），为空 fail-closed；信封与管理鉴权判定在 `api/envelope.py`，查询接口鉴权在 `api/v1_auth.py`）、`ingestion/sync_service.py`（30s 轮询 + admin 触发式同步）。本体元数据没有轮询同步，只经 `POST /api/ontology/sync` 触发（逐项目同步）。可观测性由 `api/middleware.py`（X-Request-ID、访问/审计日志、HTTP 指标）与 `api/health.py`（`/healthz`、`/readyz`、`/metrics`）提供。
- 测试：`uv run pytest`（全绿；单元测试全部用替身，不连真实服务）；真实 Milvus/MinIO 集成测试在 `rag-servers/tests/integration/`（默认跳过，设 `RAG_RUN_INTEGRATION=1` 并启动 `rag-servers/docker-compose.integration.yml`，`-m integration` 运行）。

## 3. 已确定的关键技术决策

- **向量库**：Milvus standalone v3.0.7（`192.168.1.150:19530`；2026-12-14 由 v2.4.17 全新替换），配套 SDK pymilvus 3.0.4（`pyproject.toml` 约束 `>=3.0.4`；已全迁 `MilvusClient`，不再锁 `<3.1` 上界）；**两个 Milvus database**：`aquilair_data_rag`（本体知识库：每个项目独立集合 `elements_<项目ID规范化>`，如 `elements_01a19ac6_4c5f_7000_8c2d_4cfe7158ca8f`（不同本体物理隔离，不混检），共享模型账本 `ledger` 每项目一行）+ `text_rag`（文档库：`chunks` 文档分块 + `ledger` 文档账本，文档行与知识库行用 `kind` 区分）。全部读写检索统一走 `MilvusClient`；集合建表、字段/索引漂移校验与集合就绪在共享底座 `vector_store/collection.py`；稠密索引固定 `AUTOINDEX`（度量 `metric_type` 可配，默认 IP）、稀疏 `SPARSE_INVERTED_INDEX + IP`、`knowledge_id`/`doc_id`（文档库）与 `model_id`/`element_type`（本体）标量 `INVERTED`；文档库检索按 `parent_id` 用 Milvus 服务端 `group_by_field` 分组（每父块 1 条）；无 ORM、无索引调参项（`[retrieval]` 里 dense_index_type/ivf_*/pq_*/hnsw_*/index_mismatch_action 等已删）。
- **原始文件存储**：MinIO（`192.168.1.150:19000`，桶 `rag-docs`，对象键 `{knowledge_id}/{doc_id}/{文件名}`）。
- **账本（2026-12-15 迁到 Milvus，PostgreSQL 已整体移除）**：文档库账本 `vector_store/document_ledger.py`（`text_rag` 库 `ledger` 集合，`kind=document` 每文档一行、`kind=knowledge` 每知识库一行）与本体账本 `vector_store/ontology_ledger.py`（`aquilair_data_rag` 库 `ledger` 集合，每项目一行），两者继承 `vector_store/ledger.py` 的 `MilvusLedgerBase`（惰性客户端、建集合、字段/维度一致性校验）。Milvus 3.0.7 约束：集合必须带向量字段（账本一律带 2 维占位向量 `placeholder_vector`，固定 `[0.0, 0.0]`，FLAT+IP）；VARCHAR 按 UTF-8 字节计长度且不接受空值（缺失写空串）；没有事务、外键、主键外唯一约束——靠顺序写、失败标记、幂等覆盖、`upsert(partial_update=True)` 只写变更字段保证一致。账本读操作传 `consistency_level="Strong"`。`chunk_map` 已取消（分块信息在 `chunks` 字段里）；`storage/postgres_*`、`psycopg2-binary`、`[postgres]` 配置已删除（150 的 `rag_meta` 库三张空表未删，共享实例由负责人决定）。`stable_doc_id` 在 `ingestion/doc_ids.py`。文档账本 `list_knowledge_bases` 列举 `kind == "knowledge"` 行供系统总览统计。本体账本不存快照原文，只存快照哈希（`content_hash`）做变更检测。
- **Embedding**：火山方舟 `doubao-embedding-vision-251215`（`https://ark.cn-beijing.volces.com/api/v3`，多模态向量 HTTP 接口 `/embeddings/multimodal`（requests 直连），稠密 1024 + 稀疏恒开；一次请求只处理一条文本、同时返回该条的稠密+稀疏向量，批量逐条并发 `max_workers`；客户端 L2 归一化后写入）。文档库与本体检索共用 `vector_store/embedding_client.py`；单条查询编码走 LRU 缓存（`[embedding] query_cache_size`，默认 256，0=禁用；批量写入不缓存）。**没有重排层**（2026-12-15 去掉）：排序由 Milvus 混合检索融合分决定（默认 `rrf`（k=60）/ `weighted` 可配），归一化后 `score_source` 恒为 `fusion_normalized`。查询编码与混合检索统一由 `retrieval/service.py` 执行，查询编码失败直接抛错（不静默返回空结果）。
- **文档分块**：`ingestion/document_processor.py` 用普通 dict 承载父子块（`parent_id`/`parent_content`；原 LlamaIndex 节点中转层已移除，`llama-index-core` 已从依赖移除）；三层父块切分（Markdown 结构 → 语义模型 → 递归）与子块递归切分保留；`base/hashing.py` 是 SHA-1 哈希单一实现（MinIO 内容哈希、文件哈希、分块文本哈希）。
- **评估裁判 LLM**：火山方舟 GLM-5.2（接入点 `ep-20260831174701-9mmz8`），独立配置在 `config.ini [eval] llm_*`（base_url/api_key 留空回退复用 `[llm]` 解析值）；`base/llm_client.py` 为通用 LLM 客户端（评估裁判缺省回退，OpenAI 兼容 `/chat/completions`，API Key 缺省回退账号级 `RAG_ARK_API_KEY`）。检索链路不做查询处理层，无 LLM 策略选择或查询改写。
- **默认知识库 ID**：`kb-supplychain-001`。
- **同步机制**：MinIO→Milvus 增量同步（`ingestion/sync_service.py`）——变更检测比对 MinIO ETag 指纹（存在文档账本行的 `etag` 字段，零下载）；重建时先写新分块（同主键覆盖）再清理不在新主键集合内的旧分块（避免先删后写空窗）；单文档失败标 `failed` 下轮自动重试，`pending` 同样纳入重试（覆盖进程硬退出的恢复）；整库重建走 admin `/reindex` 的 etag 哨兵 `__reindex__`，复用同步管线零新增代码。文档状态机语义与旧 PG 账本一致（`upsert_document` 已存在时不重置 status/created_at；标记/更新 etag/删除行不存在静默返回）。
- **OCR**：不绕过；**豆包视觉模型（火山方舟）是唯一 OCR 引擎**——PDF 毒化页整页转写、Word/PPT 内嵌图、独立图片全部走 `ingestion/edu_document_loaders/edu_vlm_ocr.py`；RapidOCR/onnxruntime 已从依赖移除（旧决策「onnxruntime 锁 1.19.2」作废）；识别失败不回退，标记 failed 由同步链路重试。
- **依赖管理**：uv 项目（`pyproject.toml` + `uv.lock`，`.python-version` 锚 3.12），依赖事实源只有 `pyproject.toml` + `uv.lock`；**按场景拆分 extras**——默认安装为 API/检索/存储/文档解析，`semantic` extra（modelscope / transformers / datasets / torch 2.5.1+cpu 走官方 CPU 源）与 `eval` extra（ragas，锁 0.2 线）为可选重依赖；dev 组含 pytest / pytest-cov / ruff / pre-commit / httpx / pip-audit / cyclonedx-bom（`uv run pip-audit` 漏洞扫描、`cyclonedx-py requirements` 生成 SBOM）；向量模型经方舟多模态向量 HTTP 接口（requests 直连，不依赖官方 SDK）；PostgreSQL 驱动与 `llama-index-core` 已移除；`base/hashing.py` 统一哈希实现；日常命令全部 `uv run`，CI 见 `.github/workflows/ci.yml`（ruff + 覆盖率门禁 + 依赖审计巡检 + 镜像构建）、部署见 `rag-servers/Dockerfile` / `docker-compose.yml`。
- **本体知识库（核心）**（2026-12-14 新增、2026-12-15 真实联调通过，`rag-servers/ingestion/ontology/` 包；配置速查见 README「1d」）：
  - **数据源**是本体管理平台的工作区模型接口 `getWorkspaceModel`（不是导出的 yaml）。平台根地址与**项目 ID 列表**（`[ontology] project_ids`，逗号分隔，支持多个项目；旧键 `project_id` 单值兼容）配在 `config.ini [ontology]`，是必填业务值、代码无默认值；接口令牌在 `.env RAG_METADATA_API_TOKEN`（登录态 JWT，12 小时左右过期，过期需换），配置期不校验，同步时缺失即鉴权失败。
  - **入库范围**（用户 2026-12-15 确认）：**只入规则（rule）、动作（action）、函数（function）**——由 `[ontology] indexed_element_types`（必填，可入库三类 `INDEXABLE_ELEMENT_TYPES` 内校验）配置驱动；**实体、属性、关系、算法不入 RAG**（精确查询/清单走数据库或平台）。同步仍解析并校验完整工作区模型（引用完整性看全量），单元化只构建配置内的类型。真实库约 96 行（规则 59 + 动作 22 + 函数 15）。
  - **检索单元**：标识 `<项目ID>:<元素类型>:<引用码>`（每元素一个单元、不切分，`parent_id` 为自身）。编码文本由 `ingestion/ontology/flatten.py` 通用 JSON 扁平化渲染：收集全部字符串叶子（引用码替换为名称、去重保序、按 UTF-8 字节截断，`position` / `*EditorMode` / 顶层 `id` 不收集）；结构化定义原样经 `payload`（完整定义 + 反向关联）交付智能体，不渲染可读全文，元素集合无 `content` 字段（13 字段）。停用元素照常入库，默认检索过滤。
  - **存储**（物理隔离）：本体独立 database `[ontology] database_name = aquilair_data_rag`；**每个项目一个独立元素集合** `elements_<项目ID规范化>`（前缀 `[ontology] collection_prefix = elements`，项目 ID 的 `-` → `_`，命名单一来源 `vector_store.schemas.project_collection_name`；稠密 `AUTOINDEX` + config 度量（IP）、稀疏 `SPARSE_INVERTED_INDEX + IP`、`model_id`/`element_type` 标量 INVERTED；字段或索引与定义/配置不一致时拒绝服务并提示删除集合重建）+ 共享 Milvus 账本集合 `ledger`（每项目一行：修订号、状态、快照哈希 `content_hash`、错误信息，不存快照原文）。两者都带 2 维占位向量；元素集合里存编码文本与结构化载荷（`element_count` 记实际入库数）；管理端点的元素列举/详情走元素集合标量查询、不依赖账本（`OntologyLedger`：指定 `project_id` 查对应项目集合；不传时遍历全部配置项目集合，`ref_code` 重复报歧义）。Milvus VARCHAR 长度上限按 **UTF-8 字节**计、不接受空值。
  - **同步**（`ingestion/ontology/indexer.py`）：逐 `PROJECT_IDS` 项目执行，各自 `ensure_collection(project_id)`（缺失则创建该项目集合）→ 先插入新（同主键覆盖）→ 清理不在新主键集合内的旧行 → 写账本行；全量替换；账本行的 `content_hash` 做变更检测（画布坐标 `position` 不参与，拖动元素不触发重建）；引用完整性校验的错误拒绝入库、警告只知会；单项目失败只在项目账本标记失败并继续其它项目（单项目部署失败仍原样抛出）；编码按 `[ontology] encode_batch_size` 分批（每批条数，豆包逐条请求并发 8）。元素契约校验在 `ingestion/ontology/element_contract.py`。账本集合与元素集合均经 `MilvusClient` 访问，读操作强一致。
  - **检索**：查询编码与混合检索委托统一检索服务 `retrieval/service.py`（融合参数与文档库共用 `[retrieval]` 段，默认 `rrf`）；**没有默认项目，每次检索只查调用方显式指定的项目**——`project_id` 必填（不传即报错），只进该项目的集合（不同本体不会互相混入；要查多个项目就在 `knowledge_ids` 里写多个 `ontology:<项目ID>`，各自检索后合并）；`element_type` 校验只接受已入库类型；不再按父元素分组（这三类 `parent_id` 为自身）；按融合分排序归一化（`score_source` 恒为 `fusion_normalized`，无重排层）。**检索经统一查询接口 `POST /v1/retrieval/search`**（知识库 `ontology:<项目ID>`；目标项目由 `knowledge_ids` 显式指定，可按已入库元素类型 `filters.element_types` 过滤）；管理端点 `/api/ontology/*` 提供并带 `project_id`；`/api/ontology/model` 返回 `{projects, count}`；`DELETE /api/ontology/projects/{project_id}` 仅清理已移出 `project_ids` 的项目（删其元素集合 + 账本行，在用项目 409）。

## 4. 已知缺口（改到相关文件时优先考虑）

- **账本无事务/外键/唯一约束**（Milvus 3.0.7 实测）：一致性靠顺序写、失败标记、幂等覆盖（同主键 upsert）与 `upsert(partial_update=True)` 只写变更字段保证；本体与文档重建已改为「先写新（同主键覆盖）→ 清理不在新主键集合内的旧行」，避免先删后写的空窗，但元素/分块写入与账本写入仍非原子；本体同步逐项目执行、单项目失败先标记失败再继续；文档状态机语义与旧 PG 账本一致。
- **多副本与跨进程仍然受限**：同步/索引/评估的后台线程与互斥锁均为进程内，容器的 uvicorn 固定 `--workers 1`；跨进程同步可能重复入库同一 pending 文档（见 README），多副本前需引入共享锁/持久化队列。
- 过程溯源已提供阶段级 trace（`retrieval/trace.py`：编码/混合检索/去重/最终过滤的耗时、候选主键与分数、阈值与 top_k 淘汰名单；写 `retrieval_trace` 应用日志 + `[retrieval] trace_file` JSONL，统一检索响应体的 `trace_ids` 带各库 trace 标识）。**稠密/稀疏两路各自召回明细仍不可得**（Milvus 混合检索只返回融合结果；需拆成两次单路查询，延迟翻倍），完整方案见 `References/检索链路可溯源性评估.md`。
- **查询接口的 Key 与限流是进程内状态**：API Key 配置在环境变量 `RAG_API_KEYS`（增改后需重启生效），限流是单进程滑动窗口（`api/rate_limit.py`）；多副本前需网关层全局限流。统一检索的各知识库分数各自归一化、跨库不可比（同分按请求中 `knowledge_ids` 的先后排序），分数与位次会随 `top_k` 变化（召回量 = `top_k` × `recall_ratio`）。
- 改 `tests/test_ontology_indexer.py`（298 纯代码行）、`tests/test_admin_api.py`（298）、`ingestion/ontology/validate.py`（296）、`api/v1_retrieval.py`（296）、`tests/document_ledger_fakes.py`（292）、`tests/test_ontology_api.py`（291）、`vector_store/ontology_ledger.py`（290）、`vector_store/document_ledger.py`（286）之前先拆分，贴近单文件 300 行上限。
- 分块自适应（单父块短文档降级为通用单层）与分段摘要增强（摘要行）方案已在对话中给出、**尚未实施**（文档库增强，优先级低于核心本体检索；需要时再排）。

## 5. 关键文档索引

- `rag-servers/README.md` — 模块进度清单 + 配置速查表（改哪个文件、哪个字段），**最准**
- `rag-servers/ingestion/`（文档处理：MinIO 文档解析/同步 + `ingestion/ontology/` 接口 JSON 单元化/同步）
- `rag-servers/vector_store/`（`collection.py` 集合底座与 `VectorCollection`、`collections.py` 文档/本体集合适配、`schemas.py`、`ledger.py`/`document_ledger.py`/`ontology_ledger.py`、`embedding_client.py`、`filters.py`）
- `rag-servers/api/`（`admin.py` 应用装配与管理接口、`v1*.py` 查询接口与按调用方 API Key 鉴权、`envelope.py`、`health.py`、`middleware.py`、`uploads.py`、`rate_limit.py`）
- `rag-servers/retrieval/`（`service.py` 统一检索服务与共享编排常量、`hybrid_search.py` 混合检索力学、`knowledge.py` 文档库检索与共享查询服务、`ontology.py` 本体检索与共享查询服务、`validation.py` 本体检索参数校验、`trace.py` 检索过程 trace）
- `rag-servers/base/`（`config.py` 配置（再导出 `OntologyConfig`）、`ontology_config.py`、`config_constants.py`、`llm_client.py`、`hashing.py`、`create_logger.py`、`api_keys.py` 按调用方 API Key 解析、`metrics.py` Prometheus 指标）
- `References/RAG设计文档.md` — 总体设计（架构、数据模型 §4、入库 §5、检索 §6、父子块 §7、管理接口 §8）
- `References/RAG存储组件部署记录.md` — Milvus / MinIO / PostgreSQL / Attu（Milvus 可视化）部署与连接参数（PostgreSQL 已不被本项目使用，见第 3 节）
- `References/embedding、rerank模型部署记录.md` — 历史部署记录（2026-12-15 起项目改用火山方舟豆包向量、无重排；所记 BGE 三个容器已不存在，内容过时）
- `References/volcengine-mcp-server知识库调研.md` — 外部知识库 MCP 工具调研（§4–§6 对照参考）
- `References/检索链路可溯源性评估.md` — 检索过程溯源现状与改造方案
- `References/RAG评估测试体系构建设计.md` — 评估体系分层设计（数据集三代理构造 / Recall@K 确定性指标 / 裁判可信度 / 回归门禁路线图）
- `References/Nessie 部署记录.md` — 同机 MinIO/PostgreSQL 实例背景

## 6. 约定

- 不要绕过 OCR 做「纯文本提取捷径」——PDF 加载必须走带毒化检测与 VLM 兜底的 `OCRPDFLoader`。
- 运行参数只改 `rag-servers/config.ini`，密钥只改 `.env`；`base/config.py` 与 `base/ontology_config.py` 只在新增字段时改动；代码内仅保留两类常量：字段白名单（如 `FILTERABLE_FIELDS`）与 Milvus 事实性约束（如 `Config` 的枚举校验 `VALID_*`、集合字段/索引常量）。
- 任何切分/OCR/索引环节失败必须降级到可用性最高的路径，链路不中断——新增代码沿用该约定（参考 `document_processor` 现有回退写法）。**写入链路不适用**：本体同步任一步失败都先写失败标记再原样抛出，不得吞异常或带着半成品继续写。
- 本服务只检索，答案生成归调用方智能体；本服务只提供 HTTP API，MCP 由调用方在其上封装，不在本服务内新增 MCP Server 或 Agent 提示词；对外检索只经 v1 查询接口，查询接口与直接调用共用共享查询服务模块；不引入答案生成类提示词与流程。
- 单文件纯代码行 ≤300（口径由 `tests/test_code_standards.py` 固化），文件头必须写明「主要 Input / 主要 Output」docstring。
- 本体集合结构的单一事实源是 `vector_store/schemas.py`；元素类型全集 `ELEMENT_TYPES` 定义在 `ingestion/ontology/model.py`，其余位置一律引用、不得另写一份。测试超限时把替身与辅助拆到独立模块（如 `tests/*_fakes.py`），不得靠压缩行宽换行数。
- 涉及 Milvus/MinIO 的实际连接参数，以 `References/RAG存储组件部署记录.md` 和 `rag-servers/config.ini` 为准。
