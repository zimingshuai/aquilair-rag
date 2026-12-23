# 项目规则与关键上下文

> 本文件是 aquilair-rag 项目的项目级规则文件。新会话开始时请先阅读本文件，再动手。
> 本文件只记决策与边界（2026-12-22 与代码现状同步）；模块进度、配置速查、已知问题以 `rag-servers/README.md` 为准。

## 1. 项目定位

**本体知识库检索服务**：RAG 的核心是本体知识库，只入**规则、动作、函数**供语义检索取得完整信息；实体、属性、关系不入本服务（精确查询 / 清单走数据库或本体平台）。本服务只做检索，答案生成归调用方智能体。

- 对外只提供 FastAPI HTTP API（默认端口 9601）；MCP 由调用方在其上封装，本服务不做 MCP Server，也不含 Agent 提示词。
- 对外检索只经 `/v1` 查询接口，查询接口与直接调用共用同一共享查询服务 `retrieval/ontology.py`。
- **文档库链路（MinIO 文档解析、OCR、切分、同步、文档库检索）与 RAGAS 评估不属于本项目**，代码已从主干移除；完整可运行的版本在归档标签 `archive/documents-2026-12-18`。不要在本项目里重新引入文档解析依赖或文档类接口，除非用户明确要求恢复。

## 2. 当前架构（分层与入口）

```
api/admin.py（FastAPI 应用装配：/v1 查询接口 + /api 管理接口 + 启动时就绪检查）
        ↓
api/v1_retrieval.py（多项目检索与条目详情）   api/ontology.py（本体管理端点）   api/system.py（系统总览）
        ↓
retrieval/ontology.py   本体共享检索服务 + 编排（search_ontology / OntologyRetriever）
        ↓
retrieval/service.py    统一检索服务：查询编码 → 混合检索（稠密+稀疏+BM25）→ 融合排序（融合参数与 max_top_k 读 config.ini）
        ↓
retrieval/hybrid_search.py   混合检索请求构造与融合分归一化
        ↓
vector_store/ontology_store.py   本体集合适配入口（按项目集合）
        ↓
vector_store/collection.py   通用 Milvus 集合底座（CollectionSpec / ensure_collection + VectorCollection 行级操作）
        ↓
vector_store/schemas.py   本体集合 Schema / 输出字段 / 字段长度 / 集合命名单一事实源
vector_store/ledger.py    通用 Milvus 占位向量账本基类
vector_store/ontology_ledger.py   本体模型账本（继承基类）
vector_store/embedding_client.py / filters.py   双向量编码 / 表达式值转义

ingestion/ontology/       接口 JSON 数据处理（metadata_client/model/validate/operands/elements/flatten/key_labels/element_payload/element_contract/indexer）
                          本体同步编排（逐 PROJECT_IDS 项目）：平台接口拉取 → 变更检测 → 校验 → 单元化 → 分批编码 → 写 Milvus → 写 Milvus 账本
```

- **按功能分三大模块**：`ingestion/`（数据入库：本体平台接口 JSON 的解析 / 校验 / 单元化 / 同步）、`vector_store/`（向量存储：集合底座、本体集合适配、Schema、账本、编码、转义）、`retrieval/`（查询检索：统一检索服务、混合检索力学、本体检索编排）。顶层包为 `base/`、`ingestion/`、`vector_store/`、`retrieval/`、`api/` 与 `tests/`；`OntologyConfig` 由 `base/config.py` 统一再导出（实现位于 `base/ontology_config.py`，共享常量在 `base/config_constants.py`）。
- **入口进程**：`api/admin.py`（默认端口 9601）。启动时连接 Milvus 并确保全部配置项目的元素集合就绪，失败即退出。本体元数据没有轮询同步，只经 `POST /api/ontology/sync` 触发（逐项目同步）；新增项目可经 `POST /api/ontology/projects` 注册并入库（写 `config.ini [ontology] project_ids`、刷新进程内共享配置、后台同步该项目，无需重启）。
- **v1 查询接口**（对外唯一检索入口，按调用方 API Key 鉴权）：知识库目录 `GET /v1/knowledge-bases`、统一检索 `POST /v1/retrieval/search`（`knowledge_ids` **必填**，每项 `ontology:<项目ID>`，没有默认项目）、按条目取详情 `POST /v1/retrieval/fetch`。调用方 API Key 配置在 `config.ini [app] api_keys`（JSON，环境变量 `RAG_API_KEYS` 可覆盖；只存哈希，每把 Key 可限定可访问的项目与每分钟请求上限；未配置时只接受管理密钥）。信封与管理鉴权判定在 `api/envelope.py`，查询接口鉴权在 `api/v1_auth.py`。
- **管理接口 `/api/*`** 用管理密钥（`config.ini [app] admin_api_key`，环境变量 `RAG_ADMIN_API_KEY` 可覆盖；为空 fail-closed）：本体同步、新项目注册与元素运维在 `api/ontology.py`，系统总览 `GET /api/system/overview` 只读查看本体库集合摘要与各项目同步统计；可观测性由 `api/middleware.py`（X-Request-ID、访问 / 审计日志、HTTP 指标）与 `api/health.py`（`/healthz`、`/readyz`、`/metrics`）提供。
- **测试**：`uv run pytest`（全绿；单元测试全部用替身，不连真实服务）。没有针对真实 Milvus 的自动化集成测试。

## 3. 已确定的关键技术决策

- **向量库**：Milvus standalone v3.0.7（`192.168.1.150:19530`），配套 SDK pymilvus 3.0.4（`MilvusClient` 接口）。本体知识库用独立 database `aquilair_data_rag`：**每个项目一个独立元素集合** `<collection_prefix>_<项目ID规范化>`（当前 `[ontology] collection_prefix = elements_bm25`，即 `elements_bm25_<项目ID规范化>`；不同本体物理隔离，不混检）+ 共享账本集合 `ledger`（每项目一行）。全部读写检索统一走 `MilvusClient`；集合建表、字段 / 索引漂移校验与集合就绪在共享底座 `vector_store/collection.py`；稠密索引固定 `AUTOINDEX`（度量 `metric_type` 可配，默认 IP）、稀疏 `SPARSE_INVERTED_INDEX + IP`、BM25 稀疏字段 `bm25_sparse` 为 `SPARSE_INVERTED_INDEX + BM25`（由 `search_text` 分词经 BM25 函数生成）、`model_id` / `element_type` 标量 `INVERTED`；无 ORM、无索引调参项。
- **账本**：本体账本 `vector_store/ontology_ledger.py`，继承 `vector_store/ledger.py` 的 `MilvusLedgerBase`（惰性客户端、建集合、字段 / 维度一致性校验）。Milvus 3.0.7 约束：集合必须带向量字段（账本带 2 维占位向量 `placeholder_vector`，固定 `[0.0, 0.0]`，FLAT + IP）；VARCHAR 按 UTF-8 字节计长度且不接受空值（缺失写空串）；没有事务、外键、主键外唯一约束——靠顺序写、失败标记、幂等覆盖、`upsert(partial_update=True)` 只写变更字段保证一致。账本读操作传 `consistency_level="Strong"`。本体账本不存快照原文，只存快照哈希（`content_hash`）做变更检测。
- **Embedding**：火山方舟 `doubao-embedding-vision-251215`（`https://ark.cn-beijing.volces.com/api/v3`，多模态向量 HTTP 接口 `/embeddings/multimodal`，requests 直连），稠密 1024 + 稀疏恒开；一次请求只处理一条文本、同时返回该条的稠密 + 稀疏向量，批量逐条并发 `max_workers`；客户端 L2 归一化后写入。单条查询编码走 LRU 缓存（`[embedding] query_cache_size`，默认 256，0 = 禁用；批量写入不缓存），并发相同文本走单飞合并；传输层线程本地 `requests.Session` 复用连接，429/5xx/连接错误按 `max_retries` / `retry_backoff_seconds` 指数退避重试，全局信号量限制在途请求数不超过 `max_workers`。密钥取 `config.ini [embedding] api_key`（环境变量 `RAG_EMBEDDING_API_KEY` 可覆盖），留空回退 `[embedding] ark_api_key`（环境变量 `RAG_ARK_API_KEY` 可覆盖）。
- **检索**：查询编码与混合检索统一由 `retrieval/service.py` 执行，查询编码失败直接抛错（不静默返回空结果）。**没有重排层**：排序由 Milvus 混合检索融合分决定（默认 `rrf`（k=60）/ `weighted` 可配），归一化后 `score_source` 恒为 `fusion_normalized`。不做查询处理层（无 LLM 策略选择、查询改写、子查询）。`max_top_k`、`max_query_chars`、`max_knowledge_ids`、`max_concurrent_projects`、`max_concurrent_search_tasks`（进程级全局检索并发槽位）均可配（查询/知识库数量超限在参数校验层拒绝；多项目检索并发执行，结果顺序与同分排序仍按请求顺序）。**BM25 第三路**（2026-12-22 实现并已启用：`[retrieval] bm25_enabled=true`、`collection_prefix=elements_bm25`）：混合检索追加一路 BM25——`search_text` 开启 chinese 分词器、由 BM25 函数生成 `bm25_sparse` 稀疏字段，查询用原始 query；RRF 天然支持三路，`weighted` 用 `bm25_weight`。元素集合为 14 字段新 schema（`build_ontology_fields(bm25=True)`），代码缺省 `bm25_enabled=false` 时按 13 字段旧规格工作、与旧集合兼容；评估集 v2 实测 Hit@1 0.832→0.924、Hit@5 0.933→0.992。
- **可观测与日志**：日志按本地日期目录分文件（`logs/YYYY-MM-DD/{app.log, access.log, audit.log}`，保留 `[logger] retention_days` 天；单文件超过 `max_file_bytes` 轮转 `.1/.2...` 备份保留 `backup_count` 个；按 `flush_interval_seconds` 延迟 flush，0=每条立即）；终端只显示 app + audit（`console_level`），access 只落文件；access/audit 日志行带 `caller`（v1 鉴权调用方名称或 `admin`）；检索 trace 每日写 `logs/YYYY-MM-DD/retrieval_trace.jsonl`，由持久 writer 按 `trace_buffer_size`/`flush_interval_seconds` 缓冲，达到阈值、定时、显式 flush 或退出时落盘，其中 `stages.search.paths` 记录各分路（稠密/稀疏/BM25）召回明细（`[retrieval] trace_path_details` 默认开启，额外约 +10~20ms）；环境变量 `RAG_LOG_DIR` 非空时覆盖日志根目录（trace JSONL 一并迁移），用于评估/临时服务与生产日志隔离。Prometheus 指标含 HTTP、后台作业、检索阶段/请求（`rag_retrieval_*`）、向量请求/缓存（`rag_embedding_*`）、本体同步（`rag_ontology_sync_*`）与平台令牌有效期（`rag_metadata_token_*`）；`/readyz` 做 Milvus TCP + 目标本体 database/ledger RPC 与向量密钥检查；未预期异常统一返回 500 JSON 信封；请求体超 `max_request_body_bytes` 返回 413；支持 GZip 压缩与 `docs_enabled` 文档端点开关。**独立评估模块在仓库根 `eval/`**（不进服务运行时；指标与运行脚本纯标准库，`export_corpus.py` 需 rag-servers .venv）：评估集 v2（131 条，deepseek-v4-1-flash-261214 生成）、语料快照只读导出、确定性指标与运行脚本、分路指标与基线结果见 `eval/README.md` 与 `eval/METRICS.md`；评估默认指向评估实例（`eval/scripts/start_eval_service.ps1`，端口 9609，`RAG_LOG_DIR=eval/reports/logs`），不污染 9601 生产日志。一键评估脚本 `eval/scripts/eval_project.py --project-id <项目ID>`（导出全量语料快照 → 生成该项目评估集 → 跑评估出报告，版本自动递增；需 rag-servers .venv python）。
- **依赖管理**：uv 项目（`pyproject.toml` + `uv.lock`，`.python-version` 锚 3.13，与公司 CI 基础镜像 `python:3.13-slim` 对齐，锁文件源指向阿里云 PyPI 镜像），依赖事实源只有 `pyproject.toml` + `uv.lock`；默认依赖只含 Web 框架、pymilvus、requests、prometheus-client，没有可选依赖组；dev 组含 pytest / pytest-cov / ruff / pre-commit / httpx / pip-audit / cyclonedx-bom。日常命令全部 `uv run`，GitHub CI 见 `.github/workflows/ci.yml`（ruff + 覆盖率门禁 + pip-audit 阻塞审计 + 镜像构建）；本地容器部署见 `rag-servers/Dockerfile` / `docker-compose.yml`（compose 含 CPU/内存上限）；公司 GitLab + Choerodon 三件套在仓库根 `.gitlab-ci.yml`、`docker/Dockerfile`（构建上下文=仓库根）与 `chart/zay-9609/`（Chart `values.application` 承接全套 `RAG_*` 运行时环境变量）。
- **配置**：服务全部参数与密钥统一到 `rag-servers/config.ini` 一份（本地文件，已 gitignore；模板 `config.example.ini`），旧 `.env` 不再读取，且 `base/dotenv_guard.py` 阻断 pymilvus 内置 `load_dotenv()` 自动注入旧 `.env`；环境变量优先于配置文件：全部字段支持 `RAG_<SECTION>_<KEY>` 覆盖（`base/config_env.py`，空白视为未设置；`[app] host/admin_port` 兼容 `APP_HOST`/`APP_PORT`），既有专用变量（`RAG_CONFIG_FILE` / `RAG_LOG_DIR` / `RAG_ADMIN_API_KEY` / `RAG_API_KEYS` / `RAG_EMBEDDING_API_KEY` / `RAG_ARK_API_KEY` / `RAG_METADATA_API_TOKEN`）继续优先；配置文件不存在时可按纯环境变量启动（容器/Chart 形态）；运行期可调项（`max_top_k`、查询/知识库数量与并发上限、列表 limit、限流窗口/桶上限、就绪超时、trace/日志截断/轮转/缓冲、校验预览、账本/删除批大小、重试与令牌告警阈值、请求体上限等）均已配置化，Milvus schema/索引/字段长度等结构性常量保留代码。**配置热加载**：请求入口检测 config.ini 内容指纹变化后先做结构性字段守卫与预校验，再原子提交共享配置/本体配置并触发模块回调（无需重启；回调失败回滚共享配置与模块快照，非法新配置保留旧值并只告警一次）；覆盖密钥、限流、检索/向量/同步/日志运行期参数，结构性字段（Milvus 地址/端口、维度、端口、`docs_enabled`/`gzip_min_size`、`bm25_enabled`、database/集合前缀/账本集合/度量/入库类型/超时/删除批大小）变化会被拒绝并要求重启。评估模块独立成 `eval/config.ini` 一份（模板 `eval/config.example.ini`，环境变量 `EVAL_SERVICE_API_KEY` / `EVAL_LLM_API_KEY` 可覆盖）。
- **本体知识库（核心）**（`rag-servers/ingestion/ontology/` 包；配置速查见 README）：
  - **数据源**是本体管理平台的工作区模型接口 `getWorkspaceModel`（不是导出的 yaml）。平台根地址与**项目 ID 列表**（`[ontology] project_ids`，逗号分隔；旧键 `project_id` 单值兼容）配在 `config.ini [ontology]`，是必填业务值、代码无默认值；接口令牌在 `config.ini [ontology] api_token`（环境变量 `RAG_METADATA_API_TOKEN` 可覆盖；登录态 JWT，约 12 小时过期，过期需换）。服务解析 JWT `exp` 做提醒：剩余有效期低于 `token_expiry_warn_seconds` 记「即将过期」告警日志并更新指标，已过期时同步在拉取前直接以鉴权失败结束；`/api/system/overview` 的 `ontology.metadata_token` 暴露状态；配置期不校验，同步时缺失即鉴权失败。平台请求带连接复用与 `platform_max_retries`/`platform_retry_backoff_seconds` 重试。新增项目可经 `POST /api/ontology/projects` 注册并入库（项目 ID 仅允许字母/数字/下划线/连字符且不得与已有集合名冲突）：追加写入 `config.ini [ontology] project_ids`、刷新进程内共享配置、后台同步该项目（无需重启）；手动改 config.ini 由热加载生效后触发同步仍可用。`config.ini [app] api_keys`（或环境变量 `RAG_API_KEYS`）中带 `knowledge_ids` 白名单的 Key 更新白名单后由配置热加载生效。
  - **入库范围**：**只入规则（rule）、动作（action）、函数（function）**——由 `[ontology] indexed_element_types`（必填，在 `INDEXABLE_ELEMENT_TYPES` 内校验）配置驱动；实体、属性、关系、算法不入本服务。同步仍解析并校验完整工作区模型（引用完整性看全量），单元化只构建配置内的类型。
  - **检索单元**：标识 `<项目ID>:<元素类型>:<引用码>`（每元素一个单元、不切分，`parent_id` 为自身）。编码文本由 `ingestion/ontology/flatten.py` 确定性模板渲染：首行「类型：名称（引用码）」，其后按定义键顺序递归输出「字段中文标签：值」行（标签表在 `ingestion/ontology/key_labels.py`，未收录键退回原键名；数字、布尔与键名全部进入文本；引用解析为「名称（引用码）」（属性为「实体名.属性名（引用码）」）；空值、`position`、`*EditorMode` 与顶层 `id` / `refCode` / `name` 不输出；按 UTF-8 字节截断）。旧版字符串叶子渲染保留在 `flatten.py` 的 `render_search_text_leaves`，仅作 A/B 对照基线。结构化定义原样经 `payload`（完整定义 + 反向关联）交付智能体，不渲染可读全文，元素集合无 `content` 字段（14 字段，含 BM25 `bm25_sparse`）。停用元素照常入库，默认检索过滤。
  - **存储**：本体独立 database `[ontology] database_name = aquilair_data_rag`；每个项目一个独立元素集合 `<collection_prefix>_<项目ID规范化>`（当前 `elements_bm25_*`；命名单一来源 `vector_store.schemas.project_collection_name`；字段或索引与定义 / 配置不一致时拒绝服务并提示删除集合重建）+ 共享 Milvus 账本集合 `ledger`。管理端点的元素列举 / 详情走元素集合标量查询、不依赖账本（不传 `project_id` 时遍历全部配置项目集合，`ref_code` 重复报歧义）。
  - **同步**（`ingestion/ontology/indexer.py`）：逐 `PROJECT_IDS` 项目执行：拉取 → 快照哈希变更检测（命中时再强一致 `count(*)` 核对集合实际元素数与账本 `element_count`，不一致或集合缺失则重建）→ 账本标记 `syncing` → 校验/单元化 → `ensure_collection(project_id)`（缺失则创建）→ 分批编码 → 先 upsert 新（同主键覆盖，不堆积物理重复版本）→ 按 `delete_batch_size` 分批清理新旧主键差集 → 写账本成功行；全量替换；账本行的 `content_hash` 做变更检测（画布坐标 `position` 不参与）；引用完整性校验的错误拒绝入库、警告只知会；单项目失败只在项目账本标记失败并继续其它项目（单项目部署失败仍原样抛出）；中途崩溃留下的 `syncing` 状态不会误跳过；编码按 `[ontology] encode_batch_size` 分批。同步期间项目在 `ingestion/ontology/sync_state.py` 登记为 active（状态机 `syncing`/`writing`/`blocked`）：写入阶段失败或启动时账本为 `syncing`/`failed` 的项目保持 blocked，检索/列举/详情明确报「正在同步/上次同步失败待重建」而不返回新旧混合行，直到下一次完整同步成功才解除；同步阶段写入 `====本体同步进度==` 日志。元素契约校验在 `ingestion/ontology/element_contract.py`。
  - **检索**：委托统一检索服务 `retrieval/service.py`（融合参数在 `[retrieval]` 段，默认 `rrf`）。**没有默认项目，每次检索只查调用方显式指定的项目**：`search_ontology` / `OntologyRetriever.search` 的 `project_id` 必填，只进该项目的集合；要查多个项目就在 `knowledge_ids` 里写多个 `ontology:<项目ID>`，按 `max_concurrent_projects` 并发检索后合并（各项目分数各自归一化、跨项目不可比，同分按请求中的先后排序）。可按 `filters.element_types`（只接受已入库类型）与 `include_disabled` 过滤。`POST /api/ontology/projects` 注册新项目（写配置 + 刷新共享配置 + 后台同步该项目）；`DELETE /api/ontology/projects/{project_id}` 仅清理已移出 `project_ids` 的项目（删其元素集合 + 账本行，在用项目 409）。

## 4. 已知缺口（改到相关文件时优先考虑）

- **账本无事务 / 外键 / 唯一约束**：一致性靠顺序写、失败标记、幂等覆盖（同主键 upsert）与 `upsert(partial_update=True)`；元素写入与账本写入仍非原子。
- **多副本与跨进程仍然受限**：本体同步的后台线程与互斥锁均为进程内，容器的 uvicorn 固定 `--workers 1`；多副本前需引入共享锁。
- **查询接口的 Key 与限流是进程内状态**：API Key 配置在 `config.ini [app] api_keys`（环境变量 `RAG_API_KEYS` 可覆盖；改文件后热加载生效），限流是单进程滑动窗口（`api/rate_limit.py`）；多副本前需网关层全局限流与配置同步。多个项目一起检索时各项目分数各自归一化、跨项目不可比（同分按请求中 `knowledge_ids` 的先后排序），分数与位次会随 `top_k` 变化（召回量 = `top_k` × `recall_ratio`）。
- **分路召回明细依赖额外单路检索**：Milvus `hybrid_search` 只返回融合结果；trace 的 `stages.search.paths` 由 `collect_path_hits` 额外执行各路单路 `search` 采集（默认 `trace_path_details=true`，约 +10~20ms）；采集失败记 `paths_error` 与警告日志、不影响混合检索返回。启用 BM25 时 `paths` 多一路 `bm25`，阶段带 `bm25: true`。
- **已有集合不能追加 BM25 函数字段**：Milvus 3.0.7 加函数字段需 StorageV3；只能新建集合并复制迁移（`rag-servers/scripts/migrate_bm25_collections.py`，复制行、不重新编码）。2026-12-22 已完成生产迁移：现役集合为 `elements_bm25_*`，旧 `elements_*` 已删除。
- **真实 Milvus 集成回归默认跳过但已补齐**：`tests/integration/` 覆盖 Strong count/query_iterator、hybrid_search/search Strong、delete_stale 分批、账本 syncing/failed、计数对账与写入后立即检索；`RAG_RUN_MILVUS_INTEGRATION=1` 手动开启，CI 仅 workflow_dispatch 手动任务运行。替身测试仍不校验全部服务端约束，涉及集合结构或检索参数的改动仍要在真实服务上验一次。
- 改体量较大的文件（如 `ingestion/ontology/validate.py`、`vector_store/ontology_ledger.py`、`tests/ontology_*_fakes.py`）之前先看纯代码行数，贴近单文件 300 行上限时先拆分。

## 5. 关键文档索引

- `rag-servers/README.md` — 项目定位、目录结构、配置速查、接口说明、快速开始，**最准**
- `eval/README.md` — 独立评估模块：评估集 v2 设计与格式、指标定义、运行方式、基线结果、与 trace 分路观测的衔接
- `rag-servers/scripts/migrate_bm25_collections.py` — 元素集合迁移到含 BM25 的新 schema（复制行，不重新编码）
- `rag-servers/ingestion/ontology/` — 本体平台接口 JSON 的解析 / 校验 / 单元化 / 同步
- `rag-servers/vector_store/` — 集合底座与 `VectorCollection`、本体集合适配、`schemas.py`、账本、编码
- `rag-servers/api/` — 应用装配、本体管理端点、系统总览、`/v1` 查询接口与鉴权
- `rag-servers/retrieval/` — 统一检索服务、混合检索力学、本体检索编排、参数校验、trace
- `rag-servers/base/` — 配置（`config.py` / `config_env.py` / `ontology_config.py` / `config_constants.py`）、日志、指标、API Key 解析
- `.gitlab-ci.yml`、`docker/Dockerfile`、`chart/zay-9609/` — 公司 GitLab + Choerodon 流水线与 Helm Chart（应用编码 `zay-9609`）
- `rag-servers/config.example.ini` — 统一配置模板（含全量 `RAG_<段>_<键>` 环境变量覆盖说明）
- `References/RAG存储组件部署记录.md` — Milvus 等存储组件的部署与连接参数
- `References/检索链路可溯源性评估.md` — 检索过程溯源现状与改造方案

## 6. 约定

- 服务运行参数与密钥只在 `rag-servers/config.ini` 一份文件里改（本地文件，已 gitignore；模板 `config.example.ini`，禁止提交含密钥的 `config.ini`）；同名环境变量可临时覆盖。评估模块配置在 `eval/config.ini`（模板 `eval/config.example.ini`）。`base/config.py` 与 `base/ontology_config.py` 只在新增字段时改动；代码内仅保留两类常量：字段白名单与 Milvus 事实性约束（如 `VALID_*` 枚举校验、集合字段 / 索引常量）。
- **写入链路不吞异常**：本体同步任一步失败都先写失败标记再原样抛出，不得吞异常或带着半成品继续写。检索链路编码失败直接抛错，不静默返回空结果。
- 本服务只检索，答案生成归调用方智能体；不引入答案生成类提示词与流程，不在本服务内新增 MCP Server。
- 单文件纯代码行 ≤300（口径由 `tests/test_code_standards.py` 固化），文件头必须写明「主要 Input / 主要 Output」docstring。
- 本体集合结构的单一事实源是 `vector_store/schemas.py`；元素类型全集 `ELEMENT_TYPES` 定义在 `ingestion/ontology/model.py`，其余位置一律引用、不得另写一份。测试超限时把替身与辅助拆到独立模块（如 `tests/*_fakes.py`），不得靠压缩行宽换行数。
- 涉及 Milvus 的实际连接参数，以 `References/RAG存储组件部署记录.md` 和 `rag-servers/config.ini` 为准。
- 配置热加载由 HTTP 中间件检测 `config.ini` 内容指纹触发，回调通过 `base.config.register_reload_callback` 注册（可带 rollback），提交前 validator 通过 `register_reload_validator` 注册；新增模块级配置快照时必须注册回调/validator 或改为动态读取共享配置，避免热加载后仍用旧值。结构性配置变化由 `base/config_reload.py` 拒绝并要求重启；同步期间检索阻断由 `sync_state` + 账本 `syncing` 恢复保证。
