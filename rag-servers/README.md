# rag-servers

**本体知识库检索服务**：把本体管理平台工作区模型里的**规则、动作、函数**（业务定义复杂、数量多）同步进 Milvus，供智能体用自然语言语义检索取得它们的完整结构化定义（`payload`）。实体、属性、关系不入本服务（它们的精确查询与清单走数据库或平台）。本服务只做检索，答案生成归调用方智能体。

对外是一个 FastAPI 应用（默认端口 9601）：`/v1/*` 是供 MCP 封装方对接的查询接口（知识库目录、按项目检索、按条目取详情），`/api/*` 是内部管理接口（本体同步、元素运维、系统总览）。

> 项目：aquilair-rag。文档库检索（MinIO 文档解析、OCR、切分、同步）与 RAGAS 评估不包含在本项目里，完整可运行的版本见归档标签 `archive/documents-2026-12-18`。

## 技术定位

| 关注点 | 选型 |
| --- | --- |
| 向量库 | Milvus 3.0.7（稠密 + 稀疏 + BM25 三路混合检索，`MilvusClient` 接口）；database `aquilair_data_rag`：每个项目一个独立集合 `<collection_prefix>_<项目ID规范化>`（当前 `elements_bm25_*`） + 共享账本 `ledger` |
| Embedding | 火山方舟豆包 `doubao-embedding-vision-251215`（多模态向量接口：稠密 1024 维 + 稀疏；requests 直连 `/embeddings/multimodal`、逐条并发调用，客户端 L2 归一化后写入） |
| 索引 / 融合 | 稠密索引固定 `AUTOINDEX`（度量默认 IP）；稀疏 `SPARSE_INVERTED_INDEX + IP`；BM25 稀疏字段 `bm25_sparse` 为 `SPARSE_INVERTED_INDEX + BM25`（`[retrieval] bm25_enabled` 当前启用，代码缺省 `false`，开启需 14 字段新集合）；融合默认 RRF（k=60）、weighted 可配；无重排层，`score_source` 恒为 `fusion_normalized` |
| 对外接口 | 共享查询服务 `retrieval/ontology.py` + FastAPI 应用：`/v1/*` 查询接口（按调用方 API Key 鉴权与限流）；`/api/*` 管理接口（管理密钥鉴权） |

**核心边界**：

- **只入规则 / 动作 / 函数**：由 `[ontology] indexed_element_types` 配置驱动，每个元素一个检索单元（不切分，编码文本检索 + 完整定义 `payload`）。
- **检索必须显式指定项目**：`POST /v1/retrieval/search` 的 `knowledge_ids` 必填，每项写 `ontology:<项目ID>`，没有默认项目，不跨项目混检。
- **实体、属性、关系、算法不入本服务**：精确查询与清单走数据库或本体平台。

## 目录结构

```
rag-servers/
├── config.example.ini          # 统一配置模板（config.ini 本地生成、含密钥不入库）
├── pyproject.toml              # 依赖定义（事实源，uv 管理）
├── uv.lock                     # 依赖锁定（uv sync 按此复现）
├── .python-version             # 解释器版本锚（3.13）
├── Dockerfile                  # 本地运行镜像（公司流水线使用仓库根 docker/Dockerfile）
├── docker-compose.yml          # 单机部署示例
├── CHANGELOG.md                # 变更记录
├── base/                       # 基础层：配置、日志、指标、调用方密钥
│   ├── config.py               # 通用配置（日志 / Milvus 连接 / 向量模型 / 融合 / 应用）
│   ├── config_env.py           # 环境变量覆盖（RAG_<段>_<键> 叠加到配置解析器）
│   ├── config_constants.py     # 路径与度量枚举常量
│   ├── ontology_config.py      # [ontology] 段配置实现
│   ├── api_keys.py             # 按调用方 API Key 配置解析与鉴权上下文
│   ├── metrics.py              # Prometheus 指标（HTTP 请求与耗时、后台作业计数）
│   └── create_logger.py        # 日志（按日期目录分文件 app/access/audit，带请求标识）
├── ingestion/                  # ① 数据入库：本体平台工作区模型 → 检索单元 → Milvus
│   └── ontology/
│       ├── metadata_client.py  #   本体平台工作区模型接口客户端（按项目 ID 拉取）
│       ├── model.py            #   工作区模型索引（正向 / 反向引用索引）
│       ├── validate.py         #   引用完整性校验（错误拒绝入库 / 警告知会）
│       ├── operands.py         #   动作步骤的引用扫描
│       ├── elements.py         #   检索单元构建（标识、按字节长度校验）
│       ├── flatten.py          #   编码文本模板渲染（字段中文标签 + 引用解析）
│       ├── key_labels.py       #   字段中文标签表（模板渲染用）
│       ├── element_payload.py  #   元素载荷（定义 + 反向关联）与哈希
│       ├── element_contract.py #   元素契约校验
│       └── indexer.py          #   同步编排（逐项目拉取 → 校验 → 单元化 → 编码 → 写库 → 写账本）
├── vector_store/               # ② 向量存储：集合底座、本体集合适配、账本、编码
│   ├── collection.py           # 通用 Milvus 集合底座（Schema/索引构造、漂移校验、集合就绪）
│   ├── ontology_store.py       # 本体集合适配（按项目集合的初始化、写入、删除、计数）
│   ├── schemas.py              # 本体集合字段、输出字段、长度常量、集合命名单一事实源
│   ├── ledger.py               # Milvus 占位向量账本基类
│   ├── ontology_ledger.py      # 本体账本（每项目一行）+ 元素精确查询
│   ├── embedding_client.py     # 向量模型客户端（稠密 + 稀疏；单条查询 LRU 缓存）
│   └── filters.py              # 表达式值转义工具
├── retrieval/                  # ③ 查询检索：统一检索服务、混合检索力学、本体检索编排
│   ├── service.py              # 统一检索服务：查询编码 → 混合检索 → 融合排序
│   ├── hybrid_search.py        # 混合检索请求构造、融合器与分数归一化
│   ├── ontology.py             # 本体检索编排与共享查询服务（search_ontology）
│   ├── validation.py           # 本体检索参数校验（元素类型、项目 ID）
│   └── trace.py                # 检索过程 trace（阶段耗时、候选/淘汰名单、分路召回明细）
└── api/                        # ④ 服务接口
    ├── admin.py                # 应用装配、管理鉴权依赖与启动入口
    ├── envelope.py             # 统一信封与管理 Bearer 鉴权判定
    ├── ontology.py             # 本体管理端点（触发同步 / 模型状态 / 元素列举与详情 / 项目清理）
    ├── system.py               # 系统总览端点（Milvus 集合摘要 + 项目同步统计）
    ├── health.py               # 存活检查、就绪检查与 Prometheus 指标端点
    ├── middleware.py           # 请求标识、访问与审计日志、HTTP 指标
    ├── rate_limit.py           # 进程内滑动窗口限流器
    ├── v1.py                   # /v1 查询接口路由
    ├── v1_auth.py              # /v1 鉴权：按调用方 API Key 校验与限流
    ├── v1_models.py            # /v1 请求与响应契约模型（OpenAPI 事实源）
    ├── v1_catalog.py           # 知识库目录与规范 ID 编解码
    ├── v1_retrieval.py         # 检索与条目详情读取
    └── v1_deps.py              # /v1 共享依赖（本体配置、账本）
├── scripts/                    # 运维脚本（一次性迁移等）
│   └── migrate_bm25_collections.py  # 元素集合迁移到含 BM25 的新 schema（复制行，不重新编码）
```

## 配置速查

> **唯一配置文件**：服务全部运行参数与密钥都放在 `rag-servers/config.ini`（本地文件，已写入 `.gitignore`，禁止提交版本库）。首次使用复制 `config.example.ini` 为 `config.ini` 并填入密钥；模板中有全部字段与注释。历史遗留 `.env` 不再被服务读取；`base/dotenv_guard.py` 会阻断 pymilvus 导入时内置的 `load_dotenv()`，避免旧 `.env` 中的密钥被重新注入环境覆盖 `config.ini`。
>
> **环境变量覆盖**（可选，优先级高于配置文件）：全部字段支持 `RAG_<段>_<键>` 形式（如 `RAG_MILVUS_HOST`、`RAG_EMBEDDING_MODEL`、`RAG_RETRIEVAL_MAX_TOP_K`、`RAG_ONTOLOGY_PROJECT_IDS`），空白值视为未设置；`[app] host/admin_port` 另兼容容器约定的 `APP_HOST`/`APP_PORT`。既有专用变量同样有效且优先：`RAG_CONFIG_FILE`（指定配置文件路径）、`RAG_LOG_DIR`（日志根目录）、`RAG_ADMIN_API_KEY`、`RAG_API_KEYS`、`RAG_EMBEDDING_API_KEY`、`RAG_ARK_API_KEY`、`RAG_METADATA_API_TOKEN`。仅靠环境变量即可启动（配置文件不存在时按空配置继续，`base/config_env.py` 负责叠加覆盖）。测试运行通过 `tests/conftest.py` 指向 `tests/config.test.ini` 与临时日志目录，不依赖本地 `config.ini`。
>
> **配置热加载**：HTTP 请求入口按配置文件内容指纹（修改时间 + 大小 + sha256）检测变化，发现变化后先做结构性字段守卫与全部预校验，再原子提交共享配置与本体配置并触发各模块回调，**无需重启**。回调失败会回滚共享配置与模块快照；新配置校验失败时**保留旧配置**并对同一无效文件只记一次错误日志，不会半更新。热加载覆盖：`[app] admin_api_key` / `api_keys` / 限流参数与请求上限、`[embedding]` 运行期字段（含密钥与重试）、`[retrieval]` 融合/trace/条数与查询上限、`[ontology]` 令牌/平台地址/重试/项目列表/告警阈值、`[logger]` 级别/目录/保留天数/大小轮转/flush 间隔，以及元素列举上限与就绪超时。结构性配置变化会被拒绝并要求重启：Milvus 地址/端口、向量维度、`[app] host/admin_port/docs_enabled/gzip_min_size`、`[retrieval] bm25_enabled`、`[ontology] database_name/collection_prefix/ledger_collection_name/metric_type/indexed_element_types/timeout_seconds/delete_batch_size`；改维度或集合结构还需重建集合并重新同步。环境变量覆盖在热加载时重新读取当前进程环境。

### 1) 本体检索（`ingestion/ontology/` + `retrieval/ontology.py`，配置在 `[ontology]` 段）

数据源是本体管理平台的工作区模型接口（`getWorkspaceModel`），不是导出的 yaml。同步时解析并校验完整模型（引用完整性），单元化只构建配置内的类型。

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| **平台接口根地址** | `config.ini` → `[ontology] platform_base_url` | **必填**，网关前缀（不含 `/v1/...`）；缺失或协议非法时初始化即报错 |
| **本体项目 ID 列表** | `config.ini` → `[ontology] project_ids`（逗号分隔） | **必填**；每个项目一个独立元素集合（物理隔离）；新增项目可经 `POST /api/ontology/projects` 注册并后台同步（写回 `project_ids`，无需重启，自动建集合入库） |
| **入库元素类型** | `config.ini` → `[ontology] indexed_element_types` | **必填**，取值属于可入库三类 `INDEXABLE_ELEMENT_TYPES`（`rule` / `action` / `function`）；增删类型后需重新同步（`force: true`） |
| 平台接口令牌 | `config.ini` → `[ontology] api_token`（环境变量 `RAG_METADATA_API_TOKEN` 可覆盖） | 登录态 JWT（不含 `Bearer` 前缀），约 12 小时过期；服务解析 JWT `exp`：剩余有效期低于 `token_expiry_warn_seconds` 记「即将过期」告警，已过期时同步在拉取前直接以鉴权失败结束（不发无效请求）；指标 `rag_metadata_token_seconds_remaining` / `rag_metadata_token_expiry_timestamp_seconds`，`/api/system/overview` 的 `ontology.metadata_token` 可查状态 |
| 本体 Milvus database | `config.ini` → `[ontology] database_name` | **必填**，当前 `aquilair_data_rag` |
| 元素集合前缀 | `config.ini` → `[ontology] collection_prefix` | 默认 `elements`；集合名 = `{前缀}_{项目ID规范化}`（`-` → `_`） |
| 账本集合名 | `config.ini` → `[ontology] ledger_collection_name` | 默认 `ledger`；每项目一行（修订号、状态、快照哈希、失败原因） |
| 稠密度量 | `config.ini` → `[ontology] metric_type`（`IP` / `COSINE` / `L2`） | 稠密索引固定 `AUTOINDEX`；稀疏固定 `SPARSE_INVERTED_INDEX + IP` |
| 检索默认条数 / 召回放大倍数 | `config.ini` → `[ontology] retrieval_k / recall_ratio` | 默认 5 / 3；召回量 = 条数 × 倍数 |
| 编码批大小 / 平台接口超时 | `config.ini` → `[ontology] encode_batch_size / timeout_seconds` | 默认 64 / 30 |
| 校验错误预览条数 / 账本查询批大小 | `config.ini` → `[ontology] validation_error_preview_count / ledger_query_batch_size` | 默认 5 / 1000 |
| 平台重试 / 令牌告警阈值 / 删除批大小 | `config.ini` → `[ontology] platform_max_retries / platform_retry_backoff_seconds / token_expiry_warn_seconds / delete_batch_size` | 默认 2 次（指数退避 1.0 秒）/ 7200 秒 / 500；清理旧元素时按批 `id in [...]` 删除，避免超长表达式 |
| 字符串长度上限 | `vector_store/schemas.py` → `*_MAX_LENGTH` 常量 | 按 UTF-8 字节计（Milvus VARCHAR 口径）；结构性常量，不开放配置 |

> **同步**：`POST /api/ontology/sync`（可选请求体 `{"force": true}` 跳过变更检测）后台执行并立即返回，执行中重复触发 409，进度轮询 `GET /api/ontology/model` 与日志 `====本体同步进度==`（需要重建时账本状态先写 `syncing`，中途崩溃后下次不会误跳过）。本体同步只能手动触发，没有定时轮询。逐项目执行：拉取 → 快照哈希变更检测（命中后还会用强一致读 `count(*)` 核对集合实际元素数与账本 `element_count`，不一致或集合缺失则强制重建）→ 引用完整性校验 → 单元化 → 分批编码 → 写该项目的元素集合（先 upsert 新行覆盖同主键，再按批清理差集旧行）→ 写账本。账本读操作统一传 `Strong` 一致性。单项目失败只在该项目账本标记失败并继续其它项目。同步期间该项目在进程内登记为 active；若失败发生在已进入 Milvus 写入之后，会保持 `blocked`（不暴露新旧混合行），启动时对账本 `syncing`/`failed` 行恢复 blocked，直到下一次完整同步成功才解除；检索/列举/详情在 active 状态下明确返回「正在同步/上次同步失败待重建」错误。
>
> **新项目注册**：`POST /api/ontology/projects`（管理鉴权，请求体 `{"project_id": "<新项目ID>", "force": false}`）：校验项目 ID（仅允许字母、数字、下划线、连字符；长度 ≤64 字节；规范化集合名不得与已有项目冲突）→ 追加写入 `config.ini [ontology] project_ids` → 刷新进程内共享配置 → 后台同步该项目（复用现有同步锁、账本与集合自动创建）并立即返回注册回执；无需重启，新项目即可被 `/v1/knowledge-bases` 列出、经 `ontology:<新项目ID>` 检索并可通过管理端点查询。重复项目 409；已有同步在执行 409（不写配置）；同步失败项目保留在配置内并在账本标 failed。`config.ini [app] api_keys`（或环境变量 `RAG_API_KEYS`）中带 `knowledge_ids` 白名单的 Key 更新白名单后由配置热加载生效（无需重启）。容器部署需保证 `config.ini` 以可写方式挂载。

### 2) 向量模型（`vector_store/embedding_client.py`）

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| 模型 / 服务地址 | `config.ini` → `[embedding] model / base_url` | 必填；当前 `doubao-embedding-vision-251215` |
| 稠密维度 | `config.ini` → `[embedding] dimensions` | 须等于集合字段维度（1024），否则初始化报错 |
| 单次请求超时 / 并发 | `config.ini` → `[embedding] timeout_seconds / max_workers` | 默认 60 秒 / 8 |
| 查询编码缓存 | `config.ini` → `[embedding] query_cache_size` | 默认 256；0 = 禁用；单条查询并发相同文本走单飞合并，只发一次上游请求 |
| 失败重试 | `config.ini` → `[embedding] max_retries / retry_backoff_seconds` | 连接错误/超时/429/5xx 指数退避重试，默认 2 次 / 1.0 秒；传输层使用线程本地 Session 复用连接，全局信号量限制在途请求数不超过 `max_workers` |
| API Key | `config.ini` → `[embedding] api_key`（环境变量 `RAG_EMBEDDING_API_KEY` 可覆盖） | 留空时回退 `[embedding] ark_api_key`（环境变量 `RAG_ARK_API_KEY` 可覆盖）；两者皆空时编码一步抛错 |

### 3) 融合参数（`retrieval/service.py`，`[retrieval]` 段）

| 参数 | 说明 |
| --- | --- |
| `fusion_strategy` | `rrf`（默认，倒数排名融合）或 `weighted`（加权分数融合） |
| `dense_weight` / `sparse_weight` / `rrf_k` | 仅对应策略生效；默认 1.0 / 0.7 / 60 |
| `max_top_k` | `/v1/retrieval/search` 的 `top_k` 上限（同时约束接口校验与编排钳制）；默认 `20` |
| `max_query_chars` / `max_knowledge_ids` | 单次查询文本最大字符数（默认 2000）与 `knowledge_ids` 数量上限（默认 20），超限请求 422/400 |
| `max_concurrent_projects` | 单次请求内多项目检索并发度上限（默认 4；1 = 串行）；结果顺序与同分排序仍按请求中的 `knowledge_ids` 顺序 |
| `max_concurrent_search_tasks` | 进程级全局检索任务并发槽位上限（默认 16）；跨请求共享，热加载配置变更时替换信号量，已进入任务释放原实例 |
| `trace_file` | 检索过程 trace JSONL 的基文件（相对项目根；实际按日写入其目录下 `YYYY-MM-DD/<文件名>`）；留空只写应用日志摘要 |
| `trace_path_details` | 是否采集分路（稠密/稀疏/BM25）召回明细写入 trace；默认 `true`（每路一次单路检索，约 +10~20ms） |
| `bm25_enabled` | 是否在混合检索里追加 BM25 第三路；代码缺省 `false`、当前配置已设为 `true`（配合 `collection_prefix = elements_bm25`）。开启要求元素集合已按新 schema 建好（`search_text` 分词器 + `bm25_sparse` 函数字段），否则启动校验或检索会失败；迁移见 `scripts/migrate_bm25_collections.py` |
| `bm25_weight` | 仅 `weighted` 融合生效的第三路权重；默认 1.0 |

### 4) 服务与凭据（`[app]` 段，密钥同文件）

| 项 | 改哪里 | 说明 |
| --- | --- | --- |
| 监听端口 | `config.ini` → `[app] admin_port` | 默认 9601；容器部署的 compose 端口映射需同步修改 |
| 管理密钥 | `config.ini` → `[app] admin_api_key`（环境变量 `RAG_ADMIN_API_KEY` 可覆盖） | 为空时 `/api/*` 全部返回 401；未配置调用方 Key 时也用于 `/v1/*` |
| 调用方 API Key | `config.ini` → `[app] api_keys`（环境变量 `RAG_API_KEYS` 可覆盖） | JSON 数组，服务端只存 SHA-256 哈希；每把 Key 可限定可访问的项目与每分钟请求上限，格式见 `config.example.ini` |
| 限流缺省值 | `config.ini` → `[app] search_rate_limit_per_minute` | 每个 Key 每分钟请求上限；0 = 关闭 |
| 限流窗口 / 桶上限 | `config.ini` → `[app] rate_limit_window_seconds / rate_limit_max_keys` | 默认 60 秒 / 2048 个桶（单进程滑动窗口） |
| 就绪探测超时 | `config.ini` → `[app] readiness_timeout_seconds` | `/readyz` 检查 Milvus TCP 可达性、目标本体 database 下 ledger 与全部配置项目元素集合可加载、向量密钥配置的超时（秒），默认 1.5 |
| 令牌周期巡检 | `config.ini` → `[app] token_check_interval_seconds` | lifespan 后台任务按间隔复查 JWT 有效期（默认 300 秒）；单次失败只告警不终止服务 |
| 请求体上限 | `config.ini` → `[app] max_request_body_bytes` | ASGI 中间件按实际接收字节限制请求体（默认 1MB），超限返回 413 统一信封且不调用下游 |
| 元素列举 limit | `config.ini` → `[app] elements_list_default_limit / elements_list_max_limit` | `GET /api/ontology/elements` 的默认条数与防御上限，默认 50 / 200；关键字/条数/精简字段过滤下推到账本，避免拉取大 payload |
| 文档与压缩 | `config.ini` → `[app] docs_enabled / gzip_min_size` | 是否公开 `/docs`、`/redoc`、`/openapi.json`（默认公开；生产可关闭，修改后需重启）；HTTP 响应 GZip 最小字节数（默认 1024） |
| 目录缓存 | `config.ini` → `[app] catalog_cache_ttl_seconds` | `/v1/knowledge-bases` 目录缓存 TTL（秒，默认 5；0 = 禁用） |
| 向量密钥回退 | `config.ini` → `[embedding] ark_api_key`（环境变量 `RAG_ARK_API_KEY` 可覆盖） | `[embedding] api_key` 留空时使用 |
| 本体平台令牌 | `config.ini` → `[ontology] api_token`（环境变量 `RAG_METADATA_API_TOKEN` 可覆盖） | 同步本体时使用 |

### 5) 日志布局与观测（`base/create_logger.py`，`[logger]` 段）

服务同时输出终端与文件：终端 stdout 实时显示业务与审计日志（默认 INFO+，`console_level` 可调；access 只落文件）；文件按**本地日期目录 + 类别**分文件，避免全部堆在单一文件里：

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| 日志根目录 | `config.ini` → `[logger] log_dir` | 默认 `logs`；实际路径 `<log_dir>/YYYY-MM-DD/` |
| 日志根目录覆盖 | 环境变量 `RAG_LOG_DIR` | 非空时覆盖 `[logger] log_dir`，检索 trace JSONL 一并迁到该目录（只保留文件名）；用于评估/临时服务与生产日志隔离；相对路径按项目根解析 |
| 查询预览 / trace 截断 | `config.ini` → `[logger] query_preview_chars / trace_query_max_chars` | 检索日志 query 预览长度（默认 30）与 trace JSONL 中 query 最大保留字符数（默认 200） |
| 终端级别 | `config.ini` → `[logger] console_level` | `DEBUG/INFO/WARNING/ERROR/CRITICAL`，默认 `INFO`；终端只显示 app + audit |
| 文件级别 | `config.ini` → `[logger] file_level` | 默认 `DEBUG`（app.log / access.log / audit.log 共用） |
| 日期目录保留 | `config.ini` → `[logger] retention_days` | 默认 `14` 天；`0` = 永久保留；清理只针对 `YYYY-MM-DD` 目录 |
| 单文件轮转 | `config.ini` → `[logger] max_file_bytes / backup_count` | 单文件超过上限（默认 50MB）轮转为 `.1/.2...` 备份，保留 `backup_count`（默认 3）个；`max_file_bytes=0` 关闭轮转 |
| 日志/trace 缓冲 | `config.ini` → `[logger] flush_interval_seconds / trace_buffer_size` | 日志按间隔 flush（默认 1 秒，0=每条立即）；trace 按条数/间隔缓冲（默认 32 条），达到阈值、定时、显式 flush 或退出时落盘 |
| trace 文件 | `config.ini` → `[retrieval] trace_file` | 基文件；实际写 `<其目录>/YYYY-MM-DD/retrieval_trace.jsonl` |

每日目录内容：

```
logs/2026-12-21/
├── app.log               # 业务与系统日志（DEBUG+，事件名用 ==== 定界，带 [request_id]）
├── access.log            # HTTP 访问日志（每请求一行，含 request_id / route / status / duration_ms）
├── audit.log             # /api 写操作审计日志（不记请求体与密钥）
└── retrieval_trace.jsonl # 检索过程 trace（每次检索一行 JSON，含分路召回明细）
```

旧版单文件 `logs/app.log` 与 `logs/retrieval_trace.jsonl` 已停用（不再写入，历史文件可手工归档/删除）。

## /v1 查询接口（`api/v1*.py`，供 MCP 封装方对接）

请求与响应字段以 `/openapi.json` 为准（`GET /docs` 可交互调试），统一信封 `{"code", "message", "data"}`（成功 `code=0`，失败 `code` 取 HTTP 状态码）。

| 端点 | 作用 |
| --- | --- |
| `GET /v1/knowledge-bases` | 列出当前 Key 可访问的本体项目：规范 ID、名称、同步状态、入库元素数与修订号 |
| `GET /v1/knowledge-bases/{knowledge_id}` | 单个项目的目录条目；不存在或无权访问均返回 404 |
| `POST /v1/retrieval/search` | 按项目检索：`query`（≤`max_query_chars`）、`knowledge_ids`（必填，≤`max_knowledge_ids`）、`top_k`（1~`max_top_k`（默认 20），默认 5）、`score_threshold`、`filters`（`element_types` / `include_disabled`）、`include_payload`；多项目按 `max_concurrent_projects` 并发检索 |
| `POST /v1/retrieval/fetch` | 按 `knowledge_id` + `item_id` 取元素完整结构化定义 |

- **知识库规范 ID**：`ontology:<项目ID>`。`knowledge_ids` 必填（至少 1 项），不传或传空返回 422；每一项都须是已配置的项目，且在该 Key 的访问范围内。
- **检索结果**：每条带 `knowledge_id`、`item_id`（可传给 fetch）、`score`、`score_source`、`title`、`payload`（元素定义 + 派生关联，默认返回）、`citation`（来源项目与引用码）与 `metadata`。响应体的 `trace_ids` 是各项目本次检索的过程 trace 标识，`request_id` 与响应头 `X-Request-ID` 同值。
- **多个项目一起检索**：逐项目检索后合并；单个项目失败不阻断其它项目，失败项列在 `errors` 中，全部失败返回 502。
- **鉴权与限流**：`Authorization: Bearer <Key>`。Key 缺失或无效返回 401，Key 无权访问所请求的项目返回 403，超过限流返回 429（带 `Retry-After`）。

### 分数体系

`score` 是 Milvus 混合检索融合分**按本批最高分归一化**到 0~1 的相对分，`score_source` 恒为 `fusion_normalized`。

- 只用于同一次响应内排序，不要跨请求比较，也不要当作固定阈值使用：召回量 = `top_k` × `recall_ratio`，分数与位次会随 `top_k` 变化。
- 多个项目一起检索时各项目分数各自归一化、跨项目不可比，同分按请求中 `knowledge_ids` 的先后排序。

### 检索过程 trace（`retrieval/trace.py`）

每次检索生成 16 位 `trace_id`，结束时向应用日志写一行摘要（`====检索完成==: trace_id=...`），并按 `[retrieval] trace_file` 追加一行 JSONL 到 `logs/YYYY-MM-DD/retrieval_trace.jsonl`（按本地日期分目录，日期目录随 `[logger] retention_days` 清理）。响应体以 `trace_ids` 返回本次检索的 trace 标识。

| 字段 | 含义 |
| --- | --- |
| `trace_id` / `request_id` / `kind` | 检索 trace 标识、HTTP 请求标识（非 HTTP 调用为 `-`）、固定为 `ontology` |
| `query` / `filters` | 查询文本（按 `[logger] trace_query_max_chars` 截断，默认 200 字符）与入口参数（项目、top_k、阈值等） |
| `stages.encode` | 查询编码耗时、稠密向量维度、稀疏非零项数 |
| `stages.search` | 混合检索耗时、集合名、召回上限、融合命中的 `{id, raw_score}`；`bm25` 标记本次是否走了第三路；`paths` 为分路召回明细（dense / sparse，启用 BM25 时多一路 bm25，各自按排名排列的 `{id, score}`，`trace_path_details=true` 时采集），`paths_elapsed_ms` 为分路采集耗时，`paths_error` 为采集失败摘要（失败不影响混合检索结果，记警告日志） |
| `stages.final` | 归一化后保留与被 top_k 淘汰的元素主键与分数 |
| `error` / `total_ms` | 检索失败时的异常摘要 / 全链路耗时 |

trace 只记录阶段统计、主键与分数，不记录载荷与向量。Milvus `hybrid_search` 只返回融合结果，分路明细由 `collect_path_hits` 额外执行各路单路 `search` 采集（默认开启，实测附加约 14ms P50）；启用 BM25（`bm25_enabled=true`）时 `paths` 多一路 `bm25`，评估报告（`../eval/`）会自动多出 bm25 分路列。

**怎么看**：终端会打印摘要行 `====检索完成==: trace_id=…`；响应体只带 `trace_ids` / `request_id`（响应头 `X-Request-ID`），**分路明细不在响应体里**。用 trace_id 到 `logs/YYYY-MM-DD/retrieval_trace.jsonl` 查，或用只读工具 `python ../eval/scripts/show_trace.py --trace-id <id>`（`--last N` 看最近几条，会标出每条融合命中在各分路的名次）；评估报告（`../eval/README.md`）按 trace 自动汇总分路指标。

## 当前状态

> 历史迭代明细见 [CHANGELOG.md](CHANGELOG.md)。

- 测试：`uv run pytest -q` 当前 663 项通过、7 项真实 Milvus 集成回归默认跳过（`RAG_RUN_MILVUS_INTEGRATION=1` 开启；本轮在真实 192.168.1.150 上 7 项通过且无临时集合残留）；覆盖率门槛 75%（当前约 91%）。独立评估模块（仓库根 `../eval/`，不进入服务运行时）另有 27 项指标/数据集/工具单测，见 `../eval/README.md`。
- BM25 第三路：已实现并在生产启用（2026-12-22 迁移：`scripts/migrate_bm25_collections.py` 复制行到 14 字段新集合 `elements_bm25_*`、删除旧 `elements_*`；`config.ini` 的 `collection_prefix = elements_bm25`、`bm25_enabled = true`）。代码缺省 `bm25_enabled=false` 时仍按 13 字段旧规格工作。评估集 v2 实测（生产三路）：Hit@1 0.832→0.924、Hit@5 0.933→0.992，refcode Hit@5 0.615→1.000、code Hit@1 0.538→0.923；报告 `eval/reports/report-20261222-113850.json`。
- 工程质量：ruff 静态检查、pytest 覆盖率门禁、pip-audit 阻塞门禁、pre-commit、Dockerfile / compose（含 CPU/内存资源上限），CI 见 `.github/workflows/ci.yml`。
- 可观测性：`GET /healthz`（存活）、`GET /readyz`（Milvus TCP + 目标本体 database/ledger RPC + 向量密钥）、`GET /metrics`（Prometheus，管理鉴权）、`X-Request-ID` 贯穿访问 / 审计日志（access/audit 行含 `caller`）；检索阶段耗时 `rag_retrieval_stage_duration_seconds` / `rag_retrieval_requests_total`、向量请求与缓存事件 `rag_embedding_*`、本体同步 `rag_ontology_sync_*`、平台令牌 `rag_metadata_token_*`。
- 已知限制：
  - 本体同步的后台线程与互斥锁在进程内，服务固定单 worker；多副本部署前需引入共享锁。
  - 调用方 API Key 与限流状态仍在单个进程内（改 config.ini 后可热加载生效），多副本前需网关层全局限流与共享配置同步。
  - 元素写入与账本写入不是原子操作（Milvus 没有事务）；靠 upsert 覆盖同主键 + 先写新后删旧、强一致对账、`syncing`/`failed` 状态与失败标记保证可恢复。
  - 没有针对真实 Milvus 的自动化集成测试，涉及集合结构或检索参数的改动需在真实服务上验证一次。
  - 已有集合不能追加 BM25 函数字段（Milvus 3.0.7 需 StorageV3），只能新建集合并迁移（`scripts/migrate_bm25_collections.py`）。
  - 多副本 HA、备份、日志集中化与 TLS 属于部署层能力：当前服务按单实例内网部署设计，生产跨网段/公网访问需前置反向代理做 TLS 终止，并对 Milvus 与日志目录建立备份/采集。

## 快速开始

```bash
# 1. 复制 config.example.ini 为 config.ini 并填入密钥与业务值（config.ini 不提交版本库）

# 2. 安装依赖（按 uv.lock 精确复现）
uv sync

# 3. 验证向量模型连通（真实调用豆包，产生少量 API 调用）
uv run -m vector_store.embedding_client

# 3b. 验证本体配置与单元化效果（不连平台、不写库）
uv run -m base.ontology_config          # 打印 [ontology] 段解析结果（令牌只报是否已配置）
uv run -m ingestion.ontology.flatten    # 打印编码文本渲染示例（模板版与旧版叶子对照）
uv run -m ingestion.ontology.elements   # 用内置示例模型打印入库三类的编码文本

# 4. 启动服务（启动时会连接 Milvus 并确保各项目集合就绪）
uv run -m api.admin

# 5. 首次同步本体元数据（需 config.ini 已配 [ontology] api_token 与向量密钥）
curl -X POST -H "Authorization: Bearer <RAG_ADMIN_API_KEY>" http://127.0.0.1:9601/api/ontology/sync
curl -H "Authorization: Bearer <RAG_ADMIN_API_KEY>" http://127.0.0.1:9601/api/ontology/model
# 注册新项目并后台触发该项目同步（写回 config.ini [ontology] project_ids，无需重启）
curl -X POST -H "Authorization: Bearer <RAG_ADMIN_API_KEY>" -H "Content-Type: application/json" \
  -d '{"project_id":"<新项目ID>","force":false}' http://127.0.0.1:9601/api/ontology/projects

# 6. 系统总览与 v1 查询接口
curl -H "Authorization: Bearer <RAG_ADMIN_API_KEY>" http://127.0.0.1:9601/api/system/overview
curl -H "Authorization: Bearer <API_KEY>" http://127.0.0.1:9601/v1/knowledge-bases
# 检索：knowledge_ids 必填（写 ontology:<项目ID>；不传返回 422，没有默认项目）
curl -X POST -H "Authorization: Bearer <API_KEY>" -H "Content-Type: application/json" \
  -d '{"query":"库存风险金额怎么算","knowledge_ids":["ontology:<项目ID>"]}' http://127.0.0.1:9601/v1/retrieval/search
```

## 工程质量与运维

```bash
# 静态检查与测试（CI 同口径）
uv run ruff check .
uv run pytest -q --cov --cov-report=term-missing --cov-fail-under=75

# 提交前钩子（本地 ruff 快速检查）
uv run pre-commit install

# 依赖漏洞门禁与 SBOM（orjson 4 个未修复漏洞 ID 已跟踪豁免，见 CI 注释）
uv run pip-audit --ignore-vuln PYSEC-2026-4403 --ignore-vuln PYSEC-2026-4404 --ignore-vuln PYSEC-2026-4405 --ignore-vuln PYSEC-2026-4406
uv export --format requirements-txt --no-hashes --no-dev -o .tmp-req.txt
uv run cyclonedx-py requirements .tmp-req.txt -o sbom.json
```

- **项目增减**：新增项目可调 `POST /api/ontology/projects`（写 `[ontology] project_ids` + 刷新进程内共享配置 + 后台同步该项目，无需重启）；也可手动把 ID 追加到 `[ontology] project_ids`（配置热加载生效）后触发同步。项目下线时先从 `project_ids` 移除（热加载生效），再用 `DELETE /api/ontology/projects/{project_id}` 清理它的元素集合与账本行。
- **容器化**：`rag-servers/Dockerfile` 以非 root 用户运行，`docker-compose.yml` 提供单机部署示例并为容器设置 CPU/内存上限；容器固定 `--workers 1`。`config.ini` 需以可写方式挂载（新项目注册接口要写回 `[ontology] project_ids`）。生产环境建议关闭 `[app] docs_enabled`、前置 TLS 反向代理，并将日志目录接入集中采集。
- **公司 GitLab / Choerodon CI/CD**：仓库根 `.gitlab-ci.yml`（`build`/`chart-build` 两阶段，分支手动、标签自动，Harbor cache 标签复用依赖层，Python 3.13 基础镜像）、`docker/Dockerfile`（构建上下文为仓库根，依赖层前置，运行时配置全部走环境变量）、`chart/zay-9609/`（应用名与 GitLab 项目名 `zay-9609` 一致；Pod 探针 readiness `/readyz`、liveness `/healthz`，资源限制与日志解析标签已配）。Chart `values.application` 内置全套 `RAG_*` 运行配置，敏感项默认留空：部署实例须在 Choerodon values 覆盖 `rag_embedding_api_key`（或 `rag_ark_api_key`）、`rag_admin_api_key`、`rag_api_keys`、`rag_metadata_api_token`；Milvus/平台地址/项目 ID 等非敏感值按环境覆盖。默认 `app_root_path=/repository-engine` 与当前 Choerodon 网关路径一致（Swagger 生成 `/repository-engine/openapi.json`；直连部署覆盖为 `/`）。平台前置：Choerodon 应用编码 `zay-9609`，GitLab CI Variables `DOCKER_REGISTRY`、`GROUP_NAME`、`PROJECT_NAME` 与平台注入的 `Token`。K8s 环境变量变更需重启 Pod；`replicaCount` 保持 1（同步锁/限流为进程内状态）。
- **配置改动**：运行期参数与密钥改 `config.ini` 后由请求入口自动热加载（见「配置热加载」）；结构性项变化会被拒绝并要求重启，改维度或 schema 需重建集合并重新同步。同步期间项目检索会明确报「正在同步」，写入阶段失败或重启发现 `failed` 时保持阻断直到下次完整同步成功，不会返回新旧混合行。
- **请求/连接边界**：请求体超过 `max_request_body_bytes` 返回 413，客户端在完整请求体到达前断开返回 400 且不调用下游；`/readyz` 校验 ledger 与全部配置项目元素集合可加载。
- **日志/trace 可靠性**：日志与 trace 采用可配置缓冲，进程被强杀时最多丢失一个 flush 周期内的缓冲数据；对审计要求严格的部署可将 `flush_interval_seconds=0` 或调小 `trace_buffer_size`。
- **存储组件部署**：Milvus 的部署与连接参数见 `../References/RAG存储组件部署记录.md`。
