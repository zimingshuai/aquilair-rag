# rag-servers

**通用 RAG 检索服务**（核心为本体知识库）：把本体管理平台工作区模型里的**规则、动作、函数**（业务定义复杂、数量多）同步进 Milvus，供智能体用自然语言语义检索取得它们的完整结构化定义（`payload`）；实体、属性、关系不入 RAG（其精确查询与清单走数据库/平台）。本服务只做检索，答案生成归调用方智能体。对外是一个 FastAPI 应用（默认端口 8001）：`/v1/*` 是供 MCP 封装方对接的查询接口（知识库目录、统一检索、按条目取详情），`/api/*` 是内部管理接口（知识库与文档运维、本体同步、系统总览）。另保留供应链文档库（国标 PDF 等资料）检索，属非核心的补充数据。

> 项目：Aquilair-dify-RAG（配套设计文档见 `../References/RAG设计文档.md`）

## 技术定位

| 关注点 | 选型 |
| --- | --- |
| 向量库 | Milvus 3.0.7（稠密 + 稀疏混合检索，`MilvusClient` 接口）；两个 database：`aquilair_data_rag`（本体知识库：每个项目独立集合 `elements_<项目ID规范化>` + 共享账本 `ledger`）与 `text_rag`（文档库：`chunks` + 账本 `ledger`） |
| Embedding | 火山方舟豆包 `doubao-embedding-vision-251215`（多模态向量接口：稠密 1024 维 + 稀疏；requests 直连 `/embeddings/multimodal`、逐条并发调用，客户端 L2 归一化后写入）；文档库与本体检索共用 |
| 索引 / 融合 | 稠密索引固定 `AUTOINDEX`（度量 `metric_type`，默认 IP）；稀疏 `SPARSE_INVERTED_INDEX + IP`；文档库检索按 `parent_id` 由 Milvus 服务端分组（`group_by_field`）；融合默认 RRF（k=60）、weighted 可配；无重排层，`score_source` 恒 `fusion_normalized` |
| 对外接口 | 共享查询服务（`retrieval/knowledge.py` + `retrieval/ontology.py`）+ FastAPI 应用：`/v1/*` 查询接口（知识库目录、统一检索 `POST /v1/retrieval/search`、按条目取详情 `POST /v1/retrieval/fetch`，按调用方 API Key 鉴权与限流）；`/api/*` 管理接口（知识库与文档运维、本体同步、`GET /api/system/overview`，管理密钥鉴权） |

**核心边界（重要）**：

- **核心是本体知识库，且只入规则/动作/函数**：`[ontology] indexed_element_types = rule,action,function` 配置驱动（合法取值仅 `INDEXABLE_ELEMENT_TYPES`：rule / action / function），每个元素一个单元（不切分，编码文本检索 + 完整定义 payload）；Agent 经统一检索接口 `POST /v1/retrieval/search`（知识库 `ontology:<项目ID>`，自然语言 → dense+sparse 向量相似度召回）取得完整结构化定义。实体、属性、关系、算法不入 RAG（精确查询与清单走数据库/平台）。
- **文档库**（供应链国标 PDF）是另一类资料，父子块检索保留，但不是核心（分块/摘要等文档增强优先级低于本体检索）。
- **单一事实源**：向量只存一份在 Milvus，读写统一走 `MilvusClient`；父子块切分用普通字典结构承载（原 LlamaIndex 中转层已于 2026-12-15 移除）。

## 目录结构

```
rag-servers/
├── config.ini                  # 配置（Milvus / 豆包向量模型 / 检索参数 / 本体检索）
├── pyproject.toml              # 依赖定义（事实源，uv 管理）
├── uv.lock                     # 依赖锁定（全量解析含可选 extras；uv sync 按此复现默认环境）
├── .python-version             # 解释器版本锚（3.12，实测锁定组合的前提）
├── Dockerfile                  # 运行镜像（默认只装运行所需依赖，可选依赖用构建参数加装）
├── docker-compose.yml          # 单机部署示例（API 服务与可选的轮询同步服务）
├── docker-compose.integration.yml  # 集成测试用的 Milvus + MinIO
├── CHANGELOG.md                # 历史迭代记录
├── base/                       # 配置、日志与通用基础能力
│   ├── config.py               # 配置管理（Config + 再导出 OntologyConfig，初始化 fail-fast 校验）
│   ├── config_constants.py     # 路径与度量枚举常量（Config 与 OntologyConfig 共用）
│   ├── ontology_config.py      # [ontology] 段配置实现（由 base.config 统一再导出）
│   ├── llm_client.py           # 通用 LLM 客户端（评估裁判缺省回退，requests 直连，[llm] 配置）
│   ├── hashing.py              # SHA-1 哈希工具（MinIO 内容哈希 / 文件哈希 / 分块文本哈希共用）
│   ├── api_keys.py             # 按调用方 API Key 配置解析与鉴权上下文
│   ├── metrics.py              # Prometheus 指标（HTTP 请求与耗时、后台作业计数）
│   └── create_logger.py        # 日志（含请求标识上下文，日志行带 request_id）
├── ingestion/                  # ① 文档处理模块（输入：MinIO 文档或接口 JSON）
│   ├── document_processor.py   # LangChain 加载器 + 语义/Markdown 结构/递归三层切分的父子块（普通字典结构）
│   ├── minio_client.py         # MinIO 对象存取
│   ├── doc_ids.py              # 稳定 doc_id（由知识库标识与文件名派生）
│   ├── pdf_flag.py             # PDF 扩展名判断辅助
│   ├── sync_service.py         # MinIO 到 Milvus 增量同步（ETag 指纹比对，临时文件即用即删）
│   ├── sync_helpers.py         # 同步流程纯数据转换（对象键解析、分块行组装）
│   ├── edu_document_loaders/   # PDF/Word/PPT/图片加载器 + Markdown/TXT/XLSX/HTML；OCR 统一走豆包视觉（edu_vlm_ocr.py）
│   ├── edu_text_spliter/       # 中文递归切分器 + 模型切分器（语义切分 pipeline 进程内单例）
│   └── ontology/               # 本体接口 JSON 数据：清洗 / 校验 / 单元化 / 同步
│       ├── metadata_client.py  #   本体平台工作区模型接口客户端（按项目 ID 拉取）
│       ├── model.py            #   工作区模型索引（正向 / 反向引用索引）
│       ├── validate.py         #   引用完整性校验（错误拒绝入库 / 警告知会）
│       ├── operands.py         #   动作步骤的引用扫描
│       ├── elements.py         #   检索单元构建（标识、按字节长度校验）
│       ├── flatten.py          #   通用 JSON 扁平化渲染（编码文本）
│       ├── element_payload.py  #   元素载荷（定义 + 反向关联）与哈希
│       ├── element_contract.py #   元素契约校验
│       └── indexer.py          #   同步编排（逐项目拉取 → 校验 → 单元化 → 编码 → 写库 → 写账本）
├── vector_store/               # ② 向量存储模块
│   ├── collection.py           # 通用 Milvus 集合底座（Schema/索引构造、漂移校验、集合就绪）+ VectorCollection
│   ├── collections.py          # 薄适配：VectorStore（文档库集合单例）与 OntologyStore（本体按项目集合）
│   ├── schemas.py              # 两套集合 Schema、输出字段、长度常量、集合命名单一事实源
│   ├── ledger.py               # Milvus 占位向量账本基类（惰性客户端、建集合、字段/维度校验）
│   ├── document_ledger.py      # 文档库账本（text_rag 库 ledger 集合：文档行 + 知识库行）
│   ├── ontology_ledger.py      # 本体账本（aquilair_data_rag 库 ledger 集合：每项目一行）+ 元素精确查询
│   ├── embedding_client.py     # 向量模型客户端（多模态向量接口 dense+sparse；单条查询 LRU 缓存）
│   └── filters.py              # metadata_condition → Milvus 表达式翻译（含否定路径）与 json_list
├── retrieval/                  # ③ 查询检索模块
│   ├── service.py              # 统一检索服务：查询编码 → 混合检索 → 过滤 → 融合排序 + 共享编排常量
│   ├── hybrid_search.py        # 共享混合检索执行与融合分归一化
│   ├── knowledge.py            # 文档库父块去重、检索编排与共享查询服务（search_knowledge）
│   ├── ontology.py             # 本体检索编排与共享查询服务（search_ontology）
│   ├── validation.py           # 本体检索参数校验（元素类型、项目 ID）
│   └── trace.py                # 检索过程 trace（各阶段耗时、候选与淘汰名单）
├── api/
│   ├── admin.py                # 管理接口（§8.2 知识库/文档运维 + 触发式同步）、应用装配与启动入口
│   ├── envelope.py             # 统一信封与管理 Bearer 鉴权判定
│   ├── ontology.py             # 本体管理端点（触发同步 / 模型状态 / 元素列举与详情）
│   ├── system.py               # 系统总览端点（Milvus 库/集合摘要 + 文档知识库统计）
│   ├── health.py               # 存活检查、就绪检查与 Prometheus 指标端点
│   ├── middleware.py           # 请求标识、访问与审计日志、HTTP 指标
│   ├── uploads.py              # 上传流式落盘与大小上限
│   ├── rate_limit.py           # 进程内滑动窗口限流器
│   ├── v1.py                   # v1 查询接口路由（知识库目录、统一检索、按条目取详情）
│   ├── v1_auth.py              # v1 鉴权：按调用方 API Key 校验与限流
│   ├── v1_models.py            # v1 请求与响应契约模型（OpenAPI 事实源）
│   ├── v1_catalog.py           # 知识库目录与规范 ID 编解码
│   ├── v1_retrieval.py         # 统一检索与条目详情读取
│   └── v1_deps.py              # v1 共享依赖（配置、账本、向量存储）
├── nlp_bert_document-segmentation_chinese-base/  # 达摩院文档分割模型（本地 CPU 推理，约 400MB）
└── rag_evaluate/               # RAGAS 离线评估闭环（§9）
    ├── eval_records.py         #   评估请求契约：记录模型 + 指标白名单 + 字段覆盖校验
    ├── langchain_bridge.py     #   项目 LLM/Embedding 客户端 → Langchain 适配（不引入 openai SDK）
    ├── ragas_evaluator.py      #   自动补全上下文 + ragas 执行 + 报告组装
    └── eval_jobs.py            #   后台作业生命周期 + 报告 JSON 存取（重启后回读）
```
## 已知问题与处理记录

- **PostgreSQL 已整体移除**（2026-12-15）：文档库账本（`document` / `knowledge_base` 表）与本体账本（`ontology_model` / `ontology_element` 表）均迁到 Milvus 账本集合（`text_rag.ledger` / `aquilair_data_rag.ledger`）；`chunk_map` 表取消（分块信息在 `chunks` 字段里）；`storage/postgres_*` 模块、`psycopg2-binary` 依赖、`[postgres]` 配置段、`RAG_PG_PASSWORD` 一并删除。150 上 `rag_meta` 库三张空表未删（共享实例，由负责人决定）。账本集合用 `MilvusClient` 接口、默认强一致；受 Milvus 约束集合带 2 维占位向量 `placeholder_vector`（`[0.0, 0.0]`，不参与检索）。
- **无重排层**（2026-12-15）：不再有重排模型/服务，`[rerank]` 配置与 `score_source=rerank` 已删除；分数只有 `fusion_normalized` 一套（见 9)）。`[ontology] rerank_enabled` 同删。
- **代码规模口径澄清**（2026-08-26）：「单文件不超过 300 行」按**纯代码行**统计（非空、非注释、不计 docstring；中文说明与分段注释不受限）。当前贴近上限的文件：`tests/test_ontology_indexer.py` 298、`tests/test_admin_api.py` 298、`ingestion/ontology/validate.py` 296、`api/v1_retrieval.py` 296、`tests/document_ledger_fakes.py` 292、`tests/test_ontology_api.py` 291；改动前先拆分。口径由 `tests/test_code_standards.py` 固化并检查文件头说明。
- **DRM 毒化文本层 PDF**（2026-08-26）：本批国标 PDF 经书生阅读器 DRM 处理，`get_text()` 提取的是被 ToUnicode 投毒的乱码（变体一：拉丁字母→康熙部首字如"犌犅/犜"；变体二：全文散布格拉哥里文/卡纳达文等生僻码点；变体三：仅吞标点的干净来源文件不判毒走快速路径）。渲染像素层完好。`OCRPDFLoader` 已内置双规则毒化检测（部首区计数 + 有效字符占比）+ 整页渲染 OCR 兜底路径。
- **豆包视觉 OCR 引擎**（2026-08-26，当日升级为唯一 OCR 引擎）：`config.ini [ocr]`（火山方舟接入点）+ `.env RAG_ARK_API_KEY`。PDF 毒化页整页转写、Word 段落与表格内嵌图、PPT 图片、独立图片**全部走豆包视觉**，RapidOCR 及 onnxruntime 依赖已移除；整页版面还原优于本地 OCR（标准号空格、Markdown 层级、图题识别），单页约 11s。识别失败不回退：抛 `RuntimeError` → 同步链路标记文档 failed → 下一轮自动重试。注意：Seed 系列默认开启深度思考，必须带 `thinking: {"type": "disabled"}`，否则单页延迟恶化到分钟级超时。
- **递归切分器字符级兜底**（2026-08-26）：OCR 文本可能完全无标点无换行，分隔符全部落空时原实现会把整篇当一个块输出（曾撞穿 Milvus `text` VARCHAR(8192) 上限导致入库失败），已在默认分隔符表尾补 `""` 字符级兜底，保证任何输入都能切成 `chunk_size` 内的块。
- **术语类文档语义段偏碎**：术语定义列表体裁下语义模型会逐行切段（数千段），相邻合并步骤负责把父块尺寸拉回 `parent_chunk_size`，块长合规但语义边界价值有限——属预期行为。
- **跨进程并发同步可能重复入库同一 pending 文档**（2026-08-31，随「pending 纳入重试」放宽的已知窗口）：独立轮询进程与 admin 触发式同步（另一进程）同时运行时，正在处理中的 pending 文档（OCR 分钟级窗口）会被另一进程再入库一遍——代价是重复 OCR/编码（豆包 VLM 费用 + CPU）与 Milvus 短暂的同主键重复行（检索侧按 `parent_id` 去重掩盖，下次该文档重建时被 §5.4 入库前清理）。账本一致性不受影响：chunk_id 确定性生成 + 账本行同主键 upsert + 失败标记。处置：生产环境只跑一个同步入口（单进程内已有 `_SYNC_LOCK` 与单循环，此问题不存在）；确需双进程时，可在 `sync_once` 开头加跨进程互斥（Milvus 没有原子锁原语，需外部锁或改单入口）。
- **Milvus 3.0.7 约束备忘**（2026-12-15 实测）：集合必须至少有一个向量字段（纯标量集合被拒）→ 账本集合带 2 维占位向量；稠密向量维度须 2~32768（1 维被拒）；VARCHAR `max_length` 按 UTF-8 字节计且不接受 `None`（空值写空串）；没有事务、外键、主键外唯一约束（靠顺序写、失败标记、幂等 upsert 保证一致）。

## 关键服务端点（存储组件部署见 `../References/RAG存储组件部署记录.md`）

| 服务 | 端点 | 说明 |
| --- | --- | --- |
| 豆包向量模型（火山方舟） | HTTP 调用：`vector_store/embedding_client.py` 用 requests 直连，`config.ini [embedding] base_url` + 模型 `[embedding] model` | 多模态向量接口 `/embeddings/multimodal`（OpenAI 兼容 `/embeddings` 对该模型返回 400）；一次请求只产一个向量、稀疏恒开；密钥 `.env RAG_EMBEDDING_API_KEY`（缺省回退 `RAG_ARK_API_KEY`） |
| 本体平台工作区模型接口 | `config.ini [ontology] platform_base_url` + `/v1/api/ontology/metadata/projects/{project_id}/agent/workspace-model` | Bearer 登录态 JWT（约 12 小时过期，过期后同步在拉取一步 401）；接口文档在平台 `/metadata/doc.html` |
| Milvus WebUI（内置） | `http://192.168.1.150:9091/webui` | Milvus 3.0.7 内置运维面板（Home / Collections / Query / Tasks / Slow requests / Configurations / Tools）；2026-12-15 起 150 上 `9091` 绑定 `0.0.0.0`（原 `127.0.0.1`），内网直接访问（WebUI 无鉴权，150 ufw 未启用，同网段可访问；要限制来源另配防火墙）。偏系统可观测性与维护（慢请求阈值 `proxy.slowQuerySpanInSeconds`，显示最近 15 分钟） |
| Attu（Milvus 可视化） | `http://192.168.1.150:3001` | 独立部署（v3.0.0，登录方式与资源配置见部署记录）；面向数据库管理与操作任务（集合/数据浏览、增删改查）；与 WebUI 分工互补 |
| 存活检查 | `GET /healthz` | 公开端点；进程存活即返回 `{"code":0,"message":"ok","data":{"status":"ok"}}` |
| 依赖就绪检查 | `GET /readyz` | 公开端点；检查 Milvus/MinIO 端口可达性与 Embedding 密钥配置，任一不满足返回 503（只做 TCP 连通性判断，不验证存储鉴权，也不调用计费接口） |
| Prometheus 指标 | `GET /metrics` | 管理鉴权；输出 `rag_http_requests_total`、`rag_http_request_duration_seconds`、`rag_background_jobs_total` 等进程内指标 |

## 配置速查表（改哪个文件、哪个字段）

**总规则**：运行参数只改 `rag-servers/config.ini`；密钥只改 `.env`（模板见 `.env.example`）。`base/config.py`（`Config` + 再导出 `OntologyConfig`；`[ontology]` 实现位于 `base/ontology_config.py`）只在**新增字段**时改动（读取 config.ini 并暴露为 `Config.XXX` 属性）。代码内仅保留两类常量：字段白名单（如 `FILTERABLE_FIELDS`）与 Milvus 事实性约束（如 `vector_store/schemas.py` 的合法枚举与参数区间），其余调参项已全部配置化。

**配置 fail-fast**：`Config` 初始化即校验枚举与数值（拼错 `fusion_strategy = weigthed` 会直接抛 `ValueError`，不再静默回退导致调参结论错误）；`metric_type`（IP/COSINE/L2）与本体侧 `metric_type` 均由 `Config`/`OntologyConfig` 校验；稠密索引已固定 `AUTOINDEX`，无索引家族调参项。

### 1) 检索链路（`retrieval/service.py` + `retrieval/knowledge.py` + `retrieval/ontology.py`）

| 参数 | 改哪里（文件 → 字段/常量） | 说明 |
| --- | --- | --- |
| 默认 top_k | `config.ini` → `[retrieval] retrieval_k` | 调用方未传条数时的返回数量 |
| 召回放大倍数 | `config.ini` → `[retrieval] recall_ratio` | 召回量 = top_k × 该值；服务端按 `parent_id` 分组时其语义为「分组组数」 |
| **粗排融合策略** | `config.ini` → `[retrieval] fusion_strategy`（`rrf` 默认 / `weighted` 可配） | rrf→`RRFRanker(k)`（官方推荐：无特别侧重时用 RRF，两路分数尺度不可比时更稳）；weighted→`WeightedRanker(w1,w2)`（分数尺度差异大，权重需经验调） |
| 融合权重（weighted 专用） | `config.ini` → `[retrieval] dense_weight / sparse_weight` | 仅 `fusion_strategy=weighted` 生效 |
| RRF 平滑常数（rrf 专用） | `config.ini` → `[retrieval] rrf_k` | 越大越偏多路共同命中，经典值 60 |
| 统一检索服务 | `retrieval/service.py` → `RetrievalService` | 文档库与本体共用：查询编码 → 混合检索（稠密+稀疏）→ 过滤 → 融合排序；检索目标 `RetrievalTarget` 声明客户端/集合名/输出字段/度量/分组字段 |
| 服务端父块分组 | 无本地配置：`retrieval/knowledge.py` 常量 `GROUP_BY_PARENT_FIELD="parent_id"`；`retrieval/service.py` 的 `RetrievalTarget.group_by_field` 透传 | Milvus `hybrid_search` 的 kwargs `group_by_field`：同父块只返回分值最佳 1 条；过滤 `expr` 必须放每路 `AnnSearchRequest` 上并两路都带 |
| 召回量上限/分数阈值 | 无本地字段——由调用方传入（HTTP 检索参数 / 直接调用），经共享查询服务生效 | 参数不入 config.ini；阈值**逐条过滤**（不在首个低分处截断） |
| 检索过程 trace 文件 | `config.ini` → `[retrieval] trace_file` | 每次检索追加一行 JSONL（默认 `logs/retrieval_trace.jsonl`；留空则只写应用日志）。同时应用日志固定写 `retrieval_trace {json}`；统一检索响应体的 `trace_ids` 列出各库本次的 trace 标识 |
| 元数据过滤白名单 | `vector_store/filters.py` → 常量 `FILTERABLE_FIELDS`（`rag_system` 兼容再导出） | 允许出现在 metadata_condition 的标量字段；比较符全集见同文件 `COMPARISON_OPERATORS` |

### 1b) 内部管理接口（`api/admin.py`）

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| 监听地址 / 端口 | `config.ini` → `[app] host / admin_port` | 独立管理服务：`python -m api.admin` 或 `uvicorn api.admin:admin_app`（默认 8001，与检索服务分开暴露） |
| 管理鉴权密钥 | `.env` → `RAG_ADMIN_API_KEY` | Bearer 校验（`/api/*` 统一 router 级依赖）；为空时 fail-closed 全拒；该密钥同时兼容放行 `/v1/*` 查询接口 |
| 单文档上传上限 | `config.ini` → `[app] max_upload_mb` | 默认 50 MB；流式落盘时计数，超限返回 413 且不写 MinIO、不登记账本 |
| 查询接口限流 | `config.ini` → `[app] search_rate_limit_per_minute` | 每个 API Key 每分钟请求上限的缺省值（单进程滑动窗口，按 Key 名称分桶；0=关闭）；单 Key 可在 `RAG_API_KEYS` 中用 `rate_limit_per_minute` 覆盖。多副本需网关层做全局限流 |
| 请求标识与审计 | `api/middleware.py` | 接受/生成 `X-Request-ID` 并回写响应头；访问日志与写操作审计日志都带 request_id；日志格式见 `base/create_logger.py` |
| 强制重建哨兵 | `api/admin.py` → 常量 `REINDEX_ETAG` | `POST /api/kb/{kb_id}/reindex` 写入文档账本行 `etag` 的哨兵值，同步链路按「指纹不符 → §5.4 清库重建」完成整库重切分/重编码 |
| 触发式同步并发 | `api/admin.py` → 常量 `_SYNC_LOCK` | 本进程同一时刻至多一轮触发式 `sync_once`；与独立轮询进程并发由「同主键覆盖 + 写后清旧」兜底 |
| 本体端点 | 见下文 1d；共用模块 `api/envelope.py` | 信封与 Bearer 鉴权判定抽到 `api/envelope.py`，`api/admin.py` 与 `api/ontology.py`、`api/system.py`、`api/health.py` 共用；密钥仍是 `RAG_ADMIN_API_KEY` |
| 系统总览 | `api/system.py` → `GET /api/system/overview` | 只读汇总：Milvus 两个配置 database（`[milvus] database_name` 与 `[ontology] database_name`）的集合摘要（字段 / 索引 / 行数）与文档账本知识库统计（`vector_store/document_ledger.py` → `list_knowledge_bases` + `get_documents_by_kb`，文档总数与 pending/ingested/failed/deleted 计数）；Milvus 故障返回 500 信封 |

> 端点契约见设计文档 §8.2/§8.3：统一信封 `{"code", "message", "data"}`（成功 code=0，失败 code=HTTP 状态码）；上传与重建为异步触发（OCR 分钟级，端点立即返回），进度轮询 `GET /api/kb/{kb_id}/documents/{doc_id}`；`POST /api/eval` 后台执行 RAGAS 评估（返回 report_id，轮询 `GET /api/eval/{report_id}` 取状态/报告，同进程同时至多一轮，重复触发 409）。删除顺序：MinIO 源对象 → Milvus 向量 → 文档账本行标 `deleted`（保留审计），各步幂等可重试。

### 1c) RAGAS 评估（`rag_evaluate/`，设计文档 §9）

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| 报告输出目录 | `config.ini` → `[eval] report_dir` | 报告 JSON 落盘位置（默认 `logs/eval`）；重启后 `GET /api/eval/{id}` 也从这里回读 |
| 评估集上限 | `config.ini` → `[eval] max_records` | LLM 裁判按「记录 × 指标」次数调用，防御性上限（默认 200，超限 422） |
| ragas RunConfig | `config.ini` → `[eval] max_workers / max_retries / max_wait / timeout` | 并发协程（过高触发方舟限流）、指标任务失败重试次数、重试退避上限（秒）、整体任务超时（秒） |
| LLM 裁判 / 语义向量 | `config.ini` → `[eval] llm_base_url / llm_model / api_key`；语义向量复用 `vector_store/embedding_client`（`[embedding]` 豆包向量模型） | 裁判与 `[llm]` 通用 LLM 客户端配置分开，缺项回退 `[llm]`（当前方舟 GLM-5.2 `ep-20260831174701-9mmz8`）；base_url/api_key 留空回退复用 `[llm]` 已解析值（含 `RAG_LLM_API_KEY`/`RAG_ARK_API_KEY` 回退链）；经 `langchain_bridge.py` 适配 ragas，不引入 langchain-openai / openai SDK 调用路径 |
| 指标选择 | 请求体 `metrics`（缺省全四项） | 白名单：`faithfulness` / `answer_relevancy` / `context_precision` / `context_recall`；字段覆盖不全的指标整指标剔除（记入报告 meta.dropped_metrics） |
| 检索回归评估 | 请求体 `autofill_contexts + knowledge_id + top_k` | 为缺 contexts 的记录走生产检索链路自动补全；切分/索引参数变更后重跑即可对比 context 类指标 |

> 用法：`POST /api/eval` 提交 §9.2 格式评估集（`question/answer/contexts/ground_truth`；本服务只检索，回答由调用方随集提供或收集自调用方智能体对话）→ 立即返回 `report_id` → 轮询 `GET /api/eval/{report_id}`（completed 时返回 aggregate + per_record 报告，JSON 同步落盘）。同进程同时至多一轮评估（409）；报告 id 形如 `eval-YYYYmmdd-HHMMSS-xxxxxx`。依赖约束：ragas 锁 0.2 线且经 `[tool.uv] constraint-dependencies` 把 langchain 家族约束在 0.3 线（ragas 0.2.15 源码 import 的模块在 langchain 1.x 已迁往 langchain-classic，实测 import 即碎），换版前先看 pyproject.toml 注释。

### 1d) 本体元数据检索（`ingestion/ontology/`，配置由 `base/config.py` 读取）

数据源是本体管理平台的工作区模型接口（`getWorkspaceModel`），不是导出的 yaml。平台协议共七类元素（实体、属性、关系、规则、动作、算法、函数），**入库范围只允许规则、动作、函数**（`[ontology] indexed_element_types` 配置驱动，合法取值仅 `INDEXABLE_ELEMENT_TYPES`）；同步仍解析并校验完整模型（引用完整性），单元化只构建配置内的类型：编码文本由 `ingestion/ontology/flatten.py` 通用 JSON 扁平化渲染——收集全部字符串叶子（引用码替换为名称、去重保序、按 UTF-8 字节截断；`position` / `*EditorMode` / 顶层 `id` 不收集）；载荷存完整定义与反向关联。实体、属性、关系、算法不入 RAG（精确查询与清单走数据库/平台）。

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| **平台接口根地址** | `config.ini` → `[ontology] platform_base_url` | **必填**，网关前缀（不含 `/v1/...`）；缺失或协议非法时初始化即报错，代码无默认值 |
| **本体项目 ID 列表** | `config.ini` → `[ontology] project_ids`（逗号分隔，支持多个；旧键 `project_id` 兼容单项目） | **必填**；每个项目一个独立元素集合（物理隔离，不同本体不混检）；同步与账本逐项目各自执行 |
| **默认检索项目** | `config.ini` → `[ontology] default_project_id` | 必填（须在 `project_ids` 内；缺省取首项）；`search_ontology` 不传 `project_id` 时只查该项目，传 `project_id` 才查其他项目（不再默认跨项目检索） |
| **入库元素类型** | `config.ini` → `[ontology] indexed_element_types` | **必填**（逗号分隔，取值属于可入库三类 `INDEXABLE_ELEMENT_TYPES`：`rule` / `action` / `function`）；当前 `rule,action,function`。同步时仍校验完整模型，单元化只构建这些类型；增删类型后需重新同步（`force: true`） |
| 平台接口令牌 | `.env` → `RAG_METADATA_API_TOKEN` | 登录态 JWT（不含 `Bearer` 前缀），过期后需更换；缺失不在启动时报错，同步在拉取一步以鉴权失败结束 |
| 本体 Milvus database | `config.ini` → `[ontology] database_name` | **必填**；本体知识库独立 database，当前 `aquilair_data_rag`（文档库 database 是 `[milvus] database_name = text_rag`） |
| 本体元素集合前缀 | `config.ini` → `[ontology] collection_prefix` | 默认 `elements`；每项目独立集合名 = `{prefix}_{项目ID规范化}`（项目 ID 的 `-` → `_`），如 `elements_01a19ac6_4c5f_7000_8c2d_4cfe7158ca8f`；现存集合的字段 / 索引与定义或配置不一致时拒绝服务（提示删除集合重建） |
| 本体账本集合名 | `config.ini` → `[ontology] ledger_collection_name` | 默认 `ledger`（共享，位于 `aquilair_data_rag` 库）；每项目一行（修订号、状态、快照哈希 `content_hash`、失败原因），不存快照原文；带 2 维占位向量，读操作强一致；集合生命周期与字段校验由 `vector_store/ledger.py` 基类提供 |
| 稠密索引 / 度量 | `config.ini` → `[ontology] metric_type`（`IP` / `COSINE` / `L2`） | 稠密索引固定 `AUTOINDEX`（该度量）、稀疏固定 `SPARSE_INVERTED_INDEX + IP`、标量 `model_id`/`element_type` INVERTED；无索引家族调参项，不一致时拒绝服务 |
| 融合策略与权重 | 沿用 `[retrieval] fusion_strategy / dense_weight / sparse_weight / rrf_k` | 由统一检索服务 `retrieval/service.py` 读取；本体集合与文档库共用同一组融合参数（默认 `rrf`） |
| 检索默认条数 / 召回放大倍数 | `config.ini` → `[ontology] retrieval_k / recall_ratio` | 默认 5 / 3；召回量 = 条数 × 倍数；按融合分排序归一化后截断（无重排层，`score_source` 恒为 `fusion_normalized`，口径同 9)） |
| 编码批大小 | `config.ini` → `[ontology] encode_batch_size` | 同步时每批送编码的元素条数，默认 64；豆包向量接口一次请求只处理一条文本（同时返回该条的稠密+稀疏向量），批内逐条并发（`[embedding] max_workers`） |
| 平台接口超时 | `config.ini` → `[ontology] timeout_seconds` | 默认 30 |
| 字符串长度上限 | `vector_store/schemas.py` → `*_MAX_LENGTH` 常量 | **按 UTF-8 字节计**（Milvus VARCHAR 口径，中文每字 3 字节）；标识与名称超限直接报错，检索文本超限按 UTF-8 字节截断 |
| 管理端点列举上限 | `api/ontology.py` → 常量 `MAX_LIST_LIMIT` / `DEFAULT_LIST_LIMIT` | 管理面默认 50、最大 200 |

> **同步**：`POST /api/ontology/sync`（可选请求体 `{"force": true}` 跳过变更检测）后台执行并立即返回，执行中重复触发 409，进度轮询 `GET /api/ontology/model`。逐项目执行：拉取 → 快照哈希变更检测（画布坐标 `position` 不参与哈希；与账本行 `content_hash` 相同且修订号一致则跳过）→ 引用完整性校验（任一错误即拒绝入库）→ 单元化（只构建 `indexed_element_types` 指定的类型）→ 契约校验 → 分批编码 → 写该项目的独立元素集合（`elements_<项目ID规范化>`；先插入新行覆盖同主键，再删除不在新主键集合内的旧行，只写入库类型；集合不存在时自动创建）→ 写账本集合 `ledger`（该项目一行，`element_count` 记实际入库数；无事务）。单项目失败只在该项目账本标记失败并继续其它项目；单项目部署失败仍原样抛出。**管理查询（运维面）**：`GET /api/ontology/model`（不带 `project_id` 返回 `{projects: [...], count}` 全部项目账本行；带 `project_id` 返回单项目行）；`GET /api/ontology/elements`（类型 / 关键字 / 停用开关 / 条数 / `project_id`；`element_type` 只接受已入库类型；不传 `project_id` 时遍历全部配置项目的集合）与 `GET /api/ontology/elements/{ref_code}`（全量，含结构化载荷；`project_id` 可选，跨项目引用码重复时报 400 要求指定），走元素集合标量查询、不依赖账本。**项目下线清理**：`DELETE /api/ontology/projects/{project_id}`——仅允许清理已从 `project_ids` 移除的项目（仍在配置内 409）；删除该项目的元素集合 + 账本行，幂等。
>
> **检索单元**：标识形如 `<项目ID>:<元素类型>:<引用码>`；只入 `indexed_element_types` 指定的类型（当前 `rule`/`action`/`function`，每元素一个单元、`parent_id` 为自身，检索不再按父去重）；停用元素照常入库，默认检索过滤，`include_disabled` 可见。每个项目一个独立元素集合 `elements_<项目ID规范化>`（13 个字段，无 `content`：`id` / 双向量 / `element_type` / `ref_code` / `name` / `enabled` / `model_id` / `parent_id` / `search_text` / `payload` / `content_hash` / `timestamp`），存编码文本与结构化载荷（检索记录带 `model_id`）；元素集合建表与字段/索引漂移校验由共享底座 `vector_store/collection.py` 提供。账本集合 `ledger` 存每项目的模型行（修订号、状态、哈希、失败原因）；账本集合生命周期由 `vector_store/ledger.py` 基类提供。本体语义检索经统一查询接口 `POST /v1/retrieval/search`（知识库 `ontology:<项目ID>`，内部调用共享查询服务 `retrieval/ontology.py` 的 `search_ontology`）：**缺省只查 `default_project_id`**，可按 `filters.element_types`（只接受已入库类型）与 `knowledge_ids` 中的项目 ID 选择项目；元素列举/详情只在管理端点 `/api/ontology/elements` 提供。

### 1e) v1 查询接口（`api/v1*.py`，供 MCP 封装方对接）

对外检索只走 `/v1`，请求与响应字段以 `/openapi.json`（`GET /docs` 可交互调试）为准，统一信封 `{"code", "message", "data"}`（成功 `code=0`，失败 `code` 取 HTTP 状态码）。

| 端点 | 作用 |
| --- | --- |
| `GET /v1/knowledge-bases` | 列出当前 Key 可访问的知识库目录：规范 ID、类型、状态与统计（文档库的文档数与各状态计数，本体库的元素数与修订号） |
| `GET /v1/knowledge-bases/{knowledge_id}` | 单个知识库的目录条目；不存在或无权访问均返回 404 |
| `POST /v1/retrieval/search` | 统一检索：`query`、`knowledge_ids`、`top_k`（1~20，默认 5）、`score_threshold`、`filters`（`element_types` / `include_disabled` / `doc_id`）、`include_content`、`include_payload`、`snippet_max_chars` |
| `POST /v1/retrieval/fetch` | 按 `knowledge_id` + `item_id` 取完整内容：本体元素返回完整结构化 `payload`，文档分块返回父块全文 |

- **知识库规范 ID**：文档库 `documents:<知识库ID>`，本体库 `ontology:<项目ID>`。`knowledge_ids` 缺省时，限定了访问范围的 Key 取其允许的全部知识库，未限定范围的 Key 只检索默认本体项目（文档库需显式指定）。
- **检索结果**：每条带 `knowledge_id`、`item_id`（可传给 fetch）、`score`、`title`、`snippet`、`citation`（来源与定位）与 `metadata`。本体元素默认带完整 `payload`；文档默认只给 `snippet`，`include_content=true` 才带父块正文。响应体的 `trace_ids` 是各库本次检索的过程 trace 标识，`request_id` 与响应头 `X-Request-ID` 同值。
- **部分失败**：多个知识库中个别库检索失败不阻断其它库，失败的库列在 `errors` 中；全部失败返回 502。
- **鉴权与限流**：`Authorization: Bearer <Key>`。Key 在 `.env RAG_API_KEYS` 中按调用方配置（服务端只存 SHA-256 哈希），每把 Key 可限定 `knowledge_ids` 与每分钟请求上限；未配置任何 Key 时只接受管理密钥。Key 缺失或无效返回 401，Key 无权访问所请求的知识库返回 403，超过限流返回 429（带 `Retry-After`）。

### 2) 向量库与索引（`vector_store/collections.py` + `vector_store/schemas.py`；底座 `vector_store/collection.py`）

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| Milvus 连接 | `config.ini` → `[milvus] host / port / database_name / collection_name` | 地址、端口；文档库 database `text_rag`、集合 `chunks`（本体知识库用 `[ontology] database_name = aquilair_data_rag`） |
| 文档库账本集合名 | `config.ini` → `[milvus] document_ledger_collection_name` | 默认 `ledger`（位于 `text_rag` 库）；文档行（`kind=document`，每文档一行：状态 / ETag 指纹 / 分块数 / 错误信息）与知识库行（`kind=knowledge`）同集合；带 2 维占位向量，读操作强一致 |
| **度量方法 metric_type** | `config.ini` → `[retrieval] metric_type`（`IP` 内积 / `COSINE` 余弦 / `L2` 欧氏距离） | 向量客户端已 L2 归一化，建议 IP（与余弦等价）；稠密索引固定 `AUTOINDEX` 即用此度量；改动后需删索引/重建才生效 |
| 索引固定口径 | 底座常量 `vector_store/collection.py` → `DENSE_INDEX_TYPE="AUTOINDEX"` / `SPARSE_INDEX_TYPE="SPARSE_INVERTED_INDEX"` / `SCALAR_INDEX_TYPE="INVERTED"`；文档库标量字段 `vector_store/collections.py` → `SCALAR_INDEX_FIELDS=("knowledge_id","doc_id")` | 无索引调参项：稠密 `AUTOINDEX`（服务端自选，实测与 `group_by_field` 兼容）、稀疏 `SPARSE_INVERTED_INDEX + IP`、`knowledge_id`/`doc_id` 标量 `INVERTED`。改索引需删集合或索引后重建（代码不自动重建） |
| 分块 Schema 字段 | `vector_store/schemas.py` → `build_chunk_fields()` | 返回 `(字段名, 类型, kwargs)` 描述，组装为 `CollectionSpec` 后由共享底座 `vector_store/collection.py` 用 `client.create_schema()` 构造；加字段需同步改 document_processor 输出并全量重建 |

### 3) 向量模型客户端（`vector_store/embedding_client.py`，火山方舟豆包）

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| 模型 / 服务地址 | `config.ini` → `[embedding] model / base_url` | 默认 `doubao-embedding-vision-251215` 与 `https://ark.cn-beijing.volces.com/api/v3`；构造校验非空 |
| 稠密维度 | `config.ini` → `[embedding] dimensions` | 须等于 `vector_store/schemas.py` 的 `DENSE_DIM`（1024），否则初始化报错；稀疏向量恒随多模态请求返回 |
| 单次请求超时 | `config.ini` → `[embedding] timeout_seconds` | 单次 HTTP 请求超时（requests，默认 60 秒） |
| 批内并发 | `config.ini` → `[embedding] max_workers` | 豆包多模态接口一次请求只处理一条文本（同时返回该条的稠密与稀疏向量），批量按条并发（默认 8） |
| 查询编码缓存 | `config.ini` → `[embedding] query_cache_size` | 单条查询文本编码的 LRU 缓存条数（默认 256；0=禁用）；命中时不调 SDK；批量写入不查不写缓存；返回值为新 list/dict 与缓存隔离 |
| API Key | `.env` → `RAG_EMBEDDING_API_KEY`（`[embedding] api_key` 可覆盖） | 缺省回退 `RAG_ARK_API_KEY`；两者皆空时编码一步抛错 |

> `[rerank]` 配置段与重排客户端已随 2026-12-15 去掉重排层一并删除。

### 4) 入库切分（`ingestion/document_processor.py`）

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| 父/子块大小与重叠 | `config.ini` → `[retrieval] parent_chunk_size / child_chunk_size / parent_overlap / child_overlap` | 改后需重建知识库才生效到存量 |
| 父块切分策略 | `config.ini` → `[retrieval] parent_split_strategy`（semantic / recursive） | semantic 失败自动回退 recursive |
| Markdown 结构切分扩展名 | `ingestion/document_processor.py` → 常量 `STRUCTURAL_EXTENSIONS` | 目前 .md/.markdown |
| 递归切分分隔符 | `ingestion/edu_text_spliter/edu_chinese_recursive_text_splitter.py` 内部分隔符表 | 尾部保留 `""` 字符级兜底勿删 |
| 父子块承载结构 | `ingestion/document_processor.py`（普通 dict：`parent_id`/`parent_content`） | 2026-12-15 起移除 LlamaIndex 中转层，父子切分逻辑与字段不变 |

### 5) 通用 LLM 客户端（`base/llm_client.py`，评估裁判缺省回退）

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| 服务地址 / 模型 / 温度 / 超时 | `config.ini` → `[llm] base_url / model / temperature / timeout_seconds` | OpenAI 兼容 Chat Completions |
| API Key | `.env` → `RAG_LLM_API_KEY` | 缺省回退 `RAG_ARK_API_KEY`；评估裁判 `[eval]` 缺项也回退 `[llm]` 已解析 Key |

### 6) 同步与 OCR

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| 同步开关 / 轮询间隔 | `config.ini` → `[sync] enabled / poll_interval` | sync_service 消费 |
| OCR 接入点 / 超时 | `config.ini` → `[ocr] ark_endpoint / ark_base_url / timeout_seconds` | Key 在 `.env → RAG_ARK_API_KEY` |

### 7) 凭据与应用（`.env` 一览）

| 变量 | 消费方 |
| --- | --- |
| `RAG_MINIO_ACCESS_KEY` / `RAG_MINIO_SECRET_KEY` | ingestion/minio_client |
| `RAG_ARK_API_KEY` | ingestion/edu_document_loaders/edu_vlm_ocr（豆包视觉 OCR）；vector_store/embedding_client 与 base/llm_client 的密钥缺省回退 |
| `RAG_EMBEDDING_API_KEY` | vector_store/embedding_client（豆包向量模型；缺省回退 `RAG_ARK_API_KEY`） |
| `RAG_LLM_API_KEY` | base/llm_client（缺省回退 `RAG_ARK_API_KEY`） |
| `RAG_ADMIN_API_KEY` | api/admin（管理接口 Bearer 校验；为空时 fail-closed 全拒 `/api/*`）；同时兼容放行 `/v1/*` 查询接口 |
| `RAG_API_KEYS` | api/v1_auth（按调用方 API Key，JSON 数组，只存 SHA-256 哈希；每把 Key 可限定 `knowledge_ids` 与每分钟请求上限；格式见 `.env.example`） |
| `RAG_METADATA_API_TOKEN` | ingestion/ontology/metadata_client（本体平台工作区模型接口的 Bearer 令牌，登录态 JWT 约 12 小时过期；缺失或过期时同步在拉取一步以鉴权失败结束） |

> `[postgres]` 段与 `RAG_PG_PASSWORD`、`[rerank]` 段、`[embedding] tei_dense_url / hybrid_url` 已随 2026-12-15 改造删除；参考项目口径残留的 `candidate_m` 已于 2026-08-27 从 `config.ini` 与 `base/config.py` 一并清除（最终条数由调用方传入的 top_k 决定）。

### 8) 溯源字段（统一检索结果文档条目的 `metadata` 与 `citation`）

| 字段 | 含义 | 反查路径 |
| --- | --- | --- |
| `item_id`（即 `metadata.chunk_id`） | 触发该父块入选的**子块主键** | Milvus `text_rag` 库 `chunks` 集合的 `chunk_id` 行 → 同行的 `doc_id` / `parent_id`；可传给 `POST /v1/retrieval/fetch` |
| `metadata.parent_id`（即 `citation.locator`） | 返回内容所属父块 | `text_rag.chunks` 按 `parent_id` 可拉出同父块全部子块 |
| `doc_id` / `object_key` / `title` | 来源文档标识、MinIO 对象键、文档标题 | 文档账本集合 `text_rag.ledger`（`id`=doc_id）→ MinIO `{knowledge_id}/{doc_id}/{文件名}` |
| `content_hash` | 命中子块文本哈希 | 校验返回文本与集合记录是否同一版本（重建后有用） |
| `knowledge_id` / `source` | 知识库隔离标识 | — |
| `score_source` | 分数体系标记，见下节 | — |

> 过程溯源已提供阶段级 trace（见 10），包括编码/混合检索/去重/最终过滤各阶段耗时、候选主键与分数、阈值与 top_k 淘汰名单。Milvus `hybrid_search` 只返回融合结果，**稠密/稀疏两路各自召回明细仍不可得**（需要拆成两次单路查询才能补齐，代价是双倍召回延迟）；评估与完整方案见 `../References/检索链路可溯源性评估.md`。

### 9) 分数体系（检索结果的 `score`）

| 路径 | score 含义 | `score_source` |
| --- | --- | --- |
| 融合分归一化（唯一路径，无重排层） | 混合检索融合分**按本批最高分归一化**到 0~1 的相对分，仅本次请求内可比 | `fusion_normalized` |

> 融合分原始尺度不满足调用方的 0~1 契约（weighted 权重和可 >1，RRF 约 1/(k+rank)），因此归一化前先按融合分排序，再归一化并逐条阈值过滤。默认 `fusion_strategy=rrf`。本体检索（`search_ontology`）沿用同一口径与同一组常量。
>
> 调用方须知：同一句查询的分数与位次会随 `top_k` 变化——召回量 = `top_k` × `recall_ratio`，一条结果是否落在两路各自的召回窗口内取决于窗口大小，融合分随之变化。所以 `score` 只用于同一次响应内排序，不要跨请求比较，也不要当作固定阈值使用。多知识库检索时各库分数各自归一化、跨库不可比，同分按请求中 `knowledge_ids` 的先后排序。

### 10) 检索过程 trace（`retrieval/trace.py`）

每次共享检索入口（`search_knowledge` / `search_ontology`）生成 16 位 `trace_id`，并输出一行
`retrieval_trace {json}` 应用日志，同时按 `[retrieval] trace_file` 追加 JSONL（默认
`logs/retrieval_trace.jsonl`）。统一检索接口的响应体以 `trace_ids` 列出各库本次检索的 trace 标识，
调用方可据此反查服务端 trace。

| 字段 | 含义 |
| --- | --- |
| `trace_id` / `request_id` / `kind` | 检索 trace 标识、HTTP 请求标识（非 HTTP 调用为 `-`）、knowledge / ontology |
| `query` / `filters` | 查询文本（截断 200 字符）与入口参数（knowledge_id / project_id / top_k / threshold 等） |
| `stages.encode` | 查询编码耗时、稠密向量维度、稀疏非零项数；编码失败时含 `error` |
| `stages.search` | 混合检索耗时、集合名、召回上限、命中数，以及融合命中的 `{id, raw_score}` |
| `stages.dedupe` | 文档库：原始子块命中数、去重父块数、父块主键列表、子块主键列表 |
| `stages.final` | 归一化后保留的 `kept`、低于阈值的 `dropped_threshold`、超出 top_k 的 `dropped_top_k`（含主键与分数） |
| `error` / `total_ms` | 检索失败时的异常摘要 / 全链路耗时 |

trace 只记录阶段统计、主键与分数，不记录正文与向量；查询文本限制 200 字符。写文件失败只记告警、
不打断检索。JSONL 按行追加，生产部署需按大小轮转（logrotate 或外部采集）。

> 已知限制：trace 中的 `search.hits` 是 Milvus 融合后的命中，不包含稠密/稀疏两路各自召回的明细；
> 由于当前无重排层，也不存在重排位次变化。补齐两路明细需要把混合检索拆成单路查询，当前按延迟
> 代价未做。

## 当前状态

> 历史迭代明细见 [CHANGELOG.md](CHANGELOG.md)（其中的 MCP 门面、PostgreSQL 账本、Dify /retrieval 等描述为当时快照，均已撤除；当前事实以本 README 顶部章节与 AGENTS.md 为准）。

- 核心能力：本体规则/动作/函数语义检索（默认单项目隔离）+ 文档库父子块混合检索；对外检索只经 `/v1` 查询接口。
- 入口：`api/admin.py`（应用装配：`/v1` 查询接口与 `/api` 管理接口）、`ingestion/sync_service.py`（文档轮询同步）。
- 测试：`uv run pytest -q` 当前 506 项通过、2 项真实存储集成测试默认跳过；`uv run pytest -q --cov` 覆盖率门槛 75%（当前约 79.5%）。
- 工程质量：ruff 静态检查（CI）、pytest 覆盖率门禁（CI）、pip-audit 巡检、pre-commit、Dockerfile/compose。
- 身份鉴权：`RAG_ADMIN_API_KEY`（管理接口；兼容放行查询接口）、`RAG_API_KEYS`（按调用方的查询 Key，可限定知识库范围与限流）。
- 可观测性：`GET /healthz`（存活）、`GET /readyz`（Milvus/MinIO 端口可达 + Embedding 密钥）、
  `GET /metrics`（Prometheus，管理鉴权）、`X-Request-ID` 贯穿访问/审计日志；检索过程 trace 输出到应用日志与
  `logs/retrieval_trace.jsonl`，统一检索响应体以 `trace_ids` 返回本次检索的 trace 标识。
- 运行约束：进程内锁与后台线程意味着固定单 worker；多副本前需引入共享锁/队列。

## 快速开始（骨架验证）

```bash
# 1. 设置敏感连接参数：复制 .env.example 为 .env 并填入真实值
#    （.env 已被 .gitignore 忽略；同名环境变量可临时覆盖 .env 值）

# 2. 安装依赖（按 uv.lock 精确复现；升级用 uv lock --upgrade）
#    默认 = API + 检索 + 存储 + 文档解析（不含本地语义切分模型与 RAGAS 两个重依赖场景）
uv sync
# 按场景加装可选依赖：
#   uv sync --extra semantic   本地语义切分（torch / modelscope / transformers / datasets）
#   uv sync --extra eval       RAGAS 离线评估
#   uv sync --all-extras       全量（开发/完整部署）

# 3. 验证向量模型连通（真实调用豆包，产生少量 API 调用；需 .env 已配 RAG_EMBEDDING_API_KEY 或 RAG_ARK_API_KEY）
uv run -m vector_store.embedding_client

# 3b. 验证本体配置与渲染效果（不连平台、不写库）
uv run -m base.ontology_config # 打印 [ontology] 段解析结果（令牌只报是否已配置）
uv run -m ingestion.ontology.flatten         # 打印通用 JSON 扁平化渲染示例（编码文本）
uv run -m ingestion.ontology.elements        # 用内置示例模型打印入库三类的编码文本

# 4. 启动服务
uv run -m api.admin                        # FastAPI HTTP 检索与管理端点（8001）
uv run -m ingestion.sync_service --forever      # MinIO→Milvus 同步轮询

# 5. 首次同步本体元数据（需 .env 已配 RAG_METADATA_API_TOKEN 与向量密钥；平台令牌约 12 小时过期）
curl -X POST -H "Authorization: Bearer <RAG_ADMIN_API_KEY>" http://127.0.0.1:8001/api/ontology/sync
curl -H "Authorization: Bearer <RAG_ADMIN_API_KEY>" http://127.0.0.1:8001/api/ontology/model

# 6. 系统总览（管理密钥）与 v1 查询接口（按调用方的 API Key；未配置 API Key 时用管理密钥；返回统一信封）
curl -H "Authorization: Bearer <RAG_ADMIN_API_KEY>" http://127.0.0.1:8001/api/system/overview
curl -H "Authorization: Bearer <API_KEY>" http://127.0.0.1:8001/v1/knowledge-bases
# 不传 knowledge_ids：只检索默认本体项目
curl -X POST -H "Authorization: Bearer <API_KEY>" -H "Content-Type: application/json" \
  -d '{"query":"出库动作做什么"}' http://127.0.0.1:8001/v1/retrieval/search
# 检索文档库需显式指定其规范 ID
curl -X POST -H "Authorization: Bearer <API_KEY>" -H "Content-Type: application/json" \
  -d '{"query":"冷链温度要求","knowledge_ids":["documents:kb-supplychain-001"]}' http://127.0.0.1:8001/v1/retrieval/search
```

## 工程质量与运维

```bash
# 依赖安装（本地开发/完整测试环境）
uv sync --all-extras --dev

# 静态检查与测试（CI 同口径）
uv run ruff check .
uv run pytest -q --cov --cov-report=term-missing --cov-fail-under=75

# 提交前钩子（本地 ruff 快速检查）
uv run pre-commit install

# 依赖漏洞巡检与 SBOM（见下一节）
uv run pip-audit

# 真实 Milvus/MinIO 集成测试（需 Docker daemon）
docker compose -f docker-compose.integration.yml up -d --wait
export RAG_RUN_INTEGRATION=1
export RAG_INTEGRATION_CONFIG="$PWD/tests/integration/integration-config.ini"
# PowerShell: $env:RAG_RUN_INTEGRATION="1"; $env:RAG_INTEGRATION_CONFIG=(Resolve-Path "tests/integration/integration-config.ini").Path
uv run pytest -q -m integration
docker compose -f docker-compose.integration.yml down -v
```

- **CI**：`.github/workflows/ci.yml` 在 push/PR 上执行 ruff、pytest 覆盖率门禁（fail_under 75%）、pip-audit 巡检（外网漏洞库，当前非阻塞）与 Docker 镜像构建。
- **集成测试**：`.github/workflows/integration.yml`（手动触发 + 每周一 02:00 UTC）用 `docker-compose.integration.yml` 拉起 Milvus standalone + MinIO + etcd，执行 `tests/integration/test_live_stores.py`（真实建临时集合/临时桶并清理）。测试默认跳过；服务镜像可用 `MILVUS_IMAGE` 覆盖，以匹配生产版本。
- **容器化**：`rag-servers/Dockerfile` 默认只安装运行所需依赖（本地语义切分与 RAGAS 评估按需用构建参数 `UV_EXTRAS="--extra semantic --extra eval"` 加装）、非 root 运行、绕过缓存的 `uv run --no-sync` 启动、暴露 8001。语义切分模型不随镜像分发：启用 semantic 且需要语义切分时，把模型目录挂载到 `/app/nlp_bert_document-segmentation_chinese-base`（未挂载或未加装 semantic 时按既有约定回退递归切分）。`rag-servers/docker-compose.yml` 提供 api 服务与可选 `poller` profile 的轮询同步服务（已知跨进程并发约束见「已知问题与处理记录」，生产只启用一种同步入口）。
- **运行约束**：同步/索引/评估后台任务与互斥锁都在进程内，容器固定 `--workers 1`；多副本部署前需先引入共享锁或持久化队列（见 AGENTS.md 已知缺口）。
- **可观测性**：结构化访问/审计日志（`access`/`audit` 前缀 + request_id）、Prometheus 指标（HTTP 请求/耗时、后台作业成功/失败计数）、`/readyz` 依赖就绪检查、阶段级检索 trace（见上文 10）；两路召回明细仍为已知缺口。
- **安全边界**：查询接口按调用方 API Key 鉴权（服务端只存哈希，每把 Key 可限定知识库范围与每分钟请求上限），管理接口使用独立密钥，密钥缺失时 fail-closed，上传有大小上限。API Key 配置与限流状态都在单个进程内（增改 Key 需重启生效），多副本部署需在网关层做全局限流；Milvus/MinIO 本身鉴权与传输加密、密钥轮换、审计持久化仍依赖基础设施侧配置。

## 依赖安全与 SBOM

依赖事实源只有 `pyproject.toml` + `uv.lock`（`requirements.txt` 已移除）。可选重依赖按场景拆 `extras`：`semantic`（语义切分）、`eval`（RAGAS 评估）；默认安装不含它们。dev 组带 `pip-audit` 与 `cyclonedx-bom`：

```bash
# 漏洞扫描（审计当前环境）
uv run pip-audit

# SBOM 生成（CycloneDX JSON；用 lock 导出清单保证与锁定版本一致）
uv export --format requirements-txt --no-hashes --no-dev -o .tmp-req.txt
uv run cyclonedx-py requirements .tmp-req.txt -o sbom.json
```

已知待办：`langchain-core` / `langchain-text-splitters` 的漏洞修复版本为 1.x，与 `eval` extra 中 RAGAS 0.2 依赖的 langchain 0.3 约束冲突（升级 RAGAS 时一并处理）；`orjson`（传递依赖）上游暂无修复版本。
