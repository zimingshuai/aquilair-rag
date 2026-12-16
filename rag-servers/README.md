# rag-servers

**通用 RAG 检索服务**（核心为本体知识库）：把本体管理平台工作区模型里的**规则、动作、函数**（业务定义复杂、数量多）同步进 Milvus，供智能体用自然语言语义检索取得它们的完整结构化定义（`payload`）；实体、属性、关系不入 RAG（其精确查询与清单走数据库/平台）。本服务只做检索，答案生成归调用方智能体；经 MCP 协议作为工具供任意 MCP 客户端智能体接入（ZCode、WorkBuddy、Cursor、Claude Desktop 等），也可经 admin HTTP 检索端点（`POST /api/search/knowledge`、`POST /api/search/ontology`）调用。另保留供应链文档库（国标 PDF 等资料）检索，属非核心的补充数据。

> 项目：Aquilair-dify-RAG（配套设计文档见 `../References/RAG设计文档.md`）

## 技术定位

| 关注点 | 选型 |
| --- | --- |
| 向量库 | Milvus 3.0.7（稠密 + 稀疏混合检索，`MilvusClient` 接口）；两个 database：`aquilair_data_rag`（本体知识库：每个项目独立集合 `elements_<项目ID规范化>` + 共享账本 `ledger`）与 `text_rag`（文档库：`chunks` + 账本 `ledger`） |
| Embedding | 火山方舟豆包 `doubao-embedding-vision-251215`（多模态向量接口：稠密 1024 维 + 稀疏；arkruntime SDK 逐条并发调用，客户端 L2 归一化后写入）；文档库与本体检索共用 |
| 索引 / 融合 | 稠密索引固定 `AUTOINDEX`（度量 `metric_type`，默认 IP）；稀疏 `SPARSE_INVERTED_INDEX + IP`；文档库检索按 `parent_id` 由 Milvus 服务端分组（`group_by_field`）；融合默认 RRF（k=60）、weighted 可配；无重排层，`score_source` 恒 `fusion_normalized` |
| 对外接口 | 共享检索服务（`sources/documents/query_service.py` + `sources/ontology/query_service.py`）：MCP 门面（`mcp_server.py`，stdio/SSE/Streamable-HTTP 三传输，5 个工具：本体 1 `search_ontology` + 文档库 4）+ admin HTTP 检索端点（`POST /api/search/knowledge`、`POST /api/search/ontology`）；系统总览 `GET /api/system/overview`（Milvus 库/集合/文档统计） |

**核心边界（重要）**：

- **核心是本体知识库，且只入规则/动作/函数**：`[ontology] indexed_element_types = rule,action,function` 配置驱动（合法取值仅 `INDEXABLE_ELEMENT_TYPES`：rule / action / function），每个元素一个单元（不切分，编码文本检索 + 完整定义 payload）；Agent 经唯一的本体 MCP 工具 `search_ontology`（自然语言 → dense+sparse 向量相似度召回）取得完整结构化定义。实体、属性、关系、算法不入 RAG（精确查询与清单走数据库/平台）。
- **文档库**（供应链国标 PDF）是另一类资料，父子块检索保留，但不是核心（分块/摘要等文档增强优先级低于本体检索）。
- **单一事实源**：向量只存一份在 Milvus，读写统一走 `MilvusClient`；父子块切分用普通字典结构承载（原 LlamaIndex 中转层已于 2026-12-15 移除）。

## 目录结构

```
rag-servers/
├── config.ini                  # 配置（Milvus / 豆包向量模型 / 检索参数 / 本体检索）
├── pyproject.toml              # 依赖定义（uv 管理，2026-08-31 收编 requirements.txt）
├── uv.lock                     # 依赖锁定（298 包闭包；uv sync 按此复现环境）
├── .python-version             # 解释器版本锚（3.12，实测锁定组合的前提）
├── base/
│   ├── config.py               # 配置管理（初始化 fail-fast 校验）
│   ├── hashing.py              # SHA-1 哈希工具（MinIO 内容哈希 / 文件哈希 / 分块文本哈希共用）
│   └── create_logger.py        # 日志
├── pipeline/                   # 【完成】通用流水线层（文档库与本体知识库共用，与具体数据源无关）
│   ├── embedding_client.py     #   向量模型客户端（多模态向量接口 dense+sparse；单条查询 LRU 缓存）
│   ├── hybrid_search.py        #   共享混合检索执行与融合分归一化（供统一检索服务调用）
│   ├── filters.py              #   metadata_condition → Milvus 表达式翻译（含否定路径）与 json_list
│   ├── llm_client.py           #   通用 LLM 客户端（评估裁判缺省回退，requests 直连，[llm] 配置）
│   ├── retriever.py            #   统一检索服务：查询编码 → 混合检索（稠密+稀疏）→ 过滤 → 融合排序 + 共享编排常量
│   ├── store.py                #   Milvus 集合底座：Schema/索引构造、字段/索引漂移校验、集合就绪 + 共享常量
│   └── ledger.py               #   Milvus 占位向量账本基类：惰性客户端、建集合、字段/维度一致性校验（两类账本共用）
├── sources/
│   ├── __init__.py             # 数据源包说明
│   ├── documents/              # 【完成】文档库数据源
│   │   ├── document_processor.py  # LangChain 加载器 + 语义/Markdown 结构/递归三层切分的父子块（普通字典结构）
│   │   ├── vector_store.py        # 文档库 Milvus 存储层（MilvusClient）：连接/写入删除；建表与漂移校验委托 pipeline/store.py
│   │   ├── vector_schema.py       # 分块 Schema 字段描述、混合检索输出字段、分块标识与文本哈希
│   │   ├── sync_service.py        # MinIO 到 Milvus 增量同步（ETag 指纹比对，临时文件即用即删）
│   │   ├── sync_helpers.py        # 同步流程纯数据转换（对象键解析、分块行组装）
│   │   ├── pdf_flag.py            # PDF 扩展名判断辅助
│   │   ├── searcher.py            # 文档库检索结果后处理：父块去重与溯源元数据
│   │   ├── rag_system.py          # 文档库检索编排（过滤契约 + 统一检索调用 + records 组装）
│   │   ├── query_service.py       # 文档库共享检索服务（MCP 与 HTTP 检索端点共用：校验/钳制/返回组装）
│   │   ├── minio_client.py        # MinIO 对象存取
│   │   ├── document_ledger.py     # 文档库账本（text_rag 库 ledger 集合：文档行 + 知识库行，读操作强一致；账本基类 pipeline/ledger.py）
│   │   ├── doc_ids.py             # 稳定 doc_id（由知识库标识与文件名派生）
│   │   ├── edu_document_loaders/  # PDF/Word/PPT/图片加载器 + Markdown/TXT/XLSX/HTML；OCR 统一走豆包视觉（edu_vlm_ocr.py）
│   │   └── edu_text_spliter/      # 【已复用】中文递归切分器 + 模型切分器（语义切分 pipeline 进程内单例）
│   └── ontology/               # 【完成】本体知识库数据源（核心；只入 rule/action/function；配置速查见 1e）
│       ├── config.py           #   [ontology] 段配置（project_ids 多项目、indexed_element_types 入库范围、初始化即校验）
│       ├── metadata_client.py  #   本体平台工作区模型接口客户端（按项目 ID 拉取）
│       ├── model.py            #   工作区模型索引（正向 / 反向引用索引）
│       ├── operands.py         #   动作步骤的引用扫描
│       ├── validate.py         #   引用完整性校验（错误拒绝入库 / 警告知会）
│       ├── element_contract.py #   元素契约校验（validate_elements 与契约常量，自 indexer 拆出）
│       ├── flatten.py          #   通用 JSON 扁平化渲染（编码文本：字符串叶子收集、引用名解析、去重保序、按 UTF-8 字节截断）
│       ├── schema.py           #   本体 Milvus 集合的字段定义与长度上限
│       ├── store.py            #   本体元素集合存储层（MilvusClient；写入/删除/计数/客户端与集合名访问；建表与漂移校验委托 pipeline/store.py）
│       ├── ledger.py           #   本体账本（aquilair_data_rag 库 ledger 集合：每项目一行，读操作强一致；跨项目精确查；账本基类 pipeline/ledger.py）
│       ├── element_payload.py  #   元素载荷（定义 + 反向关联）与哈希
│       ├── elements.py         #   检索单元构建（标识、按字节长度校验）
│       ├── indexer.py          #   同步编排（逐项目拉取 → 校验 → 单元化 → 编码 → 写库 → 写账本，结果汇总）
│       ├── retriever.py        #   检索编排（语义检索目标构造 + 融合分排序 / 精确列举 / 精确取元素；统一委托 pipeline/retriever.py）
│       └── query_service.py    #   本体共享检索服务（MCP 与 HTTP 检索端点共用：校验/钳制/返回组装）
├── api/
│   ├── admin.py                # 【完成】内部管理接口（§8.2 知识库/文档运维 + 触发式同步 + §8.3 统一信封）
│   ├── envelope.py             # 【完成】管理接口共用信封与 Bearer 鉴权判定
│   ├── ontology.py             # 【完成】本体管理端点（触发同步 / 模型状态 / 元素列举与详情）
│   ├── system.py               # 【完成】系统总览端点（Milvus 库/集合摘要 + 文档知识库统计）
│   └── search.py               # 【完成】HTTP 检索端点（文档库/本体检索，与 MCP 共用共享检索服务）
├── mcp_server.py                # 【完成】MCP 门面（5 工具：文档库 4 + 本体语义检索 1，供任意 MCP 客户端智能体接入：ZCode、WorkBuddy、Cursor、Claude Desktop 等，调研 §4）
├── nlp_bert_document-segmentation_chinese-base/  # 【已复用】达摩院文档分割模型（本地 CPU 推理，约 400MB）
└── rag_evaluate/               # 【完成】RAGAS 离线评估闭环（§9）
    ├── eval_records.py         #   评估请求契约：记录模型 + 指标白名单 + 字段覆盖校验
    ├── langchain_bridge.py     #   项目 LLM/Embedding 客户端 → Langchain 适配（不引入 openai SDK）
    ├── ragas_evaluator.py      #   自动补全上下文 + ragas 执行 + 报告组装
    └── eval_jobs.py            #   后台作业生命周期 + 报告 JSON 存取（重启后回读）
```

## 已知问题与处理记录

- **PostgreSQL 已整体移除**（2026-12-15）：文档库账本（`document` / `knowledge_base` 表）与本体账本（`ontology_model` / `ontology_element` 表）均迁到 Milvus 账本集合（`text_rag.ledger` / `aquilair_data_rag.ledger`）；`chunk_map` 表取消（分块信息在 `chunks` 字段里）；`storage/postgres_*` 模块、`psycopg2-binary` 依赖、`[postgres]` 配置段、`RAG_PG_PASSWORD` 一并删除。150 上 `rag_meta` 库三张空表未删（共享实例，由负责人决定）。账本集合用 `MilvusClient` 接口、默认强一致；受 Milvus 约束集合带 2 维占位向量 `placeholder_vector`（`[0.0, 0.0]`，不参与检索）。
- **无重排层**（2026-12-15）：不再有重排模型/服务，`[rerank]` 配置与 `score_source=rerank` 已删除；分数只有 `fusion_normalized` 一套（见 9)）。`[ontology] rerank_enabled` 同删。
- **代码规模口径澄清**（2026-08-26）：「单文件不超过 300 行」按**纯代码行**统计（非空、非注释、不计 docstring；中文说明与分段注释不受限）。当前贴近上限的文件：`tests/test_ontology_indexer.py` 298、`tests/test_admin_api.py` 298、`sources/ontology/validate.py` 296、`tests/document_ledger_fakes.py` 292、`tests/test_ontology_api.py` 291；改动前先拆分。口径由 `tests/test_code_standards.py` 固化并检查文件头说明。
- **DRM 毒化文本层 PDF**（2026-08-26）：本批国标 PDF 经书生阅读器 DRM 处理，`get_text()` 提取的是被 ToUnicode 投毒的乱码（变体一：拉丁字母→康熙部首字如"犌犅/犜"；变体二：全文散布格拉哥里文/卡纳达文等生僻码点；变体三：仅吞标点的干净来源文件不判毒走快速路径）。渲染像素层完好。`OCRPDFLoader` 已内置双规则毒化检测（部首区计数 + 有效字符占比）+ 整页渲染 OCR 兜底路径。
- **豆包视觉 OCR 引擎**（2026-08-26，当日升级为唯一 OCR 引擎）：`config.ini [ocr]`（火山方舟接入点）+ `.env RAG_ARK_API_KEY`。PDF 毒化页整页转写、Word 段落与表格内嵌图、PPT 图片、独立图片**全部走豆包视觉**，RapidOCR 及 onnxruntime 依赖已移除；整页版面还原优于本地 OCR（标准号空格、Markdown 层级、图题识别），单页约 11s。识别失败不回退：抛 `RuntimeError` → 同步链路标记文档 failed → 下一轮自动重试。注意：Seed 系列默认开启深度思考，必须带 `thinking: {"type": "disabled"}`，否则单页延迟恶化到分钟级超时。
- **递归切分器字符级兜底**（2026-08-26）：OCR 文本可能完全无标点无换行，分隔符全部落空时原实现会把整篇当一个块输出（曾撞穿 Milvus `text` VARCHAR(8192) 上限导致入库失败），已在默认分隔符表尾补 `""` 字符级兜底，保证任何输入都能切成 `chunk_size` 内的块。
- **术语类文档语义段偏碎**：术语定义列表体裁下语义模型会逐行切段（数千段），相邻合并步骤负责把父块尺寸拉回 `parent_chunk_size`，块长合规但语义边界价值有限——属预期行为。
- **跨进程并发同步可能重复入库同一 pending 文档**（2026-08-31，随「pending 纳入重试」放宽的已知窗口）：独立轮询进程与 admin 触发式同步（另一进程）同时运行时，正在处理中的 pending 文档（OCR 分钟级窗口）会被另一进程再入库一遍——代价是重复 OCR/编码（豆包 VLM 费用 + CPU）与 Milvus 短暂的同主键重复行（检索侧按 `parent_id` 去重掩盖，下次该文档重建时被 §5.4 入库前清理）。账本一致性不受影响：chunk_id 确定性生成 + 账本行同主键 upsert + 失败标记。处置：生产环境只跑一个同步入口（单进程内已有 `_SYNC_LOCK` 与单循环，此问题不存在）；确需双进程时，可在 `sync_once` 开头加跨进程互斥（Milvus 没有原子锁原语，需外部锁或改单入口）。
- **Milvus 3.0.7 约束备忘**（2026-12-15 实测）：集合必须至少有一个向量字段（纯标量集合被拒）→ 账本集合带 2 维占位向量；稠密向量维度须 2~32768（1 维被拒）；VARCHAR `max_length` 按 UTF-8 字节计且不接受 `None`（空值写空串）；没有事务、外键、主键外唯一约束（靠顺序写、失败标记、幂等 upsert 保证一致）。

## 关键服务端点（存储组件部署见 `../References/RAG存储组件部署记录.md`）

| 服务 | 端点 | 说明 |
| --- | --- | --- |
| 豆包向量模型（火山方舟） | SDK 调用：`arkruntime` 客户端，`config.ini [embedding] base_url` + 模型 `[embedding] model` | 多模态向量接口 `/embeddings/multimodal`（OpenAI 兼容 `/embeddings` 对该模型返回 400）；一次请求只产一个向量、稀疏恒开；密钥 `.env RAG_EMBEDDING_API_KEY`（缺省回退 `RAG_ARK_API_KEY`） |
| 本体平台工作区模型接口 | `config.ini [ontology] platform_base_url` + `/v1/api/ontology/metadata/projects/{project_id}/agent/workspace-model` | Bearer 登录态 JWT（约 12 小时过期，过期后同步在拉取一步 401）；接口文档在平台 `/metadata/doc.html` |
| Milvus WebUI（内置） | `http://192.168.1.150:9091/webui` | Milvus 3.0.7 内置运维面板（Home / Collections / Query / Tasks / Slow requests / Configurations / Tools）；2026-12-15 起 150 上 `9091` 绑定 `0.0.0.0`（原 `127.0.0.1`），内网直接访问（WebUI 无鉴权，150 ufw 未启用，同网段可访问；要限制来源另配防火墙）。偏系统可观测性与维护（慢请求阈值 `proxy.slowQuerySpanInSeconds`，显示最近 15 分钟） |
| Attu（Milvus 可视化） | `http://192.168.1.150:3001` | 独立部署（v3.0.0，登录方式与资源配置见部署记录）；面向数据库管理与操作任务（集合/数据浏览、增删改查）；与 WebUI 分工互补 |

## 配置速查表（改哪个文件、哪个字段）

**总规则**：运行参数只改 `rag-servers/config.ini`；密钥只改 `.env`（模板见 `.env.example`）。`base/config.py` 只在**新增字段**时改动（读取 config.ini 并暴露为 `Config.XXX` 属性）。代码内仅保留两类常量：字段白名单（如 `FILTERABLE_FIELDS`）与 Milvus 事实性约束（如 `vector_schema` 的合法枚举与参数区间），其余调参项已全部配置化。

**配置 fail-fast**：`Config` 初始化即校验枚举与数值（拼错 `fusion_strategy = weigthed` 会直接抛 `ValueError`，不再静默回退导致调参结论错误）；`metric_type`（IP/COSINE/L2）与本体侧 `metric_type` 均由 `Config`/`OntologyConfig` 校验；稠密索引已固定 `AUTOINDEX`，无索引家族调参项。

### 1) 检索链路（`pipeline/retriever.py` + `sources/documents/rag_system.py` + `sources/documents/searcher.py`）

| 参数 | 改哪里（文件 → 字段/常量） | 说明 |
| --- | --- | --- |
| 默认 top_k | `config.ini` → `[retrieval] retrieval_k` | 调用方未传条数时的返回数量 |
| 召回放大倍数 | `config.ini` → `[retrieval] recall_ratio` | 召回量 = top_k × 该值；服务端按 `parent_id` 分组时其语义为「分组组数」 |
| **粗排融合策略** | `config.ini` → `[retrieval] fusion_strategy`（`rrf` 默认 / `weighted` 可配） | rrf→`RRFRanker(k)`（官方推荐：无特别侧重时用 RRF，两路分数尺度不可比时更稳）；weighted→`WeightedRanker(w1,w2)`（分数尺度差异大，权重需经验调） |
| 融合权重（weighted 专用） | `config.ini` → `[retrieval] dense_weight / sparse_weight` | 仅 `fusion_strategy=weighted` 生效 |
| RRF 平滑常数（rrf 专用） | `config.ini` → `[retrieval] rrf_k` | 越大越偏多路共同命中，经典值 60 |
| 统一检索服务 | `pipeline/retriever.py` → `RetrievalService` | 文档库与本体共用：查询编码 → 混合检索（稠密+稀疏）→ 过滤 → 融合排序；检索目标 `RetrievalTarget` 声明客户端/集合名/输出字段/度量/分组字段 |
| 服务端父块分组 | 无本地配置：`sources/documents/rag_system.py` 常量 `GROUP_BY_PARENT_FIELD="parent_id"`；`pipeline/retriever.py` 的 `RetrievalTarget.group_by_field` 透传 | Milvus `hybrid_search` 的 kwargs `group_by_field`：同父块只返回分值最佳 1 条；过滤 `expr` 必须放每路 `AnnSearchRequest` 上并两路都带 |
| 召回量上限/分数阈值 | 无本地字段——由调用方传入（MCP 工具参数 / 直接调用），经 `rag_system.retrieve(...)` 生效 | 参数不入 config.ini；阈值**逐条过滤**（不在首个低分处截断） |
| 元数据过滤白名单 | `pipeline/filters.py` → 常量 `FILTERABLE_FIELDS`（`rag_system` 兼容再导出） | 允许出现在 metadata_condition 的标量字段；比较符全集见同文件 `COMPARISON_OPERATORS` |

### 1b) 内部管理接口（`api/admin.py`）

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| 监听地址 / 端口 | `config.ini` → `[app] host / admin_port` | 独立管理服务：`python -m api.admin` 或 `uvicorn api.admin:admin_app`（默认 8001，与检索服务分开暴露） |
| 管理鉴权密钥 | `.env` → `RAG_ADMIN_API_KEY` | Bearer 校验（`/api/*` 统一 router 级依赖）；为空时 fail-closed 全拒；管理密钥独立于任何对外检索凭证，避免对外密钥获得管理权限 |
| 强制重建哨兵 | `api/admin.py` → 常量 `REINDEX_ETAG` | `POST /api/kb/{kb_id}/reindex` 写入文档账本行 `etag` 的哨兵值，同步链路按「指纹不符 → §5.4 清库重建」完成整库重切分/重编码 |
| 触发式同步并发 | `api/admin.py` → 常量 `_SYNC_LOCK` | 本进程同一时刻至多一轮触发式 `sync_once`；与独立轮询进程并发由 §5.4 入库前幂等清理兜底 |
| 本体端点 | 见下文 1e；共用模块 `api/envelope.py` | 信封与 Bearer 鉴权判定抽到 `api/envelope.py`，`api/admin.py` 与 `api/ontology.py`、`api/system.py`、`api/search.py` 共用；密钥仍是 `RAG_ADMIN_API_KEY` |
| 系统总览 | `api/system.py` → `GET /api/system/overview` | 只读汇总：Milvus 两个配置 database（`[milvus] database_name` 与 `[ontology] database_name`）的集合摘要（字段 / 索引 / 行数）与文档账本知识库统计（`sources/documents/document_ledger.py` → `list_knowledge_bases` + `get_documents_by_kb`，文档总数与 pending/ingested/failed/deleted 计数）；Milvus 故障返回 500 信封 |
| HTTP 检索端点 | `api/search.py` → `POST /api/search/knowledge` / `POST /api/search/ontology` | 与 MCP 工具共用共享检索服务 `sources/documents/query_service.py` / `sources/ontology/query_service.py`（同一份参数校验、钳制与返回组装）；请求体 pydantic 模型（字段带中文说明，422 走统一信封）；空 query / 未入库元素类型 / 非法项目 400，内部异常 500 |

> 端点契约见设计文档 §8.2/§8.3：统一信封 `{"code", "message", "data"}`（成功 code=0，失败 code=HTTP 状态码）；上传与重建为异步触发（OCR 分钟级，端点立即返回），进度轮询 `GET /api/kb/{kb_id}/documents/{doc_id}`；`POST /api/eval` 后台执行 RAGAS 评估（返回 report_id，轮询 `GET /api/eval/{report_id}` 取状态/报告，同进程同时至多一轮，重复触发 409）。删除顺序：MinIO 源对象 → Milvus 向量 → 文档账本行标 `deleted`（保留审计），各步幂等可重试。

### 1c) MCP 门面（`mcp_server.py`）

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| 传输方式 | `config.ini` → `[mcp] transport`（`stdio` / `sse` / `streamable-http`） | stdio=本地 IDE/Cursor（无端口）；sse=按 URL 接入的 MCP 客户端（端点 `/sse`）；streamable-http=新协议（端点 `/mcp`） |
| 监听地址 / 端口 | `config.ini` → `[mcp] host / port` | SSE/HTTP 传输用（默认 8800，避开检索 8000 / 管理 8001）；stdio 忽略 |
| 工具面 | `mcp_server.py` → `@mcp.tool` 注册区；清单常量 `TOOL_NAMES` | 本体知识库 1 个（核心）：`search_ontology`（语义检索规则/动作/函数；可按单个元素类型过滤（只接受已入库类型），可选 `project_id` 限定项目，缺省只查 `default_project_id`；返回含 `payload` 完整定义与 `name`/`ref_code`/`element_type` 等标识字段）；文档库 4 个：`search_knowledge`（检索四元组，`doc_id` 可限定单文档）/ `list_documents` / `get_document_status` / `health`。说明文字即 LLM 可见的工具描述。管理端点 `/api/ontology/elements`（列举/详情）保留给运维，不在 MCP 工具面 |
| 共享检索服务 | `sources/documents/query_service.py` / `sources/ontology/query_service.py` | MCP 工具与 admin HTTP 检索端点（`POST /api/search/*`）共用同一实现：参数校验、值域钳制、默认知识库/项目与返回组装；`MAX_TOP_K`（20）唯一定义在 `pipeline/retriever.py`，文档库与本体服务共用同一常量 |
| 本体检索默认条数 | `config.ini` → `[ontology] retrieval_k` | `search_ontology` 的 `top_k` 默认值取自配置，上限沿用 `pipeline/retriever.py` 的 `MAX_TOP_K` |
| 依赖 | `pyproject.toml` → `mcp[cli]>=2.1,<3` | mcp 2.0 起 FastMCP 更名 `MCPServer`（`mcp.server.mcpserver`） |

> 无传输层鉴权（与 Milvus/MinIO 同一信任域）：仅限可信内网使用，公网暴露必须前置网关鉴权。工具内异常统一转 `{"error": ...}` 结构化返回（MCP 抛异常会打断整次调用，LLM 读不到原因），与 HTTP 层错误码规范互不影响。

### 1d) RAGAS 评估（`rag_evaluate/`，设计文档 §9）

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| 报告输出目录 | `config.ini` → `[eval] report_dir` | 报告 JSON 落盘位置（默认 `logs/eval`）；重启后 `GET /api/eval/{id}` 也从这里回读 |
| 评估集上限 | `config.ini` → `[eval] max_records` | LLM 裁判按「记录 × 指标」次数调用，防御性上限（默认 200，超限 422） |
| ragas RunConfig | `config.ini` → `[eval] max_workers / max_retries / max_wait / timeout` | 并发协程（过高触发方舟限流）、指标任务失败重试次数、重试退避上限（秒）、整体任务超时（秒） |
| LLM 裁判 / 语义向量 | `config.ini` → `[eval] llm_base_url / llm_model / api_key`；语义向量复用 `pipeline/embedding_client`（`[embedding]` 豆包向量模型） | 裁判与 `[llm]` 通用 LLM 客户端配置分开，缺项回退 `[llm]`（当前方舟 GLM-5.2 `ep-20260831174701-9mmz8`）；base_url/api_key 留空回退复用 `[llm]` 已解析值（含 `RAG_LLM_API_KEY`/`RAG_ARK_API_KEY` 回退链）；经 `langchain_bridge.py` 适配 ragas，不引入 langchain-openai / openai SDK 调用路径 |
| 指标选择 | 请求体 `metrics`（缺省全四项） | 白名单：`faithfulness` / `answer_relevancy` / `context_precision` / `context_recall`；字段覆盖不全的指标整指标剔除（记入报告 meta.dropped_metrics） |
| 检索回归评估 | 请求体 `autofill_contexts + knowledge_id + top_k` | 为缺 contexts 的记录走生产检索链路自动补全；切分/索引参数变更后重跑即可对比 context 类指标 |

> 用法：`POST /api/eval` 提交 §9.2 格式评估集（`question/answer/contexts/ground_truth`；本服务只检索，回答由调用方随集提供或收集自调用方智能体对话）→ 立即返回 `report_id` → 轮询 `GET /api/eval/{report_id}`（completed 时返回 aggregate + per_record 报告，JSON 同步落盘）。同进程同时至多一轮评估（409）；报告 id 形如 `eval-YYYYmmdd-HHMMSS-xxxxxx`。依赖约束：ragas 锁 0.2 线且经 `[tool.uv] constraint-dependencies` 把 langchain 家族约束在 0.3 线（ragas 0.2.15 源码 import 的模块在 langchain 1.x 已迁往 langchain-classic，实测 import 即碎），换版前先看 pyproject.toml 注释。

### 1e) 本体元数据检索（`sources/ontology/`，配置由 `sources/ontology/config.py` 读取）

数据源是本体管理平台的工作区模型接口（`getWorkspaceModel`），不是导出的 yaml。平台协议共七类元素（实体、属性、关系、规则、动作、算法、函数），**入库范围只允许规则、动作、函数**（`[ontology] indexed_element_types` 配置驱动，合法取值仅 `INDEXABLE_ELEMENT_TYPES`）；同步仍解析并校验完整模型（引用完整性），单元化只构建配置内的类型：编码文本由 `sources/ontology/flatten.py` 通用 JSON 扁平化渲染——收集全部字符串叶子（引用码替换为名称、去重保序、按 UTF-8 字节截断；`position` / `*EditorMode` / 顶层 `id` 不收集）；载荷存完整定义与反向关联。实体、属性、关系、算法不入 RAG（精确查询与清单走数据库/平台）。

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| **平台接口根地址** | `config.ini` → `[ontology] platform_base_url` | **必填**，网关前缀（不含 `/v1/...`）；缺失或协议非法时初始化即报错，代码无默认值 |
| **本体项目 ID 列表** | `config.ini` → `[ontology] project_ids`（逗号分隔，支持多个；旧键 `project_id` 兼容单项目） | **必填**；每个项目一个独立元素集合（物理隔离，不同本体不混检）；同步与账本逐项目各自执行 |
| **默认检索项目** | `config.ini` → `[ontology] default_project_id` | 必填（须在 `project_ids` 内；缺省取首项）；`search_ontology` 不传 `project_id` 时只查该项目，传 `project_id` 才查其他项目（不再默认跨项目检索） |
| **入库元素类型** | `config.ini` → `[ontology] indexed_element_types` | **必填**（逗号分隔，取值属于可入库三类 `INDEXABLE_ELEMENT_TYPES`：`rule` / `action` / `function`）；当前 `rule,action,function`。同步时仍校验完整模型，单元化只构建这些类型；增删类型后需重新同步（`force: true`） |
| 平台接口令牌 | `.env` → `RAG_METADATA_API_TOKEN` | 登录态 JWT（不含 `Bearer` 前缀），过期后需更换；缺失不在启动时报错，同步在拉取一步以鉴权失败结束 |
| 本体 Milvus database | `config.ini` → `[ontology] database_name` | **必填**；本体知识库独立 database，当前 `aquilair_data_rag`（文档库 database 是 `[milvus] database_name = text_rag`） |
| 本体元素集合前缀 | `config.ini` → `[ontology] collection_prefix` | 默认 `elements`；每项目独立集合名 = `{prefix}_{项目ID规范化}`（项目 ID 的 `-` → `_`），如 `elements_01a19ac6_4c5f_7000_8c2d_4cfe7158ca8f`；现存集合的字段 / 索引与定义或配置不一致时拒绝服务（提示删除集合重建） |
| 本体账本集合名 | `config.ini` → `[ontology] ledger_collection_name` | 默认 `ledger`（共享，位于 `aquilair_data_rag` 库）；每项目一行（修订号、状态、快照哈希 `content_hash`、失败原因），不存快照原文；带 2 维占位向量，读操作强一致；集合生命周期与字段校验由 `pipeline/ledger.py` 基类提供 |
| 稠密索引 / 度量 | `config.ini` → `[ontology] metric_type`（`IP` / `COSINE` / `L2`） | 稠密索引固定 `AUTOINDEX`（该度量）、稀疏固定 `SPARSE_INVERTED_INDEX + IP`、标量 `model_id`/`element_type` INVERTED；无索引家族调参项，不一致时拒绝服务 |
| 融合策略与权重 | 沿用 `[retrieval] fusion_strategy / dense_weight / sparse_weight / rrf_k` | 由统一检索服务 `pipeline/retriever.py` 读取；本体集合与文档库共用同一组融合参数（默认 `rrf`） |
| 检索默认条数 / 召回放大倍数 | `config.ini` → `[ontology] retrieval_k / recall_ratio` | 默认 5 / 3；召回量 = 条数 × 倍数；按融合分排序归一化后截断（无重排层，`score_source` 恒为 `fusion_normalized`，口径同 9)） |
| 编码批大小 | `config.ini` → `[ontology] encode_batch_size` | 同步时每批送编码的元素条数，默认 64；豆包向量接口一次请求只处理一条文本（同时返回该条的稠密+稀疏向量），批内逐条并发（`[embedding] max_workers`） |
| 平台接口超时 | `config.ini` → `[ontology] timeout_seconds` | 默认 30 |
| 字符串长度上限 | `sources/ontology/schema.py` → `*_MAX_LENGTH` 常量 | **按 UTF-8 字节计**（Milvus VARCHAR 口径，中文每字 3 字节）；标识与名称超限直接报错，检索文本超限按 UTF-8 字节截断 |
| 管理端点列举上限 | `api/ontology.py` → 常量 `MAX_LIST_LIMIT` / `DEFAULT_LIST_LIMIT` | 管理面默认 50、最大 200 |

> **同步**：`POST /api/ontology/sync`（可选请求体 `{"force": true}` 跳过变更检测）后台执行并立即返回，执行中重复触发 409，进度轮询 `GET /api/ontology/model`。逐项目执行：拉取 → 快照哈希变更检测（画布坐标 `position` 不参与哈希；与账本行 `content_hash` 相同且修订号一致则跳过）→ 引用完整性校验（任一错误即拒绝入库）→ 单元化（只构建 `indexed_element_types` 指定的类型）→ 契约校验 → 分批编码 → 写该项目的独立元素集合（`elements_<项目ID规范化>`；按项目先删旧再插新，只写入库类型；集合不存在时自动创建）→ 写账本集合 `ledger`（该项目一行，`element_count` 记实际入库数；无事务）。单项目失败只在该项目账本标记失败并继续其它项目；单项目部署失败仍原样抛出。**管理查询（运维面，非 MCP 工具）**：`GET /api/ontology/model`（不带 `project_id` 返回 `{projects: [...], count}` 全部项目账本行；带 `project_id` 返回单项目行）；`GET /api/ontology/elements`（类型 / 关键字 / 停用开关 / 条数 / `project_id`；`element_type` 只接受已入库类型；不传 `project_id` 时遍历全部配置项目的集合）与 `GET /api/ontology/elements/{ref_code}`（全量，含结构化载荷；`project_id` 可选，跨项目引用码重复时报 400 要求指定），走元素集合标量查询、不依赖账本。**项目下线清理**：`DELETE /api/ontology/projects/{project_id}`——仅允许清理已从 `project_ids` 移除的项目（仍在配置内 409）；删除该项目的元素集合 + 账本行，幂等。
>
> **检索单元**：标识形如 `<项目ID>:<元素类型>:<引用码>`；只入 `indexed_element_types` 指定的类型（当前 `rule`/`action`/`function`，每元素一个单元、`parent_id` 为自身，检索不再按父去重）；停用元素照常入库，默认检索过滤，`include_disabled` 可见。每个项目一个独立元素集合 `elements_<项目ID规范化>`（13 个字段，无 `content`：`id` / 双向量 / `element_type` / `ref_code` / `name` / `enabled` / `model_id` / `parent_id` / `search_text` / `payload` / `content_hash` / `timestamp`），存编码文本与结构化载荷（检索记录带 `model_id`）；元素集合建表与字段/索引漂移校验由共享底座 `pipeline/store.py` 提供。账本集合 `ledger` 存每项目的模型行（修订号、状态、哈希、失败原因）；账本集合生命周期由 `pipeline/ledger.py` 基类提供。本体语义检索唯一 MCP 工具是 `search_ontology`：**缺省只查 `default_project_id`**，可按 `element_type`（只接受已入库类型）与 `project_id`（可选项目 ID 见工具说明）过滤；MCP 不再提供标量查询工具（`list_ontology_elements` / `get_ontology_element` 已撤）。

### 2) 向量库与索引（`sources/documents/vector_store.py` + `sources/documents/vector_schema.py`；底座 `pipeline/store.py`）

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| Milvus 连接 | `config.ini` → `[milvus] host / port / database_name / collection_name` | 地址、端口；文档库 database `text_rag`、集合 `chunks`（本体知识库用 `[ontology] database_name = aquilair_data_rag`） |
| 文档库账本集合名 | `config.ini` → `[milvus] document_ledger_collection_name` | 默认 `ledger`（位于 `text_rag` 库）；文档行（`kind=document`，每文档一行：状态 / ETag 指纹 / 分块数 / 错误信息）与知识库行（`kind=knowledge`）同集合；带 2 维占位向量，读操作强一致 |
| **度量方法 metric_type** | `config.ini` → `[retrieval] metric_type`（`IP` 内积 / `COSINE` 余弦 / `L2` 欧氏距离） | 向量客户端已 L2 归一化，建议 IP（与余弦等价）；稠密索引固定 `AUTOINDEX` 即用此度量；改动后需删索引/重建才生效 |
| 索引固定口径 | 底座常量 `pipeline/store.py` → `DENSE_INDEX_TYPE="AUTOINDEX"` / `SPARSE_INDEX_TYPE="SPARSE_INVERTED_INDEX"` / `SCALAR_INDEX_TYPE="INVERTED"`；文档库标量字段 `sources/documents/vector_store.py` → `SCALAR_INDEX_FIELDS=("knowledge_id","doc_id")` | 无索引调参项：稠密 `AUTOINDEX`（服务端自选，实测与 `group_by_field` 兼容）、稀疏 `SPARSE_INVERTED_INDEX + IP`、`knowledge_id`/`doc_id` 标量 `INVERTED`。改索引需删集合或索引后重建（代码不自动重建） |
| 分块 Schema 字段 | `sources/documents/vector_schema.py` → `build_chunk_fields()` | 返回 `(字段名, 类型, kwargs)` 描述，组装为 `CollectionSpec` 后由共享底座 `pipeline/store.py` 用 `client.create_schema()` 构造；加字段需同步改 document_processor 输出并全量重建 |

### 3) 向量模型客户端（`pipeline/embedding_client.py`，火山方舟豆包）

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| 模型 / 服务地址 | `config.ini` → `[embedding] model / base_url` | 默认 `doubao-embedding-vision-251215` 与 `https://ark.cn-beijing.volces.com/api/v3`；构造校验非空 |
| 稠密维度 | `config.ini` → `[embedding] dimensions` | 须等于 `sources/documents/vector_schema.py` 的 `DENSE_DIM`（1024），否则初始化报错；稀疏向量恒随多模态请求返回 |
| 单次请求超时 | `config.ini` → `[embedding] timeout_seconds` | 传给 `arkruntime.Ark(...)` 客户端（默认 60 秒） |
| 批内并发 | `config.ini` → `[embedding] max_workers` | 豆包多模态接口一次请求只处理一条文本（同时返回该条的稠密与稀疏向量），批量按条并发（默认 8） |
| 查询编码缓存 | `config.ini` → `[embedding] query_cache_size` | 单条查询文本编码的 LRU 缓存条数（默认 256；0=禁用）；命中时不调 SDK；批量写入不查不写缓存；返回值为新 list/dict 与缓存隔离 |
| API Key | `.env` → `RAG_EMBEDDING_API_KEY`（`[embedding] api_key` 可覆盖） | 缺省回退 `RAG_ARK_API_KEY`；两者皆空时编码一步抛错 |

> `[rerank]` 配置段与重排客户端已随 2026-12-15 去掉重排层一并删除。

### 4) 入库切分（`sources/documents/document_processor.py`）

| 参数 | 改哪里 | 说明 |
| --- | --- | --- |
| 父/子块大小与重叠 | `config.ini` → `[retrieval] parent_chunk_size / child_chunk_size / parent_overlap / child_overlap` | 改后需重建知识库才生效到存量 |
| 父块切分策略 | `config.ini` → `[retrieval] parent_split_strategy`（semantic / recursive） | semantic 失败自动回退 recursive |
| Markdown 结构切分扩展名 | `sources/documents/document_processor.py` → 常量 `STRUCTURAL_EXTENSIONS` | 目前 .md/.markdown |
| 递归切分分隔符 | `sources/documents/edu_text_spliter/edu_chinese_recursive_text_splitter.py` 内部分隔符表 | 尾部保留 `""` 字符级兜底勿删 |
| 父子块承载结构 | `sources/documents/document_processor.py`（普通 dict：`parent_id`/`parent_content`） | 2026-12-15 起移除 LlamaIndex 中转层，父子切分逻辑与字段不变 |

### 5) 通用 LLM 客户端（`pipeline/llm_client.py`，评估裁判缺省回退）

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
| `RAG_MINIO_ACCESS_KEY` / `RAG_MINIO_SECRET_KEY` | sources/documents/minio_client |
| `RAG_ARK_API_KEY` | sources/documents/edu_document_loaders/edu_vlm_ocr（豆包视觉 OCR）；pipeline/embedding_client 与 pipeline/llm_client 的密钥缺省回退 |
| `RAG_EMBEDDING_API_KEY` | pipeline/embedding_client（豆包向量模型；缺省回退 `RAG_ARK_API_KEY`） |
| `RAG_LLM_API_KEY` | pipeline/llm_client（缺省回退 `RAG_ARK_API_KEY`） |
| `RAG_ADMIN_API_KEY` | api/admin（内部管理接口 Bearer 校验；为空时 fail-closed 全拒 /api/*，含本体管理端点） |
| `RAG_METADATA_API_TOKEN` | sources/ontology/metadata_client（本体平台工作区模型接口的 Bearer 令牌，登录态 JWT 约 12 小时过期；缺失或过期时同步在拉取一步以鉴权失败结束） |

> `[postgres]` 段与 `RAG_PG_PASSWORD`、`[rerank]` 段、`[embedding] tei_dense_url / hybrid_url` 已随 2026-12-15 改造删除；参考项目口径残留的 `candidate_m` 已于 2026-08-27 从 `config.ini` 与 `base/config.py` 一并清除（最终条数由调用方传入的 top_k 决定）。

### 8) 溯源字段（检索 `records[].metadata`）

| 字段 | 含义 | 反查路径 |
| --- | --- | --- |
| `chunk_id` | 触发该父块入选的**子块主键** | Milvus `text_rag` 库 `chunks` 集合的 `chunk_id` 行 → 同行的 `doc_id` / `parent_id` |
| `parent_id` | 返回内容所属父块 | `text_rag.chunks` 按 `parent_id` 可拉出同父块全部子块 |
| `doc_id` / `object_key` / `title` | 来源文档标识、MinIO 对象键、文档标题 | 文档账本集合 `text_rag.ledger`（`id`=doc_id）→ MinIO `{knowledge_id}/{doc_id}/{文件名}` |
| `content_hash` | 命中子块文本哈希 | 校验返回文本与集合记录是否同一版本（重建后有用） |
| `knowledge_id` / `source` | 知识库隔离标识 | — |
| `score_source` | 分数体系标记，见下节 | — |

> 过程溯源（两路召回明细/阈值淘汰名单）目前仅有汇总日志，**尚不可查**；评估与改造方案见 `../References/检索链路可溯源性评估.md`。

### 9) 分数体系（检索 `records[].score`）

| 路径 | score 含义 | `metadata.score_source` |
| --- | --- | --- |
| 融合分归一化（唯一路径，无重排层） | 混合检索融合分**按本批最高分归一化**到 0~1 的相对分，仅本次请求内可比 | `fusion_normalized` |

> 融合分原始尺度不满足调用方的 0~1 契约（weighted 权重和可 >1，RRF 约 1/(k+rank)），因此归一化前先按融合分排序，再归一化并逐条阈值过滤。默认 `fusion_strategy=rrf`。本体检索（`search_ontology`）沿用同一口径与同一组常量。

## 当前进度

- ✅ 目录骨架 + 基础层（config / logger / embedding_client）
- ✅ 复用加载器、切分器
- ✅ `document_processor.py`、`vector_store.py`、`sync_service.py`
- ✅ **父块语义切分上线**（2026-08-25）：`parent_split_strategy=semantic`（config.ini 可切回 `recursive`）。语义段→相邻贪心合并至 `parent_chunk_size`→超长段递归兜底；模型/依赖不可用自动回退纯递归，入库链路不中断
- ✅ **混合检索层修复与动态 IVF**（2026-08-26）：`WeightedRanker` 接通 config 权重（原硬编码）；IVF 参数 `ivf_auto=true` 动态计算——nlist≈4√N（每簇≥10点保护、4096 硬顶），nprobe≈15%nlist 查询期动态取（60s 缓存）；存量索引偏差 >3× 告警，`rebuild_ivf_index()` 显式重建（现库已从 nlist=10 重建至 93）；兼容 pymilvus 新版 `hybrid_search(rerank=...)` 参数改名。真实查询冒烟通过
- ✅ **Markdown 结构切分路由**（2026-08-26）：`.md/.markdown` 父块优先按 ATX 标题层级切段（代码围栏内 `#` 不误判，标题归属所在段），相邻段贪心合并至 `parent_chunk_size`，超长段递归兜底，无标题回退语义路径——修复相对参考项目丢失的 MarkdownTextSplitter 路由。HTML 因加载器剥离标签暂不支持结构切分（已知限制）
- ✅ **DRM 毒化文本层治理 + 全量重建**（2026-08-26）：10 份国标 PDF 以「渲染 OCR + 语义切分」重新入库 → 账本 10/10 ingested，chunk_map 与 Milvus 均为 **898** 分块。干净文本使语义段粒度恢复正常（如物流术语 22310 碎段→1444 正常段）
- ✅ **端到端联调通过**（2026-08-25）：首轮 10 份国标 PDF 入库验证同步闭环（该批语料后于 2026-08-26 因毒化治理全量重建）
- ✅ **rag_system.py 检索编排上线**（2026-08-26）：对齐设计文档 §6.1/§7.2——策略选择（`query_rewrite_strategy` 开关，LLM 401/超时自动回退直接检索）→ BGE-M3 编码 → Milvus 混合检索（knowledge_id 隔离 + metadata_condition 白名单过滤）→ 子块按 parent_id 去重父块 → TEI 重排（失败回退融合分序）→ top_k 截断 + score_threshold 过滤，输出 Dify records 结构。与参考项目差异：答案生成归 Dify（本服务只检索），新增 `llm_client/prompts/strategy_selector` 三模块；真实链路冒烟通过（9 候选→5 父块→top3，0.90s）
- ✅ **检索力学抽离 searcher.py**（2026-08-27）：编码+混合检索胶水、父块去重、重排打分从 rag_system 移入 `searcher.py` 门面（单例），分层变为 `api → rag_system(策略/契约) → searcher(检索力学) → {embedding_client, vector_store}`；api 层与 RAGAS 评估可复用「无策略纯检索」。Milvus 连接/建表仍归 vector_store 独占。行为回归一致（9 候选→5 父块→top3，0.40s）
- ✅ **hybrid_search 迁入 searcher + 配置速查表**（2026-08-27）：`vector_store.py` 收敛为纯存储层（连接/建表/索引维护/写入删除，删去查询期参数与 WeightedRanker），`hybrid_search` 连同查询期 nprobe 动态计算与 60s 缓存移入 `searcher.py`，融合权重/IVF 开关由 searcher 自读 Config；度量方法当时提为代码常量 `vector_schema.METRIC_TYPE`（同日随「检索调参全量配置化」改为 `config.ini [retrieval] metric_type`，该常量已不存在）。新增 README「配置速查表」章节：逐参数给出 config.ini 字段 / .env 变量 / 代码常量的修改位置，标注 candidate_m、tei_dense_url 为无消费方的遗留预留字段。真实链路回归一致（9 候选→5 父块→top3）
- ✅ **检索调参全量配置化**（2026-08-27）：索引类型（FLAT/IVF_FLAT/IVF_SQ8/IVF_PQ/HNSW）、度量方法（IP/COSINE/L2）、粗排融合策略（weighted/RRF+rrf_k）、PQ 与 HNSW 专属参数全部进 `config.ini [retrieval]`，代码零硬编码（`vector_schema.build_dense_index/build_dense_search_param` 按配置分家族构造建索引与查询期参数；`searcher._fusion_ranker` 双策略）；`rebuild_ivf_index()` 更名 `rebuild_dense_index()` 并扩展「现存索引类型/度量 vs 配置」一致性告警。调参流程：改 config.ini → 重启（新库直接生效）或调 rebuild_dense_index()（存量生效）→ 冒烟对比。真实链路回归一致
- ✅ **查询改写 LLM 切换火山方舟 DeepSeek-V4-Flash**（2026-08-27）：`[llm]` 从 DashScope qwen-plus 迁移至方舟接入点 `ep-20260819103820-n5lwr`（北京 region，OpenAI 兼容 `/chat/completions`）。API Key 复用方舟账号级 Key：`RAG_LLM_API_KEY` 缺省时回退 `RAG_ARK_API_KEY`（与豆包 OCR 同账号），`.env` 无需新增条目
- ✅ **调参链路健壮性加固**（2026-08-27，修复调参流程审查发现的 8 项问题）：
  1. **索引错配不再"暂走存量索引"却发新参数**——新增 `[retrieval] index_mismatch_action`：`fail_fast`（默认）启动抛 `DenseIndexMismatchError` 拒绝服务，`use_existing` 则由 `searcher._query_index()` 读 `vector_store.effective_dense_index()` 按**存量索引真实类型/度量**构造查询参数（60s 缓存），杜绝向旧 IVF 索引发送 `ef` + `COSINE` 触发 Milvus mismatch；
  2. **重建先校验、失败回滚**——`vector_schema.validate_dense_params` 全量校验 metric 枚举、`pq_m` 整除 1024、`pq_bits`/`hnsw_m`/`efConstruction`/`nlist` 区间与 `nprobe ≤ nlist`，非法配置在删旧索引**之前**报错；新索引创建失败自动用旧参数原样回滚并重新 `load()`；
  3. **降级分数满足 Dify 0~1 契约**——重排失败时融合分先重新排序再按最高分归一化，`metadata.score_source` 区分 `rerank`/`fusion_normalized`；`score_threshold` 改为逐条过滤（不再首个低分即 break 丢掉后续合格片段）；
  4. **重排响应格式异常也降级**——`index`/`score` 解析移入 `_parse_rerank_items`，返回字典/缺字段/类型不符统一回退融合分，不再打断检索；
  5. **子查询召回预算生效**——每路 `⌈limit ÷ 子问题数⌉`，合并按 chunk id 去重取最高分并恢复全局降序（原每路固定 1 条，导致 `recall_ratio` 失效且 `top_k=5` 拿不满）；
  6. **硬编码调参项全部配置化**——`ivf_list_scale`/`ivf_points_per_list`/`ivf_max_nlist`/`nprobe_ratio`/`ivf_stale_factor`/`nprobe_cache_seconds`/`max_sub_queries`/`[rerank] timeout_seconds`；
  7. **Config fail-fast**——枚举拼错与数值越界初始化即报错；
  8. **残留清理**——`candidate_m` 从 config.py 删除，`vector_store`/`searcher` 文件头与 README 中已不存在的 `vector_schema.METRIC_TYPE` 说法修正；手动 IVF 模式重建返回的 nprobe 改与查询期口径一致。
  测试从 3 项扩到 44 项（新增索引构造/metric/参数校验、错配阻断与重建回滚、重排异常降级、分数归一化与阈值过滤、子查询预算、Config 校验）；真实链路回归一致（9 候选→5 父块→top3），错配阻断与重排降级已在真实 Milvus/服务上冒烟验证
- ✅ **api/retrieval.py Dify 协议层上线**（2026-08-27）：`POST /retrieval` + `GET /healthz`（设计文档 §3/§8.1）——Bearer 鉴权（`.env RAG_API_KEY`，未配置 fail-closed 全拒；错误码 1001 头格式 / 1002 鉴权失败 / 2001 知识库不存在，内部异常兜底 1000 且不泄露细节）；请求体 pydantic 全校验（top_k 1~100、score_threshold 0~1、metadata_condition 比较符与取值形状配对校验，非法即 422）；响应硬约束组装（content/score/title/metadata 四元组必在、score 含 NaN/Inf/越界钳制到 0~1、metadata 绝不为 null、无结果精确 `{"records": []}`）；检索端点同步 `def` 走线程池（LLM 策略选择与重排为秒级阻塞调用），启动 lifespan 连接 Milvus 并确保集合就绪（fail-fast）。**过滤契约下沉**：metadata_condition → Milvus 表达式翻译独立为 `core/filters.py`（支持 Dify 结构化条件 and/or 分组括号防越界 + 平坦字典兼容；比较符全集 `= != > >= < <= in not in`，否定路径经真实 Milvus 验证），`rag_system.FILTERABLE_FIELDS` 兼容再导出。真实链路冒烟通过（0.99/0.98/0.97 rerank 分、溯源四元组完整、`doc_id !=` 剔除整档）
- ✅ **api/admin.py 内部管理接口上线**（2026-08-27）：设计文档 §8.2/§8.3 全量落地——知识库登记（upsert）、文档上传（落 MinIO `{kb_id}/{doc_id}/{文件名}` + 账本登记 pending + 自动登记知识库行满足外键）、状态查询（列表/单档）、删除（先删 MinIO 源对象再清账本后删向量，堵住「源头还在却被清账」的复活窗口，各步幂等可重试）、整库重建（改写 etag 为 `__reindex__` 哨兵，复用同步链路「指纹不符→§5.4 清库重建」路径，零新增管线）、手动触发同步（`_SYNC_LOCK` 防本进程双跑）；`POST /api/eval` 占位 501（rag_evaluate 未迁移）。统一信封 `{"code","message","data"}`（成功 0/失败=HTTP 码），pydantic 校验错误经处理器转信封；鉴权走独立 `RAG_ADMIN_API_KEY`（router 级依赖，fail-closed，与检索密钥分离）；上传/重建投递 `sync_once` 后台线程后立即返回，进度轮询状态端点。新增 `[app] admin_port / admin_api_key` 配置与 `.env RAG_ADMIN_API_KEY` 模板；依赖新增 `python-multipart`。测试 15 项（鉴权 fail-closed/信封结构/上传投递与对象键规范/删除顺序/重建范围/409 冲突/501 占位/lifespan 接线），全套 85 项通过
- ✅ **rag_evaluate RAGAS 评估闭环上线**（2026-08-31，设计文档 §9）：`rag_evaluate` 四模块落地——`eval_records`（§9.2 评估集契约：pydantic 记录模型 + 指标白名单 + 字段覆盖校验）、`langchain_bridge`（项目 `LLMClient`/`EmbeddingClient` 适配为 ragas 可消费的 Langchain `BaseChatModel`/`Embeddings`，HTTP 栈仍走项目统一 requests，不新增 openai SDK 调用路径）、`ragas_evaluator`（`autofill_contexts` 经生产检索链路自动补全上下文、ragas 四指标执行、报告组装——NaN→null、aggregate 均值 + per_record 对齐、被剔除指标与降级说明入 meta.notes）、`eval_jobs`（后台线程 + `_EVAL_SLOT` 单飞互斥 + 报告原子落盘 `[eval] report_dir`，重启后回读）。admin `POST /api/eval`（提交即返回 report_id，重复触发 409）+ `GET /api/eval/{report_id}`（轮询状态/报告，id 正则校验防路径穿越）替换占位 501。新增 `[eval]` 配置段（report_dir / max_records / RunConfig 透传四项）；依赖新增 `ragas`（锁 0.2 线；其 langchain 家族传递依赖无上界而源码 import langchain-community 0.3.x 专属模块，langchain 1.x 下 import 即碎——实测后经 `[tool.uv] constraint-dependencies` 锁 0.3 线组合，websockets 随 langsmith 降至 16.1.1）。兼容性验证：真实 ragas + 桥接层假 LLM 跑通 faithfulness 端到端（裁判 JSON 正确解析得分 1.0）。测试 19 项（契约/覆盖降级/桥接/报告组装/NaN/autofill/作业生命周期/落盘回读/穿越拒绝/admin 三端点），全套 107 项通过
- ✅ **storage（MinIO / Milvus 账本）**
- ✅ **mcp_server.py MCP 门面上线**（2026-08-27，调研文档 §4 行动项）：官方 SDK `mcp[cli]` 2.1（FastMCP 已更名 `MCPServer`，requirements 锁 `>=2.1,<3`），stdio / sse / streamable-http 三传输按 `config.ini [mcp]` 启动（默认 sse:8800，端点 `/sse`）。工具面 4 个：`search_knowledge`（完整四元组输出——不学火山砍掉 score/title/metadata；`doc_id` 可限定单文档）、`list_documents`（账本最小字段集）、`get_document_status`（按 doc_id，新增 `postgres_client.get_document_by_id`）、`health`。工具内 catch-all 转结构化 `{"error": ...}` 让模型自我纠正（MCP 层特有，HTTP 层不受影响）；同步工具由 SDK 自动入线程池，Milvus 首用懒连接幂等。无传输层鉴权（可信内网定位，公网需前置网关）。真实协议冒烟通过：SSE 握手 + list_tools 4 工具 + 真库检索（0.99/0.98 rerank 分、溯源完整）+ list_documents 10/10 ingested。测试 9 项，全套 94 项通过
- ✅ **撤除 Dify 外部知识库 /retrieval 协议层**（2026-08-27 产品决策：仅走 MCP 门面）：删除 `api/retrieval.py` 及其 13 项协议测试；连带清理其专属配置——`[app] port / api_key`（`RAG_API_KEY` 进出 `.env`）与 `valid_knowledge_ids` 白名单（`Config.VALID_KNOWLEDGE_IDS` / `_parse_list`，唯一消费方即协议层）；检索核心与 `core/filters` 过滤契约不受影响（MCP `search_knowledge` 的 `doc_id` 过滤仍走它），admin / MCP 正常。检索对外能力从此只经 `mcp_server.py`
- ✅ **迁移为完整 uv 项目**（2026-08-31）：`requirements.txt` 收编进 `pyproject.toml`（约束语义不变，注释里的踩坑记录随迁），生成 `uv.lock`（151 包闭包）与 `.python-version`（3.12 锚）；`[tool.uv] package=false` 应用模式 + `link-mode=copy`（缓存与 venv 跨盘）。torch 走 PyTorch 官方 CPU 源（`[[tool.uv.index]] pytorch-cpu` 显式源）锁 `2.5.1+cpu` 与现役构建一致；`requires-python` 锁 `>=3.12,<3.13`（实测组合前提）。pytest 进 `[dependency-groups] dev`。**顺带修正两处历史遗留**：`langchain-community` 全代码库无 import（装上反牵入未验证的 langchain-classic 链）予以移除，加载器/切分器实际只需 `langchain-core` + `langchain-text-splitters`；sympy 回落到 torch 2.5.1 官方 pin 的 `1.13.1`（旧环境 1.14.0 属越权安装）。日常命令全部 `uv run` 化（见快速开始）；迁移范围 68 项单测全绿
- ✅ **账本连接池 + 批量回填与同步 pending 恢复**（2026-08-31）：`postgres_client` 改 `ThreadedConnectionPool`（1~10）懒初始化连接池（`_connection` 上下文借还，`putconn` 自动回滚残留事务），chunk_map 回填改 `execute_values` 单事务批量（`CHUNK_MAP_BATCH_SIZE=1000`，每文档 N 次建连/事务收敛为 1 次）；`sync_once` 重试分支扩为 `pending`/`failed`——`pending` 覆盖进程硬退出遗留的未完成入库（upsert 落账后、标记 ingested 前被硬杀的文档下一轮自动清旧重建），admin 上传路径随之少一次哈希比对下载。已知边界两条记录于「已知问题与处理记录」（池耗尽即报错、跨进程并发可能重复入库）。新增 `tests/test_postgres_client.py` 与 pending 重试用例，全套 88 项通过

- ✅ **本体元数据检索上线（开发完成，待联调）**（2026-12-14）：数据源是本体管理平台的工作区模型接口（非导出 yaml）。新增 `ontology/` 包 17 个模块——配置与平台接口客户端、工作区模型索引与引用完整性校验（7 类错误拒绝入库 / 6 类警告）、表达式渲染原语、七类元素的可读全文与编码文本渲染（定义的全部字段都进全文，未专门渲染的与嵌套结构里的未知字段保真输出）、Milvus 本体集合存储层（字段 / 索引一致性校验，与文档库共用 `core/hybrid_search.py`）、检索单元构建（按 UTF-8 字节校验长度）、同步编排（快照哈希变更检测、画布坐标不触发重建、任一步失败先记账再抛出）、检索编排（按父元素去重后重排）。账本新增 `ontology_model` / `ontology_element` 两表（`storage/postgres_ontology.py`）。对外：MCP 门面新增 `search_ontology` / `list_ontology_elements` / `get_ontology_element` 三工具（共 7 个）；管理接口新增 `/api/ontology/*` 四端点，信封与鉴权判定抽到 `api/envelope.py`。存储主机 150 同时部署了 Milvus 可视化组件 Attu（见 `../References/RAG存储组件部署记录.md` 第六节）。测试全套 384 项通过（全替身，对外连接为 0）。**真实链路未验证**，上线前须解除「已知问题」首条列出的四项阻塞（2026-12-15 已完成真实联调，见下）
- ✅ **真实库渲染校准 + 本体联调通过**（2026-12-15）：按真实平台响应（修订 24，507 元素：22 实体 / 360 属性 / 29 关系 / 59 规则 / 22 动作 / 15 函数）校准渲染——条件项二元结构、表达式「公式 + 引用明细」、决策表可读渲染（2252 字 JSON → 507 字可读文本）、元素顶层 `id` 不进全文、嵌套未知字段保真（注入检查 139/139 无丢失）；补齐嵌套未知字段与决策表可读渲染。真实联调：本体平台拉取 → 校验 0 错误 13 警告 → 编码 507 元素（8 批 13.9 秒）→ 写 Milvus；二次同步变更检测跳过；语义检索、精确列举、元素详情、管理端点与 MCP 三工具均正常。测试 423 项通过
- ✅ **向量模型接入火山方舟豆包**（2026-12-15）：`doubao-embedding-vision-251215` 经 `arkruntime` SDK 多模态向量接口（`/embeddings/multimodal`，稠密 1024 + 稀疏恒开）；`core/embedding_client.py` 重写——一次请求只产一个向量、批量逐条并发（`[embedding] max_workers`）、客户端 L2 归一化、Response 校验（维度 / 稀疏非空 / 零向量）与双检锁惰性客户端；`config.ini [embedding]` 改为 model / base_url / dimensions / timeout_seconds / max_workers / api_key，`.env` 新增 `RAG_EMBEDDING_API_KEY`（缺省回退 `RAG_ARK_API_KEY`），删除 BGE 的三个地址字段。真实密钥验证维度 / 归一化 / 保序 / 并发 / 失败路径；同步编排真实链路 507 元素分 8 批 13.9 秒。测试 442 项通过
- ✅ **去掉重排层**（2026-12-15，产品决策）：无重排模型资源后不再保留重排服务——`core/searcher.py` 删 HTTP 重排与解析、`core/rag_system.py` 与 `ontology/retriever.py` 只保留融合分路径，`score_source` 恒为 `fusion_normalized`（`rerank` 常量删除）；删除 `[rerank]` 配置段与 `[ontology] rerank_enabled`。测试 435 项通过
- ✅ **本体账本迁到 Milvus**（2026-12-15，去 PostgreSQL 第一步）：新增 `ontology/ledger.py`——账本集合 `rag_ontology_ledger`（每项目一行：修订号 / 状态 / 快照哈希 / 错误信息，不存快照原文；带 2 维占位向量 `placeholder_vector` 满足 Milvus 集合必须有向量字段的约束；读操作强一致）；元素精确查询（列举 / 详情）改走元素集合标量查询、不再依赖账本表；`ontology/indexer.py` 变更检测比对账本行 `content_hash`；失败先标记再抛出。真实联调：`rag_ontology` 507 行、`rag_ontology_ledger` 1 行，二次同步 skipped，管理端点 200，MCP 三工具正常；清理测试残留后确认。测试 443 项通过
- ✅ **文档库账本迁到 Milvus（去 PostgreSQL 完成）**（2026-12-15，第二步）：新增 `storage/document_ledger.py`——文档账本集合 `rag_document_ledger`（16 字段：文档行 `kind=document` 每文档一行：状态 / ETag 指纹 / 分块数 / 错误信息；知识库行 `kind=knowledge`；带 2 维占位向量；`knowledge_id`/`kind` INVERTED 标量索引；默认强一致）；`storage/doc_ids.py` 承接 `stable_doc_id`；`core/sync_service.py`、`api/admin.py`、`mcp_server.py` 改用文档账本，`chunk_map` 表取消（分块信息在 `rag_chunks` 字段里）；删除 `storage/postgres_*` 四模块、`psycopg2-binary` 依赖、`[postgres]` 配置段与 `RAG_PG_PASSWORD`。文档状态机语义与旧 PG 账本一致。真实联调：上传测试 Markdown 文档 → `added=1`（2.6 秒）→ 账本行 `ingested` / 分块数正确 → 二次同步无变化 → MCP `list_documents`/`get_document_status` 与管理端点正常 → 删除后账本标 `deleted`、`rag_chunks` 查询 0 行；测试对象与账本行已清理。测试 458 项通过
- ✅ **全链路迁 `MilvusClient` + AUTOINDEX + 服务端父块分组**（2026-12-15，简化改造第一批）：`core/vector_store.py`、`core/hybrid_search.py`、`core/searcher.py`、`core/rag_system.py` 全部改用 `MilvusClient`（删 ORM 与 `rerank`/`ranker` 兼容垫片、删 `flush()` 调用与 `get_collection()`）；稠密索引固定 `AUTOINDEX`（metric 可配）+ 稀疏 `SPARSE_INVERTED_INDEX+IP` + `knowledge_id`/`doc_id` 标量 INVERTED；检索按 `parent_id` 走 Milvus 服务端 `group_by_field` 分组（每父块 1 条）；删除整套索引家族调参/动态 nlist·nprobe/错配处置/重建回滚/过期告警与 16 个 `[retrieval]` 配置项；`metric_type` 枚举校验收进 `Config`。真实库：`rag_chunks` 重建（空集合）后确认为 AUTOINDEX + 两个 INVERTED 索引。测试 469 项通过
- ✅ **本体侧迁 `MilvusClient` + AUTOINDEX + 服务端父元素分组**（2026-12-15）：`ontology/store.py` 改 MilvusClient（`create_schema` + `IndexParams` 固定索引、字段/索引一致性 fail-fast、标量索引幂等补建）；`ontology/config.py` 删 6 个索引调参项；`ontology/retriever.py` 传 `group_by_field="parent_id"` 并删客户端去重；`core/vector_schema.py` 删本体不再用的索引校验/构造函数（`validate_dense_params` 等）。真实库 `rag_ontology` 重建索引为 AUTOINDEX/IP（507 行保留），新检索/列举/详情验证通过。测试 466 项通过
- ✅ **移除 LlamaIndex 中转层**（2026-12-15）：`core/document_processor.py` 改普通 dict 承载父子块（父子切分、id 规则、输出字段不变）；`pyproject.toml`/`uv.lock` 移除 `llama-index-core` 及其独占传递依赖；新增 `tests/test_document_processor.py`。测试 471 项通过
- ✅ **检索调整 + 账本 partial_update + 哈希合一**（2026-12-15）：默认融合策略改 `rrf`（k=60，`weighted` 可切回）；子查询多路并发（线程池、保序、异常上抛）；`searcher.search` 编码失败改为抛错（MCP 转 `{"error"}`）；`[embedding] query_cache_size` 单条查询 LRU 缓存；文档账本 `update_document_etag`/`mark_document_status`/`delete_document_rows` 改 `upsert(partial_update=True)`（merge 模式只写变更字段，真实库验证通过）；新增 `base/hashing.py` 统一三处 SHA-1 实现。测试 483 项通过
- ✅ **多项目本体支持**（2026-12-15）：`[ontology] project_ids` 多值（旧 `project_id` 兼容）；`ontology/indexer.py` 逐项目同步（单项目失败只记该项目账本并继续其它项目）；账本 `list_elements`/`get_element` 支持跨项目与歧义报错；`OntologyRetriever` 默认 `model_id in [全部项目]`、`project_id` 可选过滤；MCP 三工具新增 `project_id` 参数；`/api/ontology/model` 聚合返回 `{projects, count}`（可带 `project_id` 单项目）、元素端点加 `project_id`；列举与检索结果带 `model_id`；元素契约校验拆出 `ontology/element_contract.py`。真实库多项目表达式/端点验证通过。测试 509 项通过
- ✅ **运维：Milvus WebUI 端口开放**（2026-12-15）：150 的 `/opt/milvus/docker-compose.yml` 9091 绑定 `127.0.0.1` → `0.0.0.0`（改前备份），重建 `milvus-standalone` 后 150 本机与内网其他机器访问 `http://192.168.1.150:9091/healthz`、`/webui/` 均 200；150 的 ufw 未启用（同网段可访问，WebUI 无鉴权）
- ✅ **本体入库范围收窄为规则/动作/函数 + MCP 工具面收敛**（2026-12-15，用户范围修正）：`[ontology] indexed_element_types = rule,action,function`（必填配置，可入库三类内校验）；同步仍解析并校验完整工作区模型（引用完整性），只对已入库类型单元化/编码/入库，账本 `element_count` 记实际入库数（真实库 **96** = 规则 59 + 动作 22 + 函数 15，集合行数 507 → 96）；检索侧 `element_type` 校验收窄到已入库类型，去掉本体按父元素分组（不再传 `group_by_field`）；MCP 撤除 `list_ontology_elements` 与 `get_ontology_element`，只保留 `search_ontology`（共 5 个工具）；管理端点 `/api/ontology/elements`、`/{ref_code}` 保留且校验收窄。真实库强制同步 96 行验证通过（`search_ontology` 返回 rule/action/function + 完整 `content`/`payload`；`/api/ontology/elements?element_type=entity` → 400）。测试 510 项通过
- ✅ **Milvus 按知识库分库 + 本体按项目独立 collection 物理隔离**（2026-12-15）：拆两个 Milvus database——`aquilair_data_rag`（本体：每项目独立集合 `elements_<项目ID规范化>`，如 `elements_01a19ac6_4c5f_7000_8c2d_4cfe7158ca8f`；共享模型账本 `ledger`）与 `text_rag`（文档：`chunks` + `ledger`）；配置合并为 `[ontology] database_name / collection_prefix / default_project_id` 与 `[milvus] database_name = text_rag / collection_name = chunks`；本体侧客户端独立连接本体 database（store 自建客户端、ledger 用本体配置）。**检索改为默认单项目**：`search_ontology` 不传 `project_id` 只查 `default_project_id`（缺省取 `project_ids` 首项），不再默认跨项目混检；同步逐项目 ensure 各自集合；新增 `DELETE /api/ontology/projects/{project_id}`（仅限已移出配置的项目，删集合 + 账本行）；MCP instructions/工具说明动态列出默认与可选项目。真实库迁移完成：创建两个 database 与新集合 → `force` 重新同步 96 行（规则 59 / 动作 22 / 函数 15）→ 检索/列举/详情/管理端点验证通过 → 删除旧 `rag` 库（含四个旧集合）。测试 541 项通过

## 快速开始（骨架验证）

```bash
# 1. 设置敏感连接参数：复制 .env.example 为 .env 并填入真实值
#    （.env 已被 .gitignore 忽略；同名环境变量可临时覆盖 .env 值）

# 2. 安装依赖（按 uv.lock 精确复现；升级用 uv lock --upgrade）
uv sync

# 3. 验证向量模型连通（真实调用豆包，产生少量 API 调用；需 .env 已配 RAG_EMBEDDING_API_KEY 或 RAG_ARK_API_KEY）
uv run -m pipeline.embedding_client

# 3b. 验证本体配置与渲染效果（不连平台、不写库）
uv run -m sources.ontology.config          # 打印 [ontology] 段解析结果（令牌只报是否已配置）
uv run -m sources.ontology.flatten         # 打印通用 JSON 扁平化渲染示例（编码文本）
uv run -m sources.ontology.elements        # 用内置示例模型打印入库三类的编码文本

# 4. 启动服务
uv run mcp_server.py                       # MCP 检索门面（默认 sse:8800，端点 /sse）
uv run -m api.admin                        # 内部管理接口（8001）
uv run -m sources.documents.sync_service --forever      # MinIO→Milvus 同步轮询

# 5. 首次同步本体元数据（需 .env 已配 RAG_METADATA_API_TOKEN 与向量密钥；平台令牌约 12 小时过期）
curl -X POST -H "Authorization: Bearer <RAG_ADMIN_API_KEY>" http://127.0.0.1:8001/api/ontology/sync
curl -H "Authorization: Bearer <RAG_ADMIN_API_KEY>" http://127.0.0.1:8001/api/ontology/model

# 6. 系统总览与 HTTP 检索（均挂管理鉴权；返回统一信封）
curl -H "Authorization: Bearer <RAG_ADMIN_API_KEY>" http://127.0.0.1:8001/api/system/overview
curl -X POST -H "Authorization: Bearer <RAG_ADMIN_API_KEY>" -H "Content-Type: application/json" \
  -d '{"query":"冷链温度要求"}' http://127.0.0.1:8001/api/search/knowledge
curl -X POST -H "Authorization: Bearer <RAG_ADMIN_API_KEY>" -H "Content-Type: application/json" \
  -d '{"query":"出库动作做什么"}' http://127.0.0.1:8001/api/search/ontology
```
