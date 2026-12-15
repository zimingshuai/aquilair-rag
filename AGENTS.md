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
| `rag_qa/core/document_processor.py` | 文档加载/切分/父子块 | `core/document_processor.py`（✅ 完成：LangChain 加载器 + LlamaIndex 节点编排 + 语义/Markdown 结构/递归切分路由） |
| `rag_qa/core/vector_store.py` | Milvus 存储 + 混合检索（参考项目含重排，本项目重排层已去掉） | 拆分为三模块（✅ 完成）：`core/vector_store.py`（纯存储：连接/建表/索引/写删）+ `core/searcher.py`（检索力学：混合检索/父块去重）+ `core/vector_schema.py`（Schema/索引参数/校验） |
| `rag_qa/core/rag_system.py` | 检索编排 | `core/rag_system.py`（✅ 完成；差异：答案生成归 Dify，本服务只检索；新增策略改写调度与 records 组装） |
| `rag_qa/core/strategy_selector.py` / `query_classifier.py` / `prompts.py` | 检索策略选择/查询分类/提示词 | ✅ 已迁移：`core/strategy_selector.py`（LLM 四策略选择，query_classifier 并入）+ `core/prompts.py` + `core/llm_client.py` |
| `rag_qa/edu_document_loaders/` | 加载器（PDF/Word/PPT/图片 OCR） | `edu_document_loaders/`（已复用；OCR 统一走 `edu_vlm_ocr.py` 豆包视觉） |
| `rag_qa/edu_text_spliter/` | 切分器（中文递归/模型切分） | `edu_text_spliter/`（已复用；另加 `edu_markdown_structure_splitter.py` 结构切分） |
| `rag_qa/rag_evaluate/ragas_evaluate.py` | RAGAS 评估 | ✅ 已迁移：`rag_evaluate/` 四模块（eval_records 契约 / langchain_bridge 适配 / ragas_evaluator 执行+报告 / eval_jobs 作业+落盘），admin `POST /api/eval` + `GET /api/eval/{id}` 后台作业。ragas 锁 0.2 线 + langchain 家族 0.3 线约束（详见 README「1d) RAGAS 评估」） |
| `mysql_qa/` | MySQL + BM25 问答（旧方案） | 不迁移，仅参考 |

## 2. 当前架构（分层与入口）

```
api/admin.py（管理接口 :8001，含 api/ontology.py 本体端点）、mcp_server.py（MCP 门面 :8800）
        ↓                                                        ↓
core/rag_system.py      文档库检索编排：策略选择 → 召回调度 → records 组装
ontology/retriever.py   本体检索编排：过滤 → 混合召回 → 按父元素去重 → 融合分排序
        ↓                                                        ↓
core/searcher.py        检索力学              ontology/store.py（本体集合存储层）
        ↓                                 ↓
core/hybrid_search.py   共享混合检索执行与融合分归一化（文档库与本体集合共用）
        ↓                                 ↓
core/embedding_client.py            core/vector_store.py（文档库集合，纯存储）
storage/（minio_client、document_ledger 文档库账本、doc_ids）    core/filters.py（过滤翻译）
ontology/ledger.py      本体账本（Milvus 集合 rag_ontology_ledger）

ontology/indexer.py     本体同步编排：平台接口拉取 → 变更检测 → 校验 → 单元化（ontology/elements.py）
                        → 分批编码 → 写 Milvus → 写 Milvus 账本（全量替换，无事务：失败先标记再抛出）
```

- **对外检索只走 MCP 门面**（`mcp_server.py`，7 工具）：文档库 4 个（`search_knowledge` / `list_documents` / `get_document_status` / `health`）+ 本体元数据 3 个（`search_ontology` / `list_ontology_elements` / `get_ontology_element`）。Dify `/retrieval` 外部知识库协议层已于 2026-08-27 撤除，连带清理了 `[app] port/api_key` 与 `RAG_API_KEY`。
- 三个入口进程：`mcp_server.py`（stdio/sse/streamable-http）、`api/admin.py`（知识库/文档运维 + 本体元数据运维，鉴权密钥 `RAG_ADMIN_API_KEY`，为空 fail-closed；信封与鉴权判定在 `api/envelope.py`）、`core/sync_service.py`（30s 轮询 + admin 触发式同步）。本体元数据没有轮询同步，只经 `POST /api/ontology/sync` 触发。
- 测试：`uv run pytest`（当前 458 项全绿；全部用替身，不连真实服务）。

## 3. 已确定的关键技术决策

- **向量库**：Milvus standalone v3.0.7（`192.168.1.150:19530`，库 `rag`；2026-12-14 由 v2.4.17 全新替换），配套 SDK pymilvus 3.0.4（`pyproject.toml` 锁 `>=3.0.4,<3.1`）；四个集合：`rag_chunks`（文档分块）、`rag_ontology`（本体元素）、`rag_ontology_ledger`（本体模型账本，每项目一行）、`rag_document_ledger`（文档库账本，文档行与知识库行用 `kind` 区分）。混合检索（稠密+稀疏）直接用 `pymilvus.hybrid_search`，框架无关；LlamaIndex 只做节点编排、不碰混合检索 collection（单一事实源原则）。
- **原始文件存储**：MinIO（`192.168.1.150:19000`，桶 `rag-docs`，对象键 `{knowledge_id}/{doc_id}/{文件名}`）。
- **账本（2026-12-15 迁到 Milvus，PostgreSQL 已整体移除）**：文档库账本 `storage/document_ledger.py`（集合 `rag_document_ledger`，`kind=document` 每文档一行、`kind=knowledge` 每知识库一行）与本体账本 `ontology/ledger.py`（集合 `rag_ontology_ledger`，每项目一行）。Milvus 3.0.7 约束：集合必须带向量字段（账本一律带 2 维占位向量 `placeholder_vector`，固定 `[0.0, 0.0]`，FLAT+IP）；VARCHAR 按 UTF-8 字节计长度且不接受空值（缺失写空串）；没有事务、外键、主键外唯一约束——靠顺序写、失败标记、幂等覆盖保证一致。新账本集合一律走 `MilvusClient` 接口，读操作传 `consistency_level="Strong"`。`chunk_map` 已取消（分块信息在 `rag_chunks` 字段里）；`storage/postgres_*`、`psycopg2-binary`、`[postgres]` 配置已删除（150 的 `rag_meta` 库三张空表未删，共享实例由负责人决定）。`stable_doc_id` 在 `storage/doc_ids.py`。本体账本不存快照原文，只存快照哈希（`content_hash`）做变更检测。
- **Embedding**：火山方舟 `doubao-embedding-vision-251215`（`https://ark.cn-beijing.volces.com/api/v3`，arkruntime SDK 多模态向量接口 `client.multimodal_embeddings.create`，稠密 1024 + 稀疏恒开；一次请求只产一个向量，批量逐条并发 `max_workers`；客户端 L2 归一化后写入）。文档库与本体检索共用 `core/embedding_client.py`。**没有重排层**（2026-12-15 去掉）：排序由 Milvus 混合检索融合分决定（`weighted` 默认 / `rrf` 可配），归一化后 `score_source` 恒为 `fusion_normalized`。
- **查询改写 LLM**：火山方舟 DeepSeek-V4-Flash（OpenAI 兼容 `/chat/completions`），API Key 缺省回退复用账号级 `RAG_ARK_API_KEY`。
- **评估裁判 LLM**：火山方舟 GLM-5.2（接入点 `ep-20260831174701-9mmz8`），独立于查询改写模型、配置在 `config.ini [eval] llm_*`（base_url/api_key 留空回退复用 `[llm]` 解析值；换裁判模型不影响线上检索改写）。
- **默认知识库 ID**：`kb-supplychain-001`。
- **同步机制**：MinIO→Milvus 增量同步（`core/sync_service.py`）——变更检测比对 MinIO ETag 指纹（存在文档账本行的 `etag` 字段，零下载）；入库前幂等清理（设计文档 §5.4）；单文档失败标 `failed` 下轮自动重试，`pending` 同样纳入重试（覆盖进程硬退出的恢复）；整库重建走 admin `/reindex` 的 etag 哨兵 `__reindex__`，复用同步管线零新增代码。文档状态机语义与旧 PG 账本一致（`upsert_document` 已存在时不重置 status/created_at；标记/更新 etag/删除行不存在静默返回）。
- **OCR**：不绕过；**豆包视觉模型（火山方舟）是唯一 OCR 引擎**——PDF 毒化页整页转写、Word/PPT 内嵌图、独立图片全部走 `edu_document_loaders/edu_vlm_ocr.py`；RapidOCR/onnxruntime 已从依赖移除（旧决策「onnxruntime 锁 1.19.2」作废）；识别失败不回退，标记 failed 由同步链路重试。
- **依赖管理**：uv 项目（`pyproject.toml` + `uv.lock`，`.python-version` 锚 3.12，torch 2.5.1+cpu 走官方 CPU 源）；向量模型走火山方舟 SDK `arkruntime`；PostgreSQL 驱动已移除；日常命令全部 `uv run`，见 README「快速开始」。
- **本体元数据检索**（2026-12-14 新增、2026-12-15 真实联调通过，`rag-servers/ontology/` 包；配置速查见 README「1e」）：
  - **数据源**是本体管理平台的工作区模型接口 `getWorkspaceModel`（不是导出的 yaml）。平台根地址与项目 ID 配在 `config.ini [ontology]`，是必填业务值、代码无默认值；接口令牌在 `.env RAG_METADATA_API_TOKEN`（登录态 JWT，12 小时左右过期，过期需换），配置期不校验，同步时缺失即鉴权失败。
  - **检索单元**：实体、属性、关系、规则、动作、算法、函数七类元素各成一个单元，标识 `<项目ID>:<元素类型>:<引用码>`，属性单元的父元素是所属实体。可读全文必须包含定义的**全部字段**——未专门渲染的字段与嵌套结构（步骤配置、各类映射项、条件树）里的未知字段都保真输出（`element_text_extra.py` 负责未知键保真）；载荷另存完整定义与反向关联。停用元素照常入库，默认检索过滤。
  - **存储**：Milvus 元素集合 `rag_ontology`（默认 `FLAT` + `IP`，元数据规模小；字段或索引与定义 / 配置不一致时拒绝服务并提示删除集合重建）+ Milvus 账本集合 `rag_ontology_ledger`（每项目一行：修订号、状态、快照哈希 `content_hash`、错误信息，不存快照原文）。两者都带 2 维占位向量；元素集合里存可读全文与编码文本，精确查询（列举/取元素）走元素集合标量查询、不依赖向量库。Milvus VARCHAR 长度上限按 **UTF-8 字节**计、不接受空值。
  - **同步**（`ontology/indexer.py`）：全量替换；账本行的 `content_hash` 做变更检测（画布坐标 `position` 不参与，拖动元素不触发重建）；引用完整性校验的错误拒绝入库、警告只知会；任一步失败先在账本标记失败再原样抛出（没有事务）。编码按 `[ontology] encode_batch_size` 分批（每批条数，豆包逐条请求并发 8）。账本集合与元素集合均经 `MilvusClient` 访问，读操作强一致。
  - **检索**：混合召回的融合参数与文档库共用 `[retrieval]` 段；按父元素去重后按融合分排序归一化（`score_source` 恒为 `fusion_normalized`，无重排层）。

## 4. 已知缺口（改到相关文件时优先考虑）

- **检索质量观察**（2026-12-15）：真实库 507 个单元里属性占 360 个，语义检索结果里属性占比偏高；是否调整（属性全文带所属实体与描述／降低稀疏权重／MCP 按元素类型过滤）待负责人决定。
- **Milvus 调用尚未全迁 `MilvusClient`**：新的账本集合（`ontology/ledger.py`、`storage/document_ledger.py`）已用 `MilvusClient`；`core/vector_store.py`、`core/hybrid_search.py`、`ontology/store.py` 仍走 pymilvus 的 ORM 风格接口（`connections` / `Collection` / `utility`）——pymilvus 3.0.4 对这些调用逐个给出弃用警告，**接口在 pymilvus 3.1 移除**，`pyproject.toml` 因此锁了上界 `<3.1`。升级 SDK 前必须先整体迁到 `MilvusClient`，不要为了升级去放宽上界。
- **账本无事务/外键/唯一约束**（Milvus 3.0.7 实测）：一致性靠顺序写、失败标记、幂等覆盖（同主键 upsert）保证；本体同步任一步失败先标记失败再抛出；文档状态机语义与旧 PG 账本一致。
- 过程溯源（策略/改写文本/两路召回明细/重排名次）仅有汇总日志，尚不可查——评估与改造方案见 `References/检索链路可溯源性评估.md`；本体检索同样只有汇总日志。
- 改 `ontology/validate.py`（296 纯代码行）、`ontology/element_text_rule.py`（297 纯代码行）、`tests/test_admin_api.py`（298 纯代码行）之前先拆分，贴近单文件 300 行上限。

## 5. 关键文档索引

- `rag-servers/README.md` — 模块进度清单 + 配置速查表（改哪个文件、哪个字段），**最准**
- `References/RAG设计文档.md` — 总体设计（架构、数据模型 §4、入库 §5、检索 §6、父子块 §7、管理接口 §8）
- `References/RAG存储组件部署记录.md` — Milvus / MinIO / PostgreSQL / Attu（Milvus 可视化）部署与连接参数（PostgreSQL 已不被本项目使用，见第 3 节）
- `References/embedding、rerank模型部署记录.md` — 历史部署记录（2026-12-15 起项目改用火山方舟豆包向量、无重排；所记 BGE 三个容器已不存在，内容过时）
- `References/volcengine-mcp-server知识库调研.md` — MCP 门面的工具面依据（§4）
- `References/检索链路可溯源性评估.md` — 检索过程溯源现状与改造方案
- `References/RAG评估测试体系构建设计.md` — 评估体系分层设计（数据集三代理构造 / Recall@K 确定性指标 / 裁判可信度 / 回归门禁路线图）
- `References/Nessie 部署记录.md` — 同机 MinIO/PostgreSQL 实例背景

## 6. 约定

- 不要绕过 OCR 做「纯文本提取捷径」——PDF 加载必须走带毒化检测与 VLM 兜底的 `OCRPDFLoader`。
- 运行参数只改 `rag-servers/config.ini`，密钥只改 `.env`；`base/config.py` 只在新增字段时改动；代码内仅保留两类常量：字段白名单（如 `FILTERABLE_FIELDS`）与 Milvus 事实性约束（如 `vector_schema` 的合法枚举与参数区间）。
- 任何改写/切分/OCR/索引环节失败必须降级到可用性最高的路径，链路不中断——新增代码沿用该约定（参考 `rag_system`/`searcher`/`document_processor` 现有回退写法）。**写入链路不适用**：本体同步任一步失败都先写失败标记再原样抛出，不得吞异常或带着半成品继续写。
- 本服务只检索，答案生成归 Dify Agent；不引入答案生成类提示词与流程。
- 单文件纯代码行 ≤300（口径由 `tests/test_code_standards.py` 固化），文件头必须写明「主要 Input / 主要 Output」docstring。
- 本体集合结构的单一事实源是 `ontology/schema.py`；元素类型全集 `ELEMENT_TYPES` 定义在 `ontology/model.py`，其余位置一律引用、不得另写一份。测试超限时把替身与辅助拆到独立模块（如 `tests/*_fakes.py`），不得靠压缩行宽换行数。
- 涉及 Milvus/MinIO 的实际连接参数，以 `References/RAG存储组件部署记录.md` 和 `rag-servers/config.ini` 为准。
