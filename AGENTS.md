# 项目规则与关键上下文

> 本文件是 Aquilair-dify-RAG 项目的项目级规则文件。新会话开始时请先阅读本文件，再动手。
> 本文件只记决策与边界（2026-12-14 与代码现状同步）；模块进度、配置速查、已知问题以 `rag-servers/README.md` 为准。

## 1. 参考项目（原项目基础代码）

本项目的 `rag-servers` 是对早期参考项目的重构/迁移，参考项目的基础代码位于：

```
D:\Learning_materials\LLM_code\integrated_qa_system
```

关键对应关系（核心模块已全部补齐，勿再按「待写」理解）：

| 参考项目路径 | 说明 | 在 rag-servers 的对应 |
| --- | --- | --- |
| `rag_qa/core/document_processor.py` | 文档加载/切分/父子块 | `core/document_processor.py`（✅ 完成：LangChain 加载器 + LlamaIndex 节点编排 + 语义/Markdown 结构/递归切分路由） |
| `rag_qa/core/vector_store.py` | Milvus 存储 + 混合检索 + 重排 | 拆分为三模块（✅ 完成）：`core/vector_store.py`（纯存储：连接/建表/索引/写删）+ `core/searcher.py`（检索力学：混合检索/父块去重/重排）+ `core/vector_schema.py`（Schema/索引参数/校验） |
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
ontology/retriever.py   本体检索编排：过滤 → 混合召回 → 按父元素去重 → 重排
        ↓                                                        ↓
core/searcher.py        检索力学              ontology/store.py（本体集合存储层）
        ↓                                 ↓
core/hybrid_search.py   共享混合检索执行与融合分归一化（文档库与本体集合共用）
        ↓                                 ↓
core/embedding_client.py            core/vector_store.py（文档库集合，纯存储）
storage/（minio_client、postgres_client + schema、postgres_ontology 本体账本）    core/filters.py（过滤翻译）

ontology/indexer.py     本体同步编排：平台接口拉取 → 变更检测 → 校验 → 单元化（ontology/elements.py）
                        → 分批编码 → 写 Milvus → 写账本（全量替换，失败即标记并抛出）
```

- **对外检索只走 MCP 门面**（`mcp_server.py`，7 工具）：文档库 4 个（`search_knowledge` / `list_documents` / `get_document_status` / `health`）+ 本体元数据 3 个（`search_ontology` / `list_ontology_elements` / `get_ontology_element`）。Dify `/retrieval` 外部知识库协议层已于 2026-08-27 撤除，连带清理了 `[app] port/api_key` 与 `RAG_API_KEY`。
- 三个入口进程：`mcp_server.py`（stdio/sse/streamable-http）、`api/admin.py`（知识库/文档运维 + 本体元数据运维，鉴权密钥 `RAG_ADMIN_API_KEY`，为空 fail-closed；信封与鉴权判定在 `api/envelope.py`）、`core/sync_service.py`（30s 轮询 + admin 触发式同步）。本体元数据没有轮询同步，只经 `POST /api/ontology/sync` 触发。
- 测试：`uv run pytest`（当前 384 项全绿；全部用替身，不连真实服务）。

## 3. 已确定的关键技术决策

- **向量库**：Milvus standalone v3.0.7（`192.168.1.150:19530`，库 `rag`，collection `rag_chunks`；2026-12-14 由 v2.4.17 全新替换），配套 SDK pymilvus 3.0.4（`pyproject.toml` 锁 `>=3.0.4,<3.1`）；混合检索（稠密+稀疏）直接用 `pymilvus.hybrid_search`，框架无关；LlamaIndex 只做节点编排、不碰混合检索 collection（单一事实源原则）。
- **原始文件存储**：MinIO（`192.168.1.150:19000`，桶 `rag-docs`，对象键 `{knowledge_id}/{doc_id}/{文件名}`）。
- **元数据库**：PostgreSQL（`192.168.1.150:5432`，库 `rag_meta`，账本表 knowledge_base / document / chunk_map）；账本走 `ThreadedConnectionPool`（1~10）连接池，chunk_map 经 `execute_values` 批量回填。
- **Embedding / 重排**：BGE-M3 混合双向量服务 `192.168.1.91:8090`（dense 1024 + sparse）；BGE-Reranker-Large `192.168.1.91:8082`（TEI，输出即 0~1）。
- **查询改写 LLM**：火山方舟 DeepSeek-V4-Flash（OpenAI 兼容 `/chat/completions`），API Key 缺省回退复用账号级 `RAG_ARK_API_KEY`。
- **评估裁判 LLM**：火山方舟 GLM-5.2（接入点 `ep-20260831174701-9mmz8`），独立于查询改写模型、配置在 `config.ini [eval] llm_*`（base_url/api_key 留空回退复用 `[llm]` 解析值；换裁判模型不影响线上检索改写）。
- **默认知识库 ID**：`kb-supplychain-001`。
- **同步机制**：MinIO→Milvus 增量同步（`core/sync_service.py`）——变更检测优先比对 MinIO ETag 指纹（零下载，存量记录一次性回填）；入库前幂等清理（设计文档 §5.4）；单文档失败标 `failed` 下轮自动重试，`pending` 同样纳入重试（覆盖进程硬退出的恢复）；整库重建走 admin `/reindex` 的 etag 哨兵 `__reindex__`，复用同步管线零新增代码。
- **OCR**：不绕过；**豆包视觉模型（火山方舟）是唯一 OCR 引擎**——PDF 毒化页整页转写、Word/PPT 内嵌图、独立图片全部走 `edu_document_loaders/edu_vlm_ocr.py`；RapidOCR/onnxruntime 已从依赖移除（旧决策「onnxruntime 锁 1.19.2」作废）；识别失败不回退，标记 failed 由同步链路重试。
- **依赖管理**：uv 项目（`pyproject.toml` + `uv.lock`，`.python-version` 锚 3.12，torch 2.5.1+cpu 走官方 CPU 源）；日常命令全部 `uv run`，见 README「快速开始」。
- **本体元数据检索**（2026-12-14 新增，`rag-servers/ontology/` 包；配置速查见 README「1e」）：
  - **数据源**是本体管理平台的工作区模型接口 `getWorkspaceModel`（不是导出的 yaml）。平台根地址与项目 ID 配在 `config.ini [ontology]`，是必填业务值、代码无默认值；接口令牌在 `.env RAG_METADATA_API_TOKEN`，配置期不校验，同步时缺失即鉴权失败。
  - **检索单元**：实体、属性、关系、规则、动作、算法、函数七类元素各成一个单元，标识 `<项目ID>:<元素类型>:<引用码>`，属性单元的父元素是所属实体。可读全文必须包含定义的**全部字段**——未专门渲染的字段与嵌套结构（步骤配置、各类映射项、条件树）里的未知字段都保真输出；载荷另存完整定义与反向关联。停用元素照常入库，默认检索过滤。
  - **存储**：Milvus 第二集合 `rag_ontology`（默认 `FLAT` + `IP`，元数据规模小；字段或索引与定义 / 配置不一致时拒绝服务并提示删除集合重建）；PostgreSQL 账本 `ontology_model`（每项目一行）与 `ontology_element`（元素全量，含可读全文与编码文本，精确查询不依赖向量库）。Milvus VARCHAR 长度上限按 **UTF-8 字节**计。
  - **同步**（`ontology/indexer.py`）：全量替换；快照哈希做变更检测（画布坐标 `position` 不参与，拖动元素不触发重建）；引用完整性校验的错误拒绝入库、警告只知会；任一步失败先在账本标记失败再原样抛出。编码按 `[ontology] encode_batch_size` 分批。
  - **检索**：混合召回的融合参数与文档库共用 `[retrieval]` 段；按父元素去重后重排，`score_source` 口径同文档库（重排失败回退融合分归一化）。

## 4. 已知缺口（改到相关文件时优先考虑）

- **本体元数据检索尚未联调**（2026-12-14：开发完成、替身测试全绿，真实链路未验证）。阻塞项见 README「已知问题」首条：向量服务不可用（下一条）、平台令牌未配置、真实库结构变更待确认、若干按接口文档结构定义实现的假设待真实响应校准（其中 `refCode` 在接口定义里不是必填字段，而校验规则是「缺 `refCode` 即拒绝入库」）。拿到真实响应后先校准再联调；`ontology/validate.py` 行数已贴近单文件上限，改它之前先拆分。
- **向量与重排服务当前不可用**（2026-12-14 核实）：模型机 `192.168.1.91` 上 BGE 三个容器已不存在，`config.ini` 指向的 8090 / 8081 / 8082 连接被拒；该机现跑的是 qwen 系服务（4096 维稠密、无稀疏、无重排，与本项目不兼容）。**文档库检索与本体检索都受影响**。恢复 BGE 的镜像、权重与服务代码仍在该机上；恢复还是改接由负责人决策，在其上动容器前先征得确认。`References/embedding、rerank模型部署记录.md` 因此已过时。
- **Milvus 调用全部走 pymilvus 的 ORM 风格接口**（`connections` / `Collection` / `utility`，涉及 `core/vector_store.py`、`core/hybrid_search.py`、`ontology/store.py`）：pymilvus 3.0.4 对这些调用逐个给出弃用警告，**接口在 pymilvus 3.1 移除**，`pyproject.toml` 因此锁了上界 `<3.1`。升级 SDK 前必须先整体迁到 `MilvusClient`，不要为了升级去放宽上界。
- 过程溯源（策略/改写文本/两路召回明细/重排名次）仅有汇总日志，尚不可查——评估与改造方案见 `References/检索链路可溯源性评估.md`；本体检索同样只有汇总日志。

## 5. 关键文档索引

- `rag-servers/README.md` — 模块进度清单 + 配置速查表（改哪个文件、哪个字段），**最准**
- `References/RAG设计文档.md` — 总体设计（架构、数据模型 §4、入库 §5、检索 §6、父子块 §7、管理接口 §8）
- `References/RAG存储组件部署记录.md` — Milvus / MinIO / PostgreSQL / Attu（Milvus 可视化）部署与连接参数
- `References/embedding、rerank模型部署记录.md` — BGE-M3 / Reranker 模型服务部署（2026-12-14 核实：所记三个容器已不存在，内容过时，现状见第 4 节）
- `References/volcengine-mcp-server知识库调研.md` — MCP 门面的工具面依据（§4）
- `References/检索链路可溯源性评估.md` — 检索过程溯源现状与改造方案
- `References/RAG评估测试体系构建设计.md` — 评估体系分层设计（数据集三代理构造 / Recall@K 确定性指标 / 裁判可信度 / 回归门禁路线图）
- `References/Nessie 部署记录.md` — 同机 MinIO/PostgreSQL 实例背景

## 6. 约定

- 不要绕过 OCR 做「纯文本提取捷径」——PDF 加载必须走带毒化检测与 VLM 兜底的 `OCRPDFLoader`。
- 运行参数只改 `rag-servers/config.ini`，密钥只改 `.env`；`base/config.py` 只在新增字段时改动；代码内仅保留两类常量：字段白名单（如 `FILTERABLE_FIELDS`）与 Milvus 事实性约束（如 `vector_schema` 的合法枚举与参数区间）。
- 任何改写/重排/切分/OCR/索引环节失败必须降级到可用性最高的路径，链路不中断——新增代码沿用该约定（参考 `rag_system`/`searcher`/`document_processor` 现有回退写法；本体检索的重排回退同理）。**写入链路不适用**：本体同步任一步失败都先写失败标记再原样抛出，不得吞异常或带着半成品继续写。
- 本服务只检索，答案生成归 Dify Agent；不引入答案生成类提示词与流程。
- 单文件纯代码行 ≤300（口径由 `tests/test_code_standards.py` 固化），文件头必须写明「主要 Input / 主要 Output」docstring。
- 本体集合结构的单一事实源是 `ontology/schema.py`；元素类型全集 `ELEMENT_TYPES` 定义在 `ontology/model.py`，其余位置一律引用、不得另写一份。测试超限时把替身与辅助拆到独立模块（如 `tests/*_fakes.py`），不得靠压缩行宽换行数。
- 涉及 Milvus/MinIO/PG 的实际连接参数，以 `References/RAG存储组件部署记录.md` 和 `rag-servers/config.ini` 为准。
