# 项目规则与关键上下文

> 本文件是 Aquilair-dify-RAG 项目的项目级规则文件。新会话开始时请先阅读本文件，再动手。
> 本文件只记决策与边界（2026-08-31 与代码现状同步）；模块进度、配置速查、已知问题以 `rag-servers/README.md` 为准。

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
api/admin.py（管理接口 :8001）、mcp_server.py（MCP 门面 :8800）
        ↓
core/rag_system.py    检索编排：策略选择 → 召回调度 → records 组装
        ↓
core/searcher.py      检索力学：编码 → 混合检索 → 父块去重 → 重排打分
        ↓                       ↓
core/embedding_client.py    core/vector_store.py（纯存储）
storage/（minio_client、postgres_client + schema）    core/filters.py（过滤翻译）
```

- **对外检索只走 MCP 门面**（`mcp_server.py`，4 工具）：Dify `/retrieval` 外部知识库协议层已于 2026-08-27 撤除，连带清理了 `[app] port/api_key` 与 `RAG_API_KEY`。
- 三个入口进程：`mcp_server.py`（stdio/sse/streamable-http）、`api/admin.py`（知识库/文档运维，鉴权密钥 `RAG_ADMIN_API_KEY`，为空 fail-closed）、`core/sync_service.py`（30s 轮询 + admin 触发式同步）。
- 测试：`uv run pytest`（当前 108 项全绿）。

## 3. 已确定的关键技术决策

- **向量库**：Milvus（`192.168.1.150:19530`，库 `rag`，collection `rag_chunks`）；混合检索（稠密+稀疏）直接用 `pymilvus.hybrid_search`，框架无关；LlamaIndex 只做节点编排、不碰混合检索 collection（单一事实源原则）。
- **原始文件存储**：MinIO（`192.168.1.150:19000`，桶 `rag-docs`，对象键 `{knowledge_id}/{doc_id}/{文件名}`）。
- **元数据库**：PostgreSQL（`192.168.1.150:5432`，库 `rag_meta`，账本表 knowledge_base / document / chunk_map）；账本走 `ThreadedConnectionPool`（1~10）连接池，chunk_map 经 `execute_values` 批量回填。
- **Embedding / 重排**：BGE-M3 混合双向量服务 `192.168.1.91:8090`（dense 1024 + sparse）；BGE-Reranker-Large `192.168.1.91:8082`（TEI，输出即 0~1）。
- **查询改写 LLM**：火山方舟 DeepSeek-V4-Flash（OpenAI 兼容 `/chat/completions`），API Key 缺省回退复用账号级 `RAG_ARK_API_KEY`。
- **评估裁判 LLM**：火山方舟 GLM-5.2（接入点 `ep-20260831174701-9mmz8`），独立于查询改写模型、配置在 `config.ini [eval] llm_*`（base_url/api_key 留空回退复用 `[llm]` 解析值；换裁判模型不影响线上检索改写）。
- **默认知识库 ID**：`kb-supplychain-001`。
- **同步机制**：MinIO→Milvus 增量同步（`core/sync_service.py`）——变更检测优先比对 MinIO ETag 指纹（零下载，存量记录一次性回填）；入库前幂等清理（设计文档 §5.4）；单文档失败标 `failed` 下轮自动重试，`pending` 同样纳入重试（覆盖进程硬退出的恢复）；整库重建走 admin `/reindex` 的 etag 哨兵 `__reindex__`，复用同步管线零新增代码。
- **OCR**：不绕过；**豆包视觉模型（火山方舟）是唯一 OCR 引擎**——PDF 毒化页整页转写、Word/PPT 内嵌图、独立图片全部走 `edu_document_loaders/edu_vlm_ocr.py`；RapidOCR/onnxruntime 已从依赖移除（旧决策「onnxruntime 锁 1.19.2」作废）；识别失败不回退，标记 failed 由同步链路重试。
- **依赖管理**：uv 项目（`pyproject.toml` + `uv.lock`，`.python-version` 锚 3.12，torch 2.5.1+cpu 走官方 CPU 源）；日常命令全部 `uv run`，见 README「快速开始」。

## 4. 已知缺口（改到相关文件时优先考虑）

- 过程溯源（策略/改写文本/两路召回明细/重排名次）仅有汇总日志，尚不可查——评估与改造方案见 `References/检索链路可溯源性评估.md`。

## 5. 关键文档索引

- `rag-servers/README.md` — 模块进度清单 + 配置速查表（改哪个文件、哪个字段），**最准**
- `References/RAG设计文档.md` — 总体设计（架构、数据模型 §4、入库 §5、检索 §6、父子块 §7、管理接口 §8）
- `References/RAG存储组件部署记录.md` — Milvus / MinIO / PostgreSQL 部署与连接参数
- `References/embedding、rerank模型部署记录.md` — BGE-M3 / Reranker 模型服务部署
- `References/volcengine-mcp-server知识库调研.md` — MCP 门面的工具面依据（§4）
- `References/检索链路可溯源性评估.md` — 检索过程溯源现状与改造方案
- `References/RAG评估测试体系构建设计.md` — 评估体系分层设计（数据集三代理构造 / Recall@K 确定性指标 / 裁判可信度 / 回归门禁路线图）
- `References/Nessie 部署记录.md` — 同机 MinIO/PostgreSQL 实例背景

## 6. 约定

- 不要绕过 OCR 做「纯文本提取捷径」——PDF 加载必须走带毒化检测与 VLM 兜底的 `OCRPDFLoader`。
- 运行参数只改 `rag-servers/config.ini`，密钥只改 `.env`；`base/config.py` 只在新增字段时改动；代码内仅保留两类常量：字段白名单（如 `FILTERABLE_FIELDS`）与 Milvus 事实性约束（如 `vector_schema` 的合法枚举与参数区间）。
- 任何改写/重排/切分/OCR/索引环节失败必须降级到可用性最高的路径，链路不中断——新增代码沿用该约定（参考 `rag_system`/`searcher`/`document_processor` 现有回退写法）。
- 本服务只检索，答案生成归 Dify Agent；不引入答案生成类提示词与流程。
- 单文件纯代码行 ≤300（口径由 `tests/test_code_standards.py` 固化），文件头必须写明「主要 Input / 主要 Output」docstring。
- 涉及 Milvus/MinIO/PG 的实际连接参数，以 `References/RAG存储组件部署记录.md` 和 `rag-servers/config.ini` 为准。
