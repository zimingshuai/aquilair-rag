# RAG 知识库技术调研文档

> 项目代号：Aquilair-dify-RAG（自建 RAG 知识库服务，供 Dify Agent 调用）
> 文档版本：v1.0
> 目标读者：架构师、后端工程师、算法工程师
> 调研结论摘要：LangChain（编排框架）+ Milvus（向量库）+ BGE-M3（Embedding）+ BGE-Reranker-Large（重排序）+ PaddleOCR（图片/扫描件文字提取）+ **MinIO（原始文件对象存储）+ PostgreSQL（元数据存储）** + RAGAS（评估）。

---

## 1. 项目背景与目标

### 1.1 背景

我们需要构建一套面向 Dify Agent 的 RAG（Retrieval-Augmented Generation，检索增强生成）知识库服务。与"把文档直接上传到 Dify 内置知识库"不同，我们的目标是**自建一套独立的 RAG 服务（下文称 rag-servers）**，由 Dify 通过"外部知识库 API"协议对接，从而：

- 完全掌控文档解析、切分、索引、检索、重排序的全流程；
- 复用 Dify 的 Agent / Workflow / 编排 / 前端能力；
- 知识库可以独立扩展、独立部署、独立评估，不绑定 Dify 的存储实现。

### 1.2 目标

| 目标 | 说明 |
| --- | --- |
| 多格式文档接入 | PDF、Word（.docx）、PPT（.pptx）、图片（jpg/png 等） |
| 高精度检索 | 稠密向量 + 稀疏向量的混合检索 + 重排序 |
| 中文友好 | 中文分词、中文切分、中文重排序模型 |
| 可评估 | 基于 RAGAS 建立离线评估闭环，量化检索与生成质量 |
| 可对接 Dify | 实现 Dify External Knowledge API 协议，供 Agent 调用 |
| 可运维 | 日志、监控、向量库与元数据分离、水平扩展 |

### 1.3 与 Dify 的关系（总览）

Dify 提供"外部知识库（External Knowledge Base）"能力：Dify 只负责**检索调用**，不管理外部内容。它向自建服务发送一个 `POST /retrieval` 请求（携带 `query`、`top_k`、`score_threshold` 等参数），你的服务返回带相似度分数的文本块（chunk）。因此我们的 rag-servers 本质上是一个**实现 Dify 外部知识库协议的高性能检索后端**，Dify 拿到 chunk 后拼接 Prompt 交给 LLM 生成答案。

> 关键约束（直接影响设计）：Dify 对返回结果要求 `score` 为 0~1 的相似度分数，`metadata` 必须是对象（不能是 null），`content` 与 `score` 必须存在。详见设计文档第 3 章。

---

## 2. 总体技术栈概览

| 层级 | 组件 | 一句话说明 |
| --- | --- | --- |
| 编排框架 | **LangChain** | 标准化的文档加载、切分、Embedding、Retriever、Chain 抽象 |
| 向量数据库 | **Milvus** | 大规模向量的存储、索引、混合检索（稠密 + 稀疏） |
| Embedding | **BGE-M3** | 一个模型同时产出稠密向量 + 稀疏向量，天然支持混合检索 |
| 重排序 | **BGE-Reranker-Large** | 交叉编码器，对初检索结果精排 |
| 文档加载/OCR | **PaddleOCR（RapidOCR 封装）** | 图片、扫描件、PDF 内嵌图片的文字提取 |
| 原始文件存储 | **MinIO** | S3 兼容对象存储，存 PDF/Word/PPT/图片原文件 |
| 元数据存储 | **PostgreSQL** | 文档注册表、chunk 映射、会话、FQA 等结构化数据 |
| 评估 | **RAGAS** | RAG 检索与生成质量的自动化量化评估 |
| 对外服务 | **FastAPI** | 异步高性能 HTTP 接口，对接 Dify |
| 缓存（可选） | **Redis** | 高频问答对缓存、结果缓存 |

---

## 3. 各组件详细调研

### 3.1 编排框架：LangChain

#### 3.1.1 是什么

LangChain 是当前最主流的 LLM 应用编排框架之一，提供了一套围绕 LLM 应用的标准化抽象：文档加载器（Document Loader）、文本切分器（Text Splitter）、嵌入模型（Embeddings）、向量存储（Vector Store）、检索器（Retriever）、链（Chain）、提示模板（Prompt Template）等。核心组件包括：

- **Models**：统一封装 LLM、Chat Model、Embedding Model 的调用；
- **Prompts**：提示模板管理与序列化；
- **Indexes**：文档结构化为向量索引；
- **Retrievers**：信息检索抽象，可组合、可嵌套；
- **Chains / LCEL**：用管道符 `|` 串联组件，形成可复用的链式流程；
- **Memory**：对话上下文状态管理；
- **Agents**：让 LLM 自主规划并调用工具。

#### 3.1.2 为什么选它

1. **生态最全、社区最大**：文档加载器、切分器、向量库（含 Milvus）、重排序、评估（RAGAS）都有官方或社区集成，几乎覆盖本项目全部组件，避免重复造轮子。
2. **抽象标准化、可替换**：`BaseLoader`、`TextSplitter`、`BaseRetriever`、`VectorStore` 等接口让我们可以"自定义加载器（继承 BaseLoader）+ 复用官方组件"，参考项目中 PDF/Word/PPT/图片加载器正是通过继承 `BaseLoader` 实现，符合 LangChain 约定。
3. **LCEL 链式编程**：检索链（retrieval chain）可以用声明式管道清晰表达，便于维护与单元测试。
4. **与 Dify 解耦**：LangChain 只作为我们服务内部的编排骨架，对外暴露的是 HTTP 协议，不引入对 Dify 的框架级依赖。

#### 3.1.3 备选与对比

| 方案 | 优点 | 缺点 | 结论 |
| --- | --- | --- | --- |
| **LangChain** | 生态全、抽象标准、可组合 | 抽象层较多、版本迭代快 | ✅ 采用 |
| LlamaIndex | 索引/数据连接更强，适合复杂数据管道 | 生态与团队熟悉度相对低 | 备选 |
| 纯手写（FastAPI + 原生 SDK） | 无框架负担、可控性强 | 加载器/切分器/重排都要自研，成本高 | 不采用 |

#### 3.1.4 LangChain 与 LlamaIndex 深度对比

**一句话定位**：LangChain 是"通用 LLM 应用编排框架"（管链路/管 Agent/管工具），LlamaIndex 是"数据索引与检索框架"（管数据接入/管索引/管检索）。一个偏"编排（orchestration）"，一个偏"数据（data）"，RAG 恰好是两者能力圈的交叉地带。

**出身与定位**：

| | LangChain | LlamaIndex |
| --- | --- | --- |
| 诞生 | 2022，Harrison Chase | 2022，Jerry Liu（原名 GPT Index） |
| 定位 | 面向一切 LLM 应用的通用框架 | 专注"把 LLM 连上你的数据"（RAG/索引/检索） |
| 侧重点 | 链、Agent、工具编排、多步骤工作流 | 数据接入、索引结构、检索优化 |

**核心抽象对比**：

| 维度 | LangChain | LlamaIndex |
| --- | --- | --- |
| 模型 | Models / ChatModels / Embeddings | LLM / Embedding（类似） |
| 提示 | PromptTemplate / ChatPromptTemplate | PromptTemplate |
| 数据接入 | Document Loaders | **Data Connectors / Readers**（更丰富，接入 100+ 数据源） |
| 索引 | Indexes / VectorStore | **Indexes**（向量、摘要树、关键词表、**知识图谱**、文档结构等更丰富） |
| 检索 | Retrievers | Retrievers + **Query Engines**（含查询改写/后处理/多跳） |
| 链/流程 | Chains + **LCEL** + **LangGraph**（状态图编排，Agent 强） | Query Pipelines / Workflows（后起，Agent 编排相对弱） |
| 记忆 | Memory | Chat Engines / Memory |

**强项与短板**：

- **LangChain 强在**：生态最大、集成最广（模型/向量库/工具全覆盖）；LCEL 声明式链；LangGraph 做复杂多 Agent、有状态工作流是当前事实标准；团队/教程/社区资源最多。
- **LangChain 短板**：抽象层多、版本迭代快、API 变更频繁；对"纯 RAG"场景偏重，有过度设计之嫌。
- **LlamaIndex 强在**：数据接入与索引结构最丰富（知识图谱、摘要索引、树索引等 LangChain 没有）；检索优化开箱即用（查询改写、HyDE、Rerank、节点后处理、多跳检索、子问题分解）；内置 RAG 评估工具。
- **LlamaIndex 短板**：通用 Agent 编排不如 LangGraph 成熟；生态与团队熟悉度相对小。

**两者正在收敛**：LangChain 也提供 indexing/retriever 做 RAG；LlamaIndex 也提供 workflow/agent。实际项目中常**混合使用**（LlamaIndex 负责索引检索，LangChain/LangGraph 负责编排）。

**本项目结论**：本项目是"文档解析 → 切分 → 向量化 → 混合检索 → 重排 → 返回 chunk"的**纯检索服务**，两者都能胜任；选 **LangChain** 的理由是——① 与参考项目 EduRAG 实现一致（自定义 `BaseLoader`/`TextSplitter` 均基于 LangChain）；② 对 Milvus、BGE、RAGAS 的集成生态最全；③ 即便未来要加 Agent，也可用 LangGraph 平滑扩展。若后续需要**知识图谱索引、多跳检索、摘要树**等更复杂的数据结构，可局部引入 LlamaIndex 作为增强，而非整体替换。

---

### 3.2 向量数据库：Milvus

#### 3.2.1 是什么

Milvus 是一款开源的、专为**大规模嵌入向量的存储、索引、管理**而设计的向量数据库（2019 年开源，Zilliz 主导，LF AI & Data 基金会毕业项目）。核心概念与关系数据库对应：

| Milvus | 关系数据库 | 说明 |
| --- | --- | --- |
| Collection | 表 | 组织数据 |
| Field | 列 | Schema 中的字段 |
| Entity | 行 | 一条完整记录 |
| Index | 索引 | 加速向量相似搜索的重组结构 |
| Partition | 分区 | 物理上拆分 Collection 数据 |

关键能力：单 Collection 最多 4 个向量字段；同时支持 `FLOAT_VECTOR`（稠密）与 `SPARSE_FLOAT_VECTOR`（稀疏）字段；支持标量字段过滤（filter 表达式）；支持 `hybrid_search`（一次请求多向量字段联合搜索 + 结果融合）。

#### 3.2.2 为什么选它

1. **原生支持混合检索**：BGE-M3 会同时产出稠密向量与稀疏向量，Milvus 是少数"同一 Collection 内同时存稠密 + 稀疏向量字段、并用 `hybrid_search` 融合"的向量库，与我们的核心检索策略完美契合。
2. **海量数据高性能**：支持十亿级向量、索引类型丰富（FLAT / IVF_FLAT / IVF_SQ8 / IVF_PQ / HNSW / 稀疏倒排索引），可随数据量演进。
3. **高可用与水平扩展**：云原生架构（Proxy / Query Node / Data Node / Index Node / Coordinator 分层），支持分布式部署与容灾。
4. **标量过滤的混合查询**：检索时可叠加元数据过滤（如按知识库 ID、业务域[采购/仓储/物流]、时间过滤），这正是 Dify 外部知识库 `metadata_condition` 过滤的底层支撑。
5. **生态完善**：Python / Java / Go 多语言 SDK，与 LangChain（`Milvus` vector store）、`pymilvus`、`milvus_model`（内置 BGEM3EmbeddingFunction）无缝集成。

#### 3.2.3 索引类型选择（结合 BGE-M3）

| 索引 | 原理 | 特点 | 适用 |
| --- | --- | --- | --- |
| FLAT | 暴力全量比对 | 精度最高、最慢 | 小数据量、极致精度 |
| IVF_FLAT | 先聚类再簇内暴力 | 均衡、成熟 | 中等规模 |
| IVF_SQ8 | IVF + 8bit 量化 | 内存降、稍降精度 | 大规模一般场景 |
| IVF_PQ | 子空间量化 | 最快、内存最低 | 超大规模极速 |
| HNSW | 多层导航图 | 精度高、查询快、内存高 | 超大规模高精度 |
| SPARSE_INVERTED_INDEX | 稀疏倒排索引 | 适合稀疏向量 | 稀疏向量（BGE-M3 稀疏维度） |

> 建议：稠密向量用 **IVF_SQ8 / HNSW**（IP 度量），稀疏向量用 **SPARSE_INVERTED_INDEX**（IP 度量），与参考项目一致。

#### 3.2.4 备选与对比

| 方案 | 优点 | 缺点 | 结论 |
| --- | --- | --- | --- |
| **Milvus** | 混合检索原生支持、海量、分布式 | 部署相对重（需 etcd/MinIO 等依赖） | ✅ 采用 |
| Faiss | 轻量、库级 | 无持久化/无混合检索/无服务化，需自行封装 | 不采用 |
| Chroma | 极简、上手快 | 规模受限、混合检索能力弱 | 原型可用 |
| Qdrant | 轻量、支持稀疏向量、单机友好 | 混合检索融合能力略弱、生态略小 | 备选 |
| Elasticsearch | 全文检索强 | 向量检索性能/规模弱于专库 | 不采用 |

---

### 3.3 Embedding 模型：BGE-M3

#### 3.3.1 是什么

BGE-M3（BAAI General Embedding，Multi-Lingual / Multi-Functionality / Multi-Granularity）是智源研究院（BAAI）发布的多功能嵌入模型。它的核心特性是"一个模型同时支持三种检索功能"：

1. **稠密向量（Dense）**：1024 维浮点向量，用于语义相似度检索；
2. **稀疏向量（Sparse/Lexical）**：词法（term）级别的稀疏表示，用于关键词精确匹配；
3. **多向量（Multi-Vector / ColBERT 风格）**：token 级表示，用于细粒度匹配（本项目主要用前两者）。

同时它支持**多语言（含中文）**与**多粒度（短句到长文档，最大 8192 token）**。

#### 3.3.2 为什么选它

1. **一个模型搞定稠密 + 稀疏**：无需分别维护"向量模型"和"BM25 分词器"，一次编码同时得到语义向量和词法向量，直接支撑 Milvus 的混合检索，显著提升召回率与准确率（参考项目正是用 `milvus_model.hybrid.BGEM3EmbeddingFunction` 一次得到 dense 1024 维 + sparse）。
2. **中文表现优秀**：BGE 系列在 C-MTEB 中文榜单长期名列前茅，中文语义理解强。
3. **可本地部署**：模型开源，可离线加载（`use_fp16=True, device='cuda:0'`），数据不出域、无 API 成本、可控。
4. **多粒度**：支持长文档，配合父块（大块）语义编码效果更好。

#### 3.3.3 备选与对比

| 方案 | 优点 | 缺点 | 结论 |
| --- | --- | --- | --- |
| **BGE-M3** | 稠密+稀疏一体化、中文强、开源可本地 | 模型体积较大（约 2GB+） | ✅ 采用 |
| OpenAI text-embedding-3 | 效果好、托管省心 | 需外部 API、数据出域、有成本、无稀疏 | 备选 |
| bge-large-zh-v1.5 | 中文强、纯稠密 | 无稀疏向量，需另配 BM25 | 备选 |
| m3e | 中文、轻量 | 效果与多语能力弱于 BGE-M3 | 不采用 |

---

### 3.4 重排序模型：BGE-Reranker-Large

#### 3.4.1 是什么

BGE-Reranker-Large 是 BAAI 发布的重排序（Rerank）模型，采用**交叉编码器（Cross-Encoder）**架构：把"查询 + 文档"作为一对 `[query, document]` 输入，直接输出两者之间的相关性分数。相比"分别编码再算相似度"的双编码器（bi-encoder，即 Embedding 模型），交叉编码器能对 query 与 document 做细粒度的 token 级交互，语义理解更强、排序更准。

#### 3.4.2 为什么需要重排序

1. **候选过多，超出 LLM 输入限制**：混合检索会召回较多候选 chunk，需要精排后取 top-N 送入 LLM，保证上下文质量。
2. **相关顺序影响生成质量**：实验证明，把相关文档按"相关性从高到低"喂给 LLM，生成效果优于其他顺序。
3. **弥补向量检索的召回噪声**：向量相似度是"近似/全局语义"，重排序用交叉编码器做"精读式"二次打分，把真正相关的内容排到前面。

#### 3.4.3 为什么选它

1. **效果强**：BGE-Reranker 在中文与多语重排序任务中表现优异，是中文 RAG 的默认首选重排模型之一。
2. **使用简单**：`sentence_transformers.CrossEncoder` 一行加载，输入格式为二维 `[[query, doc], ...]`，输出相关性分数，便于排序。
3. **可本地部署、可微调**：开源、可离线加载；召回率不足时还可基于自有数据微调重排模型（参考项目提到这一优化方向）。
4. **与 BGE-M3 同源**：Embedding 与 Rerank 同属 BGE 系列，协同效果好。

#### 3.4.4 备选与对比

| 方案 | 优点 | 缺点 | 结论 |
| --- | --- | --- | --- |
| **BGE-Reranker-Large** | 交叉编码器、中文强、开源可本地 | 推理相对慢（比向量检索慢） | ✅ 采用 |
| bge-reranker-v2-m3 | 更新版本、多语更强 | 与 v1 兼容，可平滑升级 | 升级备选 |
| Cohere Rerank | 托管、效果强 | 需外部 API、数据出域 | 备选 |
| 不做重排（仅向量分数） | 简单 | 精度明显下降 | 不采用 |

---

### 3.5 文档加载 / OCR：PaddleOCR

#### 3.5.1 是什么

OCR（Optical Character Recognition，光学字符识别）用于把图片中的文字识别提取出来。PaddleOCR 是百度飞桨（PaddlePaddle）开源的全流程、超轻量、高精度 OCR 工具库，支持检测 + 识别 + 方向分类 + 版面分析，支持上百种语言（含中文），且提供表格识别、公式识别等能力。实际工程中常用 **RapidOCR（`rapidocr_paddle`）** 作为它的轻量推理封装，依赖更少、部署更简单。

#### 3.5.2 在项目中的作用

多格式文档里的"图片"是纯文本提取拿不到的，必须走 OCR：

- **PDF**：扫描版 PDF 整页是图片；即使是文本型 PDF，页内也可能嵌有图片（截图、图表、公式）。用 `fitz`（PyMuPDF）拿到图片后交给 PaddleOCR 识别，拼回正文。
- **Word**：段落中内嵌的图片需要 OCR。
- **PPT**：`shape.shape_type == 13` 的图片需要 OCR。
- **纯图片文件**：直接 OCR。

#### 3.5.3 为什么选它

1. **中文识别精度高**：PaddleOCR 的中文识别能力处于开源第一梯队，远超 Tesseract 等传统引擎。
2. **全流程能力**：检测、识别、方向分类、版面分析、表格/公式识别一站式，契合多格式文档解析需求。
3. **工程友好**：RapidOCR 提供 `rapidocr_paddle` 轻量封装，无需完整安装飞桨依赖，便于容器化部署。
4. **开源可控**：可离线运行，数据不出域。

#### 3.5.4 备选与对比

| 方案 | 优点 | 缺点 | 结论 |
| --- | --- | --- | --- |
| **PaddleOCR / RapidOCR** | 中文精度高、全流程、可离线 | 依赖 paddle 生态、模型加载有开销 | ✅ 采用 |
| Tesseract | 轻量 | 中文识别差、无版面分析 | 不采用 |
| 云 OCR（阿里/腾讯/百度） | 精度高、免运维 | 数据出域、按量计费、隐私风险 | 备选 |
| 多模态大模型读图（如 Qwen-VL） | 理解式读取、可输出结构 | 成本高、速度慢、不可控 | 增强备选 |

---

### 3.6 文档存储（调研结论）：MinIO（原始文件）+ PostgreSQL（元数据）

> 这是本次调研的重点决策项。RAG 系统里"文档存储"实际包含两类东西，必须分开设计：

#### 3.6.1 原始文件存储 → MinIO（对象存储）

**是什么**：MinIO 是一个开源的、S3 协议兼容的对象存储系统，用于存放大体积的非结构化二进制文件（PDF / Word / PPT / 图片原文件），可自建部署，单机或分布式均可。

**为什么选它**：

1. **原始文件天生是"对象"**：PDF/图片是不可变二进制大对象，不需要像数据库那样做行级更新，天然匹配对象存储。
2. **S3 兼容、可迁移**：MinIO 与 AWS S3、阿里云 OSS、腾讯云 COS 协议兼容，代码可平滑迁移到云端对象存储；**Dify 自身也默认用 S3 兼容存储（如 MinIO）存文件**，架构一致。
3. **版本管理 / 生命周期**：支持对象版本控制、过期清理，便于文档更新与审计。
4. **解耦与可扩展**：向量库（Milvus）不存大文件，只存向量 + chunk 文本 + 元数据；原文件独立存储，避免向量库膨胀，也便于重跑解析流程。
5. **可回放**：原始文件持久保存后，切分策略 / 模型升级时可以"从 MinIO 重新解析入库"，无需重新上传。

**备选对比**：

| 方案 | 优点 | 缺点 | 结论 |
| --- | --- | --- | --- |
| **MinIO（对象存储）** | 标准、S3 兼容、版本化、可迁移 | 需自建一个服务 | ✅ 采用 |
| 本地文件系统 | 最简单 | 无版本、难分布、难迁移、备份弱 | 原型可用 |
| 云 OSS/COS/S3 | 托管免运维 | 数据出域、成本、供应商锁定 | 生产可替换 |
| 存数据库 BLOB | 集中管理 | 体积膨胀、查询慢、反模式 | 不采用 |

#### 3.6.2 元数据存储 → PostgreSQL（关系型数据库）

**是什么**：PostgreSQL 是功能强大的开源关系型数据库，存结构化元数据。

**为什么选它（存什么）**：

| 数据 | 内容 | 用途 |
| --- | --- | --- |
| 文档注册表 | 文档 ID、文件名、MinIO 对象键、知识库 ID、状态、时间 | 文档生命周期管理 |
| chunk 映射表 | chunk ID ↔ 父块 ID ↔ 文档 ID ↔ 向量实体 ID | 父子块关联、追溯 |
| 知识库表 | knowledge_id、名称、配置 | 对应 Dify 的 External Knowledge ID |
| 会话表 | 用户 ID、session、问答、时间 | 多轮对话上下文 |
| FQA 表（可选） | 高频问答对 | 命中缓存直返 |

**为什么选 PostgreSQL 而非其他**：

1. **事务 + JOIN 强**：文档 / chunk / 知识库是多表关联关系，关系型事务与索引最合适。
2. **JSONB 支持**：元数据字段可灵活存 JSON，兼顾结构与非结构。
3. **与 Dify 技术栈一致**：Dify 社区版后端默认用 PostgreSQL，运维与团队熟悉度统一。
4. **未来扩展**：可用 `pgvector` 做轻量向量兜底，或做 FQA 精确匹配。
5. **参考项目用 MySQL 亦可**：团队若已有 MySQL 运维体系，MySQL 完全能满足（参考项目的 FQA/会话即用 MySQL）；从"与 Dify 统一、JSONB 更友好"角度，本方案优先推荐 PostgreSQL。

**备选对比**：

| 方案 | 优点 | 缺点 | 结论 |
| --- | --- | --- | --- |
| **PostgreSQL** | 事务强、JSONB、与 Dify 一致、可扩展 pgvector | 无明显 | ✅ 采用 |
| MySQL | 生态成熟、团队熟悉（参考项目在用） | JSON 支持弱于 PG | 备选 |
| MongoDB | 文档模型灵活 | 多表关联/事务场景弱、团队不熟 | 不采用 |

#### 3.6.3 三层存储职责划分（结论）

| 存储 | 存什么 | 类比 |
| --- | --- | --- |
| MinIO | 原始文件（PDF/Word/PPT/图片） | "档案室" |
| PostgreSQL | 文档元数据、chunk 映射、会话、FQA | "目录/台账" |
| Milvus | 稠密向量 + 稀疏向量 + chunk 文本 + 元数据标量字段 | "检索索引" |
| Redis（可选） | 高频问答缓存、结果缓存 | "加速缓存" |

---

### 3.7 评估框架：RAGAS

#### 3.7.1 是什么

RAGAS（Retrieval Augmented Generation Assessment）是专为 RAG 设计的自动化评估框架。它基于"LLM 作为裁判 + 相似度计算"的思路，用一套**指标**量化 RAG 系统在检索阶段和生成阶段的质量。

#### 3.7.2 核心指标

| 指标 | 阶段 | 作用 | 通俗理解 |
| --- | --- | --- | --- |
| **上下文相关性**（Context Relevance） | 检索 | 检索到的文档是否都与问题相关 | 开卷资料带没带对 |
| **上下文召回率**（Context Recall） | 检索 | 真实答案能否从检索文档中推出 | 开卷资料带没带全 |
| **忠实度**（Faithfulness） | 生成 | 生成答案能否从检索文档中推出（是否幻觉） | 是否照资料答 |
| **答案相关性**（Answer Relevance） | 生成 | 生成答案是否回答了问题 | 有没有跑题 |

计算方式：上下文相关性/召回率/忠实度由 LLM 做"句级/事实点级"判定后统计；答案相关性用 LLM 生成若干子问题后与原始问题算平均余弦相似度。

#### 3.7.3 为什么选它

1. **专为 RAG 设计**：指标覆盖检索 + 生成两端，恰好对应我们"混合检索 + 重排序 + 生成"需要优化的环节。
2. **自动化、可重复**：无需人工逐条打分，可持续集成到 CI/回归，支撑参数调优（nprobe、top_k、权重、重排 topN）。
3. **生态好**：与 LangChain 集成顺畅，可直接喂入 `question / answer / contexts / ground_truth` 数据集。
4. **参考项目已验证**：参考项目正是用"从 chunk 逆向生成 QA + LLM 质检 + RAGAS 量化评估"的闭环，可复用方法论。

#### 3.7.4 评估数据集构造（方法论）

1. 从 Milvus 已入库的子块内容出发，用 LLM **逆向生成**问题与答案；
2. LLM 对样本做质量审核（清晰性、可检索性）；
3. 用 RAG 系统跑样本，记录检索文档与最终答案，连同真实答案构造评估集；
4. 用 RAGAS 量化评估，输出指标报告。

#### 3.7.5 备选与对比

| 方案 | 优点 | 缺点 | 结论 |
| --- | --- | --- | --- |
| **RAGAS** | RAG 专用、指标全、自动化 | 依赖 LLM 裁判（有成本） | ✅ 采用 |
| TruLens | 可视化强、追踪好 | 偏应用监控、指标不如 RAGAS 专 | 备选 |
| 人工评测 | 最可靠 | 成本高、不可规模化 | 补充 |

---

### 3.8 与 Dify 的集成方式

#### 3.8.1 是什么

Dify 提供"外部知识库 API（External Knowledge API）"：Dify 只做检索调用，不管理外部内容。对接分三步：

1. 自建一个实现 External Knowledge API 规范的检索服务（即 rag-servers）；
2. 在 Dify 中注册 API 端点（填 Name / Endpoint / API Key，Dify 会自动在端点后追加 `/retrieval`）；
3. 创建"外部知识库"并填写 External Knowledge ID，即可在应用里像内置知识库一样使用。

#### 3.8.2 为什么选"外部知识库 API"而非其它对接方式

| 对接方式 | 说明 | 结论 |
| --- | --- | --- |
| **外部知识库 API** | Dify 原生协议，知识库作为一等公民被 Agent/Workflow 直接调用 | ✅ 采用（主路径） |
| 自定义工具（Custom Tool / HTTP） | 把 rag-servers 包装成一个 Tool，Agent 显式调用 | 备选（灵活但需手工编排） |
| 直接上传到 Dify 内置库 | 最省事 | 不采用（放弃自建控制力，与本目标相悖） |
| MCP Server | 把 RAG 能力暴露为 MCP 工具 | 增强备选（面向更开放的 Agent 生态） |

> **现状（2026-12-18）**：对外检索统一走 v1 查询接口（`POST /v1/retrieval/search`、`GET /v1/knowledge-bases`、`POST /v1/retrieval/fetch`），MCP 由调用方在本服务的 HTTP API 之上封装，本服务不交付 MCP；Dify 外部知识库协议与本服务内的 MCP 门面均已撤除，上表为 2026-08 调研时的选型记录。

#### 3.8.3 协议要点（详见设计文档）

- 请求：`POST {endpoint}/retrieval`，`Authorization: Bearer {API_KEY}`；
- Body：`knowledge_id`、`query`、`retrieval_setting{top_k, score_threshold}`、`metadata_condition`（可选）；
- 响应：`{records: [{content, score, title, metadata}]}`，`score` 为 0~1，`metadata` 必须为对象。

---

## 4. 选型汇总表

| 组件 | 选型 | 核心选型理由 | 备选 |
| --- | --- | --- | --- |
| 编排框架 | LangChain | 生态全、抽象标准、可组合 | LlamaIndex |
| 向量库 | Milvus | 原生稠密+稀疏混合检索、海量高性能 | Qdrant / Faiss |
| Embedding | BGE-M3 | 稠密+稀疏一体化、中文强、开源本地 | OpenAI / bge-large-zh |
| 重排序 | BGE-Reranker-Large | 交叉编码器、中文强、可本地微调 | bge-reranker-v2-m3 |
| OCR | PaddleOCR(RapidOCR) | 中文精度高、全流程、可离线 | 云 OCR / 多模态 |
| 原始文件存储 | **MinIO** | S3 兼容对象存储、版本化、可迁移、与 Dify 一致 | 本地磁盘 / 云 OSS |
| 元数据存储 | **PostgreSQL** | 事务强、JSONB、与 Dify 一致 | MySQL |
| 评估 | RAGAS | RAG 专用、指标全、自动化 | TruLens |
| 对外接口 | FastAPI | 异步高性能、I/O 密集场景（LLM/向量检索） | Flask |

---

## 5. 调研结论

1. **技术栈自洽**：LangChain + Milvus + BGE-M3 + BGE-Reranker-Large 形成"编排—存储—语义—精排"的完整链路；BGE-M3 同时产出稠密/稀疏向量，与 Milvus 的 `hybrid_search` 天然匹配，这是本方案精度优于纯稠密检索的核心原因。
2. **文档存储采用"分层"方案**：原始文件进 **MinIO**（对象存储），结构化元数据进 **PostgreSQL**，向量与 chunk 文本进 **Milvus**，高频缓存进 **Redis**。四者职责清晰、可独立扩展、可审计回放。
3. **对接 Dify 走原生外部知识库 API**：把 rag-servers 做成实现 Dify External Knowledge API 协议的检索后端，Dify 的 Agent 即可把我们的知识库当内置库使用，兼顾"自建控制力"与"Dify 编排能力"。
4. **质量闭环用 RAGAS**：以"chunk 逆向生成 QA + LLM 质检 + RAGAS 量化"构建可重复的离线评估，反哺检索参数与模型调优。

---

## 附：参考来源

- [Dify — Connect to External Knowledge Base](https://docs.dify.ai/en/self-host/use-dify/knowledge/connect-external-knowledge-base)
- [Dify — External Knowledge API 协议规范](https://docs.dify.ai/en/self-host/use-dify/knowledge/external-knowledge-api)
- [MinIO — Earn your RAG-ing rights with MinIO](https://www.min.io/blog/ai-ml-rag-with-minio)
- [BAAI bge-m3（多语言/多功能/多粒度 Embedding）](https://huggingface.co/BAAI/bge-m3)
- [BAAI bge-reranker-large（重排序）](https://huggingface.co/BAAI/bge-reranker-large)
- [PaddlePaddle/PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- [Milvus 集成概述 / 文档](https://milvus.io/docs/zh/integrations_overview.md)
- [Ragas — Evaluation](https://docs.ragas.io/en/v0.1.21/getstarted/evaluation.html)
