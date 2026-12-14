# RAG 知识库系统设计文档

> 项目：Aquilair-dify-RAG（rag-servers，自建 RAG 知识库服务，供 Dify Agent 调用）
> 文档版本：v1.2
> 应用场景：供应链知识库（采购 / 仓储 / 物流 / 供应商 / 计划）
> 配套文档：`RAG调研文档.md`、`embedding、rerank模型部署记录.md`、`Nessie 部署记录.md`

---

## 1. 设计目标与范围

### 1.1 目标

构建一套可独立部署的 RAG 知识库检索服务（rag-servers），通过 Dify「外部知识库 API」协议接入 Dify Agent，实现：

1. **多格式文档接入**：PDF、Word（.docx）、PPT（.pptx）、图片（jpg/png）的解析、OCR、切分、向量化入库。
2. **高精度检索**：稠密向量 + 稀疏向量混合检索 + 重排序，输出带分数与来源的 chunk。
3. **父子块（Parent-Child）策略**：小块精检索、大块补上下文。
4. **可评估**：RAGAS 离线评估闭环。
5. **可运维**：日志、监控、失败重试、水平扩展。

### 1.2 非目标（本期不做）

- 不做文档的在线协同编辑与权限精细到字段级的 RBAC（仅知识库级隔离）。
- 不负责 LLM 生成（生成由 Dify 的 LLM 完成，rag-servers 只负责检索）。
- 不做向量模型的在线训练（Embedding/Rerank 使用开源预训练模型，后续可离线微调）。

### 1.3 技术栈（最终确定）

| 层级 | 选型 |
| --- | --- |
| 编排框架 | LlamaIndex（结构化索引/图编排）+ 底层 pymilvus（混合检索，框架无关） |
| 向量库 | Milvus |
| Embedding | BGE-M3（稠密 1024 维 + 稀疏），稠密走 TEI(8081) + 混合双向量走自建 FlagEmbedding 服务(8090) |
| 重排序 | BGE-Reranker-Large（TEI `8082`，已内置 sigmoid） |
| OCR | PaddleOCR（rapidocr_paddle / RapidOCR） |
| 原始文件存储 | MinIO（S3 兼容对象存储，桶 `rag-docs`） |
| 元数据存储 | PostgreSQL（库 `rag_meta`） |
| 缓存 | Redis（可选） |
| 对外接口 | FastAPI（异步） |
| 评估 | RAGAS |

> **框架边界（重要）**：本系统的检索能力分两层，各用最合适的工具——
> 1. **混合检索（稠密 + 稀疏，本系统核心）**：直接用底层 `pymilvus` 的 `hybrid_search`，**框架无关**（见 §6.2）。因为 LlamaIndex 对 Milvus 稀疏向量（`SPARSE_FLOAT_VECTOR`）的支持较弱，绕开其短板。
> 2. **结构化索引/图（术语、引用关系、摘要树等，见 §12）**：用 **LlamaIndex** 的 Index/Retriever 编排（`KeywordTableIndex` / `KnowledgeGraphIndex` / `SummaryIndex` 等），利用其"索引类型大而全"的优势。
>
> **单一事实源原则**：chunk 文本 + 稠密/稀疏向量只存一份在 Milvus，由 pymilvus 混合检索路径统一读写；LlamaIndex 只做结构化抽取 + 索引编排 + 路由，**不直接读写混合检索那份稠密+稀疏 collection**，二者边界清晰、互不污染。

---

## 2. 总体架构

### 2.1 架构图（文字版）

```
                          ┌──────────────────────────────┐
                          │         Dify Agent           │
                          │  (Workflow / Chatflow / Tool) │
                          └──────────────┬───────────────┘
                                         │ POST /retrieval  (Bearer Token)
                                         ▼
                          ┌──────────────────────────────┐
                          │       rag-servers (FastAPI)   │
                          │                               │
                          │  ┌─────────────────────────┐  │
                          │  │   Retrieval API 层       │  │
                          │  │  (鉴权/参数校验/协议适配) │  │
                          │  └───────────┬─────────────┘  │
                          │  ┌───────────▼─────────────┐  │
                          │  │   检索编排层 (混合检索=pymilvus / 结构化=LlamaIndex) │  │
                          │  │  查询改写→混合检索→重排序 │  │
                          │  └───────────┬─────────────┘  │
                          │  ┌───────────▼─────────────┐  │
                          │  │   入库编排层 (LlamaIndex) │  │
                          │  │  解析→OCR→切分→向量化    │  │
                          │  └───────────┬─────────────┘  │
                          └──────┬───────┼───────┬───────┘
                                 │       │       │
              ┌──────────────────┘       │       └──────────────────┐
              ▼                          ▼                          ▼
     ┌──────────────┐          ┌──────────────┐          ┌──────────────┐
     │    Milvus    │          │  PostgreSQL  │          │    MinIO     │
     │ 稠密+稀疏向量 │          │ 元数据/会话   │          │  原始文件     │
     │ chunk文本/元  │          │ /FQA/映射表  │          │ (PDF/docx/..)│
     └──────────────┘          └──────────────┘          └──────────────┘
                                         │
                              ┌──────────▼──────────┐
                              │  Redis (可选缓存)    │
                              └─────────────────────┘
```

### 2.2 核心模块

| 模块 | 职责 |
| --- | --- |
| `api` | FastAPI 路由：`/retrieval`（Dify 协议）、内部管理接口（上传/删除/状态） |
| `auth` | Bearer Token 鉴权、知识库级隔离 |
| `ingestion` | 文档加载、OCR、切分、向量化、入库（编排用 LlamaIndex；向量写入用 pymilvus） |
| `retrieval` | 查询改写、混合检索、重排序、结果组装（混合检索走 pymilvus 底层；结构化检索走 LlamaIndex） |
| `storage` | Milvus / PostgreSQL / MinIO / Redis 访问封装 |
| `evaluation` | RAGAS 评估、评估集管理 |
| `logging` | 结构化日志（控制台 + 文件） |

### 2.3 代码目录结构

参考 EduRAG 工程化的模块划分，结合本服务的 Dify 对接与存储分层需要，建议目录结构如下：

```
rag-servers/
├── config.ini                     # 配置文件（数据库/模型/检索参数）
├── base/
│   ├── config.py                  # 配置管理（加载 config.ini）
│   └── create_logger.py           # 日志（控制台 + 文件）
├── api/
│   ├── retrieval.py               # Dify 外部知识库 /retrieval 接口
│   └── admin.py                   # 内部管理接口（上传/删除/评估）
├── core/
│   ├── document_processor.py      # 文档加载/OCR/父子块切分
│   ├── vector_store.py            # Milvus 存储 + 混合检索 + 重排序
│   ├── query_classifier.py        # 查询分类（可选，BERT 微调）
│   ├── strategy_selector.py       # 检索策略选择
│   └── rag_system.py              # RAG 检索编排
├── storage/                       # MinIO / PostgreSQL / Redis 访问封装
├── rag_evaluate/
│   └── ragas_evaluate.py          # RAGAS 评估
└── main.py                        # 服务入口
```

---

## 3. 与 Dify 的对接（External Knowledge API）

> 这是 rag-servers 必须严格遵循的对外契约，取自 [Dify External Knowledge API 官方规范](https://docs.dify.ai/en/self-host/use-dify/knowledge/external-knowledge-api)。

### 3.1 鉴权

Dify 对每次请求发送 API Key：

```
Authorization: Bearer {API_KEY}
```

我方负责校验 Key，并据此隔离知识库访问权限。

### 3.2 请求协议

```
POST {endpoint}/retrieval          # Dify 会自动在配置的端点后追加 /retrieval
Content-Type: application/json
```

**请求体：**

| 字段 | 必填 | 类型 | 说明 |
| --- | --- | --- | --- |
| `knowledge_id` | 是 | string | 知识源标识（Dify 创建外部知识库时填的 External Knowledge ID），用于路由到正确知识库 |
| `query` | 是 | string | 用户检索查询 |
| `retrieval_setting` | 是 | object | `{top_k, score_threshold}` |
| `metadata_condition` | 否 | object | 元数据过滤条件（当前 Dify UI 不开放，仅供程序化使用） |

`retrieval_setting`：

| 字段 | 说明 |
| --- | --- |
| `top_k` | 最多返回结果数 |
| `score_threshold` | 最小相似度分数（0~1）；未启用阈值时为 0.0 |

`metadata_condition`：

```json
{
  "logical_operator": "and",          // and | or，默认 and
  "conditions": [
    {"name": "source", "comparison_operator": "=", "value": "procurement"},
    {"name": "year",  "comparison_operator": ">=", "value": 2024}
  ]
}
```

**示例请求：**

```json
{
  "knowledge_id": "kb-supplychain-001",
  "query": "华东仓的安全库存天数是多少？",
  "retrieval_setting": {"top_k": 3, "score_threshold": 0.5}
}
```

### 3.3 响应协议

HTTP 200 + JSON：

```json
{
  "records": [
    {
      "content": "华东仓安全库存天数默认设为 15 天，旺季（11 月至次年 1 月）调整为 25 天。",
      "score": 0.98,
      "title": "仓储作业指导书.pdf",
      "metadata": {"source": "warehouse", "chunk_id": "c_xxx", "parent_id": "p_yyy"}
    }
  ]
}
```

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `content` | string | 检索到的文本块（Dify 作为上下文给 LLM） |
| `score` | float | 相似度分数 **0~1**，用于阈值过滤与排序 |
| `title` | string | 来源文档标题 |
| `metadata` | object | 任意键值；**必须是对象 `{}`，不能为 null** |

**关键约束（必须处理）：**

1. `metadata` 不能为 null，必须返回 `{}` 或对象，否则 Dify 检索管线报错。
2. `content` 与 `score` 必须存在；缺失会导致结果不完整或无法排序。
3. `score` 必须是 **0~1** 的相似度分数。TEI 的 `bge-reranker-large` 已内置 sigmoid，`/rerank` 直接返回 0~1 分数，无需再归一化；若换用其它重排实现，需自行确保落到 0~1。
4. 无结果时返回 `{"records": []}`。

### 3.4 错误处理

非 200 状态码会作为错误浮出给用户。可选返回结构化错误：

```json
{"error_code": 1002, "error_msg": "Authorization failed."}
```

| 建议错误码 | 含义 |
| --- | --- |
| 1001 | Authorization 头格式非法 |
| 1002 | 鉴权失败 |
| 2001 | 知识库不存在 |

---

## 4. 数据模型设计

### 4.1 Milvus Collection（向量库）

Collection 名建议：`rag_chunks`（也可按知识库分 Collection 或 Partition）。

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `id` | VARCHAR (主键) | chunk 唯一 ID（建议 ULID/UUID） |
| `dense_vector` | FLOAT_VECTOR (1024) | BGE-M3 稠密向量 |
| `sparse_vector` | SPARSE_FLOAT_VECTOR | BGE-M3 稀疏向量（词法匹配） |
| `text` | VARCHAR | 子块内容（检索命中的正文） |
| `parent_id` | VARCHAR | 父块 ID |
| `parent_content` | VARCHAR | 父块完整内容（检索命中后返回它补上下文） |
| `knowledge_id` | VARCHAR | 知识库 ID（Dify External Knowledge ID） |
| `doc_id` | VARCHAR | 所属文档 ID |
| `source` | VARCHAR | 元数据过滤字段（如业务域：采购/仓储/物流/计划） |
| `title` | VARCHAR | 文档标题 |
| `timestamp` | INT64 | 时间戳 |

**索引参数（建议）：**

| 字段 | 索引类型 | 度量 | 参数 |
| --- | --- | --- | --- |
| `dense_vector` | IVF_SQ8（或 HNSW） | IP | `nlist≈sqrt(文档数)`，查询 `nprobe` 按需调 |
| `sparse_vector` | SPARSE_INVERTED_INDEX | IP | — |

> 说明：BGE-M3 稠密向量通常已归一化，`IP` 与 `COSINE` 等价；稀疏向量用 `IP` 度量。

### 4.2 PostgreSQL 表（元数据）

> 数据库名 `rag_meta`：复用 `192.168.1.150:5432` 实例，但**新建独立库**，勿与 Nessie 的 `nessie` 库共用（两者是不同业务，隔离更安全）。

```sql
-- 知识库表
CREATE TABLE knowledge_base (
  id            VARCHAR PRIMARY KEY,      -- 对应 Dify External Knowledge ID
  name          VARCHAR NOT NULL,
  description   TEXT,
  config        JSONB,                    -- 检索参数、模型路径等
  created_at    TIMESTAMPTZ DEFAULT now()
);

-- 文档注册表
CREATE TABLE document (
  id            VARCHAR PRIMARY KEY,
  knowledge_id  VARCHAR NOT NULL REFERENCES knowledge_base(id),
  title         VARCHAR NOT NULL,
  file_name     VARCHAR,
  object_key    VARCHAR NOT NULL,         -- MinIO 对象键
  file_type     VARCHAR,                  -- pdf/docx/pptx/image
  status        VARCHAR,                  -- pending/parsing/ingested/failed
  chunk_count   INT DEFAULT 0,
  error_msg     TEXT,
  created_at    TIMESTAMPTZ DEFAULT now(),
  updated_at    TIMESTAMPTZ DEFAULT now()
);

-- chunk 映射表（追溯父子关系与向量实体）
CREATE TABLE chunk_map (
  chunk_id      VARCHAR PRIMARY KEY,      -- 与 Milvus id 一致
  parent_id     VARCHAR NOT NULL,
  doc_id        VARCHAR NOT NULL REFERENCES document(id),
  knowledge_id  VARCHAR NOT NULL,
  entity_id     BIGINT,                   -- Milvus 返回的实体 ID（可选）
  created_at    TIMESTAMPTZ DEFAULT now()
);

-- 会话表（多轮对话，供历史改写策略使用）
CREATE TABLE session (
  id            VARCHAR PRIMARY KEY,
  user_id       VARCHAR,
  messages      JSONB,                    -- 最近 N 轮 {role, content}
  updated_at    TIMESTAMPTZ DEFAULT now()
);

-- FQA 高频问答对表（可选）
CREATE TABLE fqa (
  id            VARCHAR PRIMARY KEY,
  question      TEXT NOT NULL,
  answer        TEXT,
  knowledge_id  VARCHAR,
  similarity    FLOAT,
  created_at    TIMESTAMPTZ DEFAULT now()
);
```

**索引设计**（针对高频查询路径）：

```sql
-- 文档：按知识库 + 状态查询（管理后台列表、失败重试）
CREATE INDEX idx_document_kb_status ON document (knowledge_id, status);
-- 文档：按对象键反查（MinIO 对象 → 文档），需唯一
CREATE UNIQUE INDEX idx_document_object_key ON document (object_key);
-- chunk 映射：删除/重建文档时按 doc_id 快速清空
CREATE INDEX idx_chunk_map_doc ON chunk_map (doc_id);
-- chunk 映射：按父块回溯
CREATE INDEX idx_chunk_map_parent ON chunk_map (parent_id);
-- 会话：按用户查最近会话
CREATE INDEX idx_session_user ON session (user_id, updated_at DESC);
-- FQA：按知识库过滤
CREATE INDEX idx_fqa_kb ON fqa (knowledge_id);
```

### 4.3 MinIO 对象键规范

> 桶名 `rag-docs`：复用 `192.168.1.150:19000` 实例，但**新建独立桶**，勿与 Nessie 的 `warehouse` 桶混用。

```
{knowledge_id}/{doc_id}/{原始文件名}
```

- `document.object_key` 存桶内对象键（不含桶名），完整路径为 `rag-docs/{object_key}`。
- 每个文档对应一个对象键。
- 支持版本控制，便于重放解析。

### 4.4 文档生命周期与事务

PostgreSQL 这层"账本"的核心价值在于用**事务**保证跨存储（PG / Milvus / MinIO）的一致性。两个关键流程：

**① 文档删除（幂等清理）**：

```python
def delete_document(tx, doc_id):
    # 1. 事务内：读对象键、清 chunk 映射、标记文档删除
    object_key = tx.query_one("SELECT object_key FROM document WHERE id=%s", doc_id)
    tx.execute("DELETE FROM chunk_map WHERE doc_id=%s", doc_id)
    tx.execute("UPDATE document SET status='deleted' WHERE id=%s", doc_id)
    tx.commit()
    # 2. 事务提交后：删 Milvus 向量（按 doc_id 过滤 delete）
    milvus.delete(collection_name, expr=f'doc_id == "{doc_id}"')
    # 3. 最后：删 MinIO 原文件（可延迟/归档，保留审计）
    minio.remove_object(object_key)
```

> 顺序说明：先动 PostgreSQL（账本，可回滚），再删 Milvus（向量），最后删 MinIO（文件）。即使中途失败，账本已提交的状态可据此补偿，不会出现"账本有记录但向量没了"的不一致。

**② 重建索引（切分/模型升级后 reindex）**：

```python
def reindex_document(tx, doc_id):
    tx.execute("UPDATE document SET status='reindexing' WHERE id=%s", doc_id)
    tx.execute("DELETE FROM chunk_map WHERE doc_id=%s", doc_id)   # 清旧映射
    tx.commit()
    milvus.delete(collection_name, expr=f'doc_id == "{doc_id}"')  # 清旧向量
    # 重新解析 → 切分 → 编码 → 写 Milvus → 回填 chunk_map
    ...
    tx.execute("UPDATE document SET status='ingested', chunk_count=%s WHERE id=%s", n, doc_id)
    tx.commit()
```

---

## 5. 入库流程（Ingestion Pipeline）

### 5.1 流程

```
上传/注册文档
   │
   ├─ 1. 原始文件写入 MinIO（生成 object_key）
   ├─ 2. PostgreSQL 写入 document 记录（status=pending）
   ├─ 3. 选择加载器（按文件类型）
   │      ├─ PDF  → PyMuPDF(fitz) 提文本 + 提取图片 → PaddleOCR
   │      ├─ Word → python-docx 遍历 Paragraph/Table + 内嵌图片 OCR
   │      ├─ PPT  → python-pptx 按视觉顺序(top,left)遍历 shape + 图片 OCR
   │      └─ 图片 → 直接 PaddleOCR
   │        ↓ 得到「纯文本 + OCR 文本 + 元数据」的 Document
   ├─ 4. 文本切分（父子块策略，见 7.1）
   │        ↓ 得到子块（含 parent_id / parent_content 元数据）
   ├─ 5. BGE-M3 编码子块 → 稠密向量 + 稀疏向量（调 8090 双向量服务，见 6.2）
   ├─ 6. 写入 Milvus（向量 + text + parent_content + 元数据标量字段）
   ├─ 7. PostgreSQL 写 chunk_map，更新 document.status=ingested
   └─ 8. （可选）写入 Redis 失效标记，触发 FQA 缓存更新
```

### 5.2 文档加载器设计（LangChain BaseLoader）

统一约定：继承 `langchain_core.document_loaders.BaseLoader`，实现 `__init__` 与 `lazy_load`，将整个文档的提取结果 + 元数据作为一个（或多个）`Document` yield。

- **PDF 加载器**：`fitz.open()` 打开 → 逐页 `page.get_text()` 提原生文本 → `page.get_image_info(xrefs=True)` 拿图片 → 超过阈值（如页面 60%）的图片走 OCR → 处理 `page.rotation` 方向 → 合并文本与 OCR。
- **Word 加载器**：`docx.Document()` → `iter_block_items` 统一遍历段落/表格 → 段落提 `block.text` + 用 XPath（`.//pic:pic`、`.//a:blip/@r:embed`）找内嵌图片 OCR → 表格遍历单元格 → 合并。
- **PPT 加载器**：`pptx.Presentation()` → 逐张 slide → shape 按 `(top, left)` 视觉排序 → 文本框/表格/图片（`shape_type==13` 取 `image.blob` OCR）/组合（`shape_type==6` 递归）→ 合并。
- **图片加载器**：`rapidocr_paddle.RapidOCR` 直接识别 → 合并文本行。

**加载器分发与元数据注入**（参考 EduRAG 实现，已适配供应链业务域）：

```python
# 按扩展名分发加载器（.md 用 Markdown 加载器，其余走自定义加载器）
document_loaders = {
    ".pdf": PDFLoader, ".docx": DocxLoader, ".pptx": PPTLoader,
    ".jpg": ImageLoader, ".png": ImageLoader, ".md": UnstructuredMarkdownLoader,
}

def load_documents_from_directory(directory_path):
    documents = []
    # 从目录名提取业务域，如 "procurement_data" -> "procurement"
    source = os.path.basename(directory_path).replace("_data", "")
    for root, _, files in os.walk(directory_path):
        for file in files:
            file_path = os.path.join(root, file)
            ext = os.path.splitext(file_path)[1].lower()
            if ext in document_loaders:
                try:
                    loaded = document_loaders[ext](file_path).load()
                    for doc in loaded:
                        doc.metadata["source"] = source          # 业务域（采购/仓储/物流）
                        doc.metadata["file_path"] = file_path    # 源文件路径
                        doc.metadata["timestamp"] = datetime.now().isoformat()
                    documents.extend(loaded)
                except Exception as e:
                    logger.error(f"加载文件 {file_path} 失败: {e}")
    return documents
```

### 5.3 OCR 实例（单例）

```python
from rapidocr_paddle import RapidOCR
ocr = RapidOCR()   # 进程内单例，避免重复加载模型
```

### 5.4 异步与失败处理

- 入库是耗时任务（OCR、编码、写库），用后台任务/任务队列执行，API 立即返回 `document_id + status=pending`。
- 状态机：`pending → parsing → ingested | failed`，失败记录 `error_msg` 支持重试。
- 幂等：以 `doc_id` 为键，重跑前清理该文档已有 chunk（删除 Milvus 实体 + chunk_map 记录）。

---

## 6. 检索流程（Retrieval Pipeline）

### 6.1 流程

```
Dify 请求 (knowledge_id, query, retrieval_setting, metadata_condition)
   │
   ├─ 1. 鉴权 + 参数校验（knowledge_id 是否存在）
   ├─ 2.（可选）查询改写策略选择（见 7.2）
   ├─ 3. BGE-M3 编码 query → 稠密向量 + 稀疏向量（调 8090 双向量服务，见 6.2）
   ├─ 4. Milvus hybrid_search 混合检索
   │      ├─ 稠密向量 ANN（IP，nprobe）
   │      ├─ 稀疏向量 ANN（IP）
   │      ├─ 过滤：knowledge_id == X（+ metadata_condition 转 filter 表达式）
   │      └─ 结果融合（WeightedRanker / RRFRanker）
   ├─ 5. 命中子块 → 取 parent_id → 去重父块 → 返回 parent_content
   ├─ 6. BGE-Reranker-Large 对去重父块重排序（[[query, parent_content]]）
   ├─ 7. 取 top_k 重排后的父块（TEI 已返回 0~1 分数）
   └─ 8. 组装 Dify 响应 records[]
```

### 6.2 混合检索实现（关键代码骨架）

```python
import requests
from pymilvus import AnnSearchRequest, WeightedRanker

# 双向量由自建 FlagEmbedding 服务（192.168.1.91:8090）产出，
# 一次请求同时返回 dense(1024) + sparse，避免本地加载模型。
BGE_M3_HYBRID_URL = "http://192.168.1.91:8090/embed"

def embed_hybrid(self, texts):
    """调 8090 双向量服务，返回 (dense_list, sparse_dict_list)。"""
    resp = requests.post(
        BGE_M3_HYBRID_URL,
        json={"inputs": texts},
        timeout=30,
    )
    resp.raise_for_status()   # 非 200 抛异常，交由上层重试/降级
    data = resp.json()
    dense = data["dense"]                          # List[List[float]]，1024 维
    # sparse[i] = {"indices": [...], "values": [...]}
    sparse_dicts = [
        {i: v for i, v in zip(s["indices"], s["values"])}
        for s in data["sparse"]
    ]
    return dense, sparse_dicts

def hybrid_search(self, query, top_k, knowledge_id, metadata_condition=None):
    dense_list, sparse_dicts = self.embed_hybrid([query])
    dense = dense_list[0]
    sparse_dict = sparse_dicts[0]

    # 过滤表达式：知识库隔离 + 元数据过滤
    # 例：knowledge_id == "kb-supplychain-001" and source == "procurement"
    expr = f'knowledge_id == "{knowledge_id}"'
    if metadata_condition:
        expr += " and " + self._to_expr(metadata_condition)

    req_dense = AnnSearchRequest(
        data=[dense], anns_field="dense_vector",
        param={"metric_type": "IP", "nprobe": self.nprobe},
        limit=top_k * self.recall_ratio, expr=expr)     # 多召回，为重排留余量
    req_sparse = AnnSearchRequest(
        data=[sparse_dict], anns_field="sparse_vector",
        param={"metric_type": "IP"},
        limit=top_k * self.recall_ratio, expr=expr)

    res = self.client.hybrid_search(
        collection_name=self.collection_name,
        reqs=[req_dense, req_sparse],
        ranker=WeightedRanker(1.0, 0.7),                # 稠密权重 1.0，稀疏权重 0.7
        limit=top_k * self.recall_ratio,
        output_fields=["text", "parent_id", "parent_content",
                       "knowledge_id", "doc_id", "source", "title"])[0]
    return self._hits_to_docs(res)
```

### 6.3 重排序（TEI 服务调用）

```python
import requests

TEI_RERANK_URL = "http://192.168.1.91:8082/rerank"

def rerank(self, query, parent_docs, top_k):
    texts = [d.page_content for d in parent_docs]
    resp = requests.post(
        TEI_RERANK_URL,
        json={"query": query, "texts": texts, "truncate": True},
        timeout=30,
    )
    resp.raise_for_status()
    # TEI /rerank 返回 [{"index": i, "score": 0.0~1.0}, ...]，已按 score 降序
    hits = resp.json()
    ranked = [parent_docs[h["index"]] for h in hits]
    scores = [h["score"] for h in hits]
    return ranked[:top_k], scores
```

**分数口径说明**：TEI 的 `bge-reranker-large` 已内置 sigmoid，`/rerank` 返回的 `score` 天然是 **0~1** 且已按分数降序，直接满足 Dify 的 `score ∈ [0,1]` 约束，无需再做归一化。

---

## 7. 关键设计细节

### 7.1 父子块切分（Parent-Child Chunking）

**问题**：块太大→检索不精准；块太小→上下文缺失、语义不完整。

**方案**：先切父块，再在每个父块内切子块；子块元数据保存 `parent_id` 与 `parent_content`。**子块做 Embedding 入库**，检索命中子块后**返回父块内容**给 LLM。

| 概念 | 大小（推荐） | 重叠 | 用途 |
| --- | --- | --- | --- |
| 父块 | 1200 字符 | 150 | 语义完整，作为返回给 LLM 的上下文 |
| 子块 | 300 字符 | 50 | 精细检索、精确命中 |

**切分器选择**（按文档类型）：

| 文档 | 切分器 |
| --- | --- |
| Markdown | `MarkdownTextSplitter`（按标题结构） |
| 无段落标识的纯文本（如爬虫文本） | `AliTextSplitter` |
| 其它（含中文通用） | 自定义 `ChineseRecursiveTextSplitter` |

**ChineseRecursiveTextSplitter**：继承 `RecursiveCharacterTextSplitter`，改写分隔符列表为中文标点 + 换行：

```python
separators = ["\n\n", "\n", "。|！|？", r"\.\s|\!\s|\?\s", "；|;\s", "，|,\s"]
```

**父子块 ID 生成约定**（参考 EduRAG 实现）：

```python
parent_id = f"doc_{i}_parent_{j}"                              # 父块 ID：第 i 个文档的第 j 个父块
sub_chunk.metadata["parent_id"] = parent_id                    # 子块记录父块 ID
sub_chunk.metadata["parent_content"] = parent_doc.page_content # 子块携带父块全文
sub_chunk.metadata["id"] = f"{parent_id}_child_{k}"            # 子块唯一 ID
```

**可选增强**：达摩院 `nlp_bert_document-segmentation_chinese-base` 文档语义分割模型（`modelscope.pipeline`），对文本做语义层段落切分，准确度与效率更优，作为高级切分选项。

### 7.2 查询改写策略

在检索前，用 LLM 依据提示词 + few-shot 选择策略（可配置开关）：

| 策略 | 做法 | 适用 |
| --- | --- | --- |
| 直接检索 | 原 query 直接检索 | 意图明确 |
| HyDE | 先生成假设答案再检索 | 抽象问题 |
| 子查询 | 拆成多个子问题分别检索再合并去重 | 多实体/多方面的复杂问题 |
| 回溯改写 | 把复杂问题简化为更基础的检索问题 | 复杂难检索 |
| 历史会话改写 | 结合多轮上下文补全缺失信息 | 多轮对话 |

> 策略选择用 Prompt 实现（后期可基于自有数据微调分类器）。对 Dify 外部知识库场景，Dify 传的是单条 `query`，历史改写能力需依赖我方维护的 `session` 表（若走多轮）。

**查询分类（可选增强）**：EduRAG 用 `BertForSequenceClassification` 微调 `bert-base-chinese`，把查询分为「通用知识」（LLM 直接答）与「专业咨询」（走检索）。供应链场景可类比为「通用闲聊 vs 供应链专业问题」二分，用于 FQA 命中优先或检索路由；Dify 场景下路由多由 Dify 编排完成，本服务可保留该能力做内部优化。

### 7.3 召回率优化手段（问题排查清单）

当召回率低时，按以下顺序调整：

1. 增大 `nprobe`（检索簇数越多越准）；
2. 增大召回数量 `limit`（为重排留余量）；
3. 调低建索引 `nlist`（单簇向量越多，簇内暴力越充分）；
4. 升级索引类型：IVF_PQ → IVF_SQ8 → HNSW（或小数据用 FLAT）；
5. 调整/微调重排模型，让有效文档排名靠前。

---

## 8. 接口设计（API）

### 8.1 对外（Dify 调用）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/retrieval` | Dify 外部知识库检索（协议见第 3 章） |
| GET | `/healthz` | 健康检查 |

### 8.2 内部管理接口（管理后台/脚本调用，需管理员鉴权）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/kb` | 创建知识库 |
| POST | `/api/kb/{kb_id}/documents` | 上传/注册文档（触发入库） |
| GET | `/api/kb/{kb_id}/documents/{doc_id}` | 查询入库状态 |
| DELETE | `/api/kb/{kb_id}/documents/{doc_id}` | 删除文档及其向量 |
| POST | `/api/kb/{kb_id}/reindex` | 重建索引（切分/模型升级后） |
| POST | `/api/eval` | 触发 RAGAS 评估 |

### 8.3 统一响应结构（内部接口）

```json
{"code": 0, "message": "ok", "data": {...}}
```

---

## 9. 评估体系（RAGAS）

### 9.1 评估闭环

```
[已入库 chunk] → LLM 逆向生成 QA → LLM 质量审核
      → RAG 系统跑样本(记录 contexts + answer)
      → 构造评估集 → RAGAS 量化 → 指标报告 → 反哺参数调优
```

### 9.2 评估数据集格式

```json
[
  {
    "question": "供应商A的付款账期是多少天？",
    "contexts": ["供应商A的付款账期为月结 60 天，账期从验收合格并收到发票之日起计算。"],
    "answer": "供应商A的付款账期是月结 60 天。",
    "ground_truth": "月结 60 天"
  }
]
```

### 9.3 指标与阈值建议

| 指标 | 阶段 | 含义 | 建议基线 |
| --- | --- | --- | --- |
| Context Relevance | 检索 | 上下文是否都与问题相关 | ≥ 0.8 |
| Context Recall | 检索 | 真实答案能否从上下文推出 | ≥ 0.8 |
| Faithfulness | 生成 | 答案是否忠实于上下文（无幻觉） | ≥ 0.85 |
| Answer Relevance | 生成 | 答案是否切题 | ≥ 0.85 |

### 9.4 评估触发方式

- 离线：管理接口触发，跑完整评估集，输出 JSON 报告 + 日志；
- 回归：切分/索引/模型参数变更后必跑，防止指标回退。

---

## 10. 部署与运维

### 10.1 服务拓扑（基于现有基础设施）

实际基础设施分布在两台机器：

| 组件 | 地址 | 说明 |
| --- | --- | --- |
| BGE-M3 混合双向量服务 | `192.168.1.91:8090` | 自建 FlagEmbedding 服务（`bge-m3-hybrid`），一次产出 dense+sparse，混合检索主用 |
| BGE-M3 稠密服务（TEI） | `192.168.1.91:8081` | TEI 纯稠密，作兜底 |
| BGE-Reranker-Large（TEI） | `192.168.1.91:8082` | TEI 重排序，返回 0~1 分数 |
| PostgreSQL | `192.168.1.150:5432` | 新建库 `rag_meta`（与 Nessie 的 `nessie` 库分离） |
| MinIO | `192.168.1.150:19000` | 新建桶 `rag-docs`（与 Nessie 的 `warehouse` 桶分离） |
| Milvus | 待部署 | 向量库，就近部署在有内网直连的机器 |
| rag-servers | 待部署 | FastAPI 服务，独立容器可水平扩 |
| Redis | 可选 | 高频问答缓存 |

> GPU 说明：`192.168.1.91` 为双 RTX 4090。BGE-M3 混合服务占用 GPU#0；`llm-qwen`（Qwen 27B）为吃卡大户，必要时保持 stop 状态释放显存（详见 `embedding、rerank模型部署记录.md`）。

### 10.2 日志规范

- 使用 `logging`，同时输出控制台 + 文件（参考项目实践）；
- 关键日志点：请求鉴权、入库各阶段、检索耗时、重排结果、错误堆栈、评估结果；
- 日志级别按处理器独立设置（控制台 WARNING 以上，文件 INFO 以上）。

### 10.3 配置项（建议）

| 配置 | 说明 |
| --- | --- |
| `BGE_M3_HYBRID_URL` | BGE-M3 混合双向量服务（`http://192.168.1.91:8090/embed`），混合检索主用 |
| `TEI_DENSE_URL` | BGE-M3 稠密兜底服务（`http://192.168.1.91:8081/embed`） |
| `TEI_RERANK_URL` | BGE-Reranker 服务（`http://192.168.1.91:8082/rerank`），返回 0~1 分数 |
| `MILVUS_*` | Milvus 连接参数 |
| `PG_DSN` | PostgreSQL 连接串（`192.168.1.150:5432`，库 `rag_meta`） |
| `MINIO_ENDPOINT` | MinIO 端点（`192.168.1.150:19000`） |
| `MINIO_BUCKET` | 原始文件桶名（`rag-docs`） |
| `RETRIEVAL_K` | 最终返回 top_k |
| `CANDIDATE_M` | 重排后取前 M 个 |
| `RECALL_RATIO` | 初检索召回放大倍数 |
| `DENSE_WEIGHT` / `SPARSE_WEIGHT` | 混合检索权重（如 1.0 / 0.7） |
| `NPROBE` / `NLIST` | 向量索引检索参数 |

> 检索/切分关键默认值（参考 EduRAG 生产参数，可按业务数据量调优）：`parent_chunk_size=1200`、`child_chunk_size=300`、`parent_overlap=150`、`child_overlap=50`、`retrieval_k=3`、`candidate_m=2`、混合检索稠密:稀疏权重 `1.0 : 0.7`。

---

## 11. 风险与后续优化

| 风险/局限 | 应对 |
| --- | --- |
| 重排模型推理慢、占用 GPU | 批量预测、控制召回量、GPU 半精度（fp16）、必要时量化 |
| 混合检索权重需手工调 | 引入 RRFRanker 免调权重，或用查询自适应权重 |
| 查询改写依赖 Prompt 稳定性 | few-shot 规范化输出，后期微调分类器 |
| 扫描版 PDF 大量依赖 OCR，耗时 | 按图片尺寸阈值过滤、异步队列、缓存 OCR 结果 |
| 分数口径不满足 Dify 0~1 约束 | TEI rerank 已返回 0~1；若换其它重排实现需自行归一化 |
| Milvus 单机规模上限 | 升级集群部署；按知识库分 Partition/Collection |
| 评估集偏差（LLM 生成） | 人工抽检 + 定期更新评估集 |

**后续优化方向**：

1. 稀疏+稠密查询自适应权重（学习每个 query 的融合比例）；
2. 重排模型基于自有数据微调；
3. 引入多模态（图/表）内容理解，增强图文混排文档召回；
4. 引入缓存命中（Redis 高频问答对），降低检索与 LLM 成本；
5. 向量索引升级为 HNSW/GPU 索引以支撑更大规模与更低延迟。

---

## 12. 面向国标数据的索引结构选型与高级检索路线图

> 本章基于对 `rag-data/` 下 10 份国标/行标（GB/T、GB/Z）的**抽样解析**得出，回答"是否需要知识图谱/多跳/摘要树，复杂度如何"的问题。

### 12.1 源数据实测结论

抽样解析了 `GBT+18354-2021物流术语.pdf`（41 页）与 `GBT+46888-2025数字化供应链 采购管理规范.pdf`（15 页），两类国标结构如下：

| 类型 | 代表文档 | 结构特征 |
| --- | --- | --- |
| **术语类标准** | GB/T 18354 物流术语 | 8 章术语分类（基础/作业服务/技术设施/信息/管理/国际）+ 参考文献 + **中英文索引**；词条格式 `编号 中文术语 英文术语` + 定义 + 可选 `注`/`[来源: GB/T xxxx]` |
| **条款类规范** | GB/T 46888 采购管理规范 | `1 范围 / 2 规范性引用 / 3 术语定义 / 4 缩略语 / 5 原则 / 6 策划 / 7 要求 / 8 证实方法`；条款号层级 `5.1`、`6.2.3`、`7.4.3`；术语带 `[来源: GB/T33456—2016, 3.2]` 跨标准引用 |

三点共性结论：

1. **结构规整、术语/条款密集**——词条与条款格式高度一致，机器可解析；
2. **存在标准间引用关系**（`规范性引用文件` 章节 + 定义后的 `[来源: GB/T xxxx]`），这是轻量"引用图"，不是复杂实体关系网；
3. **PDF 提取的数字为全角**（`１/２/３`、`５．１`），入库前必须做全角→半角归一化，否则条款号/术语号无法匹配。

### 12.2 结论：本批国标**不需要完整知识图谱**

明确回答：这批数据是"规范性条款 + 术语定义 + 标准间引用"，不是"实体之间的复杂推理关系网"。真实的检索诉求是三类：

1. 术语精确定义（"什么是冷链物流？"→ GB/T 28577 原文定义 + 标准号溯源）；
2. 条款级定位（"采购管理规范对供应商准入要求了什么？"→ 按条款号取内容）；
3. 标准引用关系（"食品冷链物流追溯遵循哪些相关标准？"→ A 引用 B）。

**这三类用"结构化抽取 + 轻量引用表"即可解决约 80%，无需 `KnowledgeGraphIndex + Neo4j` 的完整知识图谱。**

### 12.3 索引结构选型（多索引并存）

| 索引 | 存储 | 支撑能力 | 是否需要新组件 |
| --- | --- | --- | --- |
| ① 向量索引（现状） | Milvus 稠密+稀疏 + 重排序 | 语义模糊召回 | 否（已有） |
| ② **术语定义索引** | PostgreSQL 术语表 + 专用稠密索引（或 Milvus 独立 collection） | 术语精确命中 + 来源溯源 | 需新增结构化抽取 |
| ③ **条款级 chunk + 元数据** | Milvus（`clause_no`/`standard_no` 标量字段） | 条款号精确定位与过滤 | 改切分器（轻量） |
| ④ **标准引用关系表** | PostgreSQL 表 `standard_cites(citing, cited)` | 跨标准引用/一跳展开 | 需新增引用抽取 |

### 12.4 高级检索能力分阶段路线图（复杂度渐进）

**第一梯队（立即做，成本低、收益高、不动架构）**：

1. 条款级结构化切分：规范类按条款号切 chunk，注入 `standard_no` + `clause_no` 元数据（先做全角归一化）；
2. 术语定义结构化抽取：把 `编号/中文术语/英文术语/定义/来源标准` 抽进术语表，建术语索引——这比"向量召回术语"精确得多；
3. 检索时术语精确命中优先于向量模糊召回。

**第二梯队（真有多跳/引用问题再上）**：

4. 抽取 `[来源:...]` 与 `规范性引用文件` 生成 `standard_cites` 表，检索命中的标准做一跳引用展开；
5. 多跳检索：用 LangChain 的查询分解 + 多轮检索 + 去重合并（即设计文档 7.2 节已有雏形，**无需换栈**）。

**第三梯队（谨慎，确有明确场景才做）**：

6. 只有出现大量"跨多个标准的推理性关系问答"（如"追溯义务的承担主体有哪些、各标准如何分工"）时，才引入 LlamaIndex `KnowledgeGraphIndex` + 图数据库做真·知识图谱。

### 12.5 复杂度结论（回答"会不会更复杂"）

- **第一、二梯队的增量复杂度远低于完整知识图谱**，且全部在"LangChain + 现有 Milvus/PostgreSQL"内完成，不换框架、不上图库；
- 真正的大复杂度来自**第三梯队（知识图谱）**，但那是"实体关系抽取流水线 + Neo4j + 图维护 + 更重评估"，且对纯国标文本性价比低；
- **摘要树**（"这份标准总体规定了什么"）属于轻量增强，LangChain 手写 summarization chain 即可，不影响架构。

---

## 附：接口契约速查

- 检索入口：`POST /retrieval`
- 请求核心字段：`knowledge_id`、`query`、`retrieval_setting.top_k`、`retrieval_setting.score_threshold`
- 响应核心字段：`records[].{content, score, title, metadata}`
- 约束：`score ∈ [0,1]`，`metadata` 必须为对象（可为 `{}`），无结果返回 `{"records": []}`
