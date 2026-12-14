# Python Code Readability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不改变公共 API、数据结构、数据库 Schema 和运行行为的前提下，使 `rag-servers` 的 Python 代码符合项目中文说明、命名、分段和日志规范。

**Architecture:** 保留当前 `base -> storage/core -> loader/splitter` 模块边界和包级单例，只整理文件结构、导入、说明、局部变量及资源管理。外部服务依赖保持原样，验证过程不连接 MinIO、PostgreSQL、Milvus 或 Embedding 服务。

**Tech Stack:** Python 3、LangChain、PyMilvus、MinIO、psycopg2、RapidOCR、PyMuPDF、python-docx、python-pptx。

## Global Constraints

- 沟通、文件说明、类和函数说明、业务变量备注及日志使用中文。
- Python 单文件纯代码行数小于 300 行（2026-08-26 口径澄清：只统计非空、非注释、且不计入 docstring 的代码行；中文说明、分段注释和空行不受此限）。
- 文件顺序为文件说明、标准库、第三方依赖、项目模块、常量或类型、类与核心函数、入口或导出。
- 主要阶段使用 `#===========一、阶段名称==========`，子步骤使用 `#   1. 子步骤`。
- 不硬编码密钥，不输出密码、Token 或完整敏感数据。
- 不改变公共方法签名、返回结构、数据库 Schema 和对象键规范。
- 当前目录不是 Git 仓库，因此本计划不执行 commit 或 push。

---

### Task 1: 基础配置与包边界

**Files:**
- Modify: `rag-servers/base/config.py`
- Modify: `rag-servers/base/create_logger.py`
- Modify: `rag-servers/config.ini`
- Modify: `rag-servers/README.md`
- Modify: `rag-servers/base/__init__.py`
- Modify: `rag-servers/core/__init__.py`
- Modify: `rag-servers/api/__init__.py`
- Modify: `rag-servers/rag_evaluate/__init__.py`
- Modify: `rag-servers/storage/__init__.py`
- Modify: `rag-servers/edu_document_loaders/__init__.py`
- Modify: `rag-servers/edu_text_spliter/__init__.py`

**Interfaces:**
- Consumes: 现有 `Config`、`logger` 和各包公开类。
- Produces: 保持现有导入路径可用的明确 `__all__` 导出。

- [x] **Step 1: 补齐文件级 Input/Output 与配置字段说明**

```python
"""读取 RAG 服务配置。

Input: config.ini 路径。
Output: 带有服务连接和检索参数的 Config 实例。
"""
```

- [x] **Step 2: 整理导入、常量命名和公开函数 docstring**

```python
def setup_logger(name: str, log_file: str = "logs/app.log") -> logging.Logger:
    """创建控制台与文件日志记录器。

    Args:
        name: 日志记录器名称。
        log_file: 日志文件路径。
    Returns:
        完成处理器配置的日志记录器。
    """
```

- [x] **Step 3: 运行基础模块语法检查**

Run: `python -m compileall -q rag-servers/base`

Expected: 退出码为 0。

### Task 2: 核心处理与同步流程

**Files:**
- Modify: `rag-servers/core/embedding_client.py`
- Modify: `rag-servers/core/document_processor.py`
- Modify: `rag-servers/core/vector_store.py`
- Modify: `rag-servers/core/sync_service.py`
- Create: `rag-servers/core/sync_helpers.py`
- Create: `rag-servers/core/vector_schema.py`

**Interfaces:**
- Consumes: `Config`、加载器、切分器和存储客户端现有接口。
- Produces: 原有 `embedding_client`、`document_processor`、`vector_store`、`sync_service` 单例及方法签名。

- [x] **Step 1: 补齐类、公开方法与 Schema 字段的中文说明**

```python
class DocumentProcessor:
    """将源文件转换为可写入向量库的父子分块。

    Input: 文件路径、知识库标识和文档元数据。
    Return: 与 Milvus 字段对应的分块字典列表。
    """
```

- [x] **Step 2: 使用含义明确的局部变量并整理阶段结构**

```python
#===========二、文档解析与切分==========
#   1. 下载并计算源文件哈希
#   2. 解析父子分块
#   3. 生成稠密与稀疏向量
```

- [x] **Step 3: 将关键日志改为中文参数化日志**

```python
logger.info("====文档入库完成==: %s -> %s 个分块", object_key, chunk_count)
```

- [x] **Step 4: 运行核心模块语法检查**

Run: `python -m compileall -q rag-servers/core`

Expected: 退出码为 0。

### Task 3: 存储客户端

**Files:**
- Modify: `rag-servers/storage/minio_client.py`
- Modify: `rag-servers/storage/postgres_client.py`
- Create: `rag-servers/storage/postgres_schema.py`
- Create: `rag-servers/storage/postgres_admin.py`
- Create: `rag-servers/storage/postgres_utils.py`

**Interfaces:**
- Consumes: `Config` 中现有连接参数。
- Produces: 原有 MinIO、PostgreSQL 方法和返回结构。

- [x] **Step 1: 补齐连接、CRUD 方法的 Args/Returns/Raises**

```python
def download_to(self, object_key: str, target_path: str) -> str:
    """下载对象到本地路径。

    Args:
        object_key: MinIO 对象键。
        target_path: 本地目标路径。
    Returns:
        已写入的本地目标路径。
    Raises:
        S3Error: MinIO 下载失败时由客户端抛出。
    """
```

- [x] **Step 2: 用上下文管理器收敛数据库资源释放并保持事务语义**

```python
with self._conn() as connection:
    with connection.cursor() as cursor:
        cursor.execute(statement, parameters)
```

- [x] **Step 3: 运行存储模块语法检查**

Run: `python -m compileall -q rag-servers/storage`

Expected: 退出码为 0。

### Task 4: OCR 加载器与文本切分器

**Files:**
- Modify: `rag-servers/edu_document_loaders/edu_ocr.py`
- Modify: `rag-servers/edu_document_loaders/edu_pdfloader.py`
- Modify: `rag-servers/edu_document_loaders/edu_docloader.py`
- Modify: `rag-servers/edu_document_loaders/edu_pptloader.py`
- Modify: `rag-servers/edu_document_loaders/edu_imgloader.py`
- Modify: `rag-servers/edu_text_spliter/edu_chinese_recursive_text_splitter.py`
- Modify: `rag-servers/edu_text_spliter/edu_model_text_spliter.py`

**Interfaces:**
- Consumes: 现有文件路径、文本和 LangChain 基类接口。
- Produces: 原有 Loader 类、`get_ocr` 和切分器类。

- [x] **Step 1: 整理导入和删除教学式、失效或调试注释**

```python
#===========二、内容提取==========
#   1. 提取原生文本
#   2. 对满足尺寸阈值的图片执行 OCR
```

- [x] **Step 2: 补齐类与方法的中文 Input/Output/Raises 说明**

```python
def img2text(self) -> str:
    """识别图片中的文本。

    Returns:
        按识别顺序拼接的文本。
    Raises:
        RuntimeError: OCR 引擎初始化或识别失败时抛出。
    """
```

- [x] **Step 3: 将 `p`、`resp`、`ls` 等局部变量改为业务含义明确的名称**

```python
segmentation_pipeline = pipeline(...)
extracted_text_parts: list[str] = []
```

- [x] **Step 4: 运行加载器和切分器语法检查**

Run: `python -m compileall -q rag-servers/edu_document_loaders rag-servers/edu_text_spliter`

Expected: 退出码为 0。

### Task 5: 全量质量验证

**Files:**
- Verify: `rag-servers/**/*.py`
- Create: `rag-servers/tests/test_config.py`
- Create: `rag-servers/pytest.ini`

**Interfaces:**
- Consumes: Tasks 1-4 的全部变更。
- Produces: 可复核的格式、语法、规模和敏感信息检查结果。

- [x] **Step 1: 自动格式化并检查代码规范**

Run: `black rag-servers --exclude "(\.venv|__pycache__)"`

Run: `ruff check rag-servers --exclude .venv --exclude __pycache__`

Expected: 两条命令均退出码为 0。

- [x] **Step 2: 编译全部业务模块**

Run: `python -m compileall -q rag-servers -x "(\.venv|__pycache__)"`

Expected: 退出码为 0。

- [x] **Step 3: 检查单文件规模和测试发现结果**

Run: `pytest rag-servers -q`

Expected: 配置约束测试通过，报告 `1 passed`。

> 2026-08-26 补充：新增 `tests/test_code_standards.py` 固化「纯代码 < 300 行」口径（含文件头说明检查），本步骤预期更新为全部测试通过。

- [x] **Step 4: 检查敏感信息和最终文件列表**

Run: `rg -n "(password|secret|token|access_key)" rag-servers -g "*.py" -g "!.venv/**"`

Expected: 只出现配置字段读取和参数名，不出现硬编码凭据或日志输出。
