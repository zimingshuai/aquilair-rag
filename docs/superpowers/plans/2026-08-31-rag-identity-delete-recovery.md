# RAG 文档隔离与删除恢复 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 修复跨知识库同名文档 ID 冲突和删除中途失败后无法重试的问题，并验证真实存储及模型服务连接。

**Architecture:** 文档 ID 由知识库 ID 与文件名共同生成，确保 PostgreSQL 主键、Milvus `doc_id` 和 chunk ID 在知识库间隔离。删除流程先清理可幂等重试的外部资源，再把 PostgreSQL 状态提交为 `deleted`，避免失败状态被提前隐藏；旧数据直接清除，不保留兼容分支。

**Tech Stack:** Python 3.12、pytest、PostgreSQL/psycopg2、MinIO、Milvus/PyMilvus、HTTP 模型服务。

## Global Constraints

- 不硬编码、打印或记录密钥，凭据只从项目 `.env` 或进程环境变量读取。
- 不修改数据库 Schema，不删除文件，不提交或推送 Git。
- 所有新增日志使用中文，公开函数和业务变量提供中文说明。
- 真实连接验证使用只读或无副作用请求；不写入生产数据。

---

### Task 1: 跨知识库文档标识

**Files:**
- Modify: `rag-servers/storage/postgres_utils.py`
- Modify: `rag-servers/api/admin.py`
- Modify: `rag-servers/core/sync_service.py`
- Test: `rag-servers/tests/test_admin_api.py`
- Test: `rag-servers/tests/test_sync_service.py`

**Interfaces:**
- Consumes: `knowledge_id: str` 与 `file_name: str`。
- Produces: `stable_doc_id(knowledge_id: str, name: str) -> str`，同库同名稳定、跨库同名不同。

- [x] **Step 1: Write the failing test**

```python
def test_stable_doc_id_is_scoped_by_knowledge_base() -> None:
    assert stable_doc_id("kb-a", "标准.pdf") != stable_doc_id("kb-b", "标准.pdf")
    assert stable_doc_id("kb-a", "标准.pdf") == stable_doc_id("kb-a", "标准.pdf")
```

- [x] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python -m pytest tests/test_admin_api.py -q`
Expected: FAIL，现有函数只接收文件名，无法形成知识库作用域。

- [x] **Step 3: Write minimal implementation**

```python
def stable_doc_id(knowledge_id: str, name: str) -> str:
    identity = f"{knowledge_id}\0{name}"
    return hashlib.sha1(identity.encode("utf-8")).hexdigest()[:16]
```

同时把上传、同步和失败状态回写调用统一改为传入 `knowledge_id`。

- [x] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python -m pytest tests/test_admin_api.py tests/test_sync_service.py -q`
Expected: PASS。

### Task 2: 删除失败可恢复

**Files:**
- Modify: `rag-servers/api/admin.py`
- Modify: `rag-servers/core/sync_service.py`
- Test: `rag-servers/tests/test_admin_api.py`
- Test: `rag-servers/tests/test_sync_service.py`

**Interfaces:**
- Consumes: 已定位的 `doc_id`、`object_key` 和知识库文档记录。
- Produces: 删除成功后状态为 `deleted`；Milvus 删除失败时账本仍保持可重试状态。

- [x] **Step 1: Write the failing test**

```python
def test_delete_vector_failure_keeps_document_retryable(client, monkeypatch) -> None:
    monkeypatch.setattr(vector_store, "delete_by_doc_id", raising_delete)
    response = client.delete("/api/kb/kb-a/documents/doc-1", headers=auth)
    assert response.status_code == 500
    assert ledger_delete_calls == []
```

- [x] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python -m pytest tests/test_admin_api.py -q`
Expected: FAIL，当前代码在 Milvus 调用前已把账本标记为 `deleted`。

- [x] **Step 3: Write minimal implementation**

删除顺序改为 MinIO -> Milvus -> PostgreSQL；同步检测到 MinIO 对象消失时改为 Milvus -> PostgreSQL。各步保持幂等，只有外部资源清理成功后才提交账本终态。

- [x] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python -m pytest tests/test_admin_api.py tests/test_sync_service.py -q`
Expected: PASS。

### Task 3: 本地与真实服务验证

**Files:**
- Verify: `rag-servers/pyproject.toml`
- Verify: `rag-servers/config.ini`
- Verify: `rag-servers/.env`（仅由应用加载，不输出内容）

**Interfaces:**
- Consumes: `Config` 已解析的端点与凭据是否已配置。
- Produces: 每项服务的连接结果、目标地址、非敏感响应摘要和失败原因。

- [x] **Step 1: Run local quality gates**

Run: `.venv/Scripts/python -m pytest -q`
Run: `.venv/Scripts/ruff check .`
Run: `.venv/Scripts/black --check .`
Expected: 全部通过；任何失败必须如实报告。

- [x] **Step 2: Verify storage services read-only**

通过项目客户端连接 PostgreSQL 并执行 `SELECT 1`，连接 MinIO 并检查桶是否存在，连接 Milvus 并读取集合及实体数。不得创建、更新或删除业务数据。

- [x] **Step 3: Verify model services with minimal inputs**

Embedding 请求一条短文本并校验 dense=1024 与 sparse 非空；Rerank 请求一个 query 和两条文本并校验响应结构；LLM 与 OCR 仅在凭据已配置时发最小请求并记录非敏感摘要。

- [x] **Step 4: Report verified boundaries**

明确区分代码测试、网络可达、鉴权成功、协议响应正确与未执行项，不把健康端点可达等同于完整业务成功。
