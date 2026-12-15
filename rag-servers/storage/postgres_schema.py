"""定义 RAG 文档库账本的 PostgreSQL Schema。

主要 Input：无，由 PostgreSQL 客户端直接执行建表与读写语句。
主要 Output：幂等建表 SQL 常量（知识库 / 文档 / 分块映射三表）与账本查询写入语句。
"""

# ===========一、账本 Schema==========
# CREATE_TABLES_SQL：创建全部账本表与索引的幂等 SQL。
CREATE_TABLES_SQL = """
    -- 知识库：登记接入的知识库标识（同步前必须先有此行，document 外键依赖它）
    CREATE TABLE IF NOT EXISTS knowledge_base (
        id            VARCHAR PRIMARY KEY,          -- 知识库唯一标识
        name          VARCHAR NOT NULL,             -- 知识库名称
        description   TEXT,                         -- 知识库说明
        config        JSONB,                        -- 知识库扩展配置
        created_at    TIMESTAMPTZ DEFAULT now()     -- 创建时间
    );

    -- 文档：每个 MinIO 对象一行，承载入库状态与变更检测指纹
    CREATE TABLE IF NOT EXISTS document (
        id            VARCHAR PRIMARY KEY,          -- 稳定文档标识
        knowledge_id  VARCHAR NOT NULL REFERENCES knowledge_base(id),
                                                    -- 所属知识库标识
        title         VARCHAR NOT NULL,             -- 文档标题
        file_name     VARCHAR,                      -- 原始文件名
        object_key    VARCHAR NOT NULL,             -- MinIO 对象键
        file_type     VARCHAR,                      -- 文件扩展类型
        content_hash  VARCHAR,                      -- 文档内容哈希
        etag          VARCHAR,                      -- MinIO 对象 ETag 指纹（免下载变更检测）
        status        VARCHAR DEFAULT 'pending',    -- 处理状态
        chunk_count   INT DEFAULT 0,                -- 已生成分块数量
        error_msg     TEXT,                         -- 最近一次错误信息
        created_at    TIMESTAMPTZ DEFAULT now(),    -- 创建时间
        updated_at    TIMESTAMPTZ DEFAULT now()     -- 更新时间
    );
    -- 文档：按对象键反查（MinIO 对象 → 文档），需唯一
    CREATE UNIQUE INDEX IF NOT EXISTS idx_document_object_key
        ON document (object_key);
    -- 文档：按知识库 + 状态查询（单轮同步比对、失败重试清单）
    CREATE INDEX IF NOT EXISTS idx_document_kb_status
        ON document (knowledge_id, status);

    -- 分块映射：chunk 与文档、父块的对应关系（删文档时按 doc_id 精确清理）
    CREATE TABLE IF NOT EXISTS chunk_map (
        chunk_id      VARCHAR PRIMARY KEY,          -- 分块唯一标识
        parent_id     VARCHAR NOT NULL,             -- 父块标识
        doc_id        VARCHAR NOT NULL REFERENCES document(id),
                                                    -- 所属文档标识
        knowledge_id  VARCHAR NOT NULL,             -- 所属知识库标识
        entity_id     BIGINT,                       -- Milvus 实体标识
        created_at    TIMESTAMPTZ DEFAULT now()     -- 创建时间
    );
    -- 分块映射：删除/重建文档时按 doc_id 快速清空
    CREATE INDEX IF NOT EXISTS idx_chunk_map_doc ON chunk_map (doc_id);
    -- 分块映射：按父块回溯同一父块下的全部分块
    CREATE INDEX IF NOT EXISTS idx_chunk_map_parent ON chunk_map (parent_id);
"""


# ===========二、存量表迁移==========
# MIGRATE_DOCUMENT_ETAG_SQL：为已存在的 document 表补齐 etag 列
# （CREATE TABLE IF NOT EXISTS 不会对旧表加列）。
MIGRATE_DOCUMENT_ETAG_SQL = (
    "-- 文档：存量表补齐 etag 列（免下载变更检测；IF NOT EXISTS 保证幂等）\n"
    "ALTER TABLE document ADD COLUMN IF NOT EXISTS etag VARCHAR"
)

# ===========三、账本查询==========
# CHECK_DATABASE_SQL：检查目标数据库是否已存在（建库前置查询）。
CHECK_DATABASE_SQL = "SELECT 1 FROM pg_database WHERE datname=%s"

# UPSERT_KNOWLEDGE_BASE_SQL：同步前登记/更新知识库行（满足 document 外键）。
UPSERT_KNOWLEDGE_BASE_SQL = """
    INSERT INTO knowledge_base (id, name, description, config)
    VALUES (%s, %s, %s, %s)
    ON CONFLICT (id) DO UPDATE SET name=EXCLUDED.name,
        description=EXCLUDED.description, config=EXCLUDED.config
"""

# GET_DOCUMENT_BY_OBJECT_KEY_SQL：按对象键反查单份文档（变更检测用）。
GET_DOCUMENT_BY_OBJECT_KEY_SQL = "SELECT * FROM document WHERE object_key=%s"
# GET_DOCUMENT_BY_ID_SQL：按文档 ID 查单份文档（MCP/管理接口状态查询用）。
GET_DOCUMENT_BY_ID_SQL = "SELECT * FROM document WHERE id=%s"
# GET_DOCUMENTS_BY_KB_SQL：列出知识库下全部文档（单轮同步比对基线）。
GET_DOCUMENTS_BY_KB_SQL = "SELECT * FROM document WHERE knowledge_id=%s"

# UPSERT_DOCUMENT_SQL：登记文档并重置为 pending（重新入库共用此入口）。
UPSERT_DOCUMENT_SQL = """
    INSERT INTO document (
        id, knowledge_id, title, file_name, object_key,
        file_type, content_hash, etag, status
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'pending')
    ON CONFLICT (id) DO UPDATE SET
        title=EXCLUDED.title, object_key=EXCLUDED.object_key,
        file_type=EXCLUDED.file_type,
        content_hash=EXCLUDED.content_hash, etag=EXCLUDED.etag,
        updated_at=now()
"""

# UPDATE_DOCUMENT_ETAG_SQL：存量文档补齐指纹（内容未变，仅回填不再下载）。
UPDATE_DOCUMENT_ETAG_SQL = """
    UPDATE document SET etag=%s, updated_at=now() WHERE id=%s
"""

# UPDATE_DOCUMENT_STATUS_WITH_COUNT_SQL：成功入库后的终态（含分块数量）。
UPDATE_DOCUMENT_STATUS_WITH_COUNT_SQL = """
    UPDATE document SET status=%s, chunk_count=%s,
    error_msg=%s, updated_at=now() WHERE id=%s
"""
# UPDATE_DOCUMENT_STATUS_SQL：失败/无文本等状态（chunk_count 保持原值）。
UPDATE_DOCUMENT_STATUS_SQL = """
    UPDATE document SET status=%s, error_msg=%s,
    updated_at=now() WHERE id=%s
"""

# GET_DOCUMENT_OBJECT_KEY_SQL：删除前取对象键（供 MinIO 侧清理或审计）。
GET_DOCUMENT_OBJECT_KEY_SQL = "SELECT object_key FROM document WHERE id=%s"
# DELETE_CHUNK_MAP_BY_DOC_SQL：重建/删除文档时清空其映射行。
DELETE_CHUNK_MAP_BY_DOC_SQL = "DELETE FROM chunk_map WHERE doc_id=%s"
# MARK_DOCUMENT_DELETED_SQL：标记删除而非物理删（保留审计线索）。
MARK_DOCUMENT_DELETED_SQL = """
    UPDATE document SET status='deleted', updated_at=now() WHERE id=%s
"""

# INSERT_CHUNK_MAPS_SQL：分块写入 Milvus 后批量回填映射（重复入库幂等跳过）。
INSERT_CHUNK_MAPS_SQL = """
    INSERT INTO chunk_map (
        chunk_id, parent_id, doc_id, knowledge_id, entity_id
    ) VALUES %s
    ON CONFLICT (chunk_id) DO NOTHING
"""
# GET_CHUNK_IDS_BY_DOC_SQL：按文档取全部 chunk_id（精确删除向量用）。
GET_CHUNK_IDS_BY_DOC_SQL = "SELECT chunk_id FROM chunk_map WHERE doc_id=%s"
