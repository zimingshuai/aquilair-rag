"""定义 RAG 元数据账本与本体账本的 PostgreSQL Schema。

主要 Input：无，由 PostgreSQL 客户端直接执行建表与读写语句。
主要 Output：幂等建表 SQL 常量（账本三表 + 本体两表）与账本查询写入语句。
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


# ===========四、本体账本 Schema==========
# CREATE_ONTOLOGY_TABLES_SQL：幂等创建本体模型与本体元素表及其索引。
CREATE_ONTOLOGY_TABLES_SQL = """
    -- 本体模型：每个本体项目一行，记录最近一次同步到的修订号、状态与原始响应快照
    CREATE TABLE IF NOT EXISTS ontology_model (
        id            VARCHAR PRIMARY KEY,                 -- 本体项目 ID（平台 projectId）
        name          VARCHAR,                             -- 项目名称（平台未返回时可为空）
        platform_url  VARCHAR NOT NULL,                    -- 平台接口根地址
        revision      BIGINT NOT NULL DEFAULT 0,           -- 已入库的工作区修订号
        status        VARCHAR NOT NULL DEFAULT 'pending',  -- 同步状态：pending / ingested / failed
        element_count INT DEFAULT 0,                       -- 最近一次成功入库的元素数
        snapshot      JSONB,                               -- 工作区模型原始响应（接口返回的 data 部分）
        content_hash  VARCHAR,                             -- 快照内容哈希
        error_msg     TEXT,                                -- 最近一次失败原因
        synced_at     TIMESTAMPTZ,                         -- 最近一次成功同步时间
        created_at    TIMESTAMPTZ DEFAULT now(),           -- 创建时间
        updated_at    TIMESTAMPTZ DEFAULT now()            -- 更新时间
    );

    -- 本体元素：检索单元的精确账本（按引用码取元素、按类型列举）
    CREATE TABLE IF NOT EXISTS ontology_element (
        id            VARCHAR PRIMARY KEY,                 -- 元素 ID（与 Milvus 主键一致）
        model_id      VARCHAR NOT NULL REFERENCES ontology_model(id),
                                                           -- 所属本体项目
        element_type  VARCHAR NOT NULL,                    -- 元素类型
        ref_code      VARCHAR NOT NULL,                    -- 平台稳定引用标识
        name          VARCHAR NOT NULL,                    -- 元素名称
        enabled       BOOLEAN NOT NULL,                    -- 是否启用
        parent_id     VARCHAR NOT NULL,                    -- 父元素 ID
        search_text   TEXT NOT NULL,                       -- 送编码的检索文本
        content       TEXT NOT NULL,                       -- 返回与重排用的可读全文
        payload       JSONB NOT NULL,                      -- 结构化载荷
        content_hash  VARCHAR NOT NULL,                    -- 载荷哈希
        created_at    TIMESTAMPTZ DEFAULT now()            -- 创建时间
    );
    -- 本体元素：按项目 + 类型列举
    CREATE INDEX IF NOT EXISTS idx_ontology_element_model_type
        ON ontology_element (model_id, element_type);
    -- 本体元素：同一项目内同类型元素的引用码唯一
    CREATE UNIQUE INDEX IF NOT EXISTS idx_ontology_element_model_ref
        ON ontology_element (model_id, element_type, ref_code);
"""


# ===========五、本体账本查询==========
# UPSERT_ONTOLOGY_MODEL_SQL：插入或更新本体模型行（成功入库后全量覆盖并刷新更新时间）。
UPSERT_ONTOLOGY_MODEL_SQL = """
    INSERT INTO ontology_model (
        id, name, platform_url, revision, status,
        element_count, snapshot, content_hash, error_msg, synced_at
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (id) DO UPDATE SET
        name=EXCLUDED.name, platform_url=EXCLUDED.platform_url,
        revision=EXCLUDED.revision, status=EXCLUDED.status,
        element_count=EXCLUDED.element_count, snapshot=EXCLUDED.snapshot,
        content_hash=EXCLUDED.content_hash, error_msg=EXCLUDED.error_msg,
        synced_at=EXCLUDED.synced_at, updated_at=now()
"""

# MARK_ONTOLOGY_MODEL_FAILED_SQL：插入或更新为失败态（不覆盖已有修订号与快照）。
MARK_ONTOLOGY_MODEL_FAILED_SQL = """
    INSERT INTO ontology_model (id, platform_url, status, error_msg)
    VALUES (%s, %s, 'failed', %s)
    ON CONFLICT (id) DO UPDATE SET status='failed',
        error_msg=EXCLUDED.error_msg, platform_url=EXCLUDED.platform_url,
        updated_at=now()
"""

# GET_ONTOLOGY_MODEL_SQL：按项目 ID 查询本体模型行。
GET_ONTOLOGY_MODEL_SQL = "SELECT * FROM ontology_model WHERE id=%s"

# DELETE_ONTOLOGY_ELEMENTS_SQL：整库替换元素前清空该项目的旧元素行。
DELETE_ONTOLOGY_ELEMENTS_SQL = "DELETE FROM ontology_element WHERE model_id=%s"

# INSERT_ONTOLOGY_ELEMENTS_SQL：execute_values 批量写入元素行（行占位由 %s 承载；
# 列清单与 ontology_element 建表列顺序一一对应）。
INSERT_ONTOLOGY_ELEMENTS_SQL = """
    INSERT INTO ontology_element (
        id, model_id, element_type, ref_code, name,
        enabled, parent_id, search_text, content, payload, content_hash
    ) VALUES %s
"""

# LIST_ONTOLOGY_ELEMENTS_SQL：按项目列举本体元素（类型/启用过滤片段由封装层追加）。
LIST_ONTOLOGY_ELEMENTS_SQL = "SELECT * FROM ontology_element WHERE model_id=%s"
# ELEMENT_TYPE_FILTER_SQL：按元素类型过滤的追加片段（参数与片段顺序对应）。
ELEMENT_TYPE_FILTER_SQL = " AND element_type=%s"
# ENABLED_ONLY_FILTER_SQL：仅保留启用元素的追加片段（无参数）。
ENABLED_ONLY_FILTER_SQL = " AND enabled=TRUE"

# GET_ONTOLOGY_ELEMENT_SQL：按项目 + 引用码精确查询单个元素。
GET_ONTOLOGY_ELEMENT_SQL = (
    "SELECT * FROM ontology_element WHERE model_id=%s AND ref_code=%s"
)

# COUNT_ONTOLOGY_ELEMENTS_BY_TYPE_SQL：按项目统计各元素类型的行数。
COUNT_ONTOLOGY_ELEMENTS_BY_TYPE_SQL = """
    SELECT element_type, count(*) AS total FROM ontology_element
    WHERE model_id=%s GROUP BY element_type ORDER BY element_type
"""
