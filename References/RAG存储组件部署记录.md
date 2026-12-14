# RAG 存储组件部署记录（Milvus / MinIO / PostgreSQL）

> 项目：Aquilair-dify-RAG（rag-servers）
> 部署主机：`192.168.1.150`（内网物理机，Ubuntu，Docker 29.6.1 + Compose v5.3.1）
> 配套文档：`RAG设计文档.md`（§10.1 服务拓扑）、`Nessie 部署记录.md`
> 说明：本文件记录 rag-servers 三大存储组件（向量库 Milvus、原始文件存储 MinIO、元数据库 PostgreSQL）的部署与连接参数。其中 MinIO 与 PostgreSQL 为**复用** 150 上既有实例（与 Nessie 同实例但独立桶/独立库），Milvus 为**本次新建**。

---

## 一、组件总览

| 组件 | 用途 | 地址 | 凭据 | 实例性质 |
| --- | --- | --- | --- | --- |
| Milvus | 向量库（稠密+稀疏混合检索） | `192.168.1.150:19530` | 无鉴权（内网） | 本次新建（docker compose） |
| MinIO | 原始文件存储 | `192.168.1.150:19000`（API）/ `19001`（控制台） | 见 `.env`：`RAG_MINIO_ACCESS_KEY` / `RAG_MINIO_SECRET_KEY` | 复用既有实例，新建桶 `rag-docs` |
| PostgreSQL | 元数据库账本 | `192.168.1.150:5432` | `postgres` / 见 `.env`：`RAG_PG_PASSWORD` | 复用既有实例，新建库 `rag_meta` |

> 拓扑说明：MinIO 与 PostgreSQL 是 150 上已存在的公共存储实例（Nessie 同款），按设计文档 §4.2/§4.3 约定「新建独立数据库/独立桶，勿与 Nessie 混用」。Milvus 此前不存在，本次独立部署。

---

## 二、Milvus 部署（本次新建）

### 部署方式

docker compose，standalone 模式（单机单节点）。

### 部署位置

`192.168.1.150`，目录 `/opt/milvus/`

### 组件与镜像

| 容器 | 镜像 | 说明 |
| --- | --- | --- |
| `milvus-standalone` | `milvusdb/milvus:v2.4.17` | Milvus 主服务，对外端口 19530（gRPC）、9091（健康检查） |
| `milvus-etcd` | `quay.io/coreos/etcd:v3.5.18` | 元数据存储（内网，不对外） |
| `milvus-minio` | `minio/minio:RELEASE.2023-03-20T20-16-18Z` | Milvus 自用的内部对象存储（内网，**独立于** 19000 那个 MinIO） |

> 说明：Milvus standalone 自带一个内部 minio 用于存放其日志/索引/分段数据，与对外业务用的 MinIO（`minio` 容器，端口 19000）**是两个独立实例**，勿混淆。

### docker-compose.yml（`/opt/milvus/docker-compose.yml`）

```yaml
services:
  etcd:
    container_name: milvus-etcd
    image: quay.io/coreos/etcd:v3.5.18
    environment:
      - ETCD_AUTO_COMPACTION_MODE=revision
      - ETCD_AUTO_COMPACTION_RETENTION=1000
      - ETCD_QUOTA_BACKEND_BYTES=4294967296
      - ETCD_SNAPSHOT_COUNT=50000
    volumes:
      - ./volumes/etcd:/etcd
    command: etcd -advertise-client-urls=http://127.0.0.1:2379 -listen-client-urls http://0.0.0.0:2379 --data-dir /etcd
    healthcheck:
      test: ["CMD", "etcdctl", "endpoint", "health"]
      interval: 30s
      timeout: 20s
      retries: 3
    networks:
      - milvus

  minio:
    container_name: milvus-minio
    image: minio/minio:RELEASE.2023-03-20T20-16-18Z
    environment:
      MINIO_ACCESS_KEY: <部署时自行设置，勿写入文档>
      MINIO_SECRET_KEY: <部署时自行设置，勿写入文档>
    volumes:
      - ./volumes/minio:/minio_data
    command: minio server /minio_data --console-address ":9001"
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9000/minio/health/live"]
      interval: 30s
      timeout: 20s
      retries: 3
    networks:
      - milvus

  standalone:
    container_name: milvus-standalone
    image: milvusdb/milvus:v2.4.17
    command: ["milvus", "run", "standalone"]
    security_opt:
      - seccomp:unconfined
    environment:
      ETCD_ENDPOINTS: etcd:2379
      MINIO_ADDRESS: minio:9000
    volumes:
      - ./volumes/milvus:/var/lib/milvus
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9091/healthz"]
      interval: 30s
      start_period: 90s
      timeout: 20s
      retries: 3
    ports:
      - "19530:19530"
      - "9091:9091"
    depends_on:
      - etcd
      - minio
    networks:
      - milvus

networks:
  milvus:
    driver: bridge
```

### 启动与运维

```bash
# 启动（在 /opt/milvus 下）
docker compose up -d

# 查看状态
docker compose ps

# 健康检查
curl -f http://localhost:9091/healthz    # 返回 OK

# 日志
docker logs -f --tail 100 milvus-standalone
```

### 已初始化的库与 Collection

| 对象 | 名称 | 说明 |
| --- | --- | --- |
| 数据库 | `rag` | rag-servers 专属库 |
| Collection | `rag_chunks` | chunk 存储，字段/索引见 `RAG设计文档.md` §4.1 |

Collection `rag_chunks` 关键结构：

| 字段 | 类型 |
| --- | --- |
| `id` | VARCHAR（主键，chunk ID） |
| `dense_vector` | FLOAT_VECTOR(1024) |
| `sparse_vector` | SPARSE_FLOAT_VECTOR |
| `text` / `parent_id` / `parent_content` | VARCHAR（正文/父块） |
| `knowledge_id` / `doc_id` / `object_key` | VARCHAR（溯源） |
| `content_hash` | VARCHAR（chunk 文本哈希，删除同步比对用） |
| `source` / `title` / `timestamp` | VARCHAR / VARCHAR / INT64 |

索引：`dense_vector` 用 IVF_SQ8（IP，nlist 见 config.ini）；`sparse_vector` 用 SPARSE_INVERTED_INDEX（IP）。

---

## 三、MinIO（复用既有实例，新建桶）

### 实例信息

| 项 | 值 |
| --- | --- |
| 容器 | `minio` |
| 镜像 | `pgsty/minio:RELEASE.2026-06-18T00-00-00Z` |
| API 端点 | `http://192.168.1.150:19000`（容器内 9000） |
| 控制台 | `http://192.168.1.150:19001`（容器内 9001） |
| 访问密钥 | 见 `.env`：`RAG_MINIO_ACCESS_KEY` / `RAG_MINIO_SECRET_KEY` |

> 该实例同时服务 Nessie（桶 `warehouse`）等业务。rag-servers 使用**独立桶 `rag-docs`**，未与其它桶混用。

### 本项目使用的桶

| 桶 | 用途 | 状态 |
| --- | --- | --- |
| `rag-docs` | rag-servers 原始文件存储 | 已创建，存 10 份供应链国标 PDF |

### 对象键规范（对齐 `RAG设计文档.md` §4.3）

```
{knowledge_id}/{doc_id}/{原始文件名}
```

- `knowledge_id`：Dify External Knowledge ID，当前默认 `kb-supplychain-001`
- `doc_id`：文件名 sha1 前 16 位（稳定幂等，同一文件多次导入 doc_id 不变）
- 示例：`kb-supplychain-001/8879d845e9c626eb/GBT+18354-2021物流术语.pdf`

### 运维命令（服务器上已配 mc alias `local-minio`）

```bash
mc ls local-minio/rag-docs                                  # 列对象
mc ls --recursive local-minio/rag-docs                      # 递归列
mc mb local-minio/rag-docs                                  # 建桶（已建）
```

---

## 四、PostgreSQL（复用既有实例，新建库）

### 实例信息

| 项 | 值 |
| --- | --- |
| 容器 | `postgres` |
| 镜像 | `postgres:16.14` |
| 端点 | `192.168.1.150:5432` |
| 用户名 / 密码 | `postgres` / 见 `.env`：`RAG_PG_PASSWORD` |

> 注意：150 上有**两个** Postgres 容器——`postgres`（16.14，对外 5432，本项目用这个）和 `docker-db_postgres-1`（Dify 专属，仅在 Dify 内部网络）。rag-servers 连接的是对外 5432 的 `postgres` 容器。

### 本项目使用的库

| 库 | 用途 | 状态 |
| --- | --- | --- |
| `rag_meta` | rag-servers 元数据库账本 | 已创建 |

### 账本表结构（对齐 `RAG设计文档.md` §4.2）

| 表 | 说明 | 关键字段 |
| --- | --- | --- |
| `knowledge_base` | 知识库登记 | `id`（=Dify External Knowledge ID） |
| `document` | 文档注册表 | `object_key`（唯一索引）、`status`、`content_hash`、`chunk_count` |
| `chunk_map` | chunk 溯源映射 | `chunk_id`（=Milvus id）、`parent_id`、`doc_id` |

已登记默认知识库：`kb-supplychain-001`（供应链国标知识库）。

> 账本作用：用事务保证跨存储（PG / Milvus / MinIO）一致性。删除流程 = 事务内清账本 → 删 Milvus 向量 →（MinIO 对象）。详见 `RAG设计文档.md` §4.4。

---

## 五、rag-servers 连接参数汇总（`config.ini`）

```ini
[milvus]
host = 192.168.1.150
port = 19530
database_name = rag
collection_name = rag_chunks

[minio]
endpoint = 192.168.1.150:19000
access_key =
secret_key =
secure = false
bucket = rag-docs
default_knowledge_id = kb-supplychain-001

[postgres]
host = 192.168.1.150
port = 5432
user = postgres
password =
database = rag_meta
```

> 完整配置见 `rag-servers/config.ini`。上述配置由 `rag-servers/base/config.py` 读取，各 storage 层封装（`storage/minio_client.py`、`storage/postgres_client.py`、`core/vector_store.py`）据此连接。
