# RAG 存储组件部署记录（Milvus / MinIO / PostgreSQL / Attu）

> 项目：Aquilair-dify-RAG（rag-servers）
> 部署主机：`192.168.1.150`（内网物理机，Ubuntu 22.04.5 LTS，主机名 `xhawk`，8 核 / 62GB 内存；Docker 29.6.1 + Compose v5.3.1）
> 配套文档：`RAG设计文档.md`（§10.1 服务拓扑）、`Nessie 部署记录.md`
> 说明：本文件记录 rag-servers 三个存储组件（向量库 Milvus、原始文件存储 MinIO、元数据库 PostgreSQL）及 Milvus 可视化界面 Attu 的部署与连接参数。其中 MinIO 与 PostgreSQL 为**复用** 150 上既有实例（与 Nessie 同实例但独立桶/独立库），Milvus 与 Attu 为本项目**新建**。

---

## 一、组件总览

| 组件 | 用途 | 地址 | 凭据 | 实例性质 |
| --- | --- | --- | --- | --- |
| Milvus | 向量库（稠密+稀疏混合检索） | `192.168.1.150:19530` | 无鉴权（内网） | 本项目新建（docker compose） |
| Attu | Milvus 可视化管理界面 | `http://192.168.1.150:3001` | 无登录认证（仅限内网） | 本项目新建（docker compose），见第六节 |
| MinIO | 原始文件存储 | `192.168.1.150:19000`（API）/ `19001`（控制台） | 见 `.env`：`RAG_MINIO_ACCESS_KEY` / `RAG_MINIO_SECRET_KEY` | 复用既有实例，新建桶 `rag-docs` |
| PostgreSQL | 元数据库账本 | `192.168.1.150:5432` | `postgres` / 见 `.env`：`RAG_PG_PASSWORD` | 复用既有实例，新建库 `rag_meta` |

> 拓扑说明：MinIO 与 PostgreSQL 是 150 上已存在的公共存储实例（Nessie 同款），按设计文档 §4.2/§4.3 约定「新建独立数据库/独立桶，勿与 Nessie 混用」。150 是多业务共享主机（另有 Dify、Nessie、StarRocks、DolphinScheduler、SeaTunnel、ELK、RocketMQ、Nacos、APM 等），本项目新增容器时必须配置资源限制。

---

## 二、Milvus 部署（本项目新建）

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

> 运维注意（2026-12-14 实测）：compose 中三个服务均未配置 `restart` 策略，也未配置资源限制。主机重启后 Milvus 不会自动拉起，检索服务会连接失败，需手动执行 `docker compose up -d`。

### 已初始化的库与 Collection

| 对象 | 名称 | 说明 |
| --- | --- | --- |
| 数据库 | `rag` | rag-servers 专属库 |
| Collection | `rag_chunks` | chunk 存储，字段/索引见 `RAG设计文档.md` §4.1；2026-12-14 重建，当前为空集合 |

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

> 该实例同时服务 Nessie（桶 `warehouse`）等其他多个业务。rag-servers 使用**独立桶 `rag-docs`**，未与其它桶混用；对该实例做任何清理操作时只能针对 `rag-docs`。

### 本项目使用的桶

| 桶 | 用途 | 状态 |
| --- | --- | --- |
| `rag-docs` | rag-servers 原始文件存储 | 已创建；2026-12-14 清空残留数据后为空桶 |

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

默认知识库 ID 为 `kb-supplychain-001`（供应链国标知识库）。上述三张表已于 2026-12-14 清空残留数据，当前均为 0 行；知识库行会在同步服务运行时自动登记。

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

---

## 六、Milvus 可视化组件 Attu（本项目新建）

### 选型与版本

| 项 | 取值 | 说明 |
| --- | --- | --- |
| 组件 | Attu（Zilliz 官方的 Milvus 管理界面） | 可查看数据库、集合、索引、数据段，做向量搜索与数据查询 |
| 镜像 | `zilliz/attu:v2.4.12` | 官方兼容表：Milvus 2.4.x 对应 Attu v2.4.12；Attu v3.0 只支持 Milvus 2.6.0 及以上。Attu 从 v2.6.0 起改为专有软件，v2.5.12 及之前为 Apache 2.0 |
| 命名空间 | `zilliz/attu` | 旧命名空间 `zillizlabs/attu` 在 150 的镜像加速站返回 403，无法拉取 |

### 部署位置

`192.168.1.150`，目录 `/data/midwaredockers/attu/`（与其他中间件的 compose 文件放在同一父目录，文件名同为 `compose.yaml`）。

### compose.yaml（`/data/midwaredockers/attu/compose.yaml`）

```yaml
services:
  attu:
    container_name: attu
    image: zilliz/attu:v2.4.12
    restart: unless-stopped
    environment:
      MILVUS_URL: milvus-standalone:19530
    ports:
      - "3001:3000"
    networks:
      - milvus
    deploy:
      resources:
        limits:
          cpus: "1.0"
          memory: 512M
    healthcheck:
      test: ['CMD-SHELL', "node -e \"require('http').get('http://127.0.0.1:3000/api/v1/healthy', r => process.exit(r.statusCode === 200 ? 0 : 1)).on('error', () => process.exit(1))\""]
      interval: 30s
      timeout: 5s
      retries: 3
      start_period: 20s
    logging:
      driver: json-file
      options:
        max-size: "10m"
        max-file: "3"

networks:
  milvus:
    external: true
    name: milvus_milvus
```

### 资源配置

150 是多业务共享主机，本容器限制为 **1 个 CPU 核、512MB 内存**，日志单文件 10MB、保留 3 份。Attu 是 Node.js 服务，只负责界面与请求转发，向量检索在 Milvus 侧执行；1 核 / 512MB 是上线初值，若日后在大数据量查询下出现内存超限（容器被重启）再上调。

### 访问与验证

- 访问地址：`http://192.168.1.150:3001/`（宿主机 3000 已被 Grafana 占用）。打开后自动连接 Milvus，可看到 `default` 与 `rag` 两个数据库。
- 健康检查：`curl http://192.168.1.150:3001/api/v1/healthy`，返回 `{"data":{"status":200},"statusCode":200}`。
- 连接方式：Attu 容器加入 Milvus 的内部网络 `milvus_milvus`，按容器名直连 `milvus-standalone:19530`，不经过宿主机端口映射。

### 运维命令

```bash
# 启动 / 状态 / 日志 / 停止并移除
docker compose -f /data/midwaredockers/attu/compose.yaml up -d
docker compose -f /data/midwaredockers/attu/compose.yaml ps
docker logs --tail 100 attu
docker compose -f /data/midwaredockers/attu/compose.yaml down
```

### 注意事项

- Attu v2.4.x **没有登录认证**，3001 端口对内网所有机器开放，界面上可直接删除数据库与集合。它与 Milvus 同属「可信内网」信任域，不可暴露到公网。
- 启动阶段日志里会出现一条 `ENOENT ... /app/dist/build/index.html` 的 404，是镜像通配路由的路径问题；界面使用 hash 路由，不影响使用。
