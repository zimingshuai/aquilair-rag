# RAG 存储组件部署记录（Milvus / MinIO / PostgreSQL / Attu）

> 项目：Aquilair-dify-RAG（rag-servers）
> 部署主机：`192.168.1.150`（内网物理机，Ubuntu 22.04.5 LTS，主机名 `xhawk`，8 核 / 62GB 内存；Docker 29.6.1 + Compose v5.3.1）
> 配套文档：`RAG设计文档.md`（§10.1 服务拓扑）、`Nessie 部署记录.md`
> 说明：本文件记录 rag-servers 三个存储组件（向量库 Milvus、原始文件存储 MinIO、元数据库 PostgreSQL）及 Milvus 可视化界面 Attu 的部署与连接参数。其中 MinIO 与 PostgreSQL 为**复用** 150 上既有实例（与 Nessie 同实例但独立桶/独立库），Milvus 与 Attu 为本项目**新建**。
>
> **现状注记（2026-12-15）**：rag-servers 已不再使用 PostgreSQL——文档库与本体账本迁到 Milvus 集合 `text_rag.ledger` 与 `aquilair_data_rag.ledger`，`[postgres]` 配置、`RAG_PG_PASSWORD`、`storage/postgres_*` 已从代码删除；`rag_meta` 库三张空表保留未删（共享实例，由负责人决定）。

---

## 一、组件总览

| 组件 | 用途 | 地址 | 凭据 | 实例性质 |
| --- | --- | --- | --- | --- |
| Milvus | 向量库（稠密+稀疏混合检索），standalone v3.0.7 | `192.168.1.150:19530` | 无鉴权（内网） | 本项目新建（docker compose） |
| Attu | Milvus 可视化管理界面，v3.0.0 | `http://192.168.1.150:3001` | 本地登录；引导管理员 `admin`，密码见 Attu 目录 `.env` | 本项目新建（docker compose），见第六节 |
| MinIO | 原始文件存储 | `192.168.1.150:19000`（API）/ `19001`（控制台） | 见 `.env`：`RAG_MINIO_ACCESS_KEY` / `RAG_MINIO_SECRET_KEY` | 复用既有实例，新建桶 `rag-docs` |
| PostgreSQL | 元数据库账本（**2026-12-15 起本项目不再使用**） | `192.168.1.150:5432` | `postgres` / 见 `.env`：`RAG_PG_PASSWORD`（已从本项目 `.env` 移除） | 复用既有实例，库 `rag_meta` 保留未删 |

> 拓扑说明：MinIO 与 PostgreSQL 是 150 上已存在的公共存储实例（Nessie 同款），按设计文档 §4.2/§4.3 约定「新建独立数据库/独立桶，勿与 Nessie 混用」。150 是多业务共享主机（另有 Dify、Nessie、StarRocks、DolphinScheduler、SeaTunnel、ELK、RocketMQ、Nacos、APM 等），本项目新增容器时必须配置资源限制。

---

## 二、Milvus 部署（本项目新建）

### 部署方式

docker compose，standalone 模式（单机单节点），服务端 **v3.0.7**，配套 Python SDK **pymilvus 3.0.4**（`rag-servers/pyproject.toml` 声明 `pymilvus>=3.0.4,<3.1`）。实例于 2026-12-14 以全新部署替换原 v2.4.17；替换时库内没有业务数据，未做数据迁移。

### 部署位置

`192.168.1.150`，目录 `/opt/milvus/`

| 文件 / 目录 | 用途 |
| --- | --- |
| `docker-compose.yml` | 编排文件（全文见下） |
| `.env` | 内部对象存储的访问凭据（`MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY`，随机生成，权限 600；勿写入文档、勿提交） |
| `volumes/` | 数据目录，含 `etcd` / `milvus` / `minio` 三个子目录 |

### 组件与镜像

| 容器 | 镜像 | 说明 |
| --- | --- | --- |
| `milvus-standalone` | `milvusdb/milvus:v3.0.7` | Milvus 主服务，对外端口 19530（gRPC）；9091（健康检查 / WebUI）绑定 `0.0.0.0`（2026-12-15 由 `127.0.0.1` 放开，内网可达；无鉴权，150 的 ufw 未启用） |
| `milvus-etcd` | `quay.io/coreos/etcd:v3.5.25` | 元数据存储（仅容器网络） |
| `milvus-minio` | `milvusdb/minio:RELEASE.2024-12-18T13-15-44Z` | Milvus 自用的内部对象存储（仅容器网络，不发布端口） |
| `milvus-milvus-volume-init-1` | 同 Milvus 镜像 | 一次性任务：把数据目录属主改成镜像内的 `milvus` 用户（uid 999）后退出，状态 `Exited (0)` 属正常 |

> 说明：Milvus standalone 自带一个内部 minio 用于存放其日志/索引/分段数据，与对外业务用的 MinIO（`minio` 容器，端口 19000）**是两个独立实例**，勿混淆。内部 MinIO 的官方默认口令是公开值，因此本部署改用随机凭据，并且不向宿主机发布端口。

### 编排来源与调整

编排基于官方仓库 v3.0.7 标签下的 `deployments/docker/standalone/docker-compose.yml`（GitHub 发布附件在 150 与开发机上都下载不了，源文件经静态镜像站取得）。相对官方文件做了四处调整，其余保持一致：

1. 镜像标签按官方安装文档改为 `v3.0.7`（仓库源文件里写的是发布流程改写前的上一个补丁号）。
2. 内部 MinIO 去掉端口发布（官方文件会占用宿主机 9000 / 9001）；凭据不再用官方默认值，改为随机生成后放同目录 `.env`，变量缺失时编排拒绝启动。
3. `9091` 原改为只绑定 `127.0.0.1`；2026-12-15 改回 `0.0.0.0:9091:9091`（使内网其他机器可直接访问 WebUI；改前备份为 `docker-compose.yml.bak.<时间戳>`，改后 `docker compose up -d standalone` 重建容器）。
4. 三个常驻服务加资源上限、`restart: unless-stopped` 与日志轮转；网络名沿用 `milvus_milvus`（Attu 经该网络按容器名连接）。

### docker-compose.yml（`/opt/milvus/docker-compose.yml`）

```yaml
# Milvus standalone v3.0.7
# 来源：官方仓库 v3.0.7 标签下的 deployments/docker/standalone/docker-compose.yml
#       （镜像标签按官方安装文档改为 v3.0.7）。
# 本机调整：内部 MinIO 不发布端口、凭据取自同目录 .env；9091 绑定 0.0.0.0（2026-12-15 起）；
#           三个常驻服务加资源上限、自动重启与日志轮转；网络名沿用 milvus_milvus。
x-milvus-image: &milvus-image milvusdb/milvus:v3.0.7

x-logging: &default-logging
  driver: json-file
  options:
    max-size: "50m"
    max-file: "5"

services:
  # Remove the .milvus-volume-owner-* marker after restoring files owned by a
  # different user so this one-shot migration runs again.
  milvus-volume-init:
    image: *milvus-image
    user: "0:0"
    network_mode: none
    read_only: true
    restart: "no"
    entrypoint: ["/bin/sh", "-c"]
    command:
      - |
        set -eu
        uid="$$(id -u milvus)"
        gid="$$(id -g milvus)"
        marker="/var/lib/milvus/.milvus-volume-owner-$${uid}-$${gid}"
        if [ ! -e "$${marker}" ]; then
          echo "Preparing /var/lib/milvus for $${uid}:$${gid}"
          chown -R "$${uid}:$${gid}" /var/lib/milvus
          touch "$${marker}"
          chown "$${uid}:$${gid}" "$${marker}"
        fi
    volumes:
      - ${DOCKER_VOLUME_DIRECTORY:-.}/volumes/milvus:/var/lib/milvus

  etcd:
    container_name: milvus-etcd
    image: quay.io/coreos/etcd:v3.5.25
    restart: unless-stopped
    environment:
      - ETCD_AUTO_COMPACTION_MODE=revision
      - ETCD_AUTO_COMPACTION_RETENTION=1000
      - ETCD_QUOTA_BACKEND_BYTES=4294967296
      - ETCD_SNAPSHOT_COUNT=50000
    volumes:
      - ${DOCKER_VOLUME_DIRECTORY:-.}/volumes/etcd:/etcd
    command: etcd -advertise-client-urls=http://etcd:2379 -listen-client-urls http://0.0.0.0:2379 --data-dir /etcd
    healthcheck:
      test: ["CMD", "etcdctl", "endpoint", "health"]
      interval: 30s
      timeout: 20s
      retries: 3
    networks:
      - milvus
    deploy:
      resources:
        limits:
          cpus: "1.0"
          memory: 2G
    logging: *default-logging

  minio:
    container_name: milvus-minio
    image: milvusdb/minio:RELEASE.2024-12-18T13-15-44Z
    restart: unless-stopped
    environment:
      MINIO_ACCESS_KEY: ${MINIO_ACCESS_KEY:?set MINIO_ACCESS_KEY in /opt/milvus/.env}
      MINIO_SECRET_KEY: ${MINIO_SECRET_KEY:?set MINIO_SECRET_KEY in /opt/milvus/.env}
    volumes:
      - ${DOCKER_VOLUME_DIRECTORY:-.}/volumes/minio:/minio_data
    command: minio server /minio_data --console-address ":9001"
    healthcheck:
      test: ["CMD", "mc", "ready", "local"]
      interval: 30s
      timeout: 20s
      retries: 3
    networks:
      - milvus
    deploy:
      resources:
        limits:
          cpus: "1.0"
          memory: 2G
    logging: *default-logging

  standalone:
    container_name: milvus-standalone
    image: *milvus-image
    command: ["milvus", "run", "standalone"]
    security_opt:
      - seccomp:unconfined
    restart: unless-stopped
    environment:
      MINIO_REGION: us-east-1
      ETCD_ENDPOINTS: etcd:2379
      MINIO_ADDRESS: minio:9000
      MINIO_ACCESSKEYID: ${MINIO_ACCESS_KEY:?set MINIO_ACCESS_KEY in /opt/milvus/.env}
      MINIO_SECRETACCESSKEY: ${MINIO_SECRET_KEY:?set MINIO_SECRET_KEY in /opt/milvus/.env}
    volumes:
      - ${DOCKER_VOLUME_DIRECTORY:-.}/volumes/milvus:/var/lib/milvus
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9091/healthz"]
      interval: 30s
      start_period: 90s
      timeout: 20s
      retries: 3
    ports:
      - "19530:19530"
      - "0.0.0.0:9091:9091"
    depends_on:
      milvus-volume-init:
        condition: service_completed_successfully
      etcd:
        condition: service_started
      minio:
        condition: service_started
    networks:
      - milvus
    deploy:
      resources:
        limits:
          cpus: "4.0"
          memory: 16G
    logging: *default-logging

networks:
  milvus:
    name: milvus_milvus
```

### 资源配置

150 是多业务共享主机，三个常驻服务均设上限（是上限而非预留，内存按实际用量占用）：

| 容器 | CPU 上限 | 内存上限 | 日志轮转 | 空载实测内存 |
| --- | --- | --- | --- | --- |
| `milvus-standalone` | 4 核 | 16GB | 单文件 50MB × 5 份 | 约 130MB |
| `milvus-etcd` | 1 核 | 2GB | 单文件 50MB × 5 份 | 约 15MB |
| `milvus-minio` | 1 核 | 2GB | 单文件 50MB × 5 份 | 约 85MB |

standalone 的上限取官方 standalone 硬件要求里的推荐配置（4 核 / 16GB，最低为 2 vCPU / 8GB）。重启策略为 `unless-stopped`，主机重启后自动拉起。数据量上来后若出现内存超限（容器被重启），按实测上调。

### 启动与运维

```bash
# 启动（在 /opt/milvus 下；每次 up 会先跑一次数据目录初始化任务）
docker compose up -d

# 查看状态：三个常驻服务应为 healthy，初始化任务为 Exited (0)
docker compose ps -a

# 健康检查（150 本机；9091 自 2026-12-15 起内网可达）
curl -f http://127.0.0.1:9091/healthz    # 返回 OK

# 日志
docker logs -f --tail 100 milvus-standalone

# 校验编排文件；务必带 --quiet，否则会打印解析后的凭据
docker compose config --quiet
```

### 管理端口与 WebUI

- `9091`（健康检查、指标、WebUI）绑定 `0.0.0.0`（2026-12-15 由 `127.0.0.1` 改为所有地址，内网其他机器可直接访问）；rag-servers 只连 `19530`，不依赖 `9091`。
- 浏览器直接打开 `http://192.168.1.150:9091/webui/`（WebUI 无鉴权；150 的 ufw 为 inactive，同网段任意来源可访问——如需限制来源网段，另配 iptables/ufw）。

### 已初始化的库与 Collection

| 对象 | 名称 | 说明 |
| --- | --- | --- |
| 数据库 | `aquilair_data_rag` | 本体知识库专属 database（2026-12-15 新建；原 `rag` 库已删除） |
| Collection | `elements_<项目ID规范化>` | 本体元素（**每个项目独立集合**，前缀 `[ontology] collection_prefix = elements`，项目 ID 的 `-` → `_`；当前 `elements_01a19ac6_4c5f_7000_8c2d_4cfe7158ca8f`）；字段定义见 `ontology/schema.py`，AUTOINDEX/IP + `model_id`/`element_type` INVERTED；只入 `indexed_element_types`（rule/action/function），2026-12-15 同步后 **96 行**（规则 59 + 动作 22 + 函数 15） |
| Collection | `ledger`（本体） | 本体模型账本（每项目一行：修订号 / 状态 / 内容哈希 / 错误信息，带 2 维占位向量，读操作强一致），见 `ontology/ledger.py`；当前 1 行 |
| 数据库 | `text_rag` | 文档知识库专属 database（2026-12-15 新建；原 `rag` 库已删除） |
| Collection | `chunks` | 文档库分块存储，字段/索引见 `RAG设计文档.md` §4.1；AUTOINDEX/IP + `knowledge_id`/`doc_id` INVERTED 标量索引，当前 0 行 |
| Collection | `ledger`（文档） | 文档库账本（文档行 `kind=document` + 知识库行 `kind=knowledge`，16 字段，带 2 维占位向量，`knowledge_id`/`kind` 标量索引，默认强一致），见 `storage/document_ledger.py`；当前 0 行 |

两个 database 手工创建（代码只自动建集合、不自动建库；换新实例须先建库再启动服务）；集合由服务启动或首次访问时的存储层自动创建（`vector_store.create_collection_if_not_exists()`、`OntologyStore.ensure_collection(project_id)`、`ontology/ledger.py` 与 `storage/document_ledger.py` 的 `ensure_collection()`）。

Collection `text_rag.chunks` 关键结构：

| 字段 | 类型 |
| --- | --- |
| `id` | VARCHAR（主键，chunk ID） |
| `dense_vector` | FLOAT_VECTOR(1024) |
| `sparse_vector` | SPARSE_FLOAT_VECTOR |
| `text` / `parent_id` / `parent_content` | VARCHAR（正文/父块） |
| `knowledge_id` / `doc_id` / `object_key` | VARCHAR（溯源） |
| `content_hash` | VARCHAR（chunk 文本哈希，删除同步比对用） |
| `source` / `title` / `timestamp` | VARCHAR / VARCHAR / INT64 |

索引：`dense_vector` 用 AUTOINDEX（IP）；`sparse_vector` 用 SPARSE_INVERTED_INDEX（IP）；`knowledge_id`、`doc_id` 用 INVERTED。

### 后续升级注意

- 只改 Milvus 镜像标签，不要顺带更换 etcd / 对象存储版本，除非目标版本的官方编排明确要求。
- 升级前先读目标版本 release notes 里的破坏性变更，并备份 `volumes/`；官方不支持靠回退镜像来回滚。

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

> **2026-12-15 注记**：本节记录的是历史账本部署。rag-servers 现已不用 PostgreSQL（账本迁到 Milvus 的 `ledger` 集合：`aquilair_data_rag.ledger` 与 `text_rag.ledger`，见第二节），`rag_meta` 库三张空表保留未删（共享实例，由负责人决定）。旧账本表只作历史参考。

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
database_name = text_rag
collection_name = chunks
document_ledger_collection_name = ledger

[ontology]
database_name = aquilair_data_rag
collection_prefix = elements
ledger_collection_name = ledger
default_project_id = 01a19ac6-4c5f-7000-8c2d-4cfe7158ca8f
project_ids = 01a19ac6-4c5f-7000-8c2d-4cfe7158ca8f
indexed_element_types = rule,action,function

[minio]
endpoint = 192.168.1.150:19000
access_key =
secret_key =
secure = false
bucket = rag-docs
default_knowledge_id = kb-supplychain-001
```

> 完整配置见 `rag-servers/config.ini`。上述配置由 `rag-servers/base/config.py` / `ontology/config.py` 读取，各 storage 层封装（`storage/minio_client.py`、`storage/document_ledger.py`、`core/vector_store.py`、`ontology/store.py`、`ontology/ledger.py`）据此连接；`[postgres]` 段已随 2026-12-15 去 PostgreSQL 删除。服务端 v3.0.7 配套 pymilvus 3.0.4；单独升级其中一侧时，以官方 release notes 的 Python SDK 配对表为准。

---

## 六、Milvus 可视化组件 Attu（本项目新建）

> 与 Milvus 3.0.x 内置 WebUI（`9091/webui`，访问方式见第二节「管理端口与 WebUI」）的分工：Attu 偏数据库管理与操作任务（集合与数据浏览、增删改查、导入导出）；WebUI 偏系统可观测性与维护（Home / Collections / Query / Tasks / Slow requests / Configurations / Tools，慢请求阈值 `proxy.slowQuerySpanInSeconds`，显示最近 15 分钟）。

### 选型与版本

| 项 | 取值 | 说明 |
| --- | --- | --- |
| 组件 | Attu（Zilliz 官方的 Milvus 管理界面），v3.0.0 | 浏览数据库、集合、索引与数据段，做向量搜索与数据查询、数据导入导出、备份恢复 |
| 镜像 | `zilliz/attu:v3.0.0` | 官方兼容表：Milvus 3.x 对应 Attu v3.0.0；Attu v3.0 不支持开源 Milvus 2.x |
| 许可 | 专有许可 | Attu 自 v2.6.0 起为专有软件（v2.5.12 及之前为 Apache 2.0）。条款允许使用官方二进制与构建产物，禁止查看、修改、再分发源码与逆向 |
| 命名空间 | `zilliz/attu` | 旧命名空间 `zillizlabs/attu` 在 150 的镜像加速站返回 403，无法拉取 |

### 部署位置

`192.168.1.150`，目录 `/data/midwaredockers/attu/`（与其他中间件的 compose 文件放在同一父目录，文件名同为 `compose.yaml`）。

| 文件 / 对象 | 用途 |
| --- | --- |
| `compose.yaml` | 编排文件（全文见下） |
| `.env` | 引导管理员凭据（`ATTU_ADMIN_USER` / `ATTU_ADMIN_PASSWORD`，密码随机生成，权限 600；勿写入文档、勿提交） |
| docker 命名卷 `attu_attu-data` | 挂载到容器内 `/data`，存放 Attu 的 SQLite 库 `attu.db`（连接、会话与偏好） |

### compose.yaml（`/data/midwaredockers/attu/compose.yaml`）

```yaml
# Attu v3.0.0（Milvus 3.x 对应版本；v2.6.0 起为专有许可，允许使用官方构建产物）
services:
  attu:
    container_name: attu
    image: zilliz/attu:v3.0.0
    restart: unless-stopped
    environment:
      # 预置默认连接：经 Milvus 内部网络按容器名直连
      MILVUS_ADDRESS: milvus-standalone:19530
      MILVUS_NAME: milvus-150
      # 本地登录默认开启；预置引导管理员，避免“谁先访问谁创建管理员”
      ATTU_ADMIN_USER: ${ATTU_ADMIN_USER:?set ATTU_ADMIN_USER in .env}
      ATTU_ADMIN_PASSWORD: ${ATTU_ADMIN_PASSWORD:?set ATTU_ADMIN_PASSWORD in .env}
    ports:
      - "3001:3000"
    networks:
      - milvus
    volumes:
      - attu-data:/data
    deploy:
      resources:
        limits:
          cpus: "1.0"
          memory: 1G
    healthcheck:
      # 未登录请求一律返回 401，故以“HTTP 服务在应答”作为健康判据
      test:
        - CMD-SHELL
        - |
          node -e "const h=require('http');h.get('http://127.0.0.1:3000/api/v1/healthy', r => process.exit(r.statusCode === 200 || r.statusCode === 401 ? 0 : 1)).on('error', () => process.exit(1))"
      interval: 30s
      timeout: 5s
      retries: 3
      start_period: 30s
    logging:
      driver: json-file
      options:
        max-size: "10m"
        max-file: "3"

volumes:
  attu-data:

networks:
  milvus:
    external: true
    name: milvus_milvus
```

### 凭据与登录

- Attu 服务端部署默认启用本地登录。引导管理员 `admin` 在尚无用户时由 `ATTU_ADMIN_USER` / `ATTU_ADMIN_PASSWORD` 创建，两个值保存在 `/data/midwaredockers/attu/.env`（密码随机生成）。首次登录后建议在界面里修改密码。
- 管理员密码丢失时：在 `.env` 里临时追加 `ATTU_ADMIN_RESET_PASSWORD=<新密码>`，执行 `docker compose up -d` 重建容器，登录后删除该变量。

### 资源配置

150 是多业务共享主机，本容器限制为 **1 个 CPU 核、1GB 内存**，日志单文件 10MB、保留 3 份。Attu 是 Node.js 服务，只负责界面与请求转发，向量检索在 Milvus 侧执行；上线时空载约 60MB，若日后出现内存超限（容器被重启）再上调。

### 访问与验证

- 访问地址：`http://192.168.1.150:3001/`（宿主机 3000 已被 Grafana 占用）。未登录访问会跳转到登录页；启动时已按 `MILVUS_ADDRESS` 预置名为 `milvus-150` 的连接。
- 健康检查：未登录请求一律返回 401，`curl -s -o /dev/null -w '%{http_code}' http://192.168.1.150:3001/api/v1/healthy` 返回 `401` 即表示 HTTP 服务在应答；容器状态应为 healthy。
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

- 3001 端口对内网所有机器开放，但有本地登录保护；引导管理员密码只保存在 150 的 `.env` 里，不要转发或写入文档。Attu 与 Milvus 同属「可信内网」信任域，不可暴露到公网。
- `docker compose down -v` 会删除命名卷 `attu_attu-data`，已保存的连接、用户与会话全部丢失；日常停启用不带 `-v` 的 `down`。
