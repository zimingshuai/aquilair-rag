# Nessie 部署记录

### 部署方式 



部署方式为 docker compose

代码参考 https://code\.elitescloud\.com/el\-aquilair/data\-fabric/\-/blob/2a62dad604a65e2ee409d492e8a5a877753138db/nessie/docker\-compose\.yml



### 部署位置



`192.168.1.150`  `/data/nessie`



### 配置

\.env 文件设置如下

```TOML
# ==========================================================
# Nessie Deployment Configuration (.env for docker-compose)
# ==========================================================

# 1. 部署模式配置 (Deployment Profile)
# - 填写 "local-deps" : 部署完整的本地依赖环境 (Nessie + Postgres + MinIO)
# - 留空或注释掉 : 仅部署 Nessie 服务本身 (适用于线上已有 Postgres/S3)
# COMPOSE_PROFILES=local-deps

# 2. Nessie 暴露的端口
NESSIE_PORT=19120

# 3. 数据库连接配置 (如果是连接到已有的线上 Postgres，请修改这里)
NESSIE_DB_URL=jdbc:postgresql://192.168.1.150:5432/nessie
NESSIE_DB_USER=postgres
NESSIE_DB_PASSWORD=<部署时写入服务器 .env，勿写入文档>

# 4. S3 存储配置 (如果是连接到已有的真实 S3/MinIO，请修改这里)
NESSIE_S3_ENDPOINT=http://192.168.1.150:19000
NESSIE_S3_ACCESS_KEY=<同 150 上 MinIO 的访问密钥>
NESSIE_S3_SECRET_KEY=<部署时写入服务器 .env，勿写入文档>
NESSIE_S3_LOCATION=s3://warehouse/
NESSIE_S3_REGION=us-east-1
NESSIE_S3_PATH_STYLE_ACCESS=true
```



