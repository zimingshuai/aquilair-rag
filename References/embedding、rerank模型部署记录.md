# 模型部署记录

## 一、 基础环境信息

- 服务器 IP: `192.168.1.91`

- 主机名: `PROD-AIGC02`

- 部署方式: Docker 容器化部署

- 推理框架: TEI \(Text Embeddings Inference\)

- 连接方式：联系李岩开通

---

## 二、 服务详情清单

| 服务 | 容器名 | 端口 | 推理框架 | 模型 | 向量能力 | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| BGE-M3 Embedding（稠密） | `tei-bge-m3` | `8081` | TEI | `BAAI/bge-m3`（本地 `/data/models/bge-m3`） | 仅稠密 1024 维（CLS pooling） | 只能产出稠密，无 sparse/colbert 接口 |
| BGE-M3 混合向量（稠密+稀疏） | `bge-m3-hybrid` | `8090` | FlagEmbedding + FastAPI（自建） | 同上（复用 `/data/models/bge-m3`） | **稠密 1024 维 + 稀疏** | ✅ 混合检索用，一次请求同时产 dense + sparse |
| BGE-Reranker-Large | `tei-bge-reranker-large` | `8082` | TEI | `BAAI/bge-reranker-large` | —（CrossEncoder 精排） | 对召回候选重排序 |

> 备注：部署框架确认为 TEI \(Text Embeddings Inference\)，而非 FastAPI 或 vLLM。TEI 是 HuggingFace 官方专为 Embedding/Reranker 优化的推理引擎。
>
> **重要发现**：TEI 加载 BGE-M3 只走 `Transformer→Pooling(CLS)→Normalize` 稠密路径，**不暴露稀疏头**（`GET /info` 返回 `"pooling":"cls"`，`/embed_sparse` 返回 HTTP 424）。模型权重 `/data/models/bge-m3` 本身是完整的（含 `sparse_linear.pt`、`colbert_linear.pt`），只是 TEI 不接稀疏头。因此混合检索的密集+稀疏双向量改由自建的 FlagEmbedding 服务（`bge-m3-hybrid`，端口 8090）产出。
>
> 

---

## 三、 接口调用说明与示例

### BGE\-M3 Embedding 服务 \(文本向量化\)

用于将文本转换为高维向量，适用于 RAG 检索、语义搜索、文本聚类等场景。

- 请求方式: `POST`

- 请求 URL: `http://192.168.1.91:8081/embed`

- Content\-Type: `application/json`

请求 Body 示例:

```JSON
{
  "inputs": ["你好世界", "这是一条测试文本"],
  "truncate": true,
  "normalize": true
}
```

cURL 测试命令:

bash

```Bash
curl -X POST http://192.168.1.91:8081/embed \
  -H "Content-Type: application/json" \
  -d '{"inputs": ["你好世界"], "truncate": true, "normalize": true}'
```

---

### BGE\-Reranker\-Large 服务 \(结果重排序\)

用于对 Embedding 召回的候选文档进行精排，计算 Query 与 Document 的相关性得分，大幅提升 RAG 最终准确率。

- 请求方式: `POST`

- 请求 URL: `http://192.168.1.91:8082/rerank`

- Content\-Type: `application/json`

请求 Body 示例:

json

```JSON
{
  "query": "什么是机器学习？",
  "texts": [
    "机器学习是人工智能的一个重要分支。",
    "今天天气真不错，适合出去爬山。",
    "深度学习是机器学习的子集。"
  ],
  "truncate": true
}
```

cURL 测试命令:

bash

```Bash
curl -X POST http://192.168.1.91:8082/rerank \
  -H "Content-Type: application/json" \
  -d '{"query": "什么是机器学习？", "texts": ["机器学习是AI的分支", "今天天气不错"], "truncate": true}'
```

---

### BGE\-M3 混合向量服务 \(稠密 + 稀疏，混合检索专用\)

自建服务，基于 `FlagEmbedding` 的 `BGEM3FlagModel` 原生同时产出稠密与稀疏两种向量，供 Milvus `hybrid_search` 使用。与 TEI 的 `8081` 稠密服务**互补而非替代**（TEI 保留作稠密兜底）。

- 请求方式: `POST`

- 请求 URL: `http://192.168.1.91:8090/embed`

- Content\-Type: `application/json`

- 健康检查: `GET http://192.168.1.91:8090/health`

请求 Body 示例:

```JSON
{
  "inputs": ["冷链物流的定义是什么？", "采购管理规范对供应商准入的要求"]
}
```

响应 Body 示例（同时产出 dense + sparse）:

```JSON
{
  "dense": [[-0.056976, -0.044952, -0.018158, "...1024 维浮点..."], ["..."]],
  "sparse": [
    {"indices": [10359, 105986, 121318], "values": [0.22864, 0.27295, 0.14429]},
    {"indices": [101714, 1036, 2283], "values": [0.26733, 0.04916, 0.19019]}
  ]
}
```

> `dense[i]` 是 1024 维稠密向量；`sparse[i]` 的 `indices` + `values` 组成稀疏向量（对应 Milvus `SPARSE_FLOAT_VECTOR`，只有非零项）。两者一一对应 `inputs[i]`。

cURL 测试命令:

```Bash
curl -X POST http://192.168.1.91:8090/embed \
  -H "Content-Type: application/json" \
  -d '{"inputs": ["冷链物流的定义是什么？"]}'
```

**容器部署信息**：

| 项 | 值 |
| --- | --- |
| 容器名 | `bge-m3-hybrid` |
| 镜像 | `bge-m3-hybrid:latest`（自建，约 6.17GB） |
| GPU | `--gpus '"device=0"'`（绑定 GPU#0） |
| 模型挂载 | `/data/models:/data/models`（复用同一份 bge-m3 权重） |
| 端口映射 | `8090:8090` |
| 重启策略 | `--restart unless-stopped` |
| 服务代码 | `/data/services/bge-m3-hybrid/server.py`（宿主机） |
| Dockerfile | `/data/services/bge-m3-hybrid/Dockerfile`（宿主机） |
| 关键环境变量 | `MODEL_PATH=/data/models/bge-m3`、`DEVICE=cuda:0`、`USE_FP16=1`、`MAX_LENGTH=8192` |

---

## 四、 运维与监控

### 查看服务状态

```Bash
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}" | grep tei
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}" | grep bge-m3-hybrid
```

### 查看服务日志 \(排障使用\)

```Bash
*# 查看 Embedding 服务日志（TEI 稠密）*
docker logs -f --tail 100 tei-bge-m3

*# 查看混合向量服务日志（稠密+稀疏）*
docker logs -f --tail 100 bge-m3-hybrid

*# 查看 Reranker 服务日志*
docker logs -f --tail 100 tei-bge-reranker-large
```

### 健康检查

三个服务均支持通过根路径或 `/health` 端点进行探活：

```Bash
curl http://192.168.1.91:8081/health
curl http://192.168.1.91:8090/health
curl http://192.168.1.91:8082/health
```

---

## 五、 显存排查与调整记录

> 排查背景：计划在 GPU 上新增 BGE-M3 混合向量服务，需确认是否还有显存空间。

### 5.1 显存真相

**两颗 RTX 4090（各 24GB）看似被 TEI 占满，实则占卡大户是 `llm-qwen`。**

进程级显存账本（`nvidia-smi --query-compute-apps`）：

| 进程 | 容器 | 显存 | 结论 |
| --- | --- | --- | --- |
| `text-embeddings-router` | `tei-bge-m3` | **1.56 GB** | ✅ 正常，BGE-M3 稠密就该这么多 |
| `text-embeddings-router` | `tei-bge-reranker-large` | **1.56 GB** | ✅ 正常，Reranker 就该这么多 |
| `sglang::scheduler_TP0` / `TP1` | `llm-qwen` | **20.85 GB × 2** | ❌ 真正的吃卡大户 |

### 5.2 根因

`llm-qwen` 是 **Qwen3.8-27B-FP8**（约 29GB），用 sglang 以 `--tp-size 2` 跨两张卡张量并行，且启动参数 `--mem-fraction-static 0.88` **预占每卡 88% 显存**（≈21.6GB），导致 BGE 相关服务挤不进去。

### 5.3 处理方式

考虑到 `llm-qwen` 当时为 standby 状态（零真实流量，只有 30 秒一次的 `/health` 探活），采用**可逆的停止方式**释放显存：

```Bash
# 先取消自动重启（避免 docker 守护进程重启时它幽灵复苏）
docker update --restart=no llm-qwen

# 停止容器（权重仍在本地 /data/models/Qwen3.8-27B-FP8，随时可秒级恢复）
docker stop llm-qwen
```

停止后每卡释放约 22.5GB 空闲显存，随后在 **GPU#0** 上启动了 `bge-m3-hybrid` 双向量服务。

### 5.4 恢复 llm-qwen（如需）

```Bash
docker start llm-qwen
# 如需恢复自动重启：
docker update --restart=always llm-qwen
```

> 注意：恢复 llm-qwen 前需再次核查显存余量，避免与 `bge-m3-hybrid` 争抢 GPU#0。必要时将 `bge-m3-hybrid` 的 GPU 绑定改用 `device=1`，或调低 llm-qwen 的 `--mem-fraction-static`。

---

## 六、 与 rag-servers 的对接（入库/检索链路验证）

> 本章记录 rag-servers（Aquilair-dify-RAG）侧调用上述模型服务的实际对接情况，2026-08 供应链国标知识库接入时验证。

### 6.1 调用封装

rag-servers 侧由 `core/embedding_client.py` 封装 BGE-M3 混合双向量服务（`8090`），接口契约与本文「三、BGE-M3 混合向量服务」一致：

- **请求**：`POST http://192.168.1.91:8090/embed`，`{"inputs": ["文本1", "文本2", ...]}`
- **响应**：`{"dense": [[1024 维...], ...], "sparse": [{"indices": [...], "values": [...]}, ...]}`
- 稠密向量维度固定 1024；`sparse[i]` 的 `indices`/`values` 一一对应 `inputs[i]`

### 6.2 sparse 格式转换（关键点）

8090 服务返回的稀疏向量是 `indices` + `values` 两段式结构，而 pymilvus 向 `SPARSE_FLOAT_VECTOR` 字段写入时需转成 **`{维度索引: 值}` dict**：

```
# 8090 返回                                           # Milvus 写入
{"indices": [10359, 105986, 121318],        →        {10359: 0.22864, 105986: 0.27295, 121318: 0.14429}
 "values":  [0.22864, 0.27295, 0.14429]}
```

> 本次接入中已按此转换，用 1 条测试数据验证 pymilvus 接受 `{维度: 值}` 格式后回滚，确认链路正确。

### 6.3 入库链路实测

在 MinIO→Milvus 同步入库中实际调用了 8090 双向量服务，单个国标 PDF（12 页，含 OCR）实测：

- 切分产出：12 父块 / 223 子块（`ChineseRecursiveTextSplitter`，父 1200 / 子 300 Characters）
- 向量化：dense 1024 维 + sparse（单 chunk 非零项约 30~40 项）
- 服务连通正常，批量返回数量与输入一致

### 6.4 相关配置

| 项 | 值 |
| --- | --- |
| 稠密向量服务（TEI，兜底） | `http://192.168.1.91:8081/embed` |
| 混合双向量服务（主用） | `http://192.168.1.91:8090/embed` |
| 重排序服务（TEI） | `http://192.168.1.91:8082/rerank` |

上述配置在 `rag-servers/config.ini` 的 `[embedding]`、`[rerank]` section，由 `base/config.py` 读取。



