# eval — 本体知识库检索评估模块

独立于 `rag-servers` 运行时的离线评估目录（只依赖 Python 3.12 标准库，不向服务引入任何依赖，也不进入服务进程）。通过 HTTP 黑盒调用 `POST /v1/retrieval/search`，并用服务端按日写入的 trace JSONL 补齐分路召回明细。

## 目录

```
eval/
├── config.ini                       # 评估配置：服务地址、top_k、trace 目录、LLM 模型参数（不含密钥）
├── .env.example                     # 环境变量模板；真实值写 eval/.env（已 gitignore）
├── datasets/
│   ├── corpus.v1.json               # 语料快照（115 个元素：ref_code/类型/名称/描述/关键详情）
│   ├── ontology_queries.v1.jsonl    # 评估集 v1（131 条查询）
│   └── ontology_queries.v1.meta.json# 生成元信息（模型/用量/类别统计/schema 说明）
├── scripts/
│   ├── generate_dataset.py          # 用 LLM 生成评估集（自然语言类）+ 确定性构造（边界类）
│   ├── run_eval.py                  # 调用检索接口、计算指标、输出 Markdown + JSON 报告
│   └── metrics.py                   # 指标纯函数（无第三方依赖，可单测）
├── tests/test_metrics.py            # 指标口径单测
└── reports/                         # 评估报告输出目录（gitignore）
```

密钥放 `eval/.env`（已写入 `.gitignore`，禁止提交）：

```
EVAL_LLM_API_KEY=<火山方舟对话模型 API Key，仅生成评估集用>
EVAL_SERVICE_API_KEY=<调用被评估检索服务的 Key；未配置 RAG_API_KEYS 时填 RAG_ADMIN_API_KEY>
```

## 评估集设计（v1，131 条）

评估集由两类方式构造：自然语言类用 LLM（`doubao-seed-2-2-turbo-261215`，temperature 0.3，固定抽样种子 20261221，关闭深度思考）生成；精确编码类与边界类按规则确定性构造，避免随机码被 LLM 改写并保证约束类用例可控。

每条记录格式（JSONL，一行一条）：

```json
{"id":"q001","project_id":"<项目ID>","category":"semantic","query":"...",
 "expected_ref_codes":["RULE_..."],"acceptable_ref_codes":[],
 "filters":{"element_types":null,"include_disabled":false},
 "forbidden_ref_codes":[],"notes":"target=RULE_..."}
```

- `expected_ref_codes`：必须命中的元素（权重 2）；多条表示一个查询应召回多个相关元素
- `acceptable_ref_codes`：可接受的相关元素（权重 1，常见于同名跨类型或同主题相关项）
- `filters`：请求 `/v1/retrieval/search` 时透传的过滤条件
- `forbidden_ref_codes`：不得出现在返回结果中的元素（跨项目隔离、类型过滤、停用排除校验）

| 类别 | 数量 | 生成方式 | 考察点 |
| --- | --- | --- | --- |
| `name` 业务名称直问 | 24 | LLM | 带完整业务名称的问法（名称含同名时全部列为 expected） |
| `semantic` 自然语言语义问法 | 31 | LLM | 不复述完整名称，口语化描述业务需求 |
| `detail` 定义细节问法 | 22 | LLM | 公式/输出属性/步骤/入口函数/参数/策略等细节 |
| `multi` 多期望查询 | 7 | 关键词聚类 + LLM 写 query | 一个查询期望召回 2~4 个相关元素（Recall/NDCG） |
| `refcode` 完整引用码 | 13 | 确定性 | query = refCode |
| `code` 编码/入口名/引用码子串 | 13 | 确定性 | 元素 code、函数入口名、refCode 末 8 位（为 BM25 词法路预留） |
| `filtered` 类型过滤 | 6 | LLM + 过滤条件 | `filters.element_types` 生效且过滤范围内命中 |
| `disabled` 含停用元素 | 3 | LLM + `include_disabled=true` | 停用元素可被显式检索 |
| `isolation` 跨项目隔离 | 8 | 确定性 | 用另一项目的元素名称/refCode 查本项目，`forbidden` 不得被召回 |
| `constraint` 边界约束 | 4 | 确定性 | 过滤类型/停用排除的禁止项不得出现在结果中 |

项目分布：项目 `01a19ac6-…`（105 元素，100 启用/5 停用）101 条；项目 `01a1b05c-…`（10 元素）30 条。生成与校验细节：

- 每条记录用 `generate_dataset.py --validate-only` 可离线复验：ref_code 存在于对应项目、期望元素满足 `filters`、非 isolation/constraint 记录必须有期望、同类 query 不重复、query 不泄露 refCode。
- LLM 结果解析失败/缺项/违规时自动重试（最多 3 次），仍失败则报错退出，不静默少生成。
- 语料快照 `corpus.v1.json` 导出自 Milvus `aquilair_data_rag` 两个项目元素集合（账本修订号 31 / 0，115 元素）。

重新生成评估集（会调用付费 LLM 接口）：

```powershell
# 在仓库根目录执行
.\rag-servers\.venv\Scripts\python.exe eval\scripts\generate_dataset.py
.\rag-servers\.venv\Scripts\python.exe eval\scripts\generate_dataset.py --validate-only
```

## 指标定义

按用户关注维度对应的确定性指标（无需 LLM 裁判；相关集合 = `expected ∪ acceptable`，NDCG 对 expected 给增益 2、acceptable 给增益 1）：

| 维度 | 指标 | 含义 |
| --- | --- | --- |
| ① 排名相关性 | **MRR@10**、**NDCG@K**、**MAP@K**、**Hit@1 / Accuracy@1** | 相关结果是否排在前面（首位正确率、名次折扣增益） |
| ② 上下文检索 | **Recall@K**、**Hit@K**、**FullRecall@K** | 是否抓全相关上下文（多期望时全命中率） |
| ③ 平衡性 | **Precision@K**、**噪声率@K（1-Precision）**、**平均返回条数**、**平均上下文 payload 字节**、**每相关命中 payload 字节** | 返回结果中相关占比与上下文成本；本体元素每元素一个完整单元、不切分（无 chunk size 可调），检索范围旋钮是 `top_k` / `recall_ratio` / 过滤 / 阈值，因此用精度、噪声占比和 payload 体积衡量平衡性 |
| ④ 准确率与召回率 | **Precision@K**（准确率）、**Recall@K**（召回率）、**Accuracy@1** | 精度与召回 |
| 额外：分路召回 | 各路 **Hit@1 / Hit@K / Recall@K / MRR@10 / 独占命中率@K** | 从 trace 读取 dense / sparse 单路明细，判断各路贡献与独占命中 |
| 额外：边界约束 | `forbidden` 泄漏率（应 0）、过滤违规数（应 0）、跨项目违规数（应 0）、错误率、空结果率 | 项目隔离、类型过滤、停用排除的正确性 |
| 额外：延迟与阶段 | 客户端总延迟 / trace 总耗时 / 编码 / 混合检索 / 分路采集的 P50、P95、P99、均值 | 检索性能与观测开销 |

> `top_k=5` 时 Precision@5 的分母固定为 5；单期望查询天然有 4/5 无关名额，因此 Precision@5 低是 top_k 设置的直接反映，改 `top_k` 或加阈值时观察 Precision/噪声率与 Recall/Hit 的权衡。

## 运行评估

先确保检索服务已用最新代码启动（默认 8001；`eval/config.ini` 的 `base_url` 可改）：

```powershell
cd D:\documents\elitesland-workspace\aquilair-rag
# 1) 指标口径单测（无需服务）
.\rag-servers\.venv\Scripts\python.exe -m pytest -q eval\tests
# 2) 完整评估（131 条，真实 embedding 调用，约 1~2 分钟）
.\rag-servers\.venv\Scripts\python.exe eval\scripts\run_eval.py
# 3) 与基线报告对比（打印 delta 与退化指标）
.\rag-servers\.venv\Scripts\python.exe eval\scripts\run_eval.py --baseline eval\reports\report-<时间>.json
# 4) 冒烟（只跑前 N 条）与只读 trace 对照
.\rag-servers\.venv\Scripts\python.exe eval\scripts\run_eval.py --limit 5 --no-trace
```

- 报告输出到 `eval/reports/report-<时间>.json` 与 `.md`（目录已 gitignore），终端同时打印 Markdown 摘要。
- runner 按响应体 `trace_ids` 去 `eval/config.ini` 的 `trace_dir`（默认 `../rag-servers/logs`）下扫描 `*/retrieval_trace.jsonl`，取 `stages.search.paths` 计算分路指标；读不到 trace 时只缺分路指标并提示。
- 有查询请求失败（网络/HTTP 错误）时 runner 以退出码 1 结束并打印警告。

## 基线结果（2026-12-21，评估集 v1，131 条，top_k=5，模板版 search_text）

| 指标 | 数值 |
| --- | --- |
| Hit@1 / Accuracy@1 | 0.8403 |
| Hit@K (@5) | 0.9328 |
| Precision@K (@5) | 0.2303 |
| Recall@K (@5) | 0.9111 |
| FullRecall@K (@5) | 0.9076 |
| MRR@10 | 0.8824 |
| NDCG@K (@5) | 0.8825 |
| MAP@K (@5) | 0.8655 |
| 噪声率@K | 0.7697 |
| 平均上下文 payload 字节 | 9888.2 |
| 每相关命中 payload 字节 | 8589.0 |

分类别：`name` Hit@1 0.917 / Hit@5 1.000；`semantic` 0.935 / 1.000；`detail` 0.955 / 1.000；`multi` 1.000 / 1.000（Recall@5 0.632，因 acceptable 扩大相关集合）；`refcode` 0.385 / 0.615；`code` 0.538 / 0.769；`filtered`、`disabled` 均为 1.000 / 1.000。

分路：dense Hit@1 0.849 / Hit@5 0.933 / Recall@5 0.914 / 独占命中率 0.050；sparse Hit@1 0.807 / Hit@5 0.908 / Recall@5 0.881 / 独占命中率 0.025。

边界：错误 0、空结果 0、forbidden 泄漏 0/12、过滤违规 0、跨项目违规 0。延迟（客户端）：P50 380.3ms / P95 646.4ms / P99 943.2ms；其中编码 P50 339.2ms、混合检索 P50 15.1ms、分路明细采集 P50 14.0ms。

**基线解读**：自然语言/名称/细节类命中率高（Hit@5 基本 1.0）；完整引用码（refcode）与编码子串（code）明显偏弱（Hit@1 0.385 / 0.538），这是后续加入 BM25 三路召回最直接的收益切入点。

## 与可观测性的衔接

- 服务端每次检索写一行 JSONL trace：`rag-servers/logs/YYYY-MM-DD/retrieval_trace.jsonl`（按本地日期分目录，保留天数由 `[logger] retention_days` 清理）。
- trace 的 `stages.search` 在原有 `elapsed_ms / collection / limit / returned / hits` 之外新增：
  - `paths`：`{"dense": [{"id","score"}, ...], "sparse": [...]}`，各路自有排名与原始分（`trace_path_details=true` 时采集，默认开启）；
  - `paths_elapsed_ms`：分路明细采集耗时（实测 P50 约 14ms）；
  - `paths_error`：分路明细采集失败时的错误摘要（失败不影响混合检索结果本身，会记警告日志）。
- 评估 runner 正是用 `stages.search.paths` 计算分路 Hit/Recall/MRR/独占命中率；后续加入 BM25 路后扩展 `collect_path_hits` 的 `path_specs` 即可自动出现在 trace 与评估报告里。
- 终端实时观测（stdout，默认 INFO+：业务与审计日志）与持久文件见 `rag-servers/README.md` 的「日志布局」；旧版单文件 `rag-servers/logs/app.log` 与 `logs/retrieval_trace.jsonl` 为历史遗留，不再写入，可手工归档/删除。