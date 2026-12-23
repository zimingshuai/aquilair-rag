# eval — 本体知识库检索评估模块

独立于 `rag-servers` 运行时的离线评估目录（只依赖 Python 3.13 标准库，不向服务引入任何依赖，也不进入服务进程）。通过 HTTP 黑盒调用 `POST /v1/retrieval/search`，并用服务端按日写入的 trace JSONL 补齐分路召回明细。

- 指标逐个含义、算法与判读方法见 [METRICS.md](METRICS.md)
- 单次检索「到底发生了什么」怎么看见 [可观测性：怎么看、怎么用](#可观测性怎么看怎么用)

## 目录

```
eval/
├── config.ini                       # 评估配置（本地文件，已 gitignore）：服务/LLM 参数与密钥
├── config.example.ini               # 评估配置模板（入库）；复制为 config.ini 并填密钥
├── README.md                        # 本文件：评估集设计、运行方式、基线、可观测性怎么看
├── METRICS.md                       # 指标说明与判读指南（每个指标的含义/算法/怎么算/好坏怎么判）
├── datasets/
│   ├── corpus.v1.json               # 语料快照 v1（评估集 v2 绑定的历史快照，115 个元素）
│   ├── corpus.v2.json               # 语料快照 v2（export_corpus.py 从 Milvus 只读导出，内容与 v1 一致）
│   ├── ontology_queries.v2.jsonl    # 评估集 v2（131 条查询）
│   └── ontology_queries.v2.meta.json# 生成元信息（模型/用量/类别统计/schema 说明）
├── scripts/
│   ├── export_corpus.py             # 从 Milvus 同步后的元素集合只读导出语料快照（需 rag-servers .venv）
│   ├── generate_dataset.py          # 用 LLM 生成评估集（自然语言类）+ 确定性构造（边界类）
│   ├── eval_project.py              # 按项目一键评估：导出快照 → 生成单项目评估集 → 跑评估出报告
│   ├── run_eval.py                  # 调用检索接口、计算指标、输出 Markdown + JSON 报告
│   ├── metrics.py                   # 指标纯函数（无第三方依赖，可单测）
│   ├── show_trace.py                # 只读查看某次/最近 N 次检索 trace（含各分路名次标注）
│   └── start_eval_service.ps1       # 起评估实例（端口 9609 + RAG_LOG_DIR 日志隔离）
├── tests/                           # 指标口径、评估集契约、trace 查看工具的单测
└── reports/                         # 评估报告输出目录（gitignore）
```

首次使用复制 `eval/config.example.ini` 为 `eval/config.ini`（已写入 `.gitignore`，禁止提交），在对应段填入密钥（同名环境变量 `EVAL_SERVICE_API_KEY` / `EVAL_LLM_API_KEY` 也可临时覆盖，优先级高于配置文件）：

```ini
[service]
api_key = <调用被评估检索服务的 Key；未配置 RAG_API_KEYS 时填 RAG_ADMIN_API_KEY>
[llm]
api_key = <火山方舟对话模型 API Key，仅生成评估集用>
```

## 评估集设计（v2，131 条）

### 生成方式

- **自然语言类**用火山方舟 `deepseek-v4-1-flash-261214`（temperature 0.3、关闭深度思考、固定抽样种子 20261221）按目标元素生成；校验不通过的输出会连同失败原因回灌给模型重试（最多 3 次），仍失败直接报错退出，不静默少生成。
- **编码类与边界类**按规则确定性构造：随机码/编码不能交给 LLM 改写，禁止项用例必须可控。
- 每条记录都可离线复验：`generate_dataset.py --validate-only`（ref_code 存在于对应项目、期望元素满足 `filters`、非 isolation/constraint 必须有期望、同类 query 不重复、query 不泄露 refCode）。
- 语料快照由 `export_corpus.py` 从 **Milvus 同步后的元素集合**只读导出（见下文「语料快照导出」）；评估集 v2 绑定 `corpus.v1.json`，当前 `corpus.v2.json` 内容与 v1 完全一致（115 元素，其中 5 个停用，账本修订号 31 / 0）。
- 目标项目可由 `generate_dataset.py --project-id` 任意指定（可重复，缺省为语料快照全部项目）；每个项目按元素数选配额档：`>= 40` 元素用大项目档（合计 101 条），否则用小项目档（合计 30 条）。只有当前一个项目时跳过 isolation 类别。

### 记录格式（JSONL，一行一条）

```json
{"id":"q078","project_id":"01a19ac6-4c5f-7000-8c2d-4cfe7158ca8f","category":"multi",
 "query":"新品上市时，如何基于参考品首月实销和每周销量占比拆分预测销售需求，并计算参考品上市实际均店销量？",
 "expected_ref_codes":["FUNC_CD1C3C1DDC8B463B","FUNC_084A60B46A8B4AAC","ACT_6E61A7E64CE94975","RULE_79C04626501E4DDD"],
 "acceptable_ref_codes":["ACT_502B690D1BE54BE5","ACT_EB6D25A545BB4DAF","FUNC_A99A392ADA3F48C5","RULE_29E6502F572E408A"],
 "filters":{"element_types":null,"include_disabled":false},
 "forbidden_ref_codes":[],"notes":"topic=参考品"}
```

- `expected_ref_codes`：必须命中的元素（多条 = 一个查询应召回多个相关元素）
- `acceptable_ref_codes`：可接受的相关元素（同名跨类型、同主题其它元素；NDCG 里权重低于 expected）
- `filters`：请求 `/v1/retrieval/search` 时透传的过滤条件
- `forbidden_ref_codes`：不得出现在返回结果里的元素（跨项目隔离、类型过滤、停用排除的校验）

### 类别、示例数据与设计意图

| 类别 | 数量 | 生成方式 | 示例数据（评估集 v2 真实记录，已省略 project_id） | 考察点与为什么这样设计 |
| --- | --- | --- | --- | --- |
| `name` 名称直问 | 24 | LLM | query=`【无计算规则方案】计算批次库存供应优先级 的触发规则是什么？`；expected=`[RULE_18245BA0739E4C83]` | 用户直接报业务名称。考察名称/同义表述能否稳定命中；同名元素（rule/action/function 同名）全部列入 expected，避免把“同名歧义”算成错误 |
| `semantic` 自然语言语义问法 | 31 | LLM | query=`从物料在仓库存出发，跨采购计划和供需分配两跳做一对多汇总，这个决策规则怎么配？`；expected=`[RULE_0BE126975FFD43EFA6142114]` | 用户不知道元素名称、只描述业务需求。考察向量语义检索的主战场；校验时禁止逐字包含元素完整名称，保证它和 `name` 类不重叠 |
| `detail` 定义细节问法 | 22 | LLM | query=`创建上市风险项动作需要传入哪些参数？它执行的是哪种数据操作？`；expected=`[ACT_502B690D1BE54BE5]` | 问的是元素定义内部细节（参数、步骤、公式、入口函数、策略、数值）。用来检验 `search_text` 模板是否把数字/布尔/键名/引用带进了编码文本——这类问题只有定义细节进了向量才查得到 |
| `multi` 多期望查询 | 7 | 关键词聚类 + LLM 写 query | query=`新品上市时，如何基于参考品首月实销和每周销量占比拆分预测销售需求，并计算参考品上市实际均店销量？`；expected=4 个（2 函数 + 1 动作 + 1 规则）；acceptable=4 个同主题元素 | 一个业务问题需要多条规则/动作/函数。考察 Recall@K / FullRecall@K / NDCG 能否把一组相关元素一起送上来；单期望查询测不出这个问题 |
| `refcode` 完整引用码 | 13 | 确定性 | query=`ACT_1BD33C955C8D436D`；expected=`[ACT_1BD33C955C8D436D]` | 用户拿着平台给的引用码来查。向量检索对随机码不敏感，这个类别专门把“精确编码查询”单独量出来，是后续 BM25 词法路的核心验收指标 |
| `code` 编码/入口名/引用码子串 | 13 | 确定性 | query=`action_19015c13`；expected=`[ACT_B2B9620033D040C3]`（元素 code / 函数入口名 / refCode 末 8 位，要求项目内唯一） | 用户只记得部分编码或函数入口名。覆盖面比完整 refCode 更贴近实际排查场景，同样为 BM25/字符 n-gram 方案预留 |
| `filtered` 类型过滤 | 6 | LLM 写 query + 确定性过滤条件 | query=`如何按采购周期编号批量模拟下发采购计划？多个周期编号怎么拼接传入？`；expected=`[ACT_FB4CFDF037B14F6C]`；filters=`{"element_types":["action"]}` | 调用方会带 `filters.element_types`。考察过滤条件生效且过滤范围内仍能命中（过滤后候选变少，排序更容易出错） |
| `disabled` 含停用元素 | 3 | LLM 写 query + `include_disabled=true` | query=`如何根据历史销量重新计算并更新参考品的季节系数？`；expected=`[ACT_A8F6AEFC5B2D4BCF]`；filters=`{"include_disabled":true}` | 默认检索会过滤停用元素。考察显式打开开关后能否召回停用元素 |
| `isolation` 跨项目隔离 | 8 | 确定性 | query=`FUNC_B6BED2F32B474BB3`（另一项目的元素）；project=项目 1；expected=`[]`；forbidden=`[FUNC_B6BED2F32B474BB3]` | 每个项目一个独立集合。用别的项目的元素名/refCode 查本项目，绝不能召回它——验证物理隔离没有被破坏 |
| `constraint` 过滤/停用边界 | 4 | 确定性 | query=`【待处理】计算.采购订单.最晚发货日期`（一个 rule）；filters=`{"element_types":["action","function"]}`；expected=`[]`；forbidden=`[RULE_17C6D16FC78444BC]` | 边界正确性：被类型过滤掉的元素、默认排除的停用元素不得出现在结果里。这不是“质量”而是“正确性”，任何非 0 都先修服务 |

项目分布：项目 `01a19ac6-…`（105 元素，100 启用 / 5 停用）101 条；项目 `01a1b05c-…`（10 元素）30 条。

### 重新生成与校验

```powershell
# 仓库根目录执行；会调用付费 LLM 接口
.\rag-servers\.venv\Scripts\python.exe eval\scripts\generate_dataset.py
.\rag-servers\.venv\Scripts\python.exe eval\scripts\generate_dataset.py --validate-only
# 用新语料快照生成下一版评估集（--version 决定输出文件名与 meta.dataset_version）
.\rag-servers\.venv\Scripts\python.exe eval\scripts\generate_dataset.py --corpus eval\datasets\corpus.v2.json --version v3
# 只生成指定项目（可重复；--corpus 需包含全部配置项目以提供 isolation 的 forbidden 来源）
.\rag-servers\.venv\Scripts\python.exe eval\scripts\generate_dataset.py --corpus eval\datasets\corpus.v2.json --version v3 --project-id 01a19ac6-4c5f-7000-8c2d-4cfe7158ca8f
```

### 语料快照导出（`export_corpus.py`）

语料快照必须来自 **Milvus 同步后的元素集合**，而不是直接调本体平台接口：评估对比的就是“实际入库并被检索的数据”，平台模型与索引不同步时从平台导出会造成评估假象。

```powershell
# 只读导出 corpus.v<版本>.json（默认 v2）；文件已存在时需加 --force 才会覆盖
.\rag-servers\.venv\Scripts\python.exe eval\scripts\export_corpus.py --version v2
```

- 读取 `rag-servers/config.ini` 的 `[milvus] host/port` 与 `[ontology] database_name / project_ids / collection_prefix / ledger_collection_name`；集合名复用服务侧 `vector_store.schemas.project_collection_name`（单一来源，不另写一份规则）。
- 只读：`filter=""` + `offset` 分页（默认每页 500）+ `consistency_level="Strong"`；不取向量字段，不写 Milvus。
- 输出字段与 `corpus.v1.json` 完全一致：`meta{corpus_version, exported_at, source, projects, element_count}` + `projects[项目ID]{collection, ledger{status, revision, element_count, synced_at}, elements[{ref_code, element_type, name, enabled, code, description, details}]}`（按类型 + 引用码排序）。
- 需用 `rag-servers/.venv` 运行（依赖 pymilvus）；其余脚本仍是纯标准库。
- 旧快照保留：`corpus.v1.json` 继续给历史评估集 v2 用；新快照用于后续评估集版本（生成时用 `--corpus` 指定）。

### 一键评估（按项目，`eval_project.py`）

多项目改动或新项目入库后，可用一条命令按项目重跑完整评估：

```powershell
.\rag-servers\.venv\Scripts\python.exe eval\scripts\eval_project.py --project-id 01a19ac6-4c5f-7000-8c2d-4cfe7158ca8f
```

自动完成 4 步（任一步失败立即非零退出）：

1. 解析版本号：未传 `--version` 时扫描 `eval/datasets/corpus.v<数字>.json` 与 `ontology_queries.v<数字>.jsonl`，取最大 N 并自动用 `v{N+1}`（当前仓库已有 v2 → 缺省 v3）；目标任一文件已存在且未加 `--force` 时在建文件之前报错退出。
2. 导出语料快照：从 Milvus 只读导出 `eval/datasets/corpus.v<版本>.json`，包含**全部配置项目**（跨项目 isolation 的 forbidden 来源需要其它项目），即使本次只评估一个项目。
3. 生成评估集：调用 LLM 生成 `eval/datasets/ontology_queries.v<版本>.jsonl` 与 `.meta.json`，记录只含 `--project-id` 指定的项目（可重复传多个）；配额按每个项目元素数选档：`>= 40` 元素用大项目档（合计 101 条），否则用小项目档（合计 30 条）；语料只有当前一个项目时跳过 isolation 类别。
4. 跑评估：以子进程调用 `run_eval.py`，沿用 `eval/config.ini` 的评估服务默认配置（评估实例 9609），报告输出到 `eval/reports/report-<时间>.md` 与 `.json`。

参数说明：

- `--project-id`（必填，可重复）：目标项目 ID，必须在 `rag-servers/config.ini` 的 `[ontology] project_ids` 内。
- `--version`：语料快照 / 评估集 / meta 的版本号；缺省自动取下一版本 `vN+1`。
- `--seed`：抽样随机种子；缺省沿用 `generate_dataset.DEFAULT_SEED`。
- `--service-config` / `--eval-config`：服务配置与评估配置路径；缺省分别为 `rag-servers/config.ini` 与 `eval/config.ini`。
- `--force`：允许覆盖已存在的目标语料快照 / 评估集 / meta 文件。
- `--base-url` / `--trace-dir` / `--no-trace` / `--limit` / `--out-dir`：透传给 `run_eval.py`（不传时由 `run_eval.py` 读 `eval/config.ini` 默认值；如评估 9601 生产服务用 `--base-url http://127.0.0.1:9601 --trace-dir ../rag-servers/logs`）。

运行要求：使用 `rag-servers/.venv` 的 python（`export_corpus` 需要 pymilvus）、`eval/config.ini` 中配置 `[service] api_key` 与 `[llm] api_key`、评估服务 9609 已启动（或用 `--base-url` 指向 9601）。

新项目流程：先调用 `POST /api/ontology/projects` 注册并同步该项目（新项目 ID 会写入 `rag-servers/config.ini` 的 `project_ids`），再执行 `eval_project.py --project-id <新项目ID>`。

## 指标（详见 [METRICS.md](METRICS.md)）

| 维度 | 指标 |
| --- | --- |
| ① 排名相关性 | MRR@10、NDCG@K、MAP@K、Hit@1 / Accuracy@1 |
| ② 上下文检索 | Hit@K、Recall@K、FullRecall@K |
| ③ 平衡性 | Precision@K、噪声率@K、平均返回条数、平均上下文 payload 字节、每相关命中 payload 字节（本体元素不可切分，检索范围旋钮是 top_k / 过滤 / 阈值） |
| ④ 准确率与召回率 | Precision@K、Recall@K、Accuracy@1 |
| 分路召回 | 各路 Hit@1 / Hit@K / Recall@K / MRR@10 / 独占命中率@K（dense / sparse，启用 BM25 时多 bm25） |
| 边界与稳定性 | forbidden 泄漏率、过滤违规数、跨项目违规数、错误率、空结果率 |
| 延迟 | 客户端总延迟 / 服务端总耗时 / 编码 / 混合检索 / 分路采集的均值与 P50、P95、P99 |

判读原则：**没有绝对阈值**——和基线报告比（`--baseline` 打印 delta，变化 > 0.01 标为退化），并分类别横向看；`Precision@5` 在单期望查询下理论上限就是 0.2，它反映的是 `top_k` 设得比期望结果多多少，而不是“准确率差”。

## 运行评估

评估默认指向**评估实例**（端口 9609，日志隔离到 `eval/reports/logs`），9601 生产服务的日志不会被评估查询污染。评估实例只需起一次，保持运行即可。

```powershell
# 终端 A（一次性，保持运行）：起评估实例（9609 + 独立日志目录）
cd D:\documents\elitesland-workspace\aquilair-rag
.\eval\scripts\start_eval_service.ps1          # 可选参数：-Port 9609 -LogDir <绝对路径>

# 终端 B：跑评估
cd D:\documents\elitesland-workspace\aquilair-rag
# 1) 单测（无需服务）
.\rag-servers\.venv\Scripts\python.exe -m pytest -q eval\tests
# 2) 完整评估（131 条，真实 embedding 调用，约 1~2 分钟；默认即指向 9609）
.\rag-servers\.venv\Scripts\python.exe eval\scripts\run_eval.py
# 3) 与基线报告对比（打印 delta 与退化指标）
.\rag-servers\.venv\Scripts\python.exe eval\scripts\run_eval.py --baseline eval\reports\report-<时间>.json
# 4) 冒烟（只跑前 N 条）/ 不读 trace
.\rag-servers\.venv\Scripts\python.exe eval\scripts\run_eval.py --limit 5 --no-trace
```

- `start_eval_service.ps1`：先设置环境变量 `RAG_LOG_DIR`（必须在进程启动前设置），再用 `rag-servers\.venv` 起 `uvicorn api.admin:admin_app --port 9609`；评估实例与生产共用同一个 Milvus 与向量服务，只做检索/条目读取，不调 `/api/ontology/sync` 就不会写库。脚本以 UTF-8 BOM 保存，Windows PowerShell 5.1 与 PowerShell 7 都能正确解析其中的中文。
- 报告输出到 `eval/reports/report-<时间>.json` 与 `.md`（目录已 gitignore），终端同时打印 Markdown 摘要；`details` 里逐条记录了返回的 top 引用码与命中情况。
- runner 按响应体 `trace_ids` 去 `eval/config.ini` 的 `trace_dir`（默认 `reports/logs`，即评估实例的日志目录；`--trace-dir` 可覆盖，相对路径按当前目录解析）下扫描 `*/retrieval_trace.jsonl`，取 `stages.search.paths` 计算分路指标；读不到 trace 时只缺分路指标并提示。
- 有查询请求失败（网络/HTTP 错误）时 runner 以退出码 1 结束并打印警告。
- 要评估 9601 生产服务：`--base-url http://127.0.0.1:9601 --trace-dir ../rag-servers/logs`（注意评估产生的 trace 会写进生产当日日志）。

### 部署到服务器后怎么跑评估（如公司物理机）

评估是独立 CLI，不是服务接口：服务 `/docs`（生产 9601 与评估实例 9609 都是同一套应用）只列出服务自身的 HTTP 接口，评估不进入服务运行时、不暴露 HTTP 接口。部署到服务器后：

- **在服务器上直接跑（推荐）**：把 `eval/` 目录（`datasets/` + `scripts/`）与 `eval/config.ini`（至少填 `[service] api_key`；只有换题/重生成评估集才需要 `[llm] api_key`）放到服务器，用 Python 3.10+ 执行（只用标准库，不依赖 rag-servers 的虚拟环境；`export_corpus.py` 例外，需要 pymilvus）：
  `python eval/scripts/run_eval.py --base-url http://127.0.0.1:9601 --trace-dir <服务日志根目录>`
  `--trace-dir` 指向服务写 trace 的日志根目录（能读到 `YYYY-MM-DD/retrieval_trace.jsonl` 才有分路指标；读不到时只缺分路指标，也可加 `--no-trace`）。注意这会把评估请求的 trace 写进生产当日日志。
  按项目一键重评估（`eval_project.py`）同样适用于物理机：需具备 rag-servers 虚拟环境（pymilvus）、可读的 `rag-servers/config.ini` 与可连的 Milvus 及评估服务。
- **隔离评估流量**：在服务器上另起一个同代码的评估实例（独立端口如 9609 + 独立 `RAG_LOG_DIR`，参考 `start_eval_service.ps1`），把 `eval/config.ini` 的 `base_url` 指向它（默认即 `http://127.0.0.1:9609`）、`trace_dir` 指向其日志目录；之后无参数 `run_eval.py` 即可，不污染 9601 生产日志。
- **从远端机器评估**：`--base-url http://<服务器IP>:9601 --no-trace`（需要服务端口可达 + 服务 API Key；没有 trace 就没有分路指标与延迟阶段拆分）。
- 容器部署（`Dockerfile` / `docker-compose.yml`）只包含服务本身、不含 `eval/`；可在宿主机跑评估脚本，或用镜像里的 Python 临时执行。

## 两路基线结果（2026-12-21，迁移前，评估集 v2，131 条，top_k=5，模板版 search_text）

| 指标 | 数值 |
| --- | --- |
| Hit@1 / Accuracy@1 | 0.8319 |
| Hit@K (@5) | 0.9328 |
| Precision@K (@5) | 0.2286 |
| Recall@K (@5) | 0.9083 |
| FullRecall@K (@5) | 0.8908 |
| MRR@10 | 0.8782 |
| NDCG@K (@5) | 0.8778 |
| MAP@K (@5) | 0.8582 |
| 噪声率@K | 0.7714 |
| 平均上下文 payload 字节 | 9885.3 |
| 每相关命中 payload 字节 | 8649.7 |

分类别（Hit@1 / Hit@5）：`name` 0.958 / 1.000、`semantic` 0.935 / 1.000、`detail` 0.955 / 1.000、`multi` 0.857 / 1.000（Recall@5 0.585、**FullRecall@5 0.286**）、`filtered` 1.000 / 1.000、`disabled` 0.667 / 1.000、**`refcode` 0.385 / 0.615、`code` 0.538 / 0.769**。

分路：dense Hit@1 0.857 / Hit@5 0.933 / Recall@5 0.912 / 独占命中率 0.059；sparse Hit@1 0.781 / Hit@5 0.899 / Recall@5 0.867 / 独占命中率 0.025。

边界：错误 0、空结果 0、forbidden 泄漏 0/12、过滤违规 0、跨项目违规 0。延迟（客户端）：P50 313.7ms / P95 443.5ms / P99 541.6ms；其中编码 P50 271.0ms、混合检索 P50 12.6ms、分路明细采集 P50 13.3ms。

**基线解读**：自然语言/名称/细节类命中率高（Hit@5 基本 1.0）；完整引用码与编码子串明显偏弱（Hit@1 0.385 / 0.538），这是后续加入 BM25 三路召回最直接的收益切入点。`multi` 每条期望 4 个元素：Hit@5=1.0 说明至少命中一条，但 FullRecall@5 只有 0.286，说明四条全到齐的情况少——上下文完整性不足，调大 `top_k` / `recall_ratio` 或做多查询扩展时应重点看这个指标。

## BM25 第三路：方案实测与选型（2026-12-22）

在临时集合上用评估集 v2（131 条）对比三种方案，只读生产数据、不改生产集合；base 与上面的两路基线逐项一致，说明实验口径可靠。

| 方案 | Hit@1 | Hit@5 | Recall@5 | MRR@10 | refcode Hit@1/5 | code Hit@1/5 | semantic Hit@1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base 两路（迁移前） | 0.832 | 0.933 | 0.908 | 0.878 | 0.385 / 0.615 | 0.538 / 0.769 | 0.935 |
| **A：BM25 on 完整 `search_text`**（chinese 分词，查询用原文） | **0.924** | **0.992** | **0.967** | **0.955** | 0.692 / **1.000** | **0.923** / 0.923 | **1.000** |
| B：BM25 on 自身编码 4-gram（standard 分词，查询侧 4-gram 展开） | 0.866 | 0.966 | 0.942 | 0.909 | 0.615 / 0.769 | 0.692 / 0.923 | 0.903 |
| C：A + 自身编码 4-gram 拼进同一字段 | 0.891 | 0.975 | 0.950 | 0.927 | 0.615 / 0.846 | 0.769 / 0.923 | 0.968 |

**选型结论：A**。三种方案下约束（forbidden / 过滤 / 跨项目）都是 0 违规，混合检索延迟基本不变（均值 18~33ms）；A 方案里 BM25 单路 Hit@5=1.000、Recall@5=0.974，词法路本身很强。

服务侧实现（分支 `feat/bm25-third-path`）：
- 集合：`search_text` 开启 chinese 分词器，新增 `bm25_sparse`（BM25 函数输出）及其 `SPARSE_INVERTED_INDEX / BM25` 索引（共 14 字段）；入库链路不变（`search_text` 未变，双向量照旧）。
- 检索：`[retrieval] bm25_enabled=true` 时追加第三个 `AnnSearchRequest`（数据为原始 query、`metric_type=BM25`）；RRF 天然支持三路，`weighted` 用 `bm25_weight`；trace 的 `paths` 多一路 `bm25`，阶段带 `bm25: true`。
- 闸门：代码缺省 `bm25_enabled=false` → 按 13 字段旧规格工作，与旧集合兼容；开启需迁移集合（`rag-servers/scripts/migrate_bm25_collections.py` 复制行、不重新编码），再改 `[ontology] collection_prefix` 与 `bm25_enabled` 并重启。**2026-12-22 生产已迁移并启用**：`collection_prefix = elements_bm25`、`bm25_enabled = true`，旧 `elements_*` 已删除，9601 与 9609 已重启。
- 用真实服务代码在临时集合上复验：三路 Hit@1 0.9244 / Hit@5 0.9916，与离线实验一致。

生产迁移后已重跑评估（2026-12-22，评估实例 9609，报告 `eval/reports/report-20261222-113850.json`，与上表 A 方案一致）：Hit@1 0.9244 / Hit@5 0.9916 / Recall@5 0.9672 / FullRecall@5 0.9496 / MRR@10 0.9552 / NDCG@5 0.9524 / MAP@5 0.9385；分类别 `refcode` 0.692 / 1.000、`code` 0.923 / 0.923、`semantic` 1.000 / 1.000；分路 bm25 Hit@1 0.866 / Hit@5 1.000 / Recall@5 0.974 / 独占命中率 0.042，dense 0.857 / 0.933，sparse 0.781 / 0.899；边界约束 0 违规、错误 0；与两路基线对比无退化指标。`run_eval.py --baseline` 与同一评估集 v2 的历史报告仍可直接对比。

## 可观测性：怎么看、怎么用

一次检索的观测信息分布在三个地方，分工不同：

| 位置 | 能看到什么 | 怎么用 |
| --- | --- | --- |
| **终端（服务进程 stdout）** | 业务与审计日志，默认 INFO+，事件名用 `====…==` 定界；每条检索有两行：`====本体检索完成==: query=…，召回 15 → 返回 5 条` 和 `====检索完成==: trace_id=…，kind=ontology，耗时 … ms` | 实时盯运行状态；拿到 `trace_id` 去查完整 trace |
| **日志文件** `rag-servers/logs/YYYY-MM-DD/` | `app.log`（业务/系统全量 DEBUG+）、`access.log`（每请求一行，含 request_id/route/status/耗时）、`audit.log`（`/api` 写操作）、`retrieval_trace.jsonl`（每次检索一行结构化 trace，**含分路召回明细**） | 事后排查、离线分析、评估报告的输入 |
| **HTTP 响应** `/v1/retrieval/search` | 响应体 `request_id`、`trace_ids`、`results[].score / score_source / citation / metadata`（`ref_code`、`element_type`、`enabled`、`model_id`），响应头 `X-Request-ID` | 调用方关联日志与结果；**响应体里没有分路召回明细**（避免把内部过程和体积塞进对外契约），要看分路必须用 `trace_ids` 去 trace 文件查 |

### 看某一次检索的完整过程（含各路召回）

```powershell
cd D:\documents\elitesland-workspace\aquilair-rag
# 默认读生产日志 rag-servers\logs；从响应体或终端日志里拿到 trace_id 后：
.\rag-servers\.venv\Scripts\python.exe eval\scripts\show_trace.py --trace-id <trace_id>
# 没有 trace_id 时看最近 3 条（或 --last 10 / --date 2026-12-21）：
.\rag-servers\.venv\Scripts\python.exe eval\scripts\show_trace.py --last 3
# 看评估实例（9609）的 trace：把日志目录指到 eval\reports\logs
.\rag-servers\.venv\Scripts\python.exe eval\scripts\show_trace.py --trace-dir eval\reports\logs --last 3
# 原始 JSON：
.\rag-servers\.venv\Scripts\python.exe eval\scripts\show_trace.py --trace-id <trace_id> --json
```

`show_trace.py` 是只读工具，输出形如：

```
trace_id=… request_id=… kind=ontology started_at=… total_ms=…
query  : 物料在仓库存的库存金额怎么计算
filters: {"project_id": "…", "top_k": 5}
[encode] elapsed_ms=… dense_dim=1024 sparse_nonzero=…
[search] collection=elements_… limit=15 returned=15 elapsed_ms=… paths_elapsed_ms=… paths_error=None
  融合命中（raw_score 为融合分；右侧标注该元素在各分路的名次，- 表示该路未召回）：
    1. 01a19ac6-…:rule:RULE_64AD…  raw_score=0.0327  dense#1 sparse#2
    2. …
  dense 分路明细（score 为该路原始相似度）：
    1. …  score=0.6937
  sparse 分路明细（score 为该路原始相似度）：
    1. …  score=0.5123
[final] top_k=5 threshold=None returned=5 dropped_threshold=0 dropped_top_k=10
```

不想用脚本也可以直接 `Select-String <trace_id> rag-servers\logs\<日期>\retrieval_trace.jsonl`。

### trace 里每段是什么意思

| 字段 | 含义 |
| --- | --- |
| `query` / `filters` | 查询文本（截断 200 字符）与入口参数（项目、top_k、阈值、元素类型过滤等） |
| `stages.encode` | 查询编码耗时、稠密维度、稀疏非零项数；失败时带 `error` |
| `stages.search` | 集合名、召回上限 `limit`（= top_k × recall_ratio）、融合命中的 `{id, raw_score}`；`bm25` 标记是否走了第三路；`paths` 为分路召回明细（dense / sparse，启用 BM25 时多一路 bm25，各自按名次排的 `{id, score}`），`paths_elapsed_ms` 为采集耗时，`paths_error` 为采集失败摘要 |
| `stages.final` | 归一化后保留、阈值淘汰、top_k 淘汰的元素主键与分数 |
| `error` / `total_ms` | 整次检索失败摘要 / 全链路耗时 |

分路明细由 `collect_path_hits` 额外执行两路单路 `search` 采集（`[retrieval] trace_path_details=true`，默认开启，实测附加约 14ms P50）；采集失败只记 `paths_error` + 警告日志，不影响混合检索返回。

### 日志目录与保留

- `logs/YYYY-MM-DD/` 按**本地日期 + 类别**分文件：`app.log`、`access.log`、`audit.log`、`retrieval_trace.jsonl`；跨天自动切换，过期日期目录按 `[logger] retention_days`（默认 14，`0`=永久）自动清理。
- 终端只显示业务与审计日志（`[logger] console_level`，默认 INFO）；access 只落文件，避免刷屏。
- 旧版单文件 `logs/app.log`、`logs/retrieval_trace.jsonl` 不再写入，历史文件可手工归档/删除。
- HTTP 级指标（请求数、状态码、耗时直方图、后台作业）在 `GET /metrics`（管理鉴权）；检索质量与分路分析看 trace + 评估报告。

> 服务进程需要**重启**才会加载新的日志布局与分路 trace 代码；未重启时评估 runner 读不到 `paths`，报告里分路指标会显示不可用。

## 是否需要 LLM Judge

**当前不需要，主指标全部是确定性计算**：

- 本服务只做检索、不生成答案，评估对象是「返回的元素列表」，可以直接用 refCode 标注算 Hit/Recall/Precision/MRR/NDCG/MAP，结果可复现、零成本、可做门禁。
- RAGAS / DeepEval 那些依赖答案的指标（Faithfulness、Answer Relevancy、Answer Correctness）属于下游智能体的答案评估，应放在调用方侧，不进本服务运行时。

**如果以后要引入 LLM Judge，只建议两个离线、限定的用途**（不是发布门禁）：

1. **评估集质检**：让裁判判断生成的 query 是否“像真实业务问题、是否有歧义、能否从给定元素回答”，用于筛选/修订评估集，一次性离线跑，结果写回数据集版本。
2. **无标准答案的开放查询**：当出现 refCode 无法穷举期望的查询（例如下游自由提问）时，对 top-K 候选做“相关性分级（0/1/2）”再算 NDCG，作为参考指标。

真要接的话遵守三条：离线脚本里跑（不进服务）、按 `(query, element)` 缓存结果、永远和确定性指标并列展示而不是单独作为门禁。

## 与服务代码的衔接

- 后续加入 BM25 第三路时，在 `retrieval/hybrid_search.py` 的 `collect_path_hits` 的 `path_specs` 里加一路即可，trace 与评估报告会自动多出 `bm25` 分路列。
- 检索侧任何改动（search_text、融合参数、阈值、过滤、召回量）都建议先跑 `run_eval.py --baseline <上次报告>`，重点看 `Hit@K` 不退化、`refcode`/`code` 是否提升、Precision/噪声率与上下文体积的权衡。
