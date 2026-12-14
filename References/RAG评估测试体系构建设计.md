# RAG 评估测试体系构建设计

> 编写日期：2026-08-31
> 输入来源：EduRAG 课件第五章三份文档（5.1 评估工具 / 5.2 评估实现 / 5.3 数据集构造）+ 业界最新评估方法调研 + 本项目现状（`rag-servers/rag_evaluate` 已落地的 RAGAS 四指标闭环）
> 定位：在已上线的 `rag_evaluate` 基础上，给出从「单次指标计算」走向「体系化评估测试」的完整设计——数据集怎么造、指标怎么分层、裁判怎么可信、回归怎么门禁。本文档与《RAG设计文档.md》§9（评估体系）互补：§9 定指标与格式，本文档定体系建设路径。

---

## 1. 背景与现状

### 1.1 已具备的能力（2026-08-31）

| 能力 | 现状 |
| --- | --- |
| 指标执行 | `rag_evaluate/`：ragas 0.2.15 四指标（faithfulness / answer_relevancy / context_precision / context_recall），LLM 裁判为方舟 GLM-5.2（`[eval] llm_model`，独立于查询改写模型） |
| 模型适配 | `langchain_bridge.py`：项目 requests 栈的 LLM/Embedding 客户端适配为 Langchain 接口，无 openai SDK 调用路径 |
| 触发与报告 | `POST /api/eval` 后台作业 + `GET /api/eval/{id}` 轮询；报告 JSON 落盘 `[eval] report_dir`（aggregate + per_record + meta） |
| 检索联动 | `autofill_contexts` 可经生产检索链路（`rag_system.retrieve`）自动补全 contexts，支持切分/索引参数变更后的检索回归 |
| 溯源字段 | records 已带 `chunk_id`（触发入选的子块主键）/ `parent_id` / `doc_id`，可支撑命中级检索指标（见 §5.1） |

### 1.2 主要缺口

1. **评估数据集没有生产流水线**——评估集靠手工整理，规模小、无版本管理、无质量过滤（课件 5.3 的三代理方法未落地）；
2. **检索侧缺命中级指标**——RAGAS 的 context_precision/recall 是「裁判打分」，没有 Recall@K / MRR / NDCG 这类基于 golden 标注的确定性指标，无法低成本高频回归；
3. **裁判可信度无保障机制**——单一裁判单次打分，无 rubric 化评分细则、无自一致性、无人工校准闭环；
4. **回归流程未成门禁**——「切分/索引/模型参数变更后必跑」（§9.4）尚无 A/B 对比报告与阈值门禁支撑；
5. **报告只有单次快照**——多次评估之间没有结构化对比能力。

---

## 2. EduRAG 课件方法论吸收

三份课件给出了体系的方法论骨架，全部采纳并本地化：

### 2.1 评估双维度与四指标（课件 5.1）

- **检索评估**与**生成评估**分离，端到端四指标：
  - **Context Relevance**（上下文相关性）：从上下文中抽取与问题相关句子占比，惩罚冗余检索；
  - **Context Recall**（上下文召回率）：ground_truth 中的 claims 能归因于检索上下文的比例；
  - **Faithfulness**（忠实度）：答案拆解为 statements 后能被上下文支持的比例，防幻觉核心指标；
  - **Answer Relevancy**（答案相关性）：LLM 从答案逆向生成 n 个问题，与原问题的 embedding 余弦相似度均值。
- 实现要点：全部是「LLM 拆解 → 逐条判定 → 比例计算」的管线，裁判模型质量直接决定指标可信度。

### 2.2 结构化评估观（课件 5.3）

端到端四象限（本体系作为指标归组口径）：

| 象限 | 含义 | 对应本体系指标（§5） |
| --- | --- | --- |
| Groundedness（可靠性） | 答案是否被检索内容支撑、防幻觉 | faithfulness |
| Completeness（完整性） | 回答是否覆盖问题所有方面 | context_recall + answer_correctness |
| Utilization（利用率） | 检索信息是否被有效利用 | context_utilization（新增，见 §5.3） |
| Relevance（相关性） | 检索段落与问题的相关程度 | answer_relevancy + context_precision |

关键论断：**优化 RAG 不能「试错」，必须量化指标 + 高质量评估集 + 结构化实验**——这是整个体系的立论基础。

### 2.3 三代理数据集构造（课件 5.3，本体系数据层的原型）

```
[已入库 chunk] → ① 测试样本代理（chunk 逆向生成 QA）
              → ② 样本质检代理（groundedness / relevance / standalone 三维 1~5 分过滤，先说理由再给分）
              → ③ 评估代理（rubric 化提示词量化打分）
```

- **规模建议**：特定知识库生成 ≥200 条，质检过滤后有效样本约为半数（~100 条可用）；
- **质检三维**：groundedness（问题能否由上下文无歧义回答）、relevance（对目标用户是否有用）、standalone（问题是否独立于上下文可理解）；
- **评分技巧**：要求裁判先输出评分理由再给分（reason-then-score），既可验证又提升准确性；
- **评估提示词**：1~5 分制 rubric + 参考答案 + `[RESULT]` 定界输出，可替换裁判模型（课件提到 Prometheus/JudgeLM 类专用裁判模型路线）。

---

## 3. 业界最新评估方法调研（2025–2026）

> 检索调研做了两轮（框架格局 + RAGAS 新版本方向），以下综述结合调研结果与既有行业知识整理；具体 API/版本号以各官方文档为准。

### 3.1 框架格局

| 框架 | 定位 | 对本项目的启示 |
| --- | --- | --- |
| **RAGAS** | RAG 专用指标库，已扩展 testset 生成与 agentic 评估 | 已采用（0.2.15）；0.3 线提供 SingleTurn/MultiTurn 样本模型与 testset 合成（[官方 metrics](https://docs.ragas.io/en/v0.3.6/references/metrics/)、[testset schema](https://docs.ragas.io/en/stable/references/testset_schema/index.md)、[testset generation 概念](https://github.com/vibrantlabsai/ragas/blob/746d723b4ca16faf697b048bba70b6fcad2f449a/docs/concepts/testset_generation.md)） |
| **DeepEval** | 单元测试风格的 LLM 评估（pytest 集成、指标插件多） | 思路可借鉴：评估用例 pytest 化、指标可插拔 |
| **TruLens** | 反馈函数 + 追踪（groundedness / context relevance / answer relevance 三件套） | 与观测结合的形态参考 |
| **Arize Phoenix / Langfuse / W&B Weave** | 观测平台 + 在线评估（trace 驱动、线上采样评估） | 远期选项；近期以自建 trace（见 §3.5）替代平台依赖 |
| **OpenAI Evals** | 官方基准框架，偏通用 LLM 能力 | 不直接适用 |

综合对比参考：[AIMultiple 评估工具对比](https://aimultiple.com/rag-evaluation-tools)、[RAGAS/TruLens/DeepEval/OpenAI Evals 选型分析](https://edana.ch/en/2026/05/07/ragas-trulens-deepeval-or-openai-evals-which-framework-to-choose-for-evaluating-your-ai-applications/)、[RAGAS vs TruLens vs DeepEval](https://blckalpaca.at/en/knowledge-base/ai-agents/what-is-a-rag-system/rag-evaluation-ragas-trulens)。

**结论**：本项目继续以 RAGAS 为指标执行内核（已验证、已适配），不引入第二套框架；吸收 DeepEval 的「评估即测试」组织方式与 TruLens 的「追踪-评估联动」思想。

### 3.2 指标演进方向（RAGAS 0.3 线为代表）

- **样本模型结构化**：`SingleTurnSample` / `MultiTurnSample` 显式建模（user_input / retrieved_contexts / response / reference / reference_contexts），多轮对话评估成为一等公民——本项目单轮检索为主，**多轮指标暂缓**，但报告格式应预留；
- **指标扩容**：`Faithfulness`、`AnswerCorrectness`（F1 + 语义加权）、`ContextEntityRecall`、`NoiseSensitivity`（噪声敏感度：向检索结果注入干扰文档后答案是否被带偏——**检索鲁棒性**方向值得纳入阶段三）、`FactualCorrectness` 等；
- **testset 合成框架化**：generator → (transforms) → export 的场景化合成管线（不同问题类型：simple / multi-hop / conditional），与课件三代理方法同源但工程化更完整；
- **agentic 指标**：Tool Call Accuracy / Agent Goal Accuracy——本项目 Dify Agent 侧的评估属远期（服务只检索，Agent 行为归 Dify）。

### 3.3 专用诊断与校准框架

- **RAGChecker**（亚马逊系，2024）：细粒度 claim 级诊断矩阵——把「检索/生成」细分为 8 项能力（claim-level recall/precision、noise robustness、faithfulness 等）交叉诊断，输出「改进处方」。启示：**claim 级拆解**是精确定位问题阶段的手段，可作阶段三的深度诊断选型；
- **ARES**（2024）：微调轻量裁判模型 + PPI（prediction-powered inference）置信区间，解决「LLM 裁判贵且不稳」。启示：裁判打分应报告**置信区间/波动范围**而非单点值（至少做多次取均值）。

### 3.4 公开基准（域外校准用）

RAGBench（含 TRACe 可解释标注）、CRAG（Comprehensive RAG，含错误纠正场景）、MultiHopRAG（多跳检索）——用于横向校准自建评估集的严格度，不直接替代领域评估集。**本体系以领域自建评估集为准，公开基准仅作裁判模型的域外 sanity check（阶段三选做）**。

### 3.5 观测-评估融合趋势

业界正把「评估」从离线脚本迁移到 trace 驱动的在线评估（Langfuse/Phoenix 模式：线上采样 → trace 存储 → 定期评估）。本项目《检索链路可溯源性评估.md》已规划**档 B：结构化 retrieval trace 对象 + `retrieval_trace.jsonl`**——该档落地后，评估体系可直接消费 trace 做归因（如：低 faithfulness 样本反查当时的检索明细），无需重跑检索。**本体系把档 B 列为前置依赖（阶段二）**。

### 3.6 LLM-as-Judge 可信度问题（业界共识）

- 已知偏差：**位置偏差**（候选顺序影响判定）、**冗长偏差**（偏爱长答案）、**自我偏好**（裁判偏爱同源模型输出）；
- 通用缓解：rubric 化评分细则（课件 EVALUATION_PROMPT 思路）、reason-first、多次采样自一致性取均值、候选顺序随机化、裁判模型与被评模型分离；
- 校准路径：小规模人工标注校准集 → 计算「人机一致率」→ 达标才信任裁判；专用裁判模型微调（Prometheus / ARES 路线）属远期选项。

---

## 4. 体系总体设计

### 4.1 设计原则

1. **复用既有闭环**：指标执行、裁判适配、作业管理、报告落盘已就绪，只扩展不重写；
2. **遵守服务边界**：本服务只检索——评估集的 answer 由「离线数据集构造工具」生成或外部供给（Dify 对话日志），**不在检索服务链路内生成答案**；数据集构造属离线工具，与 §6 约定不冲突（构造工具产出的 QA 供评估用，不进入任何服务路径）；
3. **确定性优先**：能用确定性指标（Recall@K）做高频回归的，不用裁判指标；裁判指标用于低频深评；
4. **成本意识**：裁判调用 = 记录数 × 指标数 × 每指标 2~4 次 LLM 调用，所有批量环节必须有采样与缓存策略；
5. **降级约定沿用**：任一指标/记录失败不中断整轮（已在 ragas_evaluator 落地）。

### 4.2 分层架构

```
┌─────────────────────────────────────────────────────────────┐
│  ⑥ 回归门禁层    对比报告 / 阈值判定 / CI 触发                  │
├─────────────────────────────────────────────────────────────┤
│  ⑤ 报告层        单次报告(JSON) → 趋势对比 → 看板(远期)         │
├─────────────────────────────────────────────────────────────┤
│  ④ 执行层        rag_evaluate（已有）+ 检索指标执行器（新增）    │
├─────────────────────────────────────────────────────────────┤
│  ③ 指标层        检索:Recall@K/MRR/NDCG + context_*            │
│                  生成:faithfulness/answer_*                    │
│                  系统:延迟/成本                                 │
├─────────────────────────────────────────────────────────────┤
│  ② 数据层        评估集仓库（版本化 JSONL）                     │
│                  三代理构造流水线（新增 dataset_builder）        │
├─────────────────────────────────────────────────────────────┤
│  ① 被测系统      rag_system 检索链路 / Dify 生成（外部）        │
│                  + retrieval trace（溯源档 B，前置依赖）        │
└─────────────────────────────────────────────────────────────┘
```

### 4.3 模块映射（复用 / 新增）

| 层 | 模块 | 状态 |
| --- | --- | --- |
| 指标执行 | `rag_evaluate/ragas_evaluator.py`（四指标 + 报告组装） | 已有，扩展 |
| 裁判适配 | `rag_evaluate/langchain_bridge.py` | 已有 |
| 作业管理 | `rag_evaluate/eval_jobs.py` | 已有，扩展（支持 dataset_id 与对比任务） |
| 契约校验 | `rag_evaluate/eval_records.py` | 已有，扩展（评估集仓库 schema） |
| **数据集构造** | `rag_evaluate/dataset_builder.py`（chunk 抽样 → QA 生成 → 三维质检 → 导出） | **新增**（离线脚本，非服务路径） |
| **检索指标** | `rag_evaluate/retrieval_metrics.py`（Recall@K/MRR/NDCG，确定性计算） | **新增** |
| **对比报告** | `rag_evaluate/report_compare.py`（两次报告 diff + 门禁判定） | **新增**（阶段三） |

---

## 5. 指标体系

### 5.1 检索层

| 指标 | 类型 | 需要什么 | 用途 |
| --- | --- | --- | --- |
| **Recall@K** | 确定性 | golden `chunk_id`/`parent_id` 标注 | 高频回归主指标：改切分/索引参数后命中是否回退 |
| **MRR / NDCG@K** | 确定性 | 同上 + 排序 | 衡量「正确 chunk 排多前」，重排调参参考 |
| **context_precision**（ragas） | 裁判 | question + contexts | 上下文噪声程度（惩罚冗余） |
| **context_recall**（ragas） | 裁判 | + ground_truth | ground_truth 信息是否被检索覆盖 |

**golden 标注方案**：评估集记录增加可选字段 `golden_chunk_ids`（或 `golden_parent_ids`）。标注来源两个：① 数据集构造流水线生成 QA 时**天然知道来源父块**（从哪个 chunk 生成的问题），自动带上——零额外标注成本；② 人工修正补充。执行时用 `rag_system.retrieve(...)` 返回的 `metadata.chunk_id` 与 golden 集合求交，算命中与排名——**records 已带 chunk_id 溯源字段，无需新增埋点**。

### 5.2 生成层（answer 由外部供给：Dify 对话日志或离线构造）

| 指标 | 类型 | 说明 |
| --- | --- | --- |
| **faithfulness** | 裁判 | 防幻觉主指标（基线 ≥0.85，§9.3） |
| **answer_relevancy** | 裁判 + embedding | 切题程度（基线 ≥0.85） |
| **answer_correctness**（阶段二扩容） | 裁判 | 与 ground_truth 的 F1 + 语义加权，比 relevancy 更硬的「答对没有」 |
| **noise_sensitivity**（阶段三选做） | 裁判 | 向 contexts 注入干扰段落，观察答案是否被带偏——检索鲁棒性 |

### 5.3 端到端四象限落位

| 象限 | 指标组合 | 覆盖情况 |
| --- | --- | --- |
| Groundedness | faithfulness | 已覆盖 |
| Completeness | context_recall + answer_correctness | correctness 阶段二 |
| Utilization | **context_utilization（新增建议）**：答案中的 statements 有多少来自被检出的 contexts（≈ faithfulness 的反向视角 + 检索利用率），或简化为「faithfulness 与 context_recall 的组合观察」 | 阶段三 |
| Relevance | answer_relevancy + context_precision | 已覆盖 |

### 5.4 系统层

| 指标 | 采集方式 |
| --- | --- |
| 检索延迟 P50/P95 | `rag_system.retrieve` 计时（评估执行器记录，非生产路径） |
| 评估成本 | 每次 eval 作业记录 LLM 调用次数/耗时（RunConfig 已有重试计数可延展） |
| OCR/入库质量间接指标 | 评估集覆盖文档的 ingested 率与 chunk 数量变化（回归时人工关注） |

### 5.5 阈值基线（沿用《RAG设计文档》§9.3）

Context Relevance ≥0.8 / Context Recall ≥0.8 / Faithfulness ≥0.85 / Answer Relevance ≥0.85；Recall@K 基线在阶段二首次标注评估后测定并写入本节。

---

## 6. 评估数据集建设（三代理流水线本地化）

### 6.1 流水线设计（`rag_evaluate/dataset_builder.py`，离线脚本）

```
[抽样父块]                    从 PG chunk_map 按 doc 分层抽样父块（parent 文本）
   ↓ ① Test Sample Agent
[QA 生成]                     方舟 GLM-5.2，课件 5.3 QA_generation_prompt 本地化：
                              事实型问题 + 答案，禁止「根据段落」措辞；
                              记录来源 parent_id/chunk_id → golden 标注自动获得
   ↓ ② Critique Agent（三维评分，reason-first，任一维 <4 分剔除）
[质量过滤]                    groundedness（能否由上下文无歧义回答）
                              relevance（对供应链领域用户是否有用——按知识库定制）
                              standalone（独立于上下文可理解）
   ↓ ③ 导出
[评估集 JSONL]                §9.2 格式 + 版本号 + golden_chunk_ids + 元数据
                              （question / answer(=生成的参考答案) / contexts(留空待运行时
                              autofill 或标注) / ground_truth / golden_chunk_ids / source）
```

- **目标留存率**：按课件经验约 50%（生成 ≥200 → 留存 ~100）；三维 prompt 全部 reason-first；
- **contexts 字段策略**：构造时**不写入** contexts（留给 `autofill_contexts` 运行时按当前检索链路实时填充——这样 context 指标始终反映「当前管线」而非「构造时刻管线」；golden_chunk_ids 不受影响）；
- **ground_truth 即生成答案**：质量过滤已保证「答案可由 chunk 无歧义得出」，人工只需抽检 10~20% 校正措辞；
- **分层配额**（建议比例）：事实型 50% / 汇总型 25% / 多跳 15% / **无法回答型 10%**（问题在知识库中无答案——预期「检索不到 + 答案拒答」，检验系统不瞎编，是 CRAG 带来的重要类别）。

### 6.2 评估集仓库

- 位置：`rag-servers/eval_datasets/`（git 管理，与代码同评审）；
- 命名：`ds-<知识库>-<版本>.jsonl`，如 `ds-supplychain-v1.jsonl`；每行一条记录 + 头部元数据行（`{"_meta": {"version": "v1", "created_at": ..., "generator": "glm5.2", "counts": {...}}}`）；
- 版本纪律：评估集只增不改（修正 = 新版本），保证历史报告可复现对比。

### 6.3 规模路线

| 阶段 | 规模 | 用途 |
| --- | --- | --- |
| v0 冒烟 | 手工 5~10 条 | 验证 GLM-5.2 裁判链路真实可用（当务之急） |
| v1 基线 | ~100 条（生成 200 过滤后） | 首次全量基线 + Recall@K 基线测定 |
| v2 扩充 | 200~300 条 + 分层补齐 | 调参实验统计效力提升 |

---

## 7. 执行与回归流程

### 7.1 触发场景（§9.4「回归必跑」的具体化）

| 变更 | 必跑指标 | 说明 |
| --- | --- | --- |
| 切分参数 / 切分策略 | Recall@K + context_* + 全库 reindex | 重建后跑 v1 评估集（autofill 重取 contexts） |
| 索引类型 / 度量 / 融合策略 | Recall@K + MRR + context_* | 无需 reindex 的调参可即时对比 |
| 检索/重排/Embedding 模型升级 | 全套 | 基线重测 |
| Dify 提示词 / Agent 变更（外部） | faithfulness + answer_*（答案来自 Dify 日志） | 本服务配合提供检索四元组 |

### 7.2 A/B 对比协议（`report_compare.py`，阶段三）

1. 同一评估集版本、同一裁判模型、同一指标集，分别跑变更前后配置；
2. 逐指标差值 + 逐记录 diff（定位回退样本：哪些问题变差、其 golden chunk 是否易位）；
3. 门禁判定：核心指标（Recall@K、faithfulness）差值超过阈值（建议 ±0.03，首期按基线波动校准）→ 阻断发布并输出回退样本清单；
4. 报告落盘 `logs/eval/compare-<id>.json`。

### 7.3 现有接口增强路线

- `POST /api/eval` 请求体增加可选 `dataset_id`（引用评估集仓库，替代内联 records）；
- 报告 meta 增加 `dataset_version` 与 `golden_hit` 统计；
- 对比任务 `POST /api/eval/compare`（baseline report_id vs candidate report_id）——阶段三。

---

## 8. 裁判可信度保障

| 机制 | 做法 | 阶段 |
| --- | --- | --- |
| **Rubric 化提示词** | 裁判评分附评分细则（1~5 分档位描述）+ reason-first（先理由后结论） | 阶段二（数据集质检即用） |
| **裁判与被评分离** | 裁判 = GLM-5.2 专用接入点；被评答案来自 Dify/被测生成链路，不混用 | 已满足 |
| **自一致性** | 关键指标（faithfulness）每记录采样 k=3 次取均值，报告中带波动范围（ARES 启示：报告区间而非单点） | 阶段三（成本 ×3，仅深评时开） |
| **人工校准集** | 从 v1 评估集抽 30 条人工打分 → 计算人机一致率（±1 分内视为一致）；一致率 <80% 时调整 rubric 或换裁判 | 阶段二建立、每版本复检 |
| **防偏差** | 逆问生成（answer→question）天然无位置偏差；未来凡涉多候选比较的场景随机化顺序 | 持续 |
| **成本控制** | 裁判调用走 `[eval] max_workers` 限流；报告缓存按 (dataset_version, pipeline_version, metric) 键复用；趋势评估按 10~20% 采样 | 已有部分 |

---

## 9. 实施路线图

| 阶段 | 内容 | 验收标准 |
| --- | --- | --- |
| **阶段一（立即）** | v0 冒烟评估集（5~10 条手工）对 GLM-5.2 裁判做真实链路验证；产出首份基线报告 | 裁判 JSON 解析稳定，四指标非 NaN；基线报告落盘 |
| **阶段二（约 1 周）** | ① `dataset_builder.py` 三代理流水线 → v1 评估集（~100 条，含 golden_chunk_ids）；② `retrieval_metrics.py`（Recall@K/MRR/NDCG）+ `/api/eval` 支持 `dataset_id`；③ 人工校准集 30 条建立；④ 依赖溯源档 B 落地（trace 归因） | v1 基线报告 + Recall@K 基线值写入 §5.5；人机一致率 ≥80% |
| **阶段三（约 1~2 周）** | ① `report_compare.py` A/B 对比 + 回归门禁；② answer_correctness / noise_sensitivity 扩容；③ faithfulness 自一致性（k=3）；④ 评估集 v2 分层扩充 | 「变更 → 评估 → 门禁」闭环可一键执行，报告可对比 |

**依赖与协作**：阶段二④依赖《检索链路可溯源性评估.md》档 B（结构化 retrieval trace）——建议同批实施；Dify 侧答案收集（外部 answer 供给）需与 Agent 提示词迭代节奏约定日志导出方式。

---

## 10. 风险与边界

| 风险 | 应对 |
| --- | --- |
| 裁判成本随规模线性增长 | 分层评估策略：Recall@K 高频全量（零裁判成本），裁判指标低频深评 + 采样 |
| 裁判输出不稳定 / 被新模型行为变化影响 | rubric + 自一致性 + 每版本人工校准；RunConfig 重试已有 |
| 评估集与知识库演进脱节 | 评估集版本与知识库重建事件绑定；reindex 后自动提示重跑 |
| OCR 质量污染评估集（毒化文本生成的 QA） | 构造流水线只从 ingested 文档抽样；质检 groundedness 维度天然过滤乱码来源 |
| 「本服务只检索」边界 | 答案永远来自评估集/外部日志；数据集构造是离线工具，不进任何服务路径 |
| 多轮/Agentic 评估需求 | 报告格式预留（ragas 0.3 MultiTurnSample 结构）；现阶段单轮为主 |

---

## 参考与来源

**EduRAG 课件（方法论输入）**
- `01-RAG系统评估工具.html`（RAGAS 四指标原理与公式）
- `02-实现EduRAG系统的评估.html`（ragas_evaluate.py 评估脚本与扩展方向）
- `03-RAG评估数据集的构造(扩展).html`（三代理构造法 + 四象限指标 + rubric 提示词）

**业界调研（2026-08-31 检索）**
- [AIMultiple: RAG Evaluation Tools 对比](https://aimultiple.com/rag-evaluation-tools)
- [RAGAS / TruLens / DeepEval / OpenAI Evals 选型分析（edana.ch）](https://edana.ch/en/2026/05/07/ragas-trulens-deepeval-or-openai-evals-which-framework-to-choose-for-evaluating-your-ai-applications/)
- [RAG Evaluation: RAGAS, TruLens and DeepEval Compared（blckalpaca.at）](https://blckalpaca.at/en/knowledge-base/ai-agents/what-is-a-rag-system/rag-evaluation-ragas-trulens)
- [RAGAS Metrics 官方参考（v0.3.6）](https://docs.ragas.io/en/v0.3.6/references/metrics/)
- [RAGAS Testset Schema（官方文档）](https://docs.ragas.io/en/stable/references/testset_schema/index.md)
- [RAGAS Testset Generation 概念文档](https://github.com/vibrantlabsai/ragas/blob/746d723b4ca16faf697b048bba70b6fcad2f449a/docs/concepts/testset_generation.md)
- [RAGAS Testset Schema & Management（DeepWiki）](https://deepwiki.com/explodinggradients/ragas/7.3-testset-schema)

> 调研声明：网络检索受配额限制完成两轮；§3.3/§3.4（RAGChecker、ARES、RAGBench、CRAG 等）基于既有行业知识整理，落地选型前应核对官方最新版本与许可证。
