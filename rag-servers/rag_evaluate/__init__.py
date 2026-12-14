"""RAG 质量评估能力包：RAGAS 离线评估闭环（设计文档 §9）。

主要 Input：评估集记录（question / answer / contexts / ground_truth，
§9.2 格式）与指标选择，经管理接口 ``POST /api/eval`` 提交。
主要 Output：RAGAS 四指标量化报告（aggregate + per_record，§9.3 基线），
JSON 落盘于报告目录，经 ``GET /api/eval/{report_id}`` 轮询获取。

模块构成：
- ``eval_records``：请求契约、指标白名单与字段覆盖校验；
- ``langchain_bridge``：项目 LLM / Embedding 客户端的 Langchain 适配；
- ``ragas_evaluator``：自动补全、ragas 执行与报告组装；
- ``eval_jobs``：后台作业生命周期与报告存取。

约定：本服务只检索，回答由调用方随评估集提供（或离线收集自 Dify 对话）；
服务端不做答案生成，可对缺 contexts 的记录走检索链路自动补全。
"""

from rag_evaluate.eval_jobs import get_evaluation, start_evaluation
from rag_evaluate.eval_records import EvalRequest

__all__ = ["EvalRequest", "start_evaluation", "get_evaluation"]
