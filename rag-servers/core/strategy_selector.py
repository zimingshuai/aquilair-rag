"""基于 LLM 提示词的【检索策略选择器】。

主要 Input：用户查询文本。
主要 Output：归一化后的检索策略名称（四选一）。

迁移自参考项目 ``rag_qa/core/strategy_selector.py`` 的提示词选择思路：
LLM 依据 few-shot 模板从四种策略中选一，任何失败（调用异常、输出
无法识别）一律回退「直接检索」，保证检索链路不中断。设计文档 §7.2
约定后期可基于自有数据微调分类器替换本实现，接口保持不变。
"""

from base.create_logger import logger
from core.llm_client import llm_client
from core.prompts import RAGPrompts


# ===========一、策略常量==========
# STRATEGY_DIRECT：兜底与默认策略，意图明确时也最常用。
STRATEGY_DIRECT = "直接检索"
# STRATEGY_HYDE：抽象问题，先生成假设答案再检索。
STRATEGY_HYDE = "假设问题检索"
# STRATEGY_SUB_QUERY：多实体/多方面问题拆分检索。
STRATEGY_SUB_QUERY = "子查询检索"
# STRATEGY_BACKTRACKING：复杂问题简化后检索。
STRATEGY_BACKTRACKING = "回溯问题检索"
# VALID_STRATEGIES：合法策略全集（用于输出归一化匹配）。
VALID_STRATEGIES = (
    STRATEGY_DIRECT,
    STRATEGY_HYDE,
    STRATEGY_SUB_QUERY,
    STRATEGY_BACKTRACKING,
)


# ===========二、策略选择器==========
class StrategySelector:
    """调用 LLM 为查询挑选检索策略。

    Input:
        可选的自定义 LLM 客户端（缺省使用包级单例）。
    Return:
        ``select_strategy(query)`` 返回四选一的策略名称。
    """

    def __init__(self, llm=None) -> None:
        """初始化策略选择器。

        Args:
            llm: 提供 ``generate(prompt)`` 的客户端；为空时用包级单例。
        Returns:
            None。
        """
        self.llm = llm or llm_client
        self.logger = logger

    def select_strategy(self, query: str) -> str:
        """为查询选择检索策略，失败回退直接检索。

        Args:
            query: 用户原始查询。
        Returns:
            归一化后的策略名称；LLM 输出包含任一合法策略名即命中，
            否则或调用异常时返回「直接检索」。
        """
        try:
            raw_output = self.llm.generate(
                RAGPrompts.strategy_prompt().format(query=query)
            ).strip()
        except Exception as exc:
            self.logger.warning("====策略选择失败，回退直接检索==: %s", exc)
            return STRATEGY_DIRECT

        # 包含式匹配：容忍模型在策略名前后附加引号、句号等噪声。
        strategy = next(
            (name for name in VALID_STRATEGIES if name in raw_output),
            STRATEGY_DIRECT,
        )
        self.logger.info("====策略选择完成==: query=%s → %s", query, strategy)
        return strategy


# ===========三、模块导出==========
# 包级单例
strategy_selector = StrategySelector()
