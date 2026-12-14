"""RAGAS 与项目自有模型服务之间的 Langchain 适配桥。

主要 Input：``core/llm_client`` 与 ``core/embedding_client`` 的客户端
（缺省用包级单例）。
主要 Output：ragas ``evaluate`` 可直接消费的 Langchain ``BaseChatModel``
与 ``Embeddings`` 实现。

依赖边界：ragas 声明的 langchain / openai 传递依赖仅其自身使用；本桥
不引入 ``langchain-openai`` / openai SDK——LLM 调用复用项目统一的
requests 栈（``core/llm_client``），语义向量复用 BGE-M3 双向量服务的
稠密通道（``core/embedding_client``），连接参数与密钥全部沿用既有配置。
"""

from typing import Any, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from core.embedding_client import EmbeddingClient, embedding_client
from core.llm_client import LLMClient, llm_client


# ===========一、LLM 适配==========
class RagasChatModel(BaseChatModel):
    """把 ``LLMClient.generate`` 适配为 Langchain ``BaseChatModel``。

    ragas 的 ``LangchainLLMWrapper`` 经 ``generate_prompt`` /
    ``agenerate_prompt`` 调用本模型；异步路径由 ``BaseChatModel`` 默认
    实现在线程池执行同步 ``_generate``，无需额外实现。
    ``LLMClient.generate`` 失败抛 ``RuntimeError``，由 ragas 按
    ``RunConfig`` 指数退避重试，重试耗尽的指标任务得 NaN（降级不中断）。
    """

    # client：OpenAI 兼容补全客户端（pydantic 字段承载任意对象；
    # exclude 避免其进入日志/序列化输出）。
    client: Any = None

    @property
    def _llm_type(self) -> str:
        """Langchain 模型类型标识。

        Returns:
            固定字符串，用于回溯调用栈。
        """
        return "rag-servers-llm-client"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """拼接消息文本为单轮提示词并调用项目补全客户端。

        Args:
            messages: ragas 渲染的消息列表（通常为单条 HumanMessage）。
            stop: 停止词（未使用，签名占位）。
            run_manager: Langchain 回调管理器（未使用，签名占位）。
            **kwargs: 其他 Langchain 生成参数（未使用）。
        Returns:
            含模型补全文本的 ``ChatResult``。
        Raises:
            RuntimeError: 补全服务调用失败或返回空内容（透传给 ragas 重试）。
        """
        prompt = "\n".join(
            message.content
            for message in messages
            if isinstance(message.content, str)
        )
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.client.generate(prompt)))]
        )


# ===========二、Embedding 适配==========
class RagasEmbeddings(Embeddings):
    """把 BGE-M3 稠密向量通道适配为 Langchain ``Embeddings``。

    仅用于 answer_relevancy 等指标的语义相似度计算，1024 维归一化稠密
    向量可直接做余弦/内积相似度；稀疏通道与重排与评估无关，不在此暴露。
    """

    def __init__(self, client: EmbeddingClient | None = None) -> None:
        """注入双向量服务客户端。

        Args:
            client: BGE-M3 双向量服务客户端；缺省用包级单例。
        Returns:
            None。
        """
        self.client = client or embedding_client

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量编码文档文本（ragas 用于候选问题/片段相似度）。

        Args:
            texts: 待编码文本列表。
        Returns:
            与输入逐条对应的稠密向量列表。
        Raises:
            RuntimeError: 双向量服务调用失败（透传给 ragas 重试）。
        """
        return self.client.encode_dense(list(texts))

    def embed_query(self, text: str) -> List[float]:
        """编码单条查询文本。

        Args:
            text: 待编码文本。
        Returns:
            1024 维稠密向量。
        """
        return self.client.encode_dense([text])[0]
