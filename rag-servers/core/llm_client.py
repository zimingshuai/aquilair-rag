"""封装 OpenAI 兼容 Chat Completions 服务的轻量客户端。

主要 Input：提示词文本。
主要 Output：模型生成的补全文本。

供查询改写链路使用（策略选择 / HyDE / 子查询 / 回溯），
连接参数来自config.ini ``[llm]`` 段，
API Key 从环境变量 ``RAG_LLM_API_KEY`` 读取
（为空时回退复用火山方舟账号级 ``RAG_ARK_API_KEY``）；
HTTP 复用项目统一的 requests 栈，不新增 openai SDK 依赖。
"""

import requests

from base.config import Config
from base.create_logger import logger


# ===========一、客户端配置==========
class LLMClient:
    """OpenAI 兼容对话补全服务客户端。

    Input:
        base_url、api_key、model、temperature、timeout 等可选覆盖项。
    Return:
        提供 ``generate(prompt)`` 单轮补全能力，失败抛 ``RuntimeError``。
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        timeout: int | None = None,
    ) -> None:
        """初始化客户端参数，缺省读取项目配置。

        Args:
            base_url: OpenAI 兼容服务根地址（不含 ``/chat/completions``）。
            api_key: 鉴权 Key；为空时读配置（含环境变量回退）。
            model: 对话模型名称。
            temperature: 采样温度；改写类任务用低温度保证稳定。
            timeout: 单次请求超时秒数。
        Returns:
            None。
        """
        conf = Config()
        # 连接属性：根地址去掉尾部斜杠便于拼接端点。
        self.base_url = (base_url or conf.LLM_BASE_URL).rstrip("/")
        self.api_key = api_key if api_key is not None else conf.LLM_API_KEY
        self.model = model or conf.LLM_MODEL
        self.temperature = conf.LLM_TEMPERATURE if temperature is None else temperature
        self.timeout = timeout or conf.LLM_TIMEOUT_SECONDS
        self.logger = logger

    # ===========二、补全调用==========
    def generate(self, prompt: str) -> str:
        """发送单轮对话补全请求并返回文本。

        Args:
            prompt: 已渲染完整的用户提示词。
        Returns:
            模型生成的非空文本（保留原始空白，由调用方决定是否 strip）。
        Raises:
            RuntimeError: HTTP 调用失败、响应结构异常或内容为空时抛出，
                由上层按各自策略降级（如回退直接检索）。
        """
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "temperature": self.temperature,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            response_data = response.json()
        except requests.RequestException as exc:
            self.logger.error("====LLM 服务调用失败==: %s", exc)
            raise RuntimeError(f"LLM 服务调用失败: {exc}") from exc

        choices = response_data.get("choices") or []
        content = ""
        if choices:
            content = (choices[0].get("message") or {}).get("content") or ""
        if not content.strip():
            raise RuntimeError("LLM 服务返回空内容")
        return content


# ===========三、模块导出==========
# 包级单例：进程内复用（纯 HTTP 客户端，无本地模型加载）。
llm_client = LLMClient()
