"""封装 BGE-M3 混合双【向量服务】。

主要 Input：单条文本或文本列表。
主要 Output：与输入逐条对应的 1024 维稠密向量和稀疏向量。
"""

import requests

from base.config import Config
from base.create_logger import logger


# ===========一、客户端配置==========
# DENSE_VECTOR_DIM：BGE-M3 稠密向量固定维度。
DENSE_VECTOR_DIM = 1024


class EmbeddingClient:
    """BGE-M3 双向量服务客户端。
    Input:
        hybrid_url: 双向量服务地址。
        timeout: HTTP 请求超时秒数。
    Return:
        提供文本批量编码和纯稠密向量编码能力。
    请求 Schema：``inputs`` 为待编码文本数组。
    响应 Schema：``dense`` 为 1024 维浮点数组列表；``sparse`` 中的
    ``indices`` 为词元索引，``values`` 为对应权重。
    """

    def __init__(self, hybrid_url: str | None = None, timeout: int = 60) -> None:
        """初始化双向量服务客户端。

        Args:
            hybrid_url: 双向量服务地址；为空时读取项目配置。
            timeout: 单次 HTTP 请求超时秒数。
        Returns:
            None。
        """
        conf = Config()
        # hybrid_url：双向量 HTTP 接口地址；timeout：请求超时秒数。
        self.hybrid_url = hybrid_url or conf.BGE_M3_HYBRID_URL
        self.timeout = timeout
        self.logger = logger
        # dense_dim：BGE-M3 稠密向量维度。
        self.dense_dim = DENSE_VECTOR_DIM

    # ===========二、向量编码==========
    def encode(
        self, texts: str | list[str]
    ) -> tuple[list[list[float]], list[dict[int, float]]]:
        """将文本批量编码为稠密与稀疏向量。

        Args:
            texts: 单条文本或文本列表。
        Returns:
            二元组：第一项为 1024 维稠密向量列表；第二项为
            ``{词元索引: 权重}`` 格式的稀疏向量列表。
        Raises:
            RuntimeError: 服务调用失败或响应数量与输入不一致时抛出。
        """
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return [], []

        try:
            response = requests.post(
                self.hybrid_url,
                json={"inputs": texts},
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            self.logger.error("====调用双向量服务失败==: %s", exc)
            raise RuntimeError(f"双向量服务调用失败: {exc}") from exc

        # response_data：服务端 JSON 响应；两类向量必须与输入逐条对应。
        response_data = response.json()
        dense_vectors = response_data["dense"]
        sparse_vectors = [
            {
                int(index): float(weight)
                for index, weight in zip(sparse_item["indices"], sparse_item["values"])
            }
            for sparse_item in response_data["sparse"]
        ]

        if len(dense_vectors) != len(texts) or len(sparse_vectors) != len(texts):
            raise RuntimeError("双向量服务返回数量与输入不一致")

        return dense_vectors, sparse_vectors

    def encode_dense(self, texts: str | list[str]) -> list[list[float]]:
        """仅生成稠密向量。

        Args:
            texts: 单条文本或文本列表。
        Returns:
            与输入逐条对应的 1024 维稠密向量列表。
        Raises:
            RuntimeError: 双向量服务调用或响应校验失败时抛出。
        """
        dense_vectors, _ = self.encode(texts)
        return dense_vectors


# ===========三、模块导出与调试入口==========
# 包级单例：进程内复用（本服务为纯 CPU，不加载模型，仅持有 HTTP 客户端）
embedding_client = EmbeddingClient()


if __name__ == "__main__":
    dense_vectors, sparse_vectors = embedding_client.encode(
        ["冷链物流的定义是什么？", "采购管理规范对供应商准入的要求"]
    )
    print("稠密向量维度:", len(dense_vectors[0]), "数量:", len(dense_vectors))
    print(
        "首条稀疏向量非零项数:",
        len(sparse_vectors[0]),
        "示例:",
        list(sparse_vectors[0].items())[:3],
    )
