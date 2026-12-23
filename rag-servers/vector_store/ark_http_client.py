"""火山方舟多模态向量接口的 HTTP 客户端（requests 直连，支持连接复用与重试）。

主要 Input：方舟 API 根地址、密钥、超时、重试次数与退避秒数，以及单条文本请求参数。
主要 Output：与官方 SDK 同形的响应对象（``data.embedding`` / ``data.sparse_embedding``）。
"""

import threading
import time
from types import SimpleNamespace
from typing import Any

import requests

from base.create_logger import logger


# RETRYABLE_HTTP_STATUS：可重试的 HTTP 状态码（限流与服务端临时错误）。
RETRYABLE_HTTP_STATUS = frozenset({429, 500, 502, 503, 504})


# ===========一、HTTP 客户端（方舟多模态向量接口）==========
class ArkHttpClient:
    """方舟多模态向量接口的最小 HTTP 客户端（requests 直连，不依赖官方 SDK）。

    暴露与官方 SDK 一致的调用面 ``client.multimodal_embeddings.create(...)``，
    使 ``EmbeddingClient`` 与测试注入替身无需区分传输实现。使用线程本地
    ``requests.Session`` 复用连接；连接错误/超时/429/5xx 按配置指数退避重试。
    全部已创建 Session 受锁登记，``close()`` 关闭全部 Session 并清空登记，
    之后的调用会重新按需创建 Session。

    Args:
        base_url: 方舟 API 根地址（不含 /embeddings/multimodal）。
        api_key: 方舟鉴权密钥。
        timeout: 单次请求超时秒数。
        max_retries: 可重试失败后的额外重试次数（0 表示不重试）。
        retry_backoff_seconds: 重试基础退避秒数（指数退避）。
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: int,
        max_retries: int = 0,
        retry_backoff_seconds: float = 0.0,
    ) -> None:
        """保存接口地址、密钥与重试策略（不发起网络请求）。

        Args:
            base_url: 方舟 API 根地址（不含 /embeddings/multimodal）。
            api_key: 方舟鉴权密钥。
            timeout: 单次请求超时秒数。
            max_retries: 可重试失败后的额外重试次数（0 表示不重试）。
            retry_backoff_seconds: 重试基础退避秒数（指数退避）。
        Returns:
            None。
        """
        # _url：多模态向量接口完整地址（配置 base_url 已含 /api/v3）。
        self._url = f"{base_url.rstrip('/')}/embeddings/multimodal"
        self._api_key = api_key
        self._timeout = timeout
        # _max_retries / _retry_backoff_seconds：重试策略（仅传输层使用）。
        self._max_retries = max(0, int(max_retries))
        self._retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        # _session_local：线程本地 Session（每线程复用连接，避免跨线程共享）。
        self._session_local = threading.local()
        # _session_lock / _sessions：保护并登记全部已创建 Session 以支持统一关闭。
        self._session_lock = threading.Lock()
        self._sessions: set[requests.Session] = set()
        # multimodal_embeddings：与 SDK 同名的资源入口（create 即 POST 该接口）。
        self.multimodal_embeddings = self

    def _get_session(self) -> requests.Session:
        """返回当前线程复用的 requests.Session。

        Returns:
            当前线程的 ``requests.Session``。
        """
        with self._session_lock:
            session = getattr(self._session_local, "session", None)
            if session is None or session not in self._sessions:
                session = requests.Session()
                self._session_local.session = session
                self._sessions.add(session)
            return session

    def close(self) -> None:
        """关闭全部已创建的 Session 并清空登记。

        Returns:
            None。
        Raises:
            RuntimeError: 任一 Session 关闭失败时抛出（全部尝试关闭后汇总）。
        """
        with self._session_lock:
            sessions = list(self._sessions)
            self._sessions.clear()
        errors = []
        for session in sessions:
            try:
                session.close()
            except Exception as exc:
                errors.append(f"{type(session).__name__}: {exc}")
        if errors:
            raise RuntimeError("向量 HTTP Session 关闭失败：" + "; ".join(errors))

    def create(
        self,
        *,
        model: str,
        input: list[dict],
        dimensions: int | None = None,
        sparse_embedding: dict | None = None,
    ) -> SimpleNamespace:
        """POST 多模态向量接口并把响应整理成 SDK 同形对象。

        Args:
            model: 向量模型 ID。
            input: 输入项列表（``[{"type": "text", "text": ...}]``）。
            dimensions: 稠密向量维度（None 时不下发）。
            sparse_embedding: 稀疏向量开关（``{"type": "enabled"}``）。
        Returns:
            含 ``data.embedding`` 与 ``data.sparse_embedding``（下标/权重对象
            列表）的响应对象。
        Raises:
            requests.RequestException: HTTP 调用失败时抛出（由上层包装成
                RuntimeError）。
        """
        payload: dict[str, Any] = {"model": model, "input": input}
        if dimensions is not None:
            payload["dimensions"] = dimensions
        if sparse_embedding is not None:
            payload["sparse_embedding"] = sparse_embedding
        # response：最终一次 HTTP 响应；可重试失败在循环内指数退避重试。
        response = None
        for attempt in range(self._max_retries + 1):
            try:
                response = self._get_session().post(
                    self._url,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json=payload,
                    timeout=self._timeout,
                )
            except requests.RequestException as exc:
                if attempt < self._max_retries:
                    logger.warning(
                        "====向量服务请求失败，准备重试==: 第 %s/%s 次：%s",
                        attempt + 1,
                        self._max_retries,
                        type(exc).__name__,
                    )
                    time.sleep(self._retry_backoff_seconds * (2 ** attempt))
                    continue
                raise
            if (
                response.status_code in RETRYABLE_HTTP_STATUS
                and attempt < self._max_retries
            ):
                logger.warning(
                    "====向量服务响应可重试状态码，准备重试==: HTTP %s，第 %s/%s 次",
                    response.status_code,
                    attempt + 1,
                    self._max_retries,
                )
                time.sleep(self._retry_backoff_seconds * (2 ** attempt))
                continue
            break
        assert response is not None  # 循环至少执行一次（max_retries >= 0）
        response.raise_for_status()
        data = (response.json() or {}).get("data") or {}
        if isinstance(data, list):  # 兼容个别网关返回单元素列表的形态
            data = data[0] if data else {}
        sparse_items = [
            SimpleNamespace(index=item.get("index"), value=item.get("value"))
            for item in (data.get("sparse_embedding") or [])
        ]
        return SimpleNamespace(
            data=SimpleNamespace(
                embedding=data.get("embedding"),
                sparse_embedding=sparse_items,
            )
        )
