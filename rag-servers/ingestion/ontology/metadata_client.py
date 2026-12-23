"""本体管理平台工作区模型拉取客户端。

主要 Input：``OntologyConfig``（平台根地址、项目 ID、令牌、超时秒数）。
主要 Output：工作区模型字典（``data`` 信封，含 entities / relations 等
数组）。

仅负责「调接口、拿 data」：鉴权失败、请求失败、业务失败分别映射为
``MetadataAuthError`` / ``MetadataRequestError`` / ``MetadataApiError``，
由调用方按异常类型决定处置。不做模型解析、校验与入库。
失败路径全部记中文 error 日志，绝不记录令牌或请求头。
"""

import threading
import time

import requests

# base.create_logger：包级日志记录器（导入时完成配置加载与日志器装配）。
from base.create_logger import logger
from base.config import OntologyConfig, shared_ontology_config
from base.token_expiry import check_token_expiry


# ===========一、协议常量与异常==========
# WORKSPACE_MODEL_PATH：工作区模型接口路径模板（平台 OpenAPI 协议常量，
# 与平台网关根地址直接拼接，project_id 为路径参数）。
WORKSPACE_MODEL_PATH = (
    "/v1/api/ontology/metadata/projects/{project_id}/agent/workspace-model"
)
# RETRYABLE_HTTP_STATUS：可重试的 HTTP 状态码（限流与服务端临时错误）。
RETRYABLE_HTTP_STATUS = frozenset({429, 500, 502, 503, 504})
# _session_local：线程本地 requests.Session（复用连接，线程内串行复用）。
_session_local = threading.local()


def _get_http_session() -> requests.Session:
    """获取当前线程的 requests.Session（测试替换本函数注入替身）。

    Returns:
        当前线程复用的 ``requests.Session`` 实例。
    """
    session = getattr(_session_local, "session", None)
    if session is None:
        session = requests.Session()
        _session_local.session = session
    return session


class MetadataClientError(Exception):
    """本体平台客户端异常基类。"""


class MetadataAuthError(MetadataClientError):
    """鉴权类失败：未配置令牌、HTTP 401/403 或业务码 3xxxx（权限错误）。"""


class MetadataRequestError(MetadataClientError):
    """请求类失败：网络错误、超时、其他非 2xx 状态码、响应非合法 JSON、
    信封结构不符或 ``data`` 不是对象。"""


class MetadataApiError(MetadataClientError):
    """业务类失败：HTTP 成功但业务 code 非 0（且不在 3xxxx 权限区间）。"""


# ===========二、平台客户端==========
class MetadataClient:
    """调用本体管理平台接口拉取工作区模型。

    Input:
        config: 本体配置实例（缺省取进程内共享配置 ``shared_ontology_config()``）。
    Return:
        通过 ``fetch_workspace_model`` 返回工作区模型字典；失败按异常
        类型抛 ``MetadataAuthError`` / ``MetadataRequestError`` /
        ``MetadataApiError``。
    """

    def __init__(self, config: OntologyConfig | None = None) -> None:
        """保存本体配置并复用包级日志记录器。

        Args:
            config: 本体配置实例；缺省时取进程内共享配置。
        Returns:
            None。
        """
        # config：本体配置（平台地址、项目 ID、令牌、超时）。
        self.config = config or shared_ontology_config()
        # logger：复用服务统一日志记录器（不单独建器）。
        self.logger = logger

    def fetch_workspace_model(self, project_id: str | None = None) -> dict:
        """拉取本体项目的工作区模型（多项目部署下每项目独立拉取）。

        Args:
            project_id: 待拉取的本体项目 ID；None 时取配置里的主项目
                ``PROJECT_ID``（兼容既有单项目调用）。
        Returns:
            响应信封中的 ``data`` 对象：至少含 ``entities`` / ``relations``
            数组，可能含 ``rules`` / ``actions`` / ``algorithms`` /
            ``functions`` / ``workspaceRevision``。
        Raises:
            MetadataAuthError: 未配置令牌、HTTP 401/403 或业务码 3xxxx。
            MetadataRequestError: 网络错误、超时、其他非 2xx 状态码、
                响应非合法 JSON、信封结构不符或 ``data`` 不是对象。
            MetadataApiError: HTTP 成功但业务 code 非 0（且非 3xxxx）。
        """
        #   0. 解析目标项目：未指定时回退配置主项目（首项）。
        target_project = project_id or self.config.PROJECT_ID
        #   1. 令牌检查：为空直接失败，不发起请求（fail-fast，不静默降级）。
        token = self.config.API_TOKEN
        if not token:
            raise MetadataAuthError(
                "未配置平台接口令牌（config.ini [ontology] api_token 或"
                "环境变量 RAG_METADATA_API_TOKEN），无法同步本体模型"
            )
        # 令牌有效期预检：已过期直接失败（避免无效请求）；临近过期记告警。
        expiry_status = check_token_expiry(
            token,
            int(getattr(self.config, "TOKEN_EXPIRY_WARN_SECONDS", 0)),
            logger=self.logger,
        )
        if expiry_status["expired"]:
            raise MetadataAuthError(
                "平台接口令牌已过期（到期时间 "
                f"{expiry_status['expires_at']}），请更新 config.ini "
                "[ontology] api_token（或环境变量 RAG_METADATA_API_TOKEN）"
            )
        #   2. 构造请求：base_url 已去除尾斜杠，直接拼接协议路径模板；
        #      Authorization 头只在内存构造，绝不进日志。
        url = (
            f"{self.config.PLATFORM_BASE_URL}"
            f"{WORKSPACE_MODEL_PATH.format(project_id=target_project)}"
        )
        max_retries = max(0, int(getattr(self.config, "PLATFORM_MAX_RETRIES", 0)))
        base_backoff = max(
            0.0, float(getattr(self.config, "PLATFORM_RETRY_BACKOFF_SECONDS", 0.0))
        )
        # response：最终一次请求的响应；可重试失败在循环内重试。
        response = None
        for attempt in range(max_retries + 1):
            try:
                response = _get_http_session().get(
                    url,
                    headers={"Authorization": f"Bearer {token}"},
                    timeout=self.config.TIMEOUT_SECONDS,
                )
            except requests.RequestException as exc:
                if attempt < max_retries:
                    self.logger.warning(
                        "====本体平台请求失败，准备重试==: %s（第 %s/%s 次）：%s",
                        url,
                        attempt + 1,
                        max_retries,
                        exc,
                    )
                    time.sleep(base_backoff * (2 ** attempt))
                    continue
                self.logger.error("====本体平台请求失败==: %s（%s）", url, exc)
                raise MetadataRequestError(f"本体平台请求失败（{url}）：{exc}") from exc
            if (
                response.status_code in RETRYABLE_HTTP_STATUS
                and attempt < max_retries
            ):
                self.logger.warning(
                    "====本体平台响应可重试状态码，准备重试==: HTTP %s，"
                    "第 %s/%s 次",
                    response.status_code,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(base_backoff * (2 ** attempt))
                continue
            break
        assert response is not None  # 循环至少执行一次（max_retries >= 0）
        #   3. HTTP 状态分流：401/403 是令牌问题，其余非 2xx 归请求失败。
        if response.status_code in (401, 403):
            self.logger.error(
                "====本体平台拒绝访问==: HTTP %s", response.status_code
            )
            raise MetadataAuthError(
                f"本体平台拒绝访问（HTTP {response.status_code}），"
                "令牌无效或已过期，请更新 config.ini [ontology] api_token"
                "（或环境变量 RAG_METADATA_API_TOKEN）"
            )
        if not 200 <= response.status_code < 300:
            self.logger.error(
                "====本体平台响应状态异常==: HTTP %s", response.status_code
            )
            raise MetadataRequestError(
                f"本体平台返回非 2xx 状态码（HTTP {response.status_code}）："
                f"{response.text[:300]}"
            )
        #   4. 解析信封：响应必须是合法 JSON 对象并携带业务码。
        try:
            payload = response.json()
        except ValueError as exc:
            self.logger.error(
                "====本体平台响应非合法 JSON==: HTTP %s", response.status_code
            )
            raise MetadataRequestError(
                f"本体平台响应不是合法 JSON（HTTP {response.status_code}）"
            ) from exc
        if not isinstance(payload, dict) or "code" not in payload:
            self.logger.error("====本体平台响应信封结构不符==")
            raise MetadataRequestError(
                "本体平台响应缺少业务信封（须为含 code 字段的对象）"
            )
        #   5. 校验业务码并返回 data。
        return self._unwrap_business_code(payload, target_project)

    def _unwrap_business_code(self, payload: dict, project_id: str) -> dict:
        """校验业务码并返回信封中的 ``data`` 对象。

        Args:
            payload: 平台响应信封（含 code / message / data / except 字段）。
            project_id: 本次拉取的本体项目 ID（成功日志标注来源项目）。
        Returns:
            信封中的 ``data`` 对象。
        Raises:
            MetadataAuthError: 业务码落在 3xxxx 权限错误区间。
            MetadataApiError: 业务码非 0 且不在 3xxxx 区间。
            MetadataRequestError: ``data`` 不是对象（dict）。
        """
        # code：业务错误码（0 成功；1xxxx 参数 / 2xxxx 业务 / 3xxxx 权限 /
        # 4xxxx 资源 / 5xxxx 系统）；message：错误描述；except_text：异常栈文本。
        code = payload.get("code")
        if code != 0:
            message = payload.get("message")
            except_text = payload.get("except")
            # detail：业务码 + message + 异常栈前 500 字符（不含令牌）。
            detail = f"业务码 {code}，message：{message}"
            if except_text:
                detail += f"，异常栈：{str(except_text)[:500]}"
            if isinstance(code, int) and 30000 <= code < 40000:
                self.logger.error("====本体平台权限校验未通过==: 业务码 %s", code)
                raise MetadataAuthError(f"本体平台权限校验未通过：{detail}")
            self.logger.error("====本体平台业务失败==: 业务码 %s", code)
            raise MetadataApiError(f"本体平台返回业务错误：{detail}")
        # data：工作区模型对象；结构不符按请求失败处理。
        data = payload.get("data")
        if not isinstance(data, dict):
            self.logger.error("====本体平台响应 data 结构不符==")
            raise MetadataRequestError("本体平台响应的 data 不是对象（dict）")
        # 各数组计数用 len(... or []) 容忍缺失键；修订号原样透传。
        self.logger.info(
            "====拉取本体模型成功==: 项目 %s，实体 %s 个，关系 %s 个，规则 %s 个，"
            "动作 %s 个，算法 %s 个，函数 %s 个，修订号 %s",
            project_id,
            len(data.get("entities") or []),
            len(data.get("relations") or []),
            len(data.get("rules") or []),
            len(data.get("actions") or []),
            len(data.get("algorithms") or []),
            len(data.get("functions") or []),
            data.get("workspaceRevision"),
        )
        return data


# ===========三、模块调试入口==========
if __name__ == "__main__":
    # client：用于人工核对平台连通性的客户端实例（令牌来自 config.ini / 环境变量）。
    client = MetadataClient()
    print(
        "请求地址:",
        f"{client.config.PLATFORM_BASE_URL}"
        f"{WORKSPACE_MODEL_PATH.format(project_id=client.config.PROJECT_ID)}",
    )
    try:
        # model：拉取到的工作区模型（成功时打印顶层字段名）。
        model = client.fetch_workspace_model()
        print("拉取成功，顶层字段:", sorted(model.keys()))
    except MetadataClientError as exc:
        # 只打印异常类型名与消息，不含令牌。
        print(f"拉取失败：{type(exc).__name__}: {exc}")
