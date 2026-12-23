"""验证本体平台客户端：请求构造、鉴权分流与信封解析。

主要 Input：tmp_path 最小 INI 构造的 ``OntologyConfig``、monkeypatch
注入的令牌与替身 ``requests.get``。
主要 Output：URL / 请求头 / 超时透传与各类异常映射的断言结果。

隔离策略：替身响应对象替换 ``ingestion.ontology.metadata_client.requests.get``，
不连接任何真实平台；测试用的地址、项目 ID 与令牌均为假值常量（非
真实凭据）。
"""

import pytest
import requests

import ingestion.ontology.metadata_client as metadata_client
from base.config import OntologyConfig
from ingestion.ontology.metadata_client import (
    MetadataApiError,
    MetadataAuthError,
    MetadataClient,
    MetadataRequestError,
)


# ===========一、测试常量==========
# TEST_BASE_URL：测试用平台根地址（假值，仅验证拼接逻辑，非真实服务）。
TEST_BASE_URL = "https://ontology-mock.example.com/metadata"
# TEST_PROJECT_ID：测试用本体项目 ID（假值）。
TEST_PROJECT_ID = "00000000-0000-0000-0000-000000000001"
# TEST_TOKEN：测试用接口令牌（假值，非真实凭据）。
TEST_TOKEN = "unit-test-token"
# WORKSPACE_MODEL_URL：客户端应请求到的完整 URL（根地址 + 协议路径模板）。
WORKSPACE_MODEL_URL = (
    f"{TEST_BASE_URL}/v1/api/ontology/metadata/projects/{TEST_PROJECT_ID}"
    "/agent/workspace-model"
)
# SUCCESS_PAYLOAD：成功信封样例（含全部可选数组与修订号）。
SUCCESS_PAYLOAD = {
    "code": 0,
    "message": "success",
    "data": {
        "entities": [{"id": "e1"}],
        "relations": [{"id": "r1"}, {"id": "r2"}],
        "rules": [],
        "actions": [],
        "algorithms": [],
        "functions": [],
        "workspaceRevision": "rev-42",
    },
    "except": None,
}


# ===========一 A、测试辅助==========
class _FakeResponse:
    """替身 HTTP 响应：提供状态码、JSON 体与原文文本。

    Input: status_code（HTTP 状态码）、payload（``json()`` 返回的对象，
    为 ``Exception`` 实例时模拟非法 JSON）、text（响应原文）。
    Return: 供客户端解析的伪响应对象。
    """

    def __init__(self, status_code, payload, text=""):
        """初始化替身响应。

        Args:
            status_code: 模拟的 HTTP 状态码。
            payload: ``json()`` 应返回的对象；为 ``Exception`` 实例时
                ``json()`` 抛出该异常（模拟非法 JSON）。
            text: 模拟的响应原文（非 2xx 时供错误消息截取）。
        Returns:
            None。
        """
        # status_code：HTTP 状态码；_payload：JSON 体或待抛异常；text：原文。
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        """按构造时给定的对象返回 JSON 体。

        Returns:
            构造时传入的 payload 对象。
        Raises:
            ValueError: payload 为 ``Exception`` 实例时抛出（模拟非法 JSON）。
        """
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def _stub_get(monkeypatch, response=None, error=None) -> dict:
    """替换平台 HTTP Session 并捕获调用参数。

    Args:
        monkeypatch: pytest 属性替换工具。
        response: 替身响应对象。
        error: 非空时抛出的异常（模拟网络错误 / 超时）。
    Returns:
        最近一次调用参数字典（url / headers / timeout）。
    """
    captured: dict = {}

    def fake_get(url, headers=None, timeout=None):
        # captured：捕获 url / headers / timeout 供断言透传关系。
        captured.update({"url": url, "headers": headers, "timeout": timeout})
        if error is not None:
            raise error
        return response

    class _StubSession:
        """requests.Session 替身：把 get 调用转发给 fake_get。"""

        def get(self, url, headers=None, timeout=None):
            """转发请求参数到 fake_get 并返回其响应。"""
            return fake_get(url, headers=headers, timeout=timeout)

    monkeypatch.setattr(metadata_client, "_get_http_session", lambda: _StubSession())
    return captured


def _make_config(
    tmp_path,
    monkeypatch,
    with_token: bool = True,
    platform_max_retries: int = 0,
    platform_retry_backoff_seconds: float = 0.0,
) -> OntologyConfig:
    """构造指向假值平台地址的临时本体配置。

    Args:
        tmp_path: pytest 提供的临时目录。
        monkeypatch: pytest 属性替换工具（注入 / 删除令牌环境变量）。
        with_token: 是否注入测试令牌环境变量。
    Returns:
        指向假值平台地址的 ``OntologyConfig`` 实例。
    """
    if with_token:
        monkeypatch.setenv("RAG_METADATA_API_TOKEN", TEST_TOKEN)
    else:
        monkeypatch.delenv("RAG_METADATA_API_TOKEN", raising=False)
    path = tmp_path / "ontology.ini"
    path.write_text(
        "[ontology]\n"
        "database_name = ontology_db_test\n"
        f"platform_base_url = {TEST_BASE_URL}\n"
        f"project_id = {TEST_PROJECT_ID}\n"
        "indexed_element_types = rule,action,function\n"
        f"platform_max_retries = {platform_max_retries}\n"
        f"platform_retry_backoff_seconds = {platform_retry_backoff_seconds}\n",
        encoding="utf-8",
    )
    return OntologyConfig(str(path))


# ===========二、成功路径==========
def test_fetch_success_builds_request_and_returns_data(tmp_path, monkeypatch) -> None:
    """验证成功拉取：URL / 鉴权头 / 超时透传正确，返回值是信封 data。

    Args:
        tmp_path: pytest 提供的临时目录。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；URL 拼接、鉴权头或返回值不符即失败。
    """
    config = _make_config(tmp_path, monkeypatch)
    captured = _stub_get(monkeypatch, response=_FakeResponse(200, SUCCESS_PAYLOAD))
    result = MetadataClient(config).fetch_workspace_model()
    # URL：根地址尾斜杠已去除 + 协议路径模板拼接。
    assert captured["url"] == WORKSPACE_MODEL_URL
    # 鉴权头：Bearer 前缀 + 令牌原文。
    assert captured["headers"]["Authorization"] == f"Bearer {TEST_TOKEN}"
    # 超时：取自配置（不写死数值）。
    assert captured["timeout"] == config.TIMEOUT_SECONDS
    # 返回值：信封中的 data 对象。
    assert result == SUCCESS_PAYLOAD["data"]


# ===========三、鉴权与令牌==========
def test_fetch_without_token_raises_and_skips_request(tmp_path, monkeypatch) -> None:
    """验证未配置令牌时抛鉴权异常且不发起任何请求。

    Args:
        tmp_path: pytest 提供的临时目录。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；未配置令牌仍发请求或异常类型不符即失败。
    """
    config = _make_config(tmp_path, monkeypatch, with_token=False)
    captured = _stub_get(monkeypatch, response=_FakeResponse(200, SUCCESS_PAYLOAD))
    with pytest.raises(MetadataAuthError):
        MetadataClient(config).fetch_workspace_model()
    assert captured == {}


def test_http_401_and_403_map_to_auth_error(tmp_path, monkeypatch) -> None:
    """验证 HTTP 401 / 403 映射为鉴权异常，且消息不泄露令牌。

    Args:
        tmp_path: pytest 提供的临时目录。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；异常类型不符或消息包含令牌即失败。
    """
    for status_code in (401, 403):
        config = _make_config(tmp_path, monkeypatch)
        _stub_get(
            monkeypatch,
            response=_FakeResponse(
                status_code, {"code": status_code, "message": "Unauthorized"}
            ),
        )
        with pytest.raises(MetadataAuthError) as excinfo:
            MetadataClient(config).fetch_workspace_model()
        assert str(status_code) in str(excinfo.value)
        assert TEST_TOKEN not in str(excinfo.value)


def test_business_code_30001_maps_to_auth_error(tmp_path, monkeypatch) -> None:
    """验证业务码 3xxxx（权限错误）映射为鉴权异常并携带业务码。

    Args:
        tmp_path: pytest 提供的临时目录。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；3xxxx 被误归为业务异常即失败。
    """
    config = _make_config(tmp_path, monkeypatch)
    _stub_get(
        monkeypatch,
        response=_FakeResponse(
            200, {"code": 30001, "message": "forbidden", "data": None, "except": None}
        ),
    )
    with pytest.raises(MetadataAuthError, match="30001"):
        MetadataClient(config).fetch_workspace_model()


# ===========四、请求与解析失败==========
def test_http_500_maps_to_request_error(tmp_path, monkeypatch) -> None:
    """验证其他非 2xx 状态码映射为请求异常，消息含状态码与响应体片段。

    Args:
        tmp_path: pytest 提供的临时目录。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；异常类型或消息内容不符即失败。
    """
    config = _make_config(tmp_path, monkeypatch)
    _stub_get(monkeypatch, response=_FakeResponse(500, {}, text="boom"))
    with pytest.raises(MetadataRequestError) as excinfo:
        MetadataClient(config).fetch_workspace_model()
    assert "500" in str(excinfo.value)
    assert "boom" in str(excinfo.value)


def test_business_code_20001_maps_to_api_error(tmp_path, monkeypatch) -> None:
    """验证 HTTP 成功但业务码 2xxxx 映射为业务异常并携带业务码。

    Args:
        tmp_path: pytest 提供的临时目录。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；非 3xxxx 业务码被误归为鉴权异常即失败。
    """
    config = _make_config(tmp_path, monkeypatch)
    _stub_get(
        monkeypatch,
        response=_FakeResponse(
            200, {"code": 20001, "message": "bad request", "data": None}
        ),
    )
    with pytest.raises(MetadataApiError, match="20001"):
        MetadataClient(config).fetch_workspace_model()


def test_timeout_maps_to_request_error(tmp_path, monkeypatch) -> None:
    """验证网络超时被包装为请求异常并保留原异常链。

    Args:
        tmp_path: pytest 提供的临时目录。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；裸抛 Timeout 或异常类型不符即失败。
    """
    config = _make_config(tmp_path, monkeypatch)
    captured = _stub_get(monkeypatch, error=requests.Timeout("连接超时"))
    with pytest.raises(MetadataRequestError) as excinfo:
        MetadataClient(config).fetch_workspace_model()
    # 消息含请求地址；原异常保留在异常链上。
    assert captured["url"] in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, requests.Timeout)


def test_invalid_json_maps_to_request_error(tmp_path, monkeypatch) -> None:
    """验证响应不是合法 JSON 时映射为请求异常。

    Args:
        tmp_path: pytest 提供的临时目录。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；解析失败未被包装即失败。
    """
    config = _make_config(tmp_path, monkeypatch)
    _stub_get(
        monkeypatch, response=_FakeResponse(200, ValueError("not a json"), text="<html>")
    )
    with pytest.raises(MetadataRequestError):
        MetadataClient(config).fetch_workspace_model()


def test_non_dict_data_maps_to_request_error(tmp_path, monkeypatch) -> None:
    """验证信封 data 不是对象时映射为请求异常。

    Args:
        tmp_path: pytest 提供的临时目录。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；数组 data 被当作合法模型返回即失败。
    """
    config = _make_config(tmp_path, monkeypatch)
    _stub_get(
        monkeypatch,
        response=_FakeResponse(200, {"code": 0, "message": "success", "data": [1, 2]}),
    )
    with pytest.raises(MetadataRequestError):
        MetadataClient(config).fetch_workspace_model()


# ===========五、多项目拉取==========
def test_fetch_with_explicit_project_id_overrides_url(tmp_path, monkeypatch) -> None:
    """验证显式传 project_id 时接口路径使用该项目（多项目逐项目拉取）。

    Args:
        tmp_path: pytest 提供的临时目录。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；URL 仍用配置首项或路径错误即失败。
    """
    config = _make_config(tmp_path, monkeypatch)
    captured = _stub_get(monkeypatch, response=_FakeResponse(200, SUCCESS_PAYLOAD))
    other_project = "22222222-2222-2222-2222-222222222222"
    result = MetadataClient(config).fetch_workspace_model(project_id=other_project)
    expected_url = (
        f"{TEST_BASE_URL}/v1/api/ontology/metadata/projects/{other_project}"
        "/agent/workspace-model"
    )
    assert captured["url"] == expected_url
    assert result == SUCCESS_PAYLOAD["data"]


# ===========六、失败重试==========
def test_retryable_http_status_is_retried_then_succeeds(tmp_path, monkeypatch) -> None:
    """503 等可重试状态码按配置重试，后续成功时正常返回 data。"""
    config = _make_config(
        tmp_path,
        monkeypatch,
        platform_max_retries=2,
        platform_retry_backoff_seconds=0.5,
    )
    responses = iter(
        [
            _FakeResponse(503, {}, text="busy"),
            _FakeResponse(200, SUCCESS_PAYLOAD),
        ]
    )
    calls: list[dict] = []
    sleeps: list[float] = []

    class _RetrySession:
        def get(self, url, headers=None, timeout=None):
            calls.append({"url": url, "headers": headers, "timeout": timeout})
            return next(responses)

    monkeypatch.setattr(
        metadata_client, "_get_http_session", lambda: _RetrySession()
    )
    monkeypatch.setattr(metadata_client.time, "sleep", lambda value: sleeps.append(value))
    result = MetadataClient(config).fetch_workspace_model()
    assert result == SUCCESS_PAYLOAD["data"]
    assert len(calls) == 2
    assert sleeps == [0.5]
