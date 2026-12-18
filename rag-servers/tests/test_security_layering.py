"""验证安全分层：检索/管理密钥分离、上传上限与检索限流。

主要 Input：经 TestClient 构造的检索/管理/上传请求与上传落盘辅助。
主要 Output：401/413/429 信封响应、存储投递边界与临时文件清理结果。

隔离策略：检索编排、账本、对象存储与同步触发全部替换为替身，不连接
真实 Milvus/MinIO；限流按应用实例创建，测试之间互不影响。
"""

import io
import os
import tempfile

import pytest
from fastapi.testclient import TestClient

import api.admin as admin_mod
import api.uploads as uploads_mod
from api.admin import create_admin_app
from api.uploads import UploadTooLargeError, save_upload_to_temp
from retrieval import knowledge as knowledge_mod


# ===========一、测试辅助==========
def _admin_client(monkeypatch, admin_key="admin-key", search_key="") -> TestClient:
    """构造管理应用客户端并固定两把密钥。"""
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", admin_key)
    monkeypatch.setattr(admin_mod, "SEARCH_API_KEY", search_key)
    return TestClient(create_admin_app())


def _auth(token: str) -> dict:
    """构造 Bearer 鉴权头。"""
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def search_stub(monkeypatch):
    """替换共享检索服务，返回固定空结果。"""
    calls: list[dict] = []

    def fake_search(query, **kwargs):
        """记录检索参数并返回空结果。"""
        calls.append({"query": query, **kwargs})
        return {"records": []}

    monkeypatch.setattr(knowledge_mod, "search_knowledge", fake_search)
    return calls


# ===========二、检索/管理密钥分离==========
def test_search_key_separates_read_from_admin(monkeypatch, search_stub) -> None:
    """检索端点只认检索密钥；管理端点只认管理密钥。"""
    client = _admin_client(monkeypatch, search_key="search-key")
    body = {"query": "冷链要求"}

    assert (
        client.post("/api/search/knowledge", json=body, headers=_auth("admin-key"))
        .status_code
        == 401
    )
    assert (
        client.post("/api/search/knowledge", json=body, headers=_auth("search-key"))
        .status_code
        == 200
    )
    assert (
        client.get("/api/kb/kb-x/documents", headers=_auth("search-key"))
        .status_code
        == 401
    )
    assert search_stub[0]["query"] == "冷链要求"


def test_search_key_falls_back_to_admin_key(monkeypatch, search_stub) -> None:
    """未配置检索密钥时兼容回退管理密钥（既有调用方无需改造）。"""
    client = _admin_client(monkeypatch, search_key="")
    response = client.post(
        "/api/search/knowledge",
        json={"query": "冷链要求"},
        headers=_auth("admin-key"),
    )
    assert response.status_code == 200


def test_management_key_missing_fails_closed(monkeypatch) -> None:
    """管理密钥为空时管理端点拒绝请求并提示补配变量。"""
    client = _admin_client(monkeypatch, admin_key="", search_key="")
    response = client.get("/api/kb/kb-x/documents", headers=_auth("any"))
    assert response.status_code == 401
    assert "RAG_ADMIN_API_KEY" in response.json()["message"]


# ===========三、上传大小上限==========
def test_upload_over_limit_returns_413_without_storage(monkeypatch) -> None:
    """超过上限的上传返回 413，不触碰 MinIO、账本与同步。"""
    monkeypatch.setattr(admin_mod.config, "MAX_UPLOAD_MB", 1)
    uploaded: list[str] = []
    triggered: list[str] = []
    monkeypatch.setattr(
        admin_mod.minio_client,
        "put_object",
        lambda path, key: uploaded.append(key),
    )
    monkeypatch.setattr(
        admin_mod,
        "_trigger_sync",
        lambda knowledge_id: triggered.append(knowledge_id) or True,
    )
    client = _admin_client(monkeypatch, search_key="")
    payload = b"x" * (1024 * 1024 + 1)
    response = client.post(
        "/api/kb/kb-a/documents",
        files={"file": ("big.pdf", payload)},
        headers=_auth("admin-key"),
    )
    assert response.status_code == 413
    assert "上传上限" in response.json()["message"]
    assert uploaded == []
    assert triggered == []


def test_bounded_temp_write_rejects_and_cleans_up(tmp_path, monkeypatch) -> None:
    """落盘辅助超限时抛错且删除已创建的临时文件。"""
    created: list[str] = []
    real_named_temp = tempfile.NamedTemporaryFile

    def fake_named_temp(*args, **kwargs):
        """把临时文件固定写入 tmp_path 并记录路径。"""
        kwargs["dir"] = str(tmp_path)
        handle = real_named_temp(*args, **kwargs)
        created.append(handle.name)
        return handle

    monkeypatch.setattr(uploads_mod.tempfile, "NamedTemporaryFile", fake_named_temp)
    with pytest.raises(UploadTooLargeError):
        save_upload_to_temp(io.BytesIO(b"x" * 11), ".txt", 10)
    assert len(created) == 1
    assert not os.path.exists(created[0])


def test_bounded_temp_write_accepts_exact_limit(tmp_path, monkeypatch) -> None:
    """恰好等于上限的内容落盘成功且内容完整。"""
    real_named_temp = tempfile.NamedTemporaryFile

    def fake_named_temp(*args, **kwargs):
        """把临时文件固定写入 tmp_path 并保持落盘。"""
        return real_named_temp(
            *args, **{**kwargs, "dir": str(tmp_path), "delete": False}
        )

    monkeypatch.setattr(
        uploads_mod.tempfile, "NamedTemporaryFile", fake_named_temp
    )
    path = save_upload_to_temp(io.BytesIO(b"x" * 10), ".txt", 10)
    try:
        with open(path, "rb") as handle:
            assert handle.read() == b"x" * 10
    finally:
        os.remove(path)


# ===========四、检索限流==========
def test_search_rate_limit_returns_429_envelope(monkeypatch, search_stub) -> None:
    """开启限流后同一调用方第三分钟内第三次请求返回 429 与 Retry-After。"""
    monkeypatch.setattr(admin_mod.config, "SEARCH_RATE_LIMIT_PER_MINUTE", 2)
    client = _admin_client(monkeypatch, search_key="search-key")
    body = {"query": "冷链要求"}
    headers = _auth("search-key")

    first = client.post("/api/search/knowledge", json=body, headers=headers)
    second = client.post("/api/search/knowledge", json=body, headers=headers)
    third = client.post("/api/search/knowledge", json=body, headers=headers)

    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429
    assert third.json()["code"] == 429
    assert int(third.headers["Retry-After"]) >= 1
    assert len(search_stub) == 2


def test_rate_limit_disabled_by_default(monkeypatch, search_stub) -> None:
    """限流为 0 时连续请求不受限制。"""
    monkeypatch.setattr(admin_mod.config, "SEARCH_RATE_LIMIT_PER_MINUTE", 0)
    client = _admin_client(monkeypatch, search_key="search-key")
    headers = _auth("search-key")
    for _ in range(5):
        response = client.post(
            "/api/search/knowledge", json={"query": "q"}, headers=headers
        )
        assert response.status_code == 200
