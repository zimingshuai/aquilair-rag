"""验证安全边界：管理鉴权 fail-closed 与文档上传大小上限。

主要 Input：经 TestClient 构造的管理请求、上传请求与上传落盘辅助。
主要 Output：401/413 信封响应、存储投递边界与临时文件清理结果。

隔离策略：账本、对象存储与同步触发全部替换为替身，不连接真实
Milvus/MinIO。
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


def _admin_client(monkeypatch, admin_key="admin-key") -> TestClient:
    """构造管理应用客户端并固定管理密钥。

    Args:
        monkeypatch: pytest 属性替换工具。
        admin_key: 本组用例使用的管理密钥。
    Returns:
        已就绪的管理应用测试客户端。
    """
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", admin_key)
    return TestClient(create_admin_app())


def _auth(token: str) -> dict:
    """构造 Bearer 鉴权头。

    Args:
        token: Bearer 凭据。
    Returns:
        头字典。
    """
    return {"Authorization": f"Bearer {token}"}


def test_management_key_missing_fails_closed(monkeypatch) -> None:
    """管理密钥为空时管理端点拒绝请求并提示补配变量。"""
    client = _admin_client(monkeypatch, admin_key="")
    response = client.get("/api/kb/kb-x/documents", headers=_auth("any"))
    assert response.status_code == 401
    assert "RAG_ADMIN_API_KEY" in response.json()["message"]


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
    client = _admin_client(monkeypatch)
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
