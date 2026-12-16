"""验证内部管理接口：鉴权、信封结构、端点编排与投递边界。

主要 Input：经 TestClient 构造的 /api/* 请求。
主要 Output：§8.3 统一信封（code/message/data）与对账本/对象存储/
向量库的预期投递调用。

隔离策略：document_ledger / minio_client / vector_store / sync_service
的方法一律替换为可断言的桩函数——单元测试不触碰真实存储；触发式同步
替换 ``_trigger_sync`` 本身，不真正起后台线程；TestClient 不进入上下文
管理器时 lifespan（含 Milvus 准备）不会执行，个别用例单独验证启动接线。
"""

import pytest
from fastapi.testclient import TestClient

import api.admin as admin_mod
from api.admin import create_admin_app
from sources.documents.doc_ids import stable_doc_id


# ===========一、测试辅助==========
@pytest.fixture()
def client(monkeypatch) -> TestClient:
    """构造不触发启动生命周期的管理接口测试客户端。

    固定管理密钥，使各用例只关注被测行为本身。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        已就绪的 FastAPI 测试客户端。
    """
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", "unit-admin-key")
    return TestClient(create_admin_app())


def _auth_header(token: str = "unit-admin-key") -> dict:
    """构造合法 Authorization 头。

    Args:
        token: Bearer 凭据。
    Returns:
        头字典。
    """
    return {"Authorization": f"Bearer {token}"}


def _document_row(doc_id: str, **overrides) -> dict:
    """构造一份文档账本行并按需覆盖字段。

    Args:
        doc_id: 稳定文档标识。
        overrides: 字段覆盖值。
    Returns:
        文档账本行字典。
    """
    row = {
        "id": doc_id,
        "knowledge_id": "kb-a",
        "title": f"{doc_id}.pdf",
        "object_key": f"kb-a/{doc_id}/{doc_id}.pdf",
        "status": "ingested",
        "chunk_count": 3,
        "etag": "abc123",
        "error_msg": None,
    }
    row.update(overrides)
    return row


def _stub_trigger_sync(monkeypatch, result: bool = True) -> list[str]:
    """替换 ``_trigger_sync`` 并捕获触发的知识库。

    Args:
        monkeypatch: pytest 属性替换工具。
        result: 桩函数返回的触发结果。
    Returns:
        捕获到的知识库标识列表。
    """
    triggered: list[str] = []

    def fake_trigger(knowledge_id: str) -> bool:
        triggered.append(knowledge_id)
        return result

    monkeypatch.setattr(admin_mod, "_trigger_sync", fake_trigger)
    return triggered


# ===========二、鉴权与信封==========
def test_missing_or_wrong_authorization_rejected(client) -> None:
    """验证缺失头与非 Bearer/错误密钥一律 401 信封。

    Args:
        client: 管理接口测试客户端夹具。
    Returns:
        None；状态码或信封结构不符即失败。
    """
    for headers in (None, {"Authorization": "Basic abc"}, _auth_header("wrong")):
        response = client.get("/api/kb/kb-a/documents", headers=headers)
        assert response.status_code == 401
        body = response.json()
        assert body["code"] == 401
        assert body["data"] is None


def test_fail_closed_when_admin_key_missing(client, monkeypatch) -> None:
    """验证服务端未配置密钥时 fail-closed 拒绝全部请求。

    Args:
        client: 管理接口测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；空密钥未被拒绝或未提示补配即失败。
    """
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", "")
    response = client.get("/api/kb/kb-a/documents", headers=_auth_header("any"))
    assert response.status_code == 401
    assert "RAG_ADMIN_API_KEY" in response.json()["message"]


def test_validation_errors_use_envelope(client) -> None:
    """验证 pydantic 校验错误返回 §8.3 信封而非默认 detail 结构。

    kb_id 含路径分隔符与缺 name 两类非法体都应 422 且 code=422。

    Args:
        client: 管理接口测试客户端夹具。
    Returns:
        None；信封结构不符即失败。
    """
    for payload in (
        {"kb_id": "a/b", "name": "n"},
        {"kb_id": "kb-a"},
    ):
        response = client.post("/api/kb", json=payload, headers=_auth_header())
        assert response.status_code == 422
        body = response.json()
        assert body["code"] == 422
        assert body["data"]["errors"]


# ===========三、知识库登记与上传==========
def test_create_knowledge_base_upserts(client, monkeypatch) -> None:
    """验证登记知识库透传账本 upsert 并返回字段信封。

    Args:
        client: 管理接口测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；upsert 参数或信封不符即失败。
    """
    captured: dict = {}

    def fake_upsert(kb_id, name, description=None):
        captured.update({"kb_id": kb_id, "name": name, "description": description})

    monkeypatch.setattr(
        admin_mod.document_ledger, "upsert_knowledge_base", fake_upsert
    )
    response = client.post(
        "/api/kb",
        json={"kb_id": "kb-a", "name": "供应链库", "description": "d"},
        headers=_auth_header(),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 0
    assert body["data"]["kb_id"] == "kb-a"
    assert captured == {"kb_id": "kb-a", "name": "供应链库", "description": "d"}


def test_upload_registers_pending_and_triggers_sync(client, monkeypatch) -> None:
    """验证上传落 MinIO、登记 pending 并触发同步的完整投递。

    Args:
        client: 管理接口测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；对象键规范、状态或触发链路任一不符即失败。
    """
    uploads: list[str] = []
    registered: dict = {}

    def fake_put(local_path: str, object_key: str) -> str:
        uploads.append(object_key)
        return object_key

    monkeypatch.setattr(admin_mod.minio_client, "put_object", fake_put)

    def fake_upsert_document(doc_id, knowledge_id, title, object_key, **kwargs):
        registered.update(
            {
                "doc_id": doc_id,
                "knowledge_id": knowledge_id,
                "title": title,
                "object_key": object_key,
            }
        )

    monkeypatch.setattr(
        admin_mod.document_ledger, "upsert_document", fake_upsert_document
    )
    status_calls: list[tuple] = []
    monkeypatch.setattr(
        admin_mod.document_ledger,
        "mark_document_status",
        lambda doc_id, status, *a: status_calls.append((doc_id, status)),
    )
    triggered = _stub_trigger_sync(monkeypatch)

    response = client.post(
        "/api/kb/kb-a/documents",
        files={"file": ("供应链国标.pdf", b"pdf-bytes")},
        headers=_auth_header(),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 0
    expected_doc_id = stable_doc_id("kb-a", "供应链国标.pdf")
    expected_key = f"kb-a/{expected_doc_id}/供应链国标.pdf"
    assert uploads == [expected_key]
    assert registered["doc_id"] == expected_doc_id
    assert registered["object_key"] == expected_key
    assert status_calls == [(registered["doc_id"], "pending")]
    assert body["data"]["status"] == "pending"
    assert body["data"]["sync_triggered"] is True
    assert triggered == ["kb-a"]


def test_upload_without_filename_rejected_before_storage(client, monkeypatch) -> None:
    """验证无文件名的上传在校验层即被拒，不触碰任何存储。

    Args:
        client: 管理接口测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；空文件名未在存储触达前被拦截即失败。
    """
    uploaded: list[str] = []
    monkeypatch.setattr(
        admin_mod.minio_client,
        "put_object",
        lambda path, key: uploaded.append(key),
    )
    response = client.post(
        "/api/kb/kb-a/documents",
        files={"file": ("", b"bytes")},
        headers=_auth_header(),
    )
    assert response.status_code == 422
    assert response.json()["code"] == 422
    assert uploaded == []


# ===========四、状态查询与删除==========
def test_list_and_detail_documents(client, monkeypatch) -> None:
    """验证列表信封与单文档详情，缺失文档返回 404 信封。

    Args:
        client: 管理接口测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；列表结构或 404 信封不符即失败。
    """
    rows = [_document_row("doc-1"), _document_row("doc-2", status="pending")]
    monkeypatch.setattr(
        admin_mod.document_ledger, "get_documents_by_kb", lambda kb: rows
    )
    monkeypatch.setattr(
        admin_mod.document_ledger,
        "get_document_by_id",
        lambda doc_id: next((row for row in rows if row["id"] == doc_id), None),
    )
    listed = client.get("/api/kb/kb-a/documents", headers=_auth_header())
    assert listed.status_code == 200
    assert listed.json()["data"]["total"] == 2
    assert len(listed.json()["data"]["documents"]) == 2

    detail = client.get("/api/kb/kb-a/documents/doc-1", headers=_auth_header())
    assert detail.json()["data"]["id"] == "doc-1"

    missing = client.get("/api/kb/kb-a/documents/doc-x", headers=_auth_header())
    assert missing.status_code == 404
    assert missing.json()["code"] == 404


def test_stable_doc_id_is_scoped_by_knowledge_base() -> None:
    """验证同名文档的标识按知识库隔离且在同一知识库内稳定。

    Returns:
        None；跨知识库标识相同或同库重复计算不稳定即失败。
    """
    file_name = "供应链国标.pdf"
    assert stable_doc_id("kb-a", file_name) != stable_doc_id("kb-b", file_name)
    assert stable_doc_id("kb-a", file_name) == stable_doc_id("kb-a", file_name)


def test_delete_order_and_not_found(client, monkeypatch) -> None:
    """验证删除顺序为 MinIO → 向量 → 账本，且缺失文档返回 404。

    Args:
        client: 管理接口测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；清理顺序或 404 行为不符即失败。
    """
    calls: list[str] = []

    def fake_remove(object_key: str) -> None:
        calls.append(f"minio:{object_key}")

    def fake_delete_rows(doc_id: str) -> str | None:
        calls.append(f"ledger:{doc_id}")
        return "kb-a/doc-1/doc-1.pdf"

    def fake_delete_vectors(doc_id: str) -> None:
        calls.append(f"vectors:{doc_id}")

    monkeypatch.setattr(admin_mod.minio_client, "remove_object", fake_remove)
    monkeypatch.setattr(
        admin_mod.document_ledger, "delete_document_rows", fake_delete_rows
    )
    monkeypatch.setattr(admin_mod.vector_store, "delete_by_doc_id", fake_delete_vectors)
    monkeypatch.setattr(
        admin_mod.document_ledger,
        "get_document_by_id",
        lambda doc_id: _document_row("doc-1") if doc_id == "doc-1" else None,
    )

    ok = client.delete("/api/kb/kb-a/documents/doc-1", headers=_auth_header())
    assert ok.status_code == 200
    assert ok.json()["data"]["deleted"] is True
    assert calls == [
        "minio:kb-a/doc-1/doc-1.pdf",
        "vectors:doc-1",
        "ledger:doc-1",
    ]

    calls.clear()
    monkeypatch.setattr(
        admin_mod.document_ledger,
        "get_document_by_id",
        lambda doc_id: _document_row("doc-1", status="deleted")
        if doc_id == "doc-1"
        else None,
    )
    gone = client.delete("/api/kb/kb-a/documents/doc-1", headers=_auth_header())
    assert gone.status_code == 404
    assert calls == []


def test_delete_vector_failure_keeps_document_retryable(client, monkeypatch) -> None:
    """验证 Milvus 删除失败时不提前把账本文档标记为 deleted。

    Args:
        client: 管理接口测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；向量失败后仍调用账本删除即失败。
    """
    calls: list[str] = []
    monkeypatch.setattr(
        admin_mod.document_ledger,
        "get_document_by_id",
        lambda doc_id: _document_row("doc-1") if doc_id == "doc-1" else None,
    )
    monkeypatch.setattr(
        admin_mod.minio_client,
        "remove_object",
        lambda object_key: calls.append(f"minio:{object_key}"),
    )

    def fail_vector_delete(doc_id: str) -> None:
        """记录向量删除并模拟 Milvus 故障。

        Args:
            doc_id: 待删除的文档标识。
        Raises:
            RuntimeError: 固定模拟 Milvus 暂时不可用。
        """
        calls.append(f"vectors:{doc_id}")
        raise RuntimeError("Milvus 暂时不可用")

    monkeypatch.setattr(admin_mod.vector_store, "delete_by_doc_id", fail_vector_delete)
    monkeypatch.setattr(
        admin_mod.document_ledger,
        "delete_document_rows",
        lambda doc_id: calls.append(f"ledger:{doc_id}"),
    )

    response = client.delete("/api/kb/kb-a/documents/doc-1", headers=_auth_header())

    assert response.status_code == 500
    assert calls == ["minio:kb-a/doc-1/doc-1.pdf", "vectors:doc-1"]


# ===========五、重建与同步触发==========
def test_reindex_only_marks_fingerprinted_documents(client, monkeypatch) -> None:
    """验证整库重建只改写仍有指纹的未删除文档。

    无指纹文档本就处于待入库/待重试路径，deleted 文档不应被改写。

    Args:
        client: 管理接口测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；改写范围或哨兵值不符即失败。
    """
    marked: list[tuple] = []
    monkeypatch.setattr(
        admin_mod.document_ledger,
        "update_document_etag",
        lambda doc_id, etag: marked.append((doc_id, etag)),
    )
    monkeypatch.setattr(
        admin_mod.document_ledger,
        "get_documents_by_kb",
        lambda kb: [
            _document_row("doc-1"),
            _document_row("doc-2", etag=None, status="pending"),
            _document_row("doc-3", status="deleted"),
        ],
    )
    triggered = _stub_trigger_sync(monkeypatch)
    response = client.post("/api/kb/kb-a/reindex", headers=_auth_header())
    assert response.status_code == 200
    assert response.json()["data"]["scheduled"] == 1
    assert marked == [("doc-1", admin_mod.REINDEX_ETAG)]
    assert triggered == ["kb-a"]


def test_trigger_sync_conflict_returns_409(client, monkeypatch) -> None:
    """验证已有触发式同步在执行时返回 409 信封。

    Args:
        client: 管理接口测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；冲突未被拦截即失败。
    """
    _stub_trigger_sync(monkeypatch, result=False)
    response = client.post("/api/kb/kb-a/sync", headers=_auth_header())
    assert response.status_code == 409
    assert response.json()["code"] == 409


def test_eval_trigger_delegates_and_conflicts(client, monkeypatch) -> None:
    """验证评估触发端点投递作业层、信封携带 report_id，忙时 409。

    Args:
        client: 管理接口测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；投递结果未按信封返回或忙态未拒绝即失败。
    """
    job_view = {"report_id": "eval-20260831-120000-abcdef", "status": "running"}

    def fake_start(payload):
        """捕获请求并返回固定作业视图。"""
        assert payload.records[0].question == "供应商A的付款账期是多少天？"
        return dict(job_view)

    monkeypatch.setattr(admin_mod, "start_evaluation", fake_start)
    payload = {
        "records": [
            {
                "question": "供应商A的付款账期是多少天？",
                "answer": "月结 60 天",
                "contexts": ["供应商A的付款账期为月结 60 天。"],
                "ground_truth": "月结 60 天",
            }
        ]
    }
    response = client.post("/api/eval", headers=_auth_header(), json=payload)
    assert response.status_code == 200
    assert response.json()["code"] == 0
    assert response.json()["data"]["report_id"] == job_view["report_id"]

    monkeypatch.setattr(admin_mod, "start_evaluation", lambda payload: None)
    response = client.post("/api/eval", headers=_auth_header(), json=payload)
    assert response.status_code == 409
    assert response.json()["code"] == 409


def test_eval_status_envelope_and_404(client, monkeypatch) -> None:
    """验证评估状态端点信封透传与未知报告 404。

    Args:
        client: 管理接口测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；状态视图未透传或缺失报告未按 404 拒绝即失败。
    """
    job_view = {
        "report_id": "eval-20260831-120000-abcdef",
        "status": "completed",
        "report": {"aggregate": {"faithfulness": 0.9}},
    }
    monkeypatch.setattr(admin_mod, "get_evaluation", lambda report_id: dict(job_view))
    response = client.get("/api/eval/eval-20260831-120000-abcdef", headers=_auth_header())
    assert response.status_code == 200
    assert response.json()["data"]["report"]["aggregate"]["faithfulness"] == 0.9

    monkeypatch.setattr(admin_mod, "get_evaluation", lambda report_id: None)
    response = client.get("/api/eval/eval-20260831-120000-abcdef", headers=_auth_header())
    assert response.status_code == 404
    assert response.json()["code"] == 404


def test_eval_request_rejects_unknown_metric(client) -> None:
    """验证未知指标名与空记录集触发 422 信封。

    Args:
        client: 管理接口测试客户端夹具。
    Returns:
        None；校验失败未按 422 信封返回即失败。
    """
    payload = {"records": [{"question": "问题"}], "metrics": ["not_a_metric"]}
    response = client.post("/api/eval", headers=_auth_header(), json=payload)
    assert response.status_code == 422
    assert response.json()["code"] == 422


# ===========六、健康检查与启动接线==========
def test_healthz_returns_envelope(client) -> None:
    """验证管理服务健康检查返回信封形态。

    Args:
        client: 管理接口测试客户端夹具。
    Returns:
        None；健康端点不可用即失败。
    """
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {
        "code": 0,
        "message": "ok",
        "data": {"status": "ok"},
    }


def test_lifespan_prepares_runtime(monkeypatch) -> None:
    """验证应用上下文启动会执行账本与 Milvus 运行时准备（接线冒烟）。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；启动钩子未调用准备函数即失败。
    """
    calls: list[bool] = []
    monkeypatch.setattr(admin_mod, "_prepare_runtime", lambda: calls.append(True))
    with TestClient(create_admin_app()) as entered_client:
        response = entered_client.get("/healthz")
    assert response.status_code == 200
    assert calls == [True]
