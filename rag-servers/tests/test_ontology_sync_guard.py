"""验证同步期间检索拒绝、状态释放、崩溃恢复与多项目隔离。

主要 Input：注入替身的 ``OntologyRetriever`` / ``OntologyIndexer``、同步
状态模块与 ``api.admin._prepare_runtime`` 的替身账本行。
主要 Output：同步中 search/list/get 明确抛错的断言、同步成功/失败/跳过
后 active 释放的断言、启动期 syncing 行恢复阻断与 ingested/failed 不阻断
的断言结果。

全部依赖为进程内替身：不连接真实 Milvus / 向量服务 / 本体平台。
"""

from types import SimpleNamespace

import pytest

import api.admin as admin_mod
from ingestion.ontology.snapshot_hash import compute_snapshot_hash
from ingestion.ontology.sync_state import (
    is_active,
    mark_blocked,
    mark_finished,
    mark_started,
)
from ontology_fixtures import sample_model
from ontology_indexer_fakes import MOCK_PROJECT_ID, FakeStack, _make
from test_ontology_retriever import (
    MOCK_PROJECT_ID_2,
    FakeEmbedder,
    FakeLedger,
    FakeStore,
    _retriever,
)
from vector_store.ontology_ledger import (
    ONTOLOGY_STATUS_FAILED,
    ONTOLOGY_STATUS_INGESTED,
    ONTOLOGY_STATUS_SYNCING,
)


# ===========一、检索侧拒绝同步中的项目==========
def test_search_rejects_syncing_project_before_encoding_or_milvus(tmp_path) -> None:
    """同步中 search 抛明确 RuntimeError，且不触达编码、存储与检索服务。"""
    embedder = FakeEmbedder()
    store = FakeStore()
    retriever = _retriever(tmp_path, store=store, embedder=embedder)
    mark_started(MOCK_PROJECT_ID)
    try:
        with pytest.raises(RuntimeError, match=MOCK_PROJECT_ID) as excinfo:
            retriever.search("查询", project_id=MOCK_PROJECT_ID)
    finally:
        mark_finished(MOCK_PROJECT_ID)
    assert "正在同步" in str(excinfo.value)
    assert embedder.texts is None
    assert retriever.retrieval_service.args is None
    assert store.ensure_calls == 0


def test_list_and_get_reject_syncing_project_before_storage(tmp_path) -> None:
    """同步中 list_elements / get_element 抛错，且不触达集合准备与账本。"""
    store = FakeStore()
    ledger = FakeLedger(rows=[], element={"id": "x"})
    retriever = _retriever(tmp_path, store=store, ledger=ledger)
    mark_started(MOCK_PROJECT_ID)
    try:
        with pytest.raises(RuntimeError, match=MOCK_PROJECT_ID) as list_exc:
            retriever.list_elements(project_id=MOCK_PROJECT_ID)
        with pytest.raises(RuntimeError, match=MOCK_PROJECT_ID) as get_exc:
            retriever.get_element("REF_A", project_id=MOCK_PROJECT_ID)
    finally:
        mark_finished(MOCK_PROJECT_ID)
    assert "正在同步" in str(list_exc.value)
    assert "正在同步" in str(get_exc.value)
    assert store.ensure_calls == 0
    assert ledger.list_args is None
    assert ledger.get_args is None


def test_all_projects_queries_reject_when_any_project_syncing(tmp_path) -> None:
    """project_id=None 的全项目查询在任一项目同步中时同样拒绝。"""
    store = FakeStore()
    ledger = FakeLedger(rows=[], element={"id": "x"})
    retriever = _retriever(
        tmp_path,
        store=store,
        ledger=ledger,
        project_ids=f"{MOCK_PROJECT_ID},{MOCK_PROJECT_ID_2}",
    )
    mark_started(MOCK_PROJECT_ID_2)
    try:
        with pytest.raises(RuntimeError, match=MOCK_PROJECT_ID_2):
            retriever.list_elements()
        with pytest.raises(RuntimeError, match=MOCK_PROJECT_ID_2):
            retriever.get_element("REF_A")
    finally:
        mark_finished(MOCK_PROJECT_ID_2)
    assert store.ensure_calls == 0
    assert ledger.list_args is None
    assert ledger.get_args is None


def test_syncing_project_does_not_block_other_project_search(tmp_path) -> None:
    """单项目同步中只阻断该项目，其他项目检索保持可用。"""
    store = FakeStore()
    embedder = FakeEmbedder()
    retriever = _retriever(
        tmp_path,
        store=store,
        embedder=embedder,
        project_ids=f"{MOCK_PROJECT_ID},{MOCK_PROJECT_ID_2}",
    )
    mark_started(MOCK_PROJECT_ID)
    try:
        with pytest.raises(RuntimeError, match=MOCK_PROJECT_ID):
            retriever.search("查询", project_id=MOCK_PROJECT_ID)
        records = retriever.search("查询", project_id=MOCK_PROJECT_ID_2)
    finally:
        mark_finished(MOCK_PROJECT_ID)
    assert records == []
    assert embedder.texts == ["查询"]
    assert retriever.retrieval_service.args["target"].collection_name == store.collection_name_for(
        MOCK_PROJECT_ID_2
    )


# ===========二、索引器注册与释放状态==========
def test_indexer_marks_active_during_sync_and_releases_on_success(tmp_path) -> None:
    """验证同步执行期间项目为 active，成功后释放。"""
    observed: list[bool] = []

    def _observe() -> None:
        """fetch 回调中记录项目当前同步状态。"""
        observed.append(is_active(MOCK_PROJECT_ID))

    stack = FakeStack(after_call=_observe)
    _, indexer = _make(tmp_path, stack)
    assert is_active(MOCK_PROJECT_ID) is False
    indexer.sync()
    assert observed == [True]
    assert is_active(MOCK_PROJECT_ID) is False


def test_indexer_releases_state_after_failure(tmp_path) -> None:
    """验证同步失败抛出后仍释放 active 状态（finally 路径）。"""
    stack = FakeStack(encode_error=RuntimeError("编码服务不可用"))
    _, indexer = _make(tmp_path, stack)
    with pytest.raises(RuntimeError, match="编码服务不可用"):
        indexer.sync()
    assert is_active(MOCK_PROJECT_ID) is False


def test_indexer_releases_state_after_skipped_sync(tmp_path) -> None:
    """验证跳过分支也短暂注册 active 并在结束时释放。"""
    data = sample_model()
    unchanged_row = {
        "id": MOCK_PROJECT_ID,
        "status": ONTOLOGY_STATUS_INGESTED,
        "content_hash": compute_snapshot_hash(data),
        "revision": 7,
        "element_count": 0,
    }
    observed: list[bool] = []

    def _observe() -> None:
        """fetch 回调中记录项目当前同步状态。"""
        observed.append(is_active(MOCK_PROJECT_ID))

    stack = FakeStack(model_row=unchanged_row, after_call=_observe)
    _, indexer = _make(tmp_path, stack)
    result = indexer.sync()
    assert result["skipped"] is True
    assert observed == [True]
    assert is_active(MOCK_PROJECT_ID) is False


def test_multi_project_sync_state_is_per_project(tmp_path) -> None:
    """验证多项目同步时 active 状态按项目独立注册且最终全部释放。"""
    project_b = MOCK_PROJECT_ID_2
    observed: list[tuple[bool, bool]] = []

    def _observe() -> None:
        """fetch 回调中记录两个项目的 active 快照。"""
        observed.append((is_active(MOCK_PROJECT_ID), is_active(project_b)))
    elements_a = [{
        "id": f"{MOCK_PROJECT_ID}:action:a",
        "model_id": MOCK_PROJECT_ID,
        "element_type": "action",
        "ref_code": "a",
        "name": "元素_a",
        "enabled": True,
        "parent_id": f"{MOCK_PROJECT_ID}:action:a",
        "search_text": "检索文本_a",
        "payload": {"ref": "a"},
        "content_hash": "hash_a",
    }]
    elements_b = [{
        "id": f"{project_b}:action:b",
        "model_id": project_b,
        "element_type": "action",
        "ref_code": "b",
        "name": "元素_b",
        "enabled": True,
        "parent_id": f"{project_b}:action:b",
        "search_text": "检索文本_b",
        "payload": {"ref": "b"},
        "content_hash": "hash_b",
    }]
    stack = FakeStack(
        elements_by_project={MOCK_PROJECT_ID: elements_a, project_b: elements_b},
        after_call=_observe,
    )
    _, indexer = _make(
        tmp_path, stack, project_ids=f"{MOCK_PROJECT_ID},{project_b}"
    )
    indexer.sync()
    assert observed == [(True, False), (False, True)]
    assert is_active(MOCK_PROJECT_ID) is False
    assert is_active(project_b) is False


# ===========三、启动期崩溃恢复==========
class _StartupLedgerFake:
    """启动期账本替身：提供 ensure_collection 与预设 list_models 行。"""

    rows: list[dict] = []

    def ensure_collection(self) -> None:
        """集合就绪（无副作用）。"""

    def list_models(self) -> list[dict]:
        """返回预设账本模型行。"""
        return list(self.rows)


class _StartupStoreFake:
    """启动期存储替身：记录 ensure_collection 的项目并返回自身。"""

    ensured: list[str] = []

    @classmethod
    def from_config(cls, config):
        """统一构造入口（返回替身实例）。"""
        return cls()

    def ensure_collection(self, project_id: str) -> None:
        """记录集合就绪项目。"""
        self.ensured.append(project_id)


def test_startup_restores_syncing_and_failed_projects_as_active(monkeypatch) -> None:
    """启动期读取账本：syncing 与 failed 行都标记 blocked，ingested 不阻断。"""
    rows = [
        {"id": "project-syncing", "status": ONTOLOGY_STATUS_SYNCING},
        {"id": "project-ingested", "status": ONTOLOGY_STATUS_INGESTED},
        {"id": "project-failed", "status": ONTOLOGY_STATUS_FAILED},
    ]
    ledger = _StartupLedgerFake()
    ledger.rows = rows
    store = _StartupStoreFake()
    store.ensured = []
    monkeypatch.setattr(admin_mod, "OntologyLedger", lambda: ledger)
    monkeypatch.setattr(admin_mod, "OntologyStore", store)
    monkeypatch.setattr(admin_mod, "ontology_config", SimpleNamespace(PROJECT_IDS=()))
    monkeypatch.setattr(admin_mod, "_check_token_expiry_now", lambda: None)
    try:
        admin_mod._prepare_runtime()
        assert is_active("project-syncing") is True
        assert is_active("project-ingested") is False
        assert is_active("project-failed") is True
    finally:
        mark_finished("project-syncing")
        mark_finished("project-failed")
    assert is_active("project-syncing") is False
    assert is_active("project-failed") is False


# ===========四、写入阶段失败阻断与恢复==========
@pytest.mark.parametrize(
    "stack",
    [
        FakeStack(upsert_error=RuntimeError("写入失败")),
        FakeStack(delete_error=RuntimeError("清理失败")),
        FakeStack(replace_error=RuntimeError("账本失败")),
    ],
    ids=["upsert", "delete_stale", "replace_model"],
)
def test_write_phase_failure_blocks_retrieval_until_success(tmp_path, stack) -> None:
    """写入/清理/账本任一阶段失败后项目保持 blocked，检索明确拒绝。"""
    _, indexer = _make(tmp_path, stack)
    try:
        with pytest.raises(RuntimeError):
            indexer.sync()
        assert is_active(MOCK_PROJECT_ID) is True
        retriever = _retriever(tmp_path)
        with pytest.raises(RuntimeError, match="上次同步失败待重建") as excinfo:
            retriever.search("查询", project_id=MOCK_PROJECT_ID)
        assert MOCK_PROJECT_ID in str(excinfo.value)
    finally:
        mark_finished(MOCK_PROJECT_ID)
    assert is_active(MOCK_PROJECT_ID) is False


@pytest.mark.parametrize(
    "stack",
    [
        FakeStack(client_error=RuntimeError("拉取失败")),
        FakeStack(ensure_error=RuntimeError("集合失败")),
        FakeStack(encode_error=RuntimeError("编码失败")),
    ],
    ids=["fetch", "ensure_collection", "encode"],
)
def test_pre_write_failure_does_not_block_retrieval(tmp_path, stack) -> None:
    """拉取/集合准备/编码失败时未写数据，不进入 blocked 状态。"""
    _, indexer = _make(tmp_path, stack)
    with pytest.raises(RuntimeError):
        indexer.sync()
    assert is_active(MOCK_PROJECT_ID) is False


def test_validation_failure_does_not_block_retrieval(tmp_path) -> None:
    """校验失败发生在写入前，不阻断后续检索。"""
    from ontology_indexer_fakes import _broken_model

    _, indexer = _make(tmp_path, FakeStack(data=_broken_model()))
    with pytest.raises(ValueError):
        indexer.sync()
    assert is_active(MOCK_PROJECT_ID) is False


def test_successful_sync_clears_blocked_state(tmp_path) -> None:
    """启动恢复/失败留下的 blocked 在下一次成功同步后解除。"""
    mark_blocked(MOCK_PROJECT_ID)
    assert is_active(MOCK_PROJECT_ID) is True
    _, indexer = _make(tmp_path)
    try:
        result = indexer.sync()
        assert result["skipped"] is False
        assert is_active(MOCK_PROJECT_ID) is False
    finally:
        mark_finished(MOCK_PROJECT_ID)


def test_sync_emits_progress_logs(tmp_path, caplog) -> None:
    """同步关键阶段输出定界中文进度日志（含项目、阶段与序号/总数）。"""
    caplog.set_level("INFO", logger="rag-servers")
    _, indexer = _make(tmp_path)
    indexer.sync()
    text = caplog.text
    assert "====本体同步进度==" in text
    assert f"项目 {MOCK_PROJECT_ID}" in text
    for stage in ("拉取完成（1/6）", "校验完成（2/6）", "编码批次（1/1）",
                  "写入完成（4/6）", "清理完成（5/6）", "账本完成（6/6）"):
        assert stage in text
