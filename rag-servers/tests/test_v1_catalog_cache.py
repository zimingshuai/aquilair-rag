"""验证 v1 知识库目录缓存的 TTL 兜底与同步 / 项目变更后的主动失效。

主要 Input：经 TestClient 构造的 /v1/knowledge-bases 与管理端点请求、假账本
与临时配置（不触碰仓库真实 config.ini）。
主要 Output：缓存命中 / 显式失效 / TTL 过期刷新、同步成功与失败收尾失效、
项目注册与删除路径调用失效的断言结果。
"""

import pytest

import api.admin as admin_mod
import api.ontology as ontology_mod
from api import v1_catalog, v1_deps
from base.config import OntologyConfig
from tests.v1_test_support import (
    PROJECT_A,
    PROJECT_B,
    build_v1_env,
    install_admin_key,
)
from ontology_api_fakes import _StubLedger, _StubStore


# ===========一、测试辅助==========
# REMOVED_PROJECT：不在配置内的待清理项目 ID（假值）。
REMOVED_PROJECT = "removed-project-id"


@pytest.fixture(autouse=True)
def _clean_catalog_cache():
    """每个用例前后清空目录缓存，避免全局缓存跨用例污染。"""
    v1_catalog.invalidate_catalog_cache()
    yield
    v1_catalog.invalidate_catalog_cache()


@pytest.fixture()
def env(monkeypatch):
    """构造隔离的 v1 测试环境。"""
    return build_v1_env(monkeypatch)


class _ImmediateThread:
    """线程替身：start 时同步执行 target（测试内等待后台同步完成）。"""

    def __init__(self, target=None, daemon=None, name=None):
        self.target = target

    def start(self) -> None:
        """立即执行目标闭包。"""
        self.target()


class _MutatingIndexer:
    """同步编排器替身：按预设修改账本模型行并可注入失败异常。"""

    def __init__(self, ledger, new_row: dict, exc: Exception | None = None):
        self.ledger = ledger        # 假账本（修改其模型行模拟同步结果）
        self.new_row = new_row      # 同步后写入的模型行
        self.exc = exc              # 非空时同步失败抛出

    def sync(self, force=False, project_ids=None):
        """更新账本模型行后返回汇总或抛出预设异常。"""
        self.ledger.models[0] = dict(self.new_row)
        if self.exc is not None:
            raise self.exc
        target = project_ids[0] if project_ids else PROJECT_A
        return {"model_id": target, "results": [{"model_id": target}], "failures": {}}


def _admin_headers(monkeypatch) -> dict:
    """同时启用管理端点与 v1 的管理密钥并返回认证头。"""
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", "unit-admin-key")
    return install_admin_key(monkeypatch, admin="unit-admin-key")


def _catalog_items(client, headers) -> dict[str, dict]:
    """请求 /v1/knowledge-bases 并返回 knowledge_id → 条目映射。"""
    response = client.get("/v1/knowledge-bases", headers=headers)
    assert response.status_code == 200
    return {
        item["knowledge_id"]: item
        for item in response.json()["data"]["knowledge_bases"]
    }


def _model_row(**overrides) -> dict:
    """构造假账本的模型行（覆盖指定字段）。"""
    row = {
        "id": PROJECT_A,
        "name": "项目 A",
        "status": "ingested",
        "element_count": 3,
        "revision": 7,
        "updated_at": "2026-01-03T00:00:00Z",
    }
    row.update(overrides)
    return row


def _temp_config(monkeypatch, tmp_path, project_ids: str) -> OntologyConfig:
    """写出临时本体配置并注入管理模块与 v1 目录共用配置对象。"""
    path = tmp_path / "config.ini"
    path.write_text(
        "[logger]\nlog_dir = logs\n[ontology]\n"
        "platform_base_url = https://ontology-mock.example.com/metadata\n"
        f"project_ids = {project_ids}\n"
        "indexed_element_types = rule,action,function\n"
        "database_name = ontology_db_test\n"
        "collection_prefix = test_elements\n",
        encoding="utf-8",
    )
    config = OntologyConfig(str(path))
    monkeypatch.setattr(ontology_mod, "ontology_config", config)
    monkeypatch.setattr(v1_deps, "ontology_config", config)
    return config


def _wrap_invalidate(monkeypatch) -> list[int]:
    """包装 invalidate_catalog_cache 记录调用次数（仍执行原始失效）。"""
    calls: list[int] = []
    original = v1_catalog.invalidate_catalog_cache

    def _spy() -> None:
        calls.append(1)
        original()

    monkeypatch.setattr(v1_catalog, "invalidate_catalog_cache", _spy)
    return calls


# ===========二、缓存命中、显式失效与 TTL 兜底==========
def test_catalog_cache_hit_invalidate_and_ttl_fallback(env, monkeypatch) -> None:
    """缓存命中返回旧结果；显式失效立即刷新；超过 TTL 后自动刷新。"""
    headers = _admin_headers(env.monkeypatch)
    clock = {"now": 100.0}
    monkeypatch.setattr(v1_catalog.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(v1_catalog._config, "CATALOG_CACHE_TTL_SECONDS", 5.0)
    key = f"ontology:{PROJECT_A}"
    assert _catalog_items(env.client, headers)[key]["stats"]["revision"] == 7
    # 未失效且未过 TTL：命中缓存（看不到账本变化）。
    env.ontology_ledger.models[0] = _model_row(revision=99)
    assert _catalog_items(env.client, headers)[key]["stats"]["revision"] == 7
    # 显式失效：立即读取新状态并重新写缓存。
    v1_catalog.invalidate_catalog_cache()
    assert _catalog_items(env.client, headers)[key]["stats"]["revision"] == 99
    # 再过 TTL 兜底：TTL 内旧值，超过后自动刷新。
    env.ontology_ledger.models[0] = _model_row(revision=100)
    assert _catalog_items(env.client, headers)[key]["stats"]["revision"] == 99
    clock["now"] += 6.0
    assert _catalog_items(env.client, headers)[key]["stats"]["revision"] == 100


# ===========三、同步收尾失效==========
def test_sync_success_invalidates_catalog_cache(env, monkeypatch) -> None:
    """后台同步成功后目录立即反映新修订号、元素数与更新时间。"""
    headers = _admin_headers(env.monkeypatch)
    monkeypatch.setattr(ontology_mod.threading, "Thread", _ImmediateThread)
    key = f"ontology:{PROJECT_A}"
    assert _catalog_items(env.client, headers)[key]["stats"]["revision"] == 7
    new_row = _model_row(
        revision=12,
        element_count=8,
        updated_at="2026-01-04T00:00:00Z",
    )
    indexer = _MutatingIndexer(env.ontology_ledger, new_row)
    monkeypatch.setattr(ontology_mod, "_get_indexer", lambda: indexer)
    response = env.client.post("/api/ontology/sync", headers=headers)
    assert response.status_code == 200
    item = _catalog_items(env.client, headers)[key]
    assert item["stats"] == {"element_count": 8, "revision": 12}
    assert item["updated_at"] == "2026-01-04T00:00:00Z"


def test_sync_failure_invalidates_catalog_cache(env, monkeypatch) -> None:
    """后台同步失败时同样失效目录缓存，失败状态立即对目录可见且锁已释放。"""
    headers = _admin_headers(env.monkeypatch)
    monkeypatch.setattr(ontology_mod.threading, "Thread", _ImmediateThread)
    key = f"ontology:{PROJECT_A}"
    assert _catalog_items(env.client, headers)[key]["status"] == "ingested"
    failed_row = _model_row(status="failed", error_msg="同步失败")
    indexer = _MutatingIndexer(env.ontology_ledger, failed_row, exc=RuntimeError("同步失败"))
    monkeypatch.setattr(ontology_mod, "_get_indexer", lambda: indexer)
    response = env.client.post("/api/ontology/sync", headers=headers)
    assert response.status_code == 200
    assert _catalog_items(env.client, headers)[key]["status"] == "failed"
    assert ontology_mod._ONTOLOGY_SYNC_LOCK.acquire(blocking=False)
    ontology_mod._ONTOLOGY_SYNC_LOCK.release()


# ===========四、项目注册 / 删除路径失效==========
def test_register_project_invalidates_catalog_cache(env, monkeypatch, tmp_path) -> None:
    """项目注册写入配置后显式失效目录缓存，新项目出现在目录中。"""
    headers = _admin_headers(env.monkeypatch)
    _temp_config(monkeypatch, tmp_path, PROJECT_A)
    monkeypatch.setattr(ontology_mod.threading, "Thread", _ImmediateThread)
    monkeypatch.setattr(
        ontology_mod,
        "_get_indexer",
        lambda: _MutatingIndexer(env.ontology_ledger, _model_row()),
    )
    calls = _wrap_invalidate(monkeypatch)
    assert list(_catalog_items(env.client, headers)) == [f"ontology:{PROJECT_A}"]
    response = env.client.post(
        "/api/ontology/projects", headers=headers, json={"project_id": PROJECT_B}
    )
    assert response.status_code == 200
    # 注册路径与后台同步收尾各失效一次。
    assert len(calls) == 2
    ids = list(_catalog_items(env.client, headers))
    assert ids == [f"ontology:{PROJECT_A}", f"ontology:{PROJECT_B}"]


def test_delete_project_invalidates_catalog_cache(env, monkeypatch) -> None:
    """项目清理成功后显式失效目录缓存。"""
    headers = _admin_headers(env.monkeypatch)
    store = _StubStore(dropped=True)
    ledger = _StubLedger()
    monkeypatch.setattr(ontology_mod, "_get_store", lambda: store)
    monkeypatch.setattr(ontology_mod, "_get_ledger", lambda: ledger)
    calls = _wrap_invalidate(monkeypatch)
    response = env.client.delete(
        f"/api/ontology/projects/{REMOVED_PROJECT}", headers=headers
    )
    assert response.status_code == 200
    assert len(calls) == 1
    assert store.drop_calls == [REMOVED_PROJECT]
    assert ledger.delete_model_calls == [REMOVED_PROJECT]
