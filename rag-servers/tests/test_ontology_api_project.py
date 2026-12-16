"""验证本体项目下线清理端点（DELETE /api/ontology/projects/{project_id}）。

主要 Input：经 TestClient 构造的 DELETE 请求（在用项目、已移除项目、
集合不存在、Milvus 故障）与记录调用参数的替身 store / ledger。
主要 Output：§8.3 统一信封——在用项目 409 拒绝、已移除项目 drop 元素
集合 + 删除账本模型行、集合不存在的幂等成功与故障 500 的断言结果。

隔离策略：``api.ontology._get_store`` / ``_get_ledger`` 替换为替身——
单元测试不触碰真实 Milvus；TestClient 不进入上下文管理器，lifespan
不会执行。
"""

import pytest
from fastapi.testclient import TestClient

import api.admin as admin_mod
import api.ontology as ontology_mod
from api.admin import create_admin_app
from ontology_api_fakes import (
    _StubLedger,
    _StubStore,
    _auth_header,
    _install_ledger,
    _install_store,
)


@pytest.fixture()
def client(monkeypatch) -> TestClient:
    """构造不触发启动生命周期的管理应用测试客户端（含本体路由）。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        已就绪的 FastAPI 测试客户端。
    """
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", "unit-admin-key")
    return TestClient(create_admin_app())


# REMOVED_PROJECT：已从配置移除的项目 ID（假值，不在真实 config.ini 内）。
REMOVED_PROJECT = "removed-project-id"


# ===========一、在用项目保护==========
def test_delete_in_use_project_returns_409(client, monkeypatch) -> None:
    """项目仍在配置 project_ids 内时 409 拒绝且不触发任何删除。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；在用项目被删除或状态码不符即失败。
    """
    store = _StubStore()
    ledger = _StubLedger()
    _install_store(monkeypatch, store)
    _install_ledger(monkeypatch, ledger)
    project_id = ontology_mod.ontology_config.PROJECT_ID  # 真实配置内的在用项目
    response = client.delete(
        f"/api/ontology/projects/{project_id}", headers=_auth_header()
    )
    assert response.status_code == 409
    body = response.json()
    assert body["code"] == 409
    assert "project_ids" in body["message"]
    assert project_id in body["message"]
    # 在用项目保护先行：store 与 ledger 都未被触达。
    assert store.drop_calls == []
    assert ledger.delete_model_calls == []


# ===========二、已移除项目清理==========
def test_delete_removed_project_drops_collection_and_ledger_row(client, monkeypatch) -> None:
    """已移除项目：drop 该项目元素集合并删除账本模型行，信封带回执。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；删除调用缺失、顺序错误或信封字段不符即失败。
    """
    store = _StubStore(dropped=True)
    ledger = _StubLedger()
    _install_store(monkeypatch, store)
    _install_ledger(monkeypatch, ledger)
    response = client.delete(
        f"/api/ontology/projects/{REMOVED_PROJECT}", headers=_auth_header()
    )
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 0
    assert body["data"]["project_id"] == REMOVED_PROJECT
    assert body["data"]["dropped_collection"] is True
    assert body["data"]["ledger_deleted"] is True
    # 先 drop 元素集合，再删账本模型行；都以待清理项目为键。
    assert store.drop_calls == [REMOVED_PROJECT]
    assert ledger.delete_model_calls == [REMOVED_PROJECT]


def test_delete_project_idempotent_when_collection_missing(client, monkeypatch) -> None:
    """元素集合不存在时幂等成功（dropped_collection=False）且账本行仍删除。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；幂等场景非 200 或字段语义不符即失败。
    """
    store = _StubStore(dropped=False)  # 集合本就不存在
    ledger = _StubLedger()
    _install_store(monkeypatch, store)
    _install_ledger(monkeypatch, ledger)
    response = client.delete(
        f"/api/ontology/projects/{REMOVED_PROJECT}", headers=_auth_header()
    )
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["dropped_collection"] is False
    assert data["ledger_deleted"] is True
    assert store.drop_calls == [REMOVED_PROJECT]
    assert ledger.delete_model_calls == [REMOVED_PROJECT]


def test_delete_project_failure_returns_500(client, monkeypatch, caplog) -> None:
    """Milvus 清理故障返回 500 信封并记录异常日志，不冒充成功。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
        caplog: pytest 日志捕获夹具。
    Returns:
        None；异常被吞或状态码不符即失败。
    """
    _install_store(monkeypatch, _StubStore(exc=RuntimeError("Milvus 不可用")))
    _install_ledger(monkeypatch, _StubLedger())
    response = client.delete(
        f"/api/ontology/projects/{REMOVED_PROJECT}", headers=_auth_header()
    )
    assert response.status_code == 500
    body = response.json()
    assert body["code"] == 500
    assert "请检查 Milvus 可用性" in body["message"]
    assert "====本体项目清理失败==" in caplog.text
