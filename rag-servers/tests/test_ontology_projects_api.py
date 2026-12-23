"""验证新项目注册端点 POST /api/ontology/projects：鉴权、校验、持久化与后台同步。

主要 Input：基于 tmp_path 临时 config.ini 的真实 ``OntologyConfig``、经
TestClient 构造的注册请求与记录 sync 参数的替身编排器。
主要 Output：200 注册回执与配置追加 / 共享配置刷新 / 后台按项目同步、
401 鉴权、400 参数校验、409 重复项目与同步锁占用、500 写配置失败的断言。

隔离策略：全部读写只针对 tmp_path 的临时 config.ini（绝不触碰仓库真实
config.ini）；后台线程替换为「start 只登记、run 手动执行」的同步替身；
TestClient 不进入上下文管理器，lifespan 不会执行。
"""

import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.admin as admin_mod
import api.ontology as ontology_mod
import base.ontology_config as ontology_config_mod
from api.admin import create_admin_app
from base import config as base_config
from base.config import Config, OntologyConfig
from ontology_api_fakes import _auth_header
from vector_store.schemas import MODEL_ID_MAX_LENGTH


# ===========一、测试常量与辅助==========
# MOCK_BASE_URL：测试用平台根地址（假值，非真实服务）。
MOCK_BASE_URL = "https://ontology-mock.example.com/metadata"
# PROJECT_A：临时配置内已存在的项目 ID（假值）。
PROJECT_A = "00000000-0000-0000-0000-000000000000"
# PROJECT_B / PROJECT_C：待注册的新项目 ID（假值）。
PROJECT_B = "11111111-1111-1111-1111-111111111111"
PROJECT_C = "22222222-2222-2222-2222-222222222222"
# REAL_THREAD：stub_thread 夹具替换 threading.Thread 前保留的真实线程类。
REAL_THREAD = threading.Thread


def _config_text(project_ids: str) -> str:
    """构造最小合法 config.ini 文本（含注释与其它段，用于写 tmp 文件）。

    Args:
        project_ids: ``project_ids`` 行取值。
    Returns:
        完整 INI 文本（LF 换行）。
    """
    return (
        "; 测试配置\n"
        "[logger]\n"
        "log_dir = logs\n"
        "[ontology]\n"
        f"platform_base_url = {MOCK_BASE_URL}\n"
        f"project_ids = {project_ids}\n"
        "indexed_element_types = rule,action,function\n"
        "database_name = ontology_db_test\n"
        "collection_prefix = elements_bm25\n"
    )


def _setup_config(monkeypatch, tmp_path) -> tuple[Path, OntologyConfig]:
    """写出临时配置并把本体模块的 ontology_config 替换为真实临时配置实例。

    Args:
        monkeypatch: pytest 属性替换工具。
        tmp_path: pytest 临时目录。
    Returns:
        (临时配置文件路径, 绑定该文件的 OntologyConfig 实例)。
    """
    path = tmp_path / "config.ini"
    path.write_bytes(_config_text(PROJECT_A).encode("utf-8"))
    config = OntologyConfig(str(path))
    monkeypatch.setattr(ontology_mod, "ontology_config", config)
    return path, config


class _RegisterStubIndexer:
    """OntologyIndexer 替身：记录 sync 的 force 与 project_ids 参数。"""

    def __init__(self, exc=None):
        """保存故障注入异常。

        Args:
            exc: 非空时 sync 抛出该异常（模拟同步失败）。
        """
        self.exc = exc          # 故障注入异常（None 表示正常）
        self.calls = []         # sync 收到的参数记录列表

    def sync(self, force=False, project_ids=None):
        """记录调用参数并按预设返回汇总字典或抛错。"""
        self.calls.append({"force": force, "project_ids": project_ids})
        if self.exc is not None:
            raise self.exc
        target = project_ids[0] if project_ids else PROJECT_A
        return {"model_id": target, "results": [{"model_id": target}], "failures": {}}


@pytest.fixture()
def client(monkeypatch) -> TestClient:
    """构造不触发启动生命周期的管理应用测试客户端。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        已就绪的 FastAPI 测试客户端。
    """
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", "unit-admin-key")
    return TestClient(create_admin_app())


@pytest.fixture()
def stub_thread(monkeypatch):
    """替换本体模块 threading.Thread 为同步替身并负责锁清理。

    Args:
        monkeypatch: pytest 属性替换工具。
    Yields:
        按触发顺序登记的替身线程列表。
    """
    created: list = []

    class _StubThread:
        """同步执行的线程替身：start 只登记，run 手动执行 target。"""

        def __init__(self, target=None, daemon=None, name=None):
            self.target = target             # 路由投递的后台同步目标闭包
            self.daemon, self.name = daemon, name  # 对齐 Thread 签名（未用）
            self.ran = False                 # 是否已手动执行过 target
            created.append(self)

        def start(self) -> None:
            """只登记启动事实，不执行同步目标。"""

        def run(self) -> None:
            """手动执行同步目标并标记已运行。"""
            self.ran = True
            self.target()

    monkeypatch.setattr(ontology_mod.threading, "Thread", _StubThread)
    yield created
    for thread in created:
        if not thread.ran:
            thread.run()


# ===========二、注册成功==========
def test_register_project_persists_config_refreshes_and_syncs(
    client, monkeypatch, tmp_path, stub_thread
) -> None:
    """注册成功：写回 tmp config.ini、刷新共享配置、后台按该项目同步且锁可复用。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
        tmp_path: pytest 临时目录。
        stub_thread: 同步线程替身夹具。
    Returns:
        None；配置、共享配置、线程或同步调用参数不符即失败。
    """
    path, config = _setup_config(monkeypatch, tmp_path)
    indexer = _RegisterStubIndexer()
    monkeypatch.setattr(ontology_mod, "_get_indexer", lambda: indexer)
    original = path.read_bytes().decode("utf-8")
    response = client.post(
        "/api/ontology/projects",
        headers=_auth_header(),
        json={"project_id": f" {PROJECT_B} "},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 0
    assert body["data"] == {
        "project_id": PROJECT_B,
        "registered": True,
        "force": False,
        "sync_triggered": True,
    }
    assert body["message"] == "新项目已注册并已在后台启动同步，可轮询模型状态端点获取进度"
    assert config.PROJECT_IDS == (PROJECT_A, PROJECT_B)
    assert path.read_bytes().decode("utf-8") == original.replace(
        f"project_ids = {PROJECT_A}\n",
        f"project_ids = {PROJECT_A},{PROJECT_B}\n",
    )
    assert len(stub_thread) == 1
    assert stub_thread[0].name == "ontology-project-sync"
    assert indexer.calls == []
    stub_thread[0].run()
    assert indexer.calls == [{"force": False, "project_ids": (PROJECT_B,)}]
    # 锁已释放：可再次注册（同时验证 force=True 透传）。
    second = client.post(
        "/api/ontology/projects",
        headers=_auth_header(),
        json={"project_id": PROJECT_C, "force": True},
    )
    assert second.status_code == 200
    assert second.json()["data"]["force"] is True
    assert config.PROJECT_IDS == (PROJECT_A, PROJECT_B, PROJECT_C)
    stub_thread[1].run()
    assert indexer.calls[1] == {"force": True, "project_ids": (PROJECT_C,)}


def test_register_background_sync_failure_logged_and_releases_lock(
    client, monkeypatch, tmp_path, stub_thread, caplog
) -> None:
    """后台同步异常只记日志，锁在 finally 中释放且不影响已返回的注册回执。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
        tmp_path: pytest 临时目录。
        stub_thread: 同步线程替身夹具。
        caplog: pytest 日志捕获夹具。
    Returns:
        None；锁未释放或异常未被捕获即失败。
    """
    _, config = _setup_config(monkeypatch, tmp_path)
    indexer = _RegisterStubIndexer(exc=RuntimeError("同步失败"))
    monkeypatch.setattr(ontology_mod, "_get_indexer", lambda: indexer)
    response = client.post(
        "/api/ontology/projects",
        headers=_auth_header(),
        json={"project_id": PROJECT_B},
    )
    assert response.status_code == 200
    stub_thread[0].run()
    assert indexer.calls == [{"force": False, "project_ids": (PROJECT_B,)}]
    assert "新项目注册同步失败" in caplog.text
    assert ontology_mod._ONTOLOGY_SYNC_LOCK.acquire(blocking=False)
    ontology_mod._ONTOLOGY_SYNC_LOCK.release()
    assert config.PROJECT_IDS == (PROJECT_A, PROJECT_B)


# ===========三、鉴权与参数校验==========
@pytest.mark.parametrize("headers", [None, {"Authorization": "Bearer wrong"}])
def test_register_rejects_missing_or_wrong_auth(client, headers) -> None:
    """缺失或错误 Authorization 头一律 401 信封（带合法 JSON body）。

    Args:
        client: 管理应用测试客户端夹具。
        headers: 请求头（None 或错误密钥）。
    Returns:
        None；未返回 401 即失败。
    """
    response = client.post(
        "/api/ontology/projects",
        headers=headers,
        json={"project_id": PROJECT_B},
    )
    assert response.status_code == 401
    assert response.json()["data"] is None


@pytest.mark.parametrize(
    "bad_id, fragment",
    [
        ("", "不可为空"),
        ("   ", "不可为空"),
        (f"{PROJECT_B},{PROJECT_C}", "逗号或空白"),
        (f"{PROJECT_B} x", "逗号或空白"),
        ("a" * (MODEL_ID_MAX_LENGTH + 1), "超过上限"),
        ("中" * 22, "超过上限"),
    ],
)
def test_register_rejects_invalid_project_id(
    client, monkeypatch, tmp_path, bad_id, fragment
) -> None:
    """空值、含逗号/空白、UTF-8 超长项目 ID 一律 400 且不写配置。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
        tmp_path: pytest 临时目录。
        bad_id: 非法项目 ID。
        fragment: 期望出现在错误消息中的片段。
    Returns:
        None；非法值被接受或配置文件被改动即失败。
    """
    path, config = _setup_config(monkeypatch, tmp_path)
    original = path.read_bytes()
    response = client.post(
        "/api/ontology/projects",
        headers=_auth_header(),
        json={"project_id": bad_id},
    )
    assert response.status_code == 400
    assert fragment in response.json()["message"]
    assert config.PROJECT_IDS == (PROJECT_A,)
    assert path.read_bytes() == original


def test_register_rejects_invalid_collection_name(client, monkeypatch, tmp_path) -> None:
    """project_collection_name 抛 ValueError 时返回 400 且不写配置。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
        tmp_path: pytest 临时目录。
    Returns:
        None；未返回 400 或配置被改动即失败。
    """
    path, config = _setup_config(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "COLLECTION_PREFIX", "1bad")
    original = path.read_bytes()
    response = client.post(
        "/api/ontology/projects",
        headers=_auth_header(),
        json={"project_id": PROJECT_B},
    )
    assert response.status_code == 400
    assert "非法" in response.json()["message"]
    assert config.PROJECT_IDS == (PROJECT_A,)
    assert path.read_bytes() == original


def test_register_rejects_configured_project_with_409(
    client, monkeypatch, tmp_path, stub_thread
) -> None:
    """已在配置内的项目返回 409，不写配置且不启动线程。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
        tmp_path: pytest 临时目录。
        stub_thread: 同步线程替身夹具。
    Returns:
        None；未返回 409 或产生副作用即失败。
    """
    path, config = _setup_config(monkeypatch, tmp_path)
    original = path.read_bytes()
    response = client.post(
        "/api/ontology/projects",
        headers=_auth_header(),
        json={"project_id": PROJECT_A},
    )
    assert response.status_code == 409
    assert "已在配置 project_ids 内" in response.json()["message"]
    assert config.PROJECT_IDS == (PROJECT_A,)
    assert path.read_bytes() == original
    assert stub_thread == []


def test_register_conflict_when_sync_lock_busy_does_not_write_config(
    client, monkeypatch, tmp_path
) -> None:
    """同步锁被占用时返回 409 且不写 config.ini。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
        tmp_path: pytest 临时目录。
    Returns:
        None；未返回 409 或配置被改动即失败。
    """
    path, config = _setup_config(monkeypatch, tmp_path)
    original = path.read_bytes()
    assert ontology_mod._ONTOLOGY_SYNC_LOCK.acquire(blocking=False)
    try:
        response = client.post(
            "/api/ontology/projects",
            headers=_auth_header(),
            json={"project_id": PROJECT_B},
        )
        assert response.status_code == 409
        assert "已有一轮本体同步在执行" in response.json()["message"]
        assert config.PROJECT_IDS == (PROJECT_A,)
        assert path.read_bytes() == original
    finally:
        ontology_mod._ONTOLOGY_SYNC_LOCK.release()


def test_register_write_failure_returns_500_and_releases_lock(
    client, monkeypatch, tmp_path, stub_thread
) -> None:
    """写配置失败返回 500、不启动线程且释放同步锁。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
        tmp_path: pytest 临时目录。
        stub_thread: 同步线程替身夹具（断言未启动）。
    Returns:
        None；未返回 500、锁未释放或启动了线程即失败。
    """
    _, config = _setup_config(monkeypatch, tmp_path)
    monkeypatch.setattr(
        config, "CONFIG_FILE", str(tmp_path / "missing" / "config.ini")
    )
    response = client.post(
        "/api/ontology/projects",
        headers=_auth_header(),
        json={"project_id": PROJECT_B},
    )
    assert response.status_code == 500
    body = response.json()
    assert body["code"] == 500
    assert "新项目注册失败" in body["message"]
    assert stub_thread == []
    assert config.PROJECT_IDS == (PROJECT_A,)
    assert ontology_mod._ONTOLOGY_SYNC_LOCK.acquire(blocking=False)
    ontology_mod._ONTOLOGY_SYNC_LOCK.release()


def test_register_concurrent_with_shared_reload_keeps_new_project(
    client, monkeypatch, tmp_path, stub_thread
) -> None:
    """项目注册与共享配置热加载并发时持同一重载锁，不丢失新追加的 PROJECT_IDS。"""
    path = tmp_path / "config.ini"
    path.write_bytes(_config_text(PROJECT_A).encode("utf-8"))
    shared_cfg = Config(str(path))
    ont = OntologyConfig(str(path))
    monkeypatch.setattr(ontology_mod, "ontology_config", ont)
    monkeypatch.setattr(base_config, "_SHARED_CONFIG", shared_cfg)
    monkeypatch.setattr(ontology_config_mod, "_SHARED_ONTOLOGY_CONFIG", ont)
    monkeypatch.setattr(base_config, "_RELOAD_CALLBACKS", [])
    monkeypatch.setattr(base_config, "_RELOAD_ROLLBACKS", {})
    monkeypatch.setattr(base_config, "_RELOAD_COMMITS", {})
    monkeypatch.setattr(base_config, "_FAILED_RELOAD_SIGNATURE", None)
    indexer = _RegisterStubIndexer()
    monkeypatch.setattr(ontology_mod, "_get_indexer", lambda: indexer)
    validator_entered = threading.Event()
    release_validator = threading.Event()
    registration_done = threading.Event()

    def slow_validator(fresh_cfg, fresh_ont) -> None:
        validator_entered.set()
        assert release_validator.wait(timeout=2)

    monkeypatch.setattr(base_config, "_RELOAD_VALIDATORS", [slow_validator])
    reload_errors: list[Exception] = []

    def run_reload() -> None:
        try:
            base_config.reload_shared_config()
        except Exception as exc:
            reload_errors.append(exc)

    def release_when_registration_blocks_or_timeout() -> None:
        registration_done.wait(timeout=0.2)
        release_validator.set()

    reload_thread = REAL_THREAD(target=run_reload)
    releaser = REAL_THREAD(target=release_when_registration_blocks_or_timeout)
    reload_thread.start()
    assert validator_entered.wait(timeout=2)
    releaser.start()
    response = client.post(
        "/api/ontology/projects",
        headers=_auth_header(),
        json={"project_id": PROJECT_B},
    )
    registration_done.set()
    releaser.join()
    reload_thread.join()
    assert reload_errors == []
    assert response.status_code == 200
    assert ont.PROJECT_IDS == (PROJECT_A, PROJECT_B)
    assert PROJECT_B in path.read_bytes().decode("utf-8")
