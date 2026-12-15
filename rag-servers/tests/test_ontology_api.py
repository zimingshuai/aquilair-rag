"""验证本体管理端点与共用信封：鉴权、参数校验、编排投递与触发互斥。

主要 Input：经 TestClient 构造的 /api/ontology/* 请求与 envelope 纯函数调用。
主要 Output：§8.3 统一信封与对替身账本/编排器的预期投递调用。

隔离策略：``api.ontology._get_ledger`` / ``_get_indexer`` 替换为记录调用
参数的替身——单元测试不触碰真实 Milvus/本体平台；触发式同步
的后台线程替换为「start 只登记、run 手动执行」的同步替身（不依赖 sleep，
fixture teardown 补跑未执行的同步目标以释放互斥锁）；TestClient 不进入
上下文管理器，lifespan（账本与 Milvus 准备）不会执行。
"""

import json
from urllib.parse import quote

import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import api.admin as admin_mod
import api.ontology as ontology_mod
from api.admin import create_admin_app
from api.envelope import AdminAuthError, auth_failure, error, ok
from api.ontology import LIST_ELEMENT_FIELDS, MAX_LIST_LIMIT
from ontology_api_fakes import (
    _ENDPOINTS,
    _StubIndexer,
    _StubLedger,
    _StubStore,
    _auth_header,
    _element_row,
    _install_indexer,
    _install_ledger,
    _install_store,
    _model_row,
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


@pytest.fixture()
def stub_thread(monkeypatch):
    """替换本体模块的 threading.Thread 为同步替身并负责锁清理。

    start() 只登记不执行——同步「挂在」未运行状态，互斥锁保持占用，
    重复触发才能复现 409；用例按需手动 run()。teardown 补跑未执行的
    同步目标（其 finally 释放 _ONTOLOGY_SYNC_LOCK），避免用例间污染。

    Args:
        monkeypatch: pytest 属性替换工具。
    Yields:
        按触发顺序登记的替身线程列表。
    """
    created: list = []

    class _StubThread:
        """同步执行的线程替身：start 只登记，run 手动执行 target。"""

        def __init__(self, target=None, daemon=None, name=None):
            self.target = target    # 路由投递的同步目标闭包
            self.daemon, self.name = daemon, name  # 对齐 threading.Thread 签名（未用）
            self.ran = False        # 是否已手动执行过 target
            created.append(self)

        def start(self) -> None:
            """只登记启动事实，不执行同步目标（执行时机由用例控制）。"""

        def run(self) -> None:
            """手动执行同步目标并标记已运行。"""
            self.ran = True
            self.target()

    monkeypatch.setattr(ontology_mod.threading, "Thread", _StubThread)
    yield created
    for thread in created:
        if not thread.ran:
            thread.run()


# ===========二、鉴权与挂载==========
def test_endpoints_reject_missing_and_wrong_key(client) -> None:
    """四个本体端点缺 Authorization 头与错误密钥一律 401 信封。

    Args:
        client: 管理应用测试客户端夹具。
    """
    for headers in (None, _auth_header("wrong")):
        for method, url in _ENDPOINTS:
            response = getattr(client, method)(url, headers=headers)
            assert response.status_code == 401, (method, url, headers)
            body = response.json()
            assert body["code"] == 401
            assert body["data"] is None


def test_fail_closed_when_admin_key_missing(client, monkeypatch) -> None:
    """服务端密钥置空时 fail-closed，本体端点同样全拒。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    """
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", "")
    response = client.get("/api/ontology/model", headers=_auth_header("any"))
    assert response.status_code == 401
    assert "RAG_ADMIN_API_KEY" in response.json()["message"]


def test_correct_key_reaches_all_endpoints(client, monkeypatch, stub_thread) -> None:
    """正确密钥下全部端点均可到达业务层并返回 code=0 信封。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
        stub_thread: 同步线程替身夹具（承接 sync 触发）。
    """
    _install_ledger(monkeypatch, _StubLedger(model_row=_model_row(), element=_element_row("ref-1")))
    _install_indexer(monkeypatch, _StubIndexer())
    _install_store(monkeypatch, _StubStore())
    for method, url in _ENDPOINTS:
        response = client.request(method.upper(), url, headers=_auth_header())
        assert response.status_code == 200, (method, url)
        assert response.json()["code"] == 0


def test_ontology_router_mounted_via_admin_app() -> None:
    """create_admin_app 的 OpenAPI 路由表包含全部本体端点路径。"""
    # starlette 1.6 起 include_router 惰性展开，路由路径经 openapi() 读取。
    paths = set(create_admin_app().openapi()["paths"])
    assert {
        "/api/ontology/sync",
        "/api/ontology/model",
        "/api/ontology/elements",
        "/api/ontology/elements/{ref_code}",
        "/api/ontology/projects/{project_id}",
    } <= paths


# ===========三、同步触发==========
def test_sync_without_body_defaults_force_false(client, monkeypatch, stub_thread) -> None:
    """省略请求体触发同步：force 透传 False，返回触发回执信封。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
        stub_thread: 同步线程替身夹具。
    """
    indexer = _StubIndexer()
    _install_indexer(monkeypatch, indexer)
    response = client.post("/api/ontology/sync", headers=_auth_header())
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 0
    assert body["data"]["model_id"] == ontology_mod.ontology_config.PROJECT_ID
    assert body["data"]["force"] is False
    assert body["data"]["sync_triggered"] is True
    assert body["message"] == "本体同步已在后台启动，可轮询模型状态端点获取进度"
    # 接口先返回、同步随后在后台线程执行：run 前编排器尚未被调用。
    assert indexer.force_calls == []
    stub_thread[0].run()
    assert indexer.force_calls == [False]


def test_sync_with_force_true_passes_through(client, monkeypatch, stub_thread) -> None:
    """请求体 {"force": true} 时 force 透传 True 到编排器。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
        stub_thread: 同步线程替身夹具。
    """
    indexer = _StubIndexer()
    _install_indexer(monkeypatch, indexer)
    response = client.post("/api/ontology/sync", json={"force": True}, headers=_auth_header())
    assert response.status_code == 200
    assert response.json()["data"]["force"] is True
    stub_thread[0].run()
    assert indexer.force_calls == [True]


def test_sync_conflict_then_recover(client, monkeypatch, stub_thread) -> None:
    """同步挂起期间重复触发 409；同步执行结束后锁释放可再次触发。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
        stub_thread: 同步线程替身夹具。
    """
    _install_indexer(monkeypatch, _StubIndexer())
    first = client.post("/api/ontology/sync", headers=_auth_header())
    assert first.status_code == 200
    # 第一次同步挂在未运行状态：锁被占用，第二次触发 409。
    second = client.post("/api/ontology/sync", headers=_auth_header())
    assert second.status_code == 409
    assert second.json()["code"] == 409
    # 手动执行第一次同步（finally 释放锁），此后可再次触发。
    stub_thread[0].run()
    assert client.post("/api/ontology/sync", headers=_auth_header()).status_code == 200


def test_sync_thread_failure_logged_not_leaked(client, monkeypatch, stub_thread, caplog):
    """同步线程内异常只记日志：接口此前已返回成功，异常不外泄。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
        stub_thread: 同步线程替身夹具。
        caplog: pytest 日志捕获夹具。
    """
    _install_indexer(monkeypatch, _StubIndexer(exc=RuntimeError("同步失败")))
    response = client.post("/api/ontology/sync", headers=_auth_header())
    assert response.status_code == 200
    assert response.json()["data"]["sync_triggered"] is True
    stub_thread[0].run()  # 线程内 catch-all：异常记日志而不抛出
    assert "====触发式本体同步失败==" in caplog.text


# ===========四、模型状态查询==========
def test_model_aggregate_returns_all_rows(client, monkeypatch) -> None:
    """未指定 project_id 时返回全部项目账本行聚合（{projects, count}）。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    """
    ledger = _StubLedger(model_rows=[_model_row(), _model_row(id="other-project", revision=9)])
    _install_ledger(monkeypatch, ledger)
    data = client.get("/api/ontology/model", headers=_auth_header()).json()["data"]
    assert data["count"] == 2
    assert [row["id"] for row in data["projects"]] == [
        ontology_mod.ontology_config.PROJECT_ID,
        "other-project",
    ]
    assert "snapshot" not in data["projects"][0]
    # 空账本：聚合视图返回空列表（200，不 404）。
    _install_ledger(monkeypatch, _StubLedger(model_row=None))
    empty = client.get("/api/ontology/model", headers=_auth_header()).json()["data"]
    assert empty == {"projects": [], "count": 0}


def test_model_project_filter_hit_and_missing(client, monkeypatch) -> None:
    """指定 project_id 过滤时单项目语义：命中返回账本行，无记录 404。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    """
    project_id = ontology_mod.ontology_config.PROJECT_ID
    ledger = _StubLedger(model_row=_model_row())
    _install_ledger(monkeypatch, ledger)
    data = client.get(
        "/api/ontology/model", params={"project_id": project_id}, headers=_auth_header()
    ).json()["data"]
    assert data == _model_row()
    assert ledger.model_calls == [project_id]
    # 无记录：404 信封（消息点名项目）。
    _install_ledger(monkeypatch, _StubLedger(model_row=None))
    response = client.get(
        "/api/ontology/model", params={"project_id": project_id}, headers=_auth_header()
    )
    assert response.status_code == 404
    assert response.json()["message"] == f"本体模型尚未同步: {project_id}"


def test_model_invalid_project_id_returns_400(client, monkeypatch) -> None:
    """project_id 不在配置列表时 400 且错误消息列出可选项目。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    """
    _install_ledger(monkeypatch, _StubLedger())
    for endpoint in ("/api/ontology/model", "/api/ontology/elements"):
        response = client.get(
            endpoint, params={"project_id": "not-configured"}, headers=_auth_header()
        )
        assert response.status_code == 400, endpoint
        assert "not-configured" in response.json()["message"]
        for configured in ontology_mod.ontology_config.PROJECT_IDS:
            assert configured in response.json()["message"]


def test_model_ledger_error_returns_500(client, monkeypatch) -> None:
    """账本查询异常返回 500 信封且 code 等于状态码。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    """
    _install_ledger(monkeypatch, _StubLedger(exc=RuntimeError("Milvus 不可用")))
    for params in ({}, {"project_id": ontology_mod.ontology_config.PROJECT_ID}):
        response = client.get("/api/ontology/model", params=params, headers=_auth_header())
        assert response.status_code == 500, params
        assert response.json()["code"] == 500
        assert "请检查 Milvus 可用性" in response.json()["message"]


# ===========五、元素列举==========
def test_elements_passthrough_trim_and_fields(client, monkeypatch) -> None:
    """过滤参数透传账本；返回项裁剪为精简字段并按 limit 截断。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    """
    rows = [
        _element_row("ref-1"),
        _element_row("ref-2", element_type="function"),
        _element_row("ref-3", name="另一个"),
    ]
    ledger = _StubLedger(elements=rows)
    _install_ledger(monkeypatch, ledger)
    #   1. 无过滤：limit=2 截断为前两条，每项只含精简字段。
    trimmed = client.get("/api/ontology/elements?limit=2", headers=_auth_header()).json()
    assert trimmed["data"]["model_id"] == ontology_mod.ontology_config.PROJECT_ID
    assert trimmed["data"]["total"] == 2
    assert [item["ref_code"] for item in trimmed["data"]["elements"]] == ["ref-1", "ref-2"]
    assert all(set(item) == set(LIST_ELEMENT_FIELDS) for item in trimmed["data"]["elements"])
    #   2. 类型与停用开关原样透传账本。
    filtered = client.get(
        "/api/ontology/elements?element_type=function&include_disabled=true",
        headers=_auth_header(),
    ).json()
    assert filtered["data"]["total"] == 1
    assert filtered["data"]["elements"][0]["ref_code"] == "ref-2"
    # 未传 project_id：账本按 None（全部配置项目）查询。
    assert ledger.list_calls == [
        (None, None, False),
        (None, "function", True),
    ]


def test_elements_unindexed_type_lists_allowed_values(client, monkeypatch) -> None:
    """未入库元素类型（含七类全集内但未入库的）400 且消息列出已入库可选值。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    """
    _install_ledger(monkeypatch, _StubLedger())
    indexed = ontology_mod.ontology_config.INDEXED_ELEMENT_TYPES
    for unindexed in ("entity", "property", "relation", "algorithm", "bogus"):
        response = client.get(
            "/api/ontology/elements", params={"element_type": unindexed}, headers=_auth_header()
        )
        assert response.status_code == 400, unindexed
        assert response.json()["code"] == 400
        # 错误消息列出已入库可选类型，且点名未入库取值。
        for element_type in indexed:
            assert element_type in response.json()["message"]
        assert unindexed in response.json()["message"]


def test_elements_limit_out_of_range_rejected(client, monkeypatch) -> None:
    """limit 为 0 或超过防御上限（MAX_LIST_LIMIT+1）时 400。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    """
    _install_ledger(monkeypatch, _StubLedger())
    for bad_limit in (0, MAX_LIST_LIMIT + 1):
        response = client.get("/api/ontology/elements", params={"limit": bad_limit}, headers=_auth_header())
        assert response.status_code == 400, bad_limit
        assert response.json()["code"] == 400

def test_elements_keyword_filter_case_insensitive(client, monkeypatch) -> None:
    """关键字按名称或引用码包含匹配且不区分大小写；纯空白视同未提供。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    """
    rows = [_element_row("sup-a", name="供应商A"), _element_row("mat-b", name="物料清单")]
    _install_ledger(monkeypatch, _StubLedger(elements=rows))
    #   1. 大写关键字命中小写引用码。
    by_ref = client.get("/api/ontology/elements?keyword=SUP-A", headers=_auth_header()).json()
    assert [item["ref_code"] for item in by_ref["data"]["elements"]] == ["sup-a"]
    #   2. 中文关键字命中名称。
    by_name = client.get(
        "/api/ontology/elements", params={"keyword": "物料"}, headers=_auth_header()
    ).json()
    assert [item["ref_code"] for item in by_name["data"]["elements"]] == ["mat-b"]
    #   3. 纯空白关键字视同未提供：不过滤。
    blank = client.get(
        "/api/ontology/elements", params={"keyword": "   "}, headers=_auth_header()
    ).json()
    assert blank["data"]["total"] == 2


def test_elements_ledger_error_returns_500(client, monkeypatch) -> None:
    """账本查询异常返回 500 信封。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    """
    _install_ledger(monkeypatch, _StubLedger(exc=RuntimeError("Milvus 不可用")))
    response = client.get("/api/ontology/elements", headers=_auth_header())
    assert response.status_code == 500
    assert response.json()["code"] == 500
    assert "请检查 Milvus 可用性" in response.json()["message"]


# ===========六、元素详情==========
def test_element_detail_returns_full_row(client, monkeypatch) -> None:
    """命中的引用码返回全量账本行（含可读全文与结构化载荷）。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    """
    row = _element_row("sup-a")
    ledger = _StubLedger(element=row)
    _install_ledger(monkeypatch, ledger)
    response = client.get("/api/ontology/elements/sup-a", headers=_auth_header())
    assert response.status_code == 200
    assert response.json()["data"] == row
    assert ledger.element_calls == [(None, "sup-a")]  # 未指定项目 = 跨项目查询


def test_element_detail_strips_whitespace_and_missing_404(client, monkeypatch) -> None:
    """引用码去空白后查询；未命中 404 且消息携带原始引用码。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    """
    ledger = _StubLedger(element=None)
    _install_ledger(monkeypatch, ledger)
    response = client.get(f"/api/ontology/elements/{quote(' sup-a ')}", headers=_auth_header())
    assert response.status_code == 404
    body = response.json()
    assert body["code"] == 404
    assert " sup-a " in body["message"]
    assert ledger.element_calls == [(None, "sup-a")]


# ===========七、信封与鉴权纯函数==========
def test_ok_envelope_structure() -> None:
    """ok() 产出 code=0 的成功信封并透传 data 与 message。"""
    assert ok() == {"code": 0, "message": "ok", "data": None}
    assert ok({"a": 1}, "已完成") == {"code": 0, "message": "已完成", "data": {"a": 1}}


def test_error_envelope_structure() -> None:
    """error() 产出 code 等于 HTTP 状态码的失败信封 JSONResponse。"""
    response = error(404, "不存在")
    assert isinstance(response, JSONResponse)
    assert response.status_code == 404
    assert json.loads(response.body) == {"code": 404, "message": "不存在", "data": None}


def test_auth_failure_branches() -> None:
    """auth_failure 覆盖缺头/非 Bearer/密钥不符/空密钥 fail-closed/正确五分支。"""
    #   1. 缺头。
    missing = auth_failure(None, "key")
    assert missing.status_code == 401
    assert "缺少 Authorization 头" in json.loads(missing.body)["message"]
    #   2. 非 Bearer 格式。
    wrong_scheme = auth_failure("Basic abc", "key")
    assert wrong_scheme.status_code == 401
    assert "Bearer" in json.loads(wrong_scheme.body)["message"]
    #   3. 密钥不符。
    mismatched = auth_failure("Bearer key", "other-key")
    assert mismatched.status_code == 401
    assert json.loads(mismatched.body)["message"] == "鉴权失败"
    #   4. 密钥为空：fail-closed。
    empty = auth_failure("Bearer any", "")
    assert empty.status_code == 401
    assert "RAG_ADMIN_API_KEY" in json.loads(empty.body)["message"]
    #   5. 正确密钥放行。
    assert auth_failure("Bearer key", "key") is None


def test_require_admin_reads_caller_module_key(monkeypatch) -> None:
    """_require_admin 调用时读取调用方模块密钥变量，替换后行为随之变化。

    Args:
        monkeypatch: pytest 属性替换工具。
    """
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", "key-v1")
    assert admin_mod._require_admin("Bearer key-v1") is None
    # 密钥变量替换后同一头立即失效：证明密钥以参数传入而非持有副本。
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", "key-v2")
    with pytest.raises(AdminAuthError) as exc_info:
        admin_mod._require_admin("Bearer key-v1")
    assert exc_info.value.response.status_code == 401


# ===========八、元素端点的 project_id 维度（多项目支持）==========
def test_elements_project_id_filter_passthrough(client, monkeypatch) -> None:
    """验证元素列举与详情端点的 project_id 参数透传账本。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    """
    project_id = ontology_mod.ontology_config.PROJECT_ID
    rows = [_element_row("ref-1"), _element_row("ref-2", model_id="other-project")]
    ledger = _StubLedger(elements=rows, element=_element_row("ref-1"))
    _install_ledger(monkeypatch, ledger)
    #   1. 列举：project_id 过滤生效（替身按 model_id 过滤）且参数透传。
    filtered = client.get(
        "/api/ontology/elements", params={"project_id": project_id}, headers=_auth_header()
    ).json()
    assert filtered["data"]["model_id"] == project_id
    assert filtered["data"]["total"] == 1
    assert filtered["data"]["elements"][0]["model_id"] == project_id
    assert ledger.list_calls == [(project_id, None, False)]
    #   2. 详情：project_id 透传为账本首参。
    client.get(
        "/api/ontology/elements/ref-1",
        params={"project_id": project_id},
        headers=_auth_header(),
    )
    assert ledger.element_calls == [(project_id, "ref-1")]


def test_element_detail_ambiguous_ref_code_returns_400(client, monkeypatch) -> None:
    """跨项目歧义引用码（账本抛 ValueError）返回 400 且消息点名需指定项目。

    Args:
        client: 管理应用测试客户端夹具。
        monkeypatch: pytest 属性替换工具。
    """

    def _ambiguous(project_id, ref_code):
        """替身 get_element：模拟账本跨项目歧义错误。"""
        raise ValueError("引用码 'ref-1' 在多个项目存在（model_id=['a', 'b']），请指定 project_id 后查询")

    ledger = _StubLedger()
    ledger.get_element = _ambiguous
    _install_ledger(monkeypatch, ledger)
    response = client.get("/api/ontology/elements/ref-1", headers=_auth_header())
    assert response.status_code == 400
    assert "多个项目" in response.json()["message"]
    assert "project_id" in response.json()["message"]
