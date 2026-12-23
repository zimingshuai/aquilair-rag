"""本体管理端点测试的共享替身与装配辅助（不连真实服务）。

主要 Input：预设的模型账本行、模型行列表、元素行、单元素与统一故障异常。
主要 Output：可被 test_ontology_api 复用的 _StubLedger / _StubIndexer /
_StubStore 替身、鉴权头与注入辅助、模型行 / 元素行工厂与端点清单。

替身只记录调用参数并按预设返回（list_elements 模拟项目 / 类型 / 停用
过滤），不做业务判断；全部数据为假值（真实平台地址与项目 ID 只进
config.ini，不出现在代码中）。
"""

import api.ontology as ontology_mod

# _ENDPOINTS：全部本体端点的方法与路径（鉴权与可达性用例共用）；
# DELETE 清理端点用不在配置内的假项目 ID（在用项目会被 409 拒绝）。
_ENDPOINTS = (
    ("post", "/api/ontology/sync"),
    ("get", "/api/ontology/model"),
    ("get", "/api/ontology/elements"),
    ("get", "/api/ontology/elements/ref-1"),
    ("delete", "/api/ontology/projects/removed-project"),
)


# ===========一、替身与测试辅助==========
class _StubLedger:
    """OntologyLedger 替身：记录调用参数并按预设返回或抛异常。"""

    def __init__(self, model_row=None, model_rows=None, elements=None, element=None, exc=None):
        """按用例需要预设各方法返回值或统一异常。

        Args:
            model_row: get_model 的预设返回（None 表示无记录）。
            model_rows: list_models 的预设行列表（None 时由 model_row 推导）。
            elements: list_elements 的预设返回列表。
            element: get_element 的预设返回（None 表示不存在）。
            exc: 非空时各方法一律抛出该异常（模拟账本故障）。
        """
        self.model_row = model_row        # get_model 的预设返回
        self.model_rows = model_rows      # list_models 的预设行列表
        self.elements = elements if elements is not None else []  # list_elements 预设
        self.element = element            # get_element 的预设返回
        self.exc = exc                    # 统一故障异常（非空即抛）
        self.model_calls = []             # get_model 收到的 model_id 列表
        self.list_models_calls = 0        # list_models 调用次数
        self.list_calls = []              # list_elements 收到的 (project_id, type, disabled)
        self.element_calls = []           # get_element 收到的 (project_id, ref_code)
        self.delete_model_calls = []      # delete_model 收到的 model_id 列表

    def get_model(self, model_id):
        self.model_calls.append(model_id)
        if self.exc is not None:
            raise self.exc
        # 模拟真实账本：每次返回新副本（端点不再剔除任何字段）。
        return dict(self.model_row) if self.model_row is not None else None

    def list_models(self):
        self.list_models_calls += 1
        if self.exc is not None:
            raise self.exc
        rows = self.model_rows
        if rows is None:
            rows = [self.model_row] if self.model_row is not None else []
        return [dict(row) for row in rows]

    def list_elements(
        self,
        project_id=None,
        element_type=None,
        include_disabled=False,
        keyword=None,
        limit=None,
        output_fields=None,
    ):
        self.list_calls.append((project_id, element_type, include_disabled))
        if self.exc is not None:
            raise self.exc
        # 模拟真实账本：按项目、类型、停用开关与关键字过滤并按 limit 截断。
        rows = [
            row
            for row in self.elements
            if (project_id is None or row["model_id"] == project_id)
            and (element_type is None or row["element_type"] == element_type)
            and (include_disabled or row["enabled"])
        ]
        needle = keyword.strip().lower() if keyword else ""
        if needle:
            rows = [
                row
                for row in rows
                if needle in str(row.get("name") or "").lower()
                or needle in str(row.get("ref_code") or "").lower()
            ]
        if limit is not None:
            rows = rows[:limit]
        return rows

    def get_element(self, project_id, ref_code):
        self.element_calls.append((project_id, ref_code))
        if self.exc is not None:
            raise self.exc
        return self.element

    def delete_model(self, model_id):
        """记录账本行删除入参；统一异常生效时抛出。"""
        self.delete_model_calls.append(model_id)
        if self.exc is not None:
            raise self.exc


class _StubStore:
    """OntologyStore 替身：记录 drop_collection 入参并按预设返回或抛异常。"""

    def __init__(self, dropped=True, exc=None):
        """按用例需要预设 drop 行为。

        Args:
            dropped: drop_collection 的预设返回（True = 集合存在并删除）。
            exc: 非空时 drop_collection 抛出该异常（模拟 Milvus 故障）。
        """
        self.dropped = dropped  # drop_collection 的预设返回
        self.exc = exc          # 统一故障异常（非空即抛）
        self.drop_calls = []    # drop_collection 收到的项目 ID 列表

    def drop_collection(self, project_id):
        self.drop_calls.append(project_id)
        if self.exc is not None:
            raise self.exc
        return self.dropped


class _StubIndexer:
    """OntologyIndexer 替身：记录 sync 的 force 参数并按预设返回或抛异常。"""

    def __init__(self, exc=None):
        """按用例需要预设同步行为。

        Args:
            exc: 非空时 sync 抛出该异常（模拟同步失败）。
        """
        self.exc = exc                    # 统一故障异常（非空即抛）
        self.force_calls = []             # sync 收到的 force 列表

    def sync(self, force=False):
        self.force_calls.append(force)
        if self.exc is not None:
            raise self.exc
        return {"model_id": ontology_mod.ontology_config.PROJECT_ID}


def _auth_header(token: str = "unit-admin-key") -> dict:
    """构造合法 Authorization 头。

    Args:
        token: Bearer 凭据。
    Returns:
        头字典。
    """
    return {"Authorization": f"Bearer {token}"}


def _install_ledger(monkeypatch, ledger: _StubLedger) -> None:
    """把账本替身注入本体路由模块。

    Args:
        monkeypatch: pytest 属性替换工具。
        ledger: 待注入的替身实例。
    """
    monkeypatch.setattr(ontology_mod, "_get_ledger", lambda: ledger)


def _install_indexer(monkeypatch, indexer: _StubIndexer) -> None:
    """把编排器替身注入本体路由模块。

    Args:
        monkeypatch: pytest 属性替换工具。
        indexer: 待注入的替身实例。
    """
    monkeypatch.setattr(ontology_mod, "_get_indexer", lambda: indexer)


def _install_store(monkeypatch, store: _StubStore) -> None:
    """把存储层替身注入本体路由模块（项目清理端点用）。

    Args:
        monkeypatch: pytest 属性替换工具。
        store: 待注入的替身实例。
    """
    monkeypatch.setattr(ontology_mod, "_get_store", lambda: store)


def _model_row(**overrides) -> dict:
    """构造一份本体模型账本行（假平台地址，字段可覆盖）。

    Args:
        overrides: 字段覆盖值。
    Returns:
        模型账本行字典。
    """
    return {
        "id": ontology_mod.ontology_config.PROJECT_ID,  # 项目 ID 取自被测配置
        "name": "本体模型",
        "platform_url": "https://platform.example.com/api",
        "revision": 7,
        "status": "ingested",
        "element_count": 2,
        "content_hash": "hash-model",
        "error_msg": "",
        "synced_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
    } | overrides


def _element_row(ref_code: str, **overrides) -> dict:
    """构造一份元素账本行（含列表端点不返回的载荷字段）。

    Args:
        ref_code: 平台引用标识。
        overrides: 字段覆盖值。
    Returns:
        元素账本行字典。
    """
    return {
        "id": f"model:{ref_code}",
        "model_id": ontology_mod.ontology_config.PROJECT_ID,
        "element_type": "entity",
        "ref_code": ref_code,
        "name": f"元素{ref_code}",
        "enabled": True,
        "parent_id": f"model:{ref_code}",
        "search_text": "检索文本",
        "payload": {"refCode": ref_code},
        "content_hash": "hash-element",
    } | overrides
