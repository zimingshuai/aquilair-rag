"""本体同步编排测试的共享替身模块：一体化替身栈与装配助手（不连真实服务）。

主要 Input：预设的模型数据、元素列表、账本行与各环节故障注入项。
主要 Output：可被 test_ontology_indexer / test_ontology_indexer_failures
复用的 FakeStack 替身栈、装配与断言辅助、调用轨迹与失败标记记录。

FakeStack 以 client/store/ledger/embedder/builder 五个角色注入
``OntologyIndexer``：各角色方法互异（fetch_workspace_model /
ensure_collection / delete_stale / upsert / get_model / replace_model /
mark_failed / encode / ``__call__``），共享一份调用日志供序列断言。
全部为进程内替身，不连接真实 Milvus / 向量服务 / 本体平台；
地址与项目 ID 均为假值常量（真实值只进 config.ini，不出现在代码中）。
"""

import pytest

from base.config import OntologyConfig
from ingestion.ontology.indexer import OntologyIndexer
from ontology_fixtures import make_entity, make_model, make_relation, sample_model


# ===========一、测试常量==========
# MOCK_BASE_URL / MOCK_PROJECT_ID：测试用假值（非真实服务与真实项目）。
MOCK_BASE_URL = "https://ontology-mock.example.com/metadata"
MOCK_PROJECT_ID = "00000000-0000-0000-0000-000000000000"
# DEFAULT_INDEXED_TYPES：临时配置默认写入的入库元素类型（当前部署取值）。
DEFAULT_INDEXED_TYPES = "rule,action,function"
# EXPECTED_INGEST_SEQUENCE：正常同步（非跳过）的完整调用序列期望。
EXPECTED_INGEST_SEQUENCE = [
    "fetch",
    "get_model",
    "mark_syncing",
    "builder",
    "ensure_collection",
    "encode",
    "encode",
    "upsert",
    "delete_stale",
    "replace_model",
]


# ===========二、一体化替身栈==========
class FakeStack:
    """一体化替身栈：同一对象以 client/store/ledger/embedder/builder 五角色注入。

    各角色方法互异且共享一份调用日志，故障经构造参数注入对应角色，
    正常路径返回正向预设数据。
    """

    def __init__(
        self,
        data=None,
        elements=None,
        model_row=None,
        call_log=None,
        client_error=None,
        ensure_error=None,
        delete_error=None,
        upsert_error=None,
        get_error=None,
        replace_error=None,
        mark_error=None,
        encode_error=None,
        wrong_count_batch=None,
        after_call=None,
        elements_by_project=None,
        model_rows_by_project=None,
        data_by_project=None,
        count_error=None,
        count_value=None,
    ) -> None:
        """保存各角色预设数据与故障注入项。

        Args:
            data: fetch 预设返回的模型 dict（None 时取正向样例）。
            elements: builder 预设元素列表（None 时取单条默认元素）。
            model_row: get_model 预设账本行（None 表示无记录）。
            call_log: 共享调用日志列表（None 时自建）。
            client_error: fetch 预设异常。
            ensure_error: ensure_collection 预设异常。
            delete_error: delete_stale（清理旧行）预设异常。
            upsert_error: upsert 预设异常。
            get_error: get_model 预设异常。
            replace_error: replace_model 预设异常。
            mark_error: mark_failed 预设异常（记录参数之后抛出）。
            encode_error: encode 预设异常。
            wrong_count_batch: 指定编码批次（0 起）返回数量减一。
            after_call: fetch 记录日志后、返回前的回调（并发重入用例）。
            elements_by_project: 项目 ID -> 元素列表映射（builder 按项目
                返回；命中不到时回退 ``elements``；多项目同步用例）。
            model_rows_by_project: 项目 ID -> 账本行映射（get_model 按
                项目返回；命中不到时回退 ``model_row``；多项目用例）。
            data_by_project: 项目 ID -> 模型数据映射（fetch 按项目返回；
                命中不到时回退 ``data``；多项目拉取用例）。
        Returns:
            None。
        """
        # data / elements：拉取数据与单元化产物（缺省取正向最小值）。
        self.data = data if data is not None else sample_model()
        self.elements = elements if elements is not None else [_element("sync-default")]
        self.model_row = model_row  # 账本模型行（None = 无记录）
        # elements_by_project / model_rows_by_project / data_by_project：
        # 按项目维度的预设（多项目同步用例；None/未命中时回退全局预设）。
        self.elements_by_project = elements_by_project
        self.model_rows_by_project = model_rows_by_project
        self.data_by_project = data_by_project
        # call_log：共享调用日志（None 时自建，供序列断言）。
        self.call_log = call_log if call_log is not None else []
        # 各角色故障注入：非 None 时对应方法调用即抛出。
        self.client_error = client_error
        self.ensure_error = ensure_error
        self.delete_error = delete_error
        self.upsert_error = upsert_error
        self.get_error = get_error
        self.replace_error = replace_error
        self.mark_error = mark_error
        self.encode_error = encode_error
        # wrong_count_batch：指定批次返回数量减一（编码数量校验用例）。
        self.wrong_count_batch = wrong_count_batch
        # after_call：fetch 记录日志后、返回前的回调（并发重入用例）。
        self.after_call = after_call
        # count_error / count_value：store.count 故障注入与预设返回值。
        self.count_error = count_error
        self.count_value = count_value
        self.batch_counter = 0  # encode 已执行批次序号
        # 断言状态：单元化入参、账本查询参数、写入与失败标记记录。
        self.received_model = None  # builder 最近收到的 ModelIndex
        self.received_models = []  # builder 收到的全部 ModelIndex（多项目按序）
        self.received_indexed_types = None  # builder 最近收到的入库类型元组
        self.received_indexed_types_list = []  # builder 收到的全部入库类型元组
        self.get_model_args = None  # (model_id,) 最近一次账本查询参数
        self.get_model_ids = []  # get_model 收到的项目 ID（按序，多项目断言）
        self.fetched_project_ids = []  # fetch 收到的 project_id（按序）
        self.ensured_project_ids = []  # ensure_collection 收到的项目 ID（按序）
        self.deleted_ids = []  # delete_stale 收到的项目 ID
        self.deleted_keep_ids = []  # delete_stale 最近一次保留的主键列表
        self.upserted_project_ids = []  # upsert 收到的项目 ID（按序）
        self.upserted_rows = None  # 最近一次 upsert 的行列表
        self.upserted_batches = []  # 每轮 upsert 的行列表副本（按序累积）
        self.replaced = []  # 账本替换模型行调用记录（每项为 model_row 副本）
        self.failed_args = []  # (model_id, platform_url, error_msg) 失败标记记录
        self.batches = []  # 每批送编码的文本列表

    def fetch_workspace_model(self, project_id=None):
        """client 角色：记日志与项目参数后执行重入回调，按预设返回或抛错。"""
        self.call_log.append("fetch")
        self.fetched_project_ids.append(project_id)
        if self.after_call is not None:
            self.after_call()
        if self.client_error is not None:
            raise self.client_error
        if self.data_by_project is not None and project_id in self.data_by_project:
            return self.data_by_project[project_id]
        return self.data

    def ensure_collection(self, project_id=None):
        """store 角色：按项目集合准备（记录项目 ID），字段/索引故障时抛错。"""
        self.call_log.append("ensure_collection")
        self.ensured_project_ids.append(project_id)
        if self.ensure_error is not None:
            raise self.ensure_error
        return object()

    def delete_by_model(self, model_id):
        """store 角色：按项目删旧并记录项目 ID，删除故障时抛错。"""
        self.call_log.append("delete_by_model")
        self.deleted_ids.append(model_id)
        if self.delete_error is not None:
            raise self.delete_error

    def delete_stale(self, project_id, keep_ids):
        """store 角色：删除不在新主键集合内的旧行并记录参数。"""
        self.call_log.append("delete_stale")
        self.deleted_ids.append(project_id)
        self.deleted_keep_ids = list(keep_ids)
        if self.delete_error is not None:
            raise self.delete_error

    def upsert(self, project_id, rows):
        """store 角色：upsert 该项目集合（记录项目 ID 与行副本）后按预设抛错。"""
        self.call_log.append("upsert")
        self.upserted_project_ids.append(project_id)
        self.upserted_rows = [dict(row) for row in rows]
        # upserted_batches：每轮写入行的副本按序累积（多项目断言各项目行）。
        self.upserted_batches.append([dict(row) for row in rows])
        if self.upsert_error is not None:
            raise self.upsert_error
        return len(rows)

    def get_model(self, model_id):
        """ledger 角色：记录查询参数（按项目映射优先），查询故障时抛错。"""
        self.call_log.append("get_model")
        self.get_model_args = (model_id,)
        self.get_model_ids.append(model_id)
        if self.get_error is not None:
            raise self.get_error
        if self.model_rows_by_project is not None and model_id in self.model_rows_by_project:
            return self.model_rows_by_project[model_id]
        return self.model_row

    def replace_model(self, model):
        """ledger 角色：记录模型行替换入参（副本），写入故障时抛错。"""
        self.call_log.append("replace_model")
        if self.replace_error is not None:
            raise self.replace_error
        self.replaced.append(dict(model))

    def mark_failed(self, model_id, platform_url, error_msg):
        """ledger 角色：先记录失败标记参数，再按预设抛错（测标记自身失败）。"""
        self.call_log.append("mark_failed")
        self.failed_args.append((model_id, platform_url, error_msg))
        if self.mark_error is not None:
            raise self.mark_error

    def mark_syncing(self, model_id, platform_url):
        """ledger 角色：记录同步中状态标记调用。"""
        self.call_log.append("mark_syncing")

    def count(self, project_id):
        """store 角色：记录计数对账调用并按预设返回实际元素数。"""
        self.call_log.append("count")
        if self.count_error is not None:
            raise self.count_error
        if self.count_value is not None:
            return self.count_value
        if self.model_rows_by_project is not None and project_id in self.model_rows_by_project:
            row = self.model_rows_by_project[project_id]
        else:
            row = self.model_row
        return int((row or {}).get("element_count") or 0)

    def encode(self, texts):
        """embedder 角色：记录批次文本，故障或数量不符时按预设行为返回/抛错。"""
        self.call_log.append("encode")
        self.batches.append(list(texts))
        batch_index = self.batch_counter
        self.batch_counter += 1
        if self.encode_error is not None:
            raise self.encode_error
        # count：本批返回向量条数（正常等于输入；指定批次少一条）。
        count = len(texts)
        if self.wrong_count_batch is not None and batch_index == self.wrong_count_batch:
            count = max(0, count - 1)
        # dense：稠密向量按批内序号取值；sparse：稀疏向量统一占位。
        dense = [[float(i), 0.1] for i in range(count)]
        sparse = [{5: 0.5} for _ in range(count)]
        return dense, sparse

    def __call__(self, model, indexed_types=None):
        """builder 角色：记录模型索引与入库类型并返回预设元素列表（副本）。

        Args:
            model: 编排器传入的 ModelIndex。
            indexed_types: 编排器传入的入库元素类型元组。
        Returns:
            预设元素列表的浅拷贝副本（多项目按元素归属项目的预设优先）。
        """
        self.call_log.append("builder")
        self.received_model = model
        self.received_models.append(model)
        self.received_indexed_types = indexed_types
        self.received_indexed_types_list.append(indexed_types)
        if self.elements_by_project is not None and model.model_id in self.elements_by_project:
            elements = self.elements_by_project[model.model_id]
        else:
            elements = self.elements
        return [dict(element) for element in elements]


# ===========三、装配与断言辅助==========
def _write_ini(tmp_path, encode_batch_size=2, project_ids=None,
               indexed_types=DEFAULT_INDEXED_TYPES) -> str:
    """写出临时 INI 配置（假值必填项；encode_batch_size 控制分批）。

    Args:
        tmp_path: pytest 临时目录。
        encode_batch_size: ``encode_batch_size`` 行取值。
        project_ids: ``project_ids`` 行取值（逗号分隔）；None 时写旧键
            ``project_id`` 单值（单项目兼容场景）。
        indexed_types: ``indexed_element_types`` 行取值（入库元素类型）。
    Returns:
        临时配置文件的绝对路径字符串。
    """
    text = "[logger]\nlog_file = logs/app.log\n[ontology]\n"
    # database_name：本体 Milvus database 名（必填项假值，符合 Milvus 命名约束）。
    text += "database_name = ontology_db_test\n"
    text += f"platform_base_url = {MOCK_BASE_URL}\n"
    if project_ids is not None:
        text += f"project_ids = {project_ids}\n"
    else:
        text += f"project_id = {MOCK_PROJECT_ID}\n"
    text += f"indexed_element_types = {indexed_types}\n"
    text += f"encode_batch_size = {encode_batch_size}\n"
    path = tmp_path / "config.ini"
    path.write_text(text, encoding="utf-8")
    return str(path)


def _make(tmp_path, stack=None, project_ids=None, indexed_element_types=None):
    """构造替身栈注入的编排器（stack 缺省为正向默认替身栈）。

    Args:
        tmp_path: pytest 临时目录（写配置用）。
        stack: 一体化替身栈；None 时取默认实例。
        project_ids: 待同步项目列表（逗号分隔文本写入 INI）；None 时
            单项目（旧键 project_id）。
        indexed_element_types: 覆盖编排器的入库元素类型；None 时取配置值。
    Returns:
        (替身栈, 编排器) 二元组。
    """
    stack = stack or FakeStack()
    config = OntologyConfig(_write_ini(tmp_path, project_ids=project_ids))
    indexer = OntologyIndexer(
        config,
        client=stack,
        store=stack,
        ledger=stack,
        embedder=stack,
        builder=stack,
        indexed_element_types=indexed_element_types,
    )
    return stack, indexer


def _failed_sync(tmp_path, stack=None):
    """执行一轮必失败的同步并捕获异常（stack 缺省为正向替身栈）。

    Args:
        tmp_path: pytest 临时目录。
        stack: 带故障注入的替身栈；None 时取默认实例（同步会成功）。
    Returns:
        (捕获到的异常, 替身栈) 二元组。
    """
    stack, indexer = _make(tmp_path, stack)
    with pytest.raises(Exception) as excinfo:
        indexer.sync()
    return excinfo.value, stack


def _element(element_id, element_type="action", model_id=MOCK_PROJECT_ID, **overrides) -> dict:
    """构造满足契约的元素行（字段可覆盖以测契约校验与故障注入）。

    Args:
        element_id: 引用标识（同时派生各展示字段）。
        element_type: 元素类型（默认 action）。
        model_id: 所属项目 ID（默认假值项目）。
        **overrides: 覆盖默认值的其余字段。
    Returns:
        元素行字典。
    """
    element = {
        "id": f"{model_id}:{element_type}:{element_id}",
        "model_id": model_id,
        "element_type": element_type,
        "ref_code": element_id,
        "name": f"元素_{element_id}",
        "enabled": True,
        "parent_id": f"{model_id}:{element_type}:{element_id}",
        "search_text": f"检索文本_{element_id}",
        "payload": {"ref": element_id},
        "content_hash": f"hash_{element_id}",
    }
    element.update(overrides)
    return element


def _without_key(element: dict, key: str) -> dict:
    """返回删除指定键后的元素副本（构造缺键违规元素）。

    Args:
        element: 原元素字典。
        key: 待删除的键名。
    Returns:
        删除键后的元素副本。
    """
    reduced = dict(element)
    del reduced[key]
    return reduced


def _broken_model() -> dict:
    """构造引用断裂模型（关系目标实体不存在，校验必报错误）。

    Returns:
        工作区模型 dict。
    """
    return make_model(
        entities=[make_entity("OBJ_X", "实体X")],
        relations=[make_relation("REL_A", "关系A", "OBJ_X", "OBJ_MISSING")],
        revision=2,
    )


def _warned_model() -> dict:
    """构造带警告但可入库的模型（实体名称以待处理标记开头）。

    Returns:
        工作区模型 dict。
    """
    return make_model(
        entities=[make_entity("OBJ_A", "【待讨论】商品")],
        relations=[make_relation("REL_A", "商品关系", "OBJ_A", "OBJ_A")],
    )


def _assert_marked_failed(stack: FakeStack) -> None:
    """断言账本恰以项目 ID 与平台地址被标记失败一次且消息非空。

    Args:
        stack: 已经历失败路径的替身栈。
    Returns:
        None；标记次数、参数或消息不符即失败。
    """
    assert len(stack.failed_args) == 1
    model_id, platform_url, error_msg = stack.failed_args[0]
    assert model_id == MOCK_PROJECT_ID
    assert platform_url == MOCK_BASE_URL
    assert error_msg
