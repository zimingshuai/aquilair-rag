"""验证本体检索编排的项目维度：默认单项目检索、显式项目与集合预初始化。

主要 Input：注入替身的 ``OntologyRetriever``（复用
``test_ontology_retriever`` 的替身与装配辅助）与 tmp_path 写出的最小
INI 配置（假值地址与项目 ID，可带多项目与默认项目行）。
主要 Output：缺省只检索默认项目（store 收到默认项目、表达式为单项目
等值）、显式 project_id 检索该项目、非法项目报错、``_ensure_collection``
对全部配置项目各 ensure 一次、list/get 的全项目与单项目语义的断言结果。

全部依赖为进程内替身：不连接真实 Milvus / 向量服务 / 本体平台；
配置与项目 ID 均为假值常量（真实值只进 config.ini，不出现在代码中）。
"""

import pytest

from test_ontology_retriever import (
    MOCK_PROJECT_ID,
    MOCK_PROJECT_ID_2,
    FakeEmbedder,
    FakeLedger,
    FakeStore,
    _hit,
    _retriever,
)


# ===========一、默认项目检索（缺省单项目）==========
def test_search_default_targets_first_project_when_default_unset(tmp_path) -> None:
    """验证多项目配置未写 default_project_id 时缺省检索首项（回退默认）。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；检索目标集合不是首项目或表达式仍为 in 列表即失败。
    """
    store = FakeStore()
    retriever = _retriever(
        tmp_path,
        store=store,
        project_ids=f"{MOCK_PROJECT_ID},{MOCK_PROJECT_ID_2}",
    )
    retriever.search("查询")
    # 缺省只查默认项目（回退取 project_ids 首项），不再检索全部项目。
    args = retriever.retrieval_service.args
    assert args["target"].collection_name == store.collection_name_for(MOCK_PROJECT_ID)
    assert args["expr"] == f'model_id == "{MOCK_PROJECT_ID}" and enabled == true'


def test_search_default_targets_configured_default_project(tmp_path) -> None:
    """验证显式配置 default_project_id 时缺省检索该项目（而非首项）。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；缺省目标与配置默认项目不符即失败。
    """
    store = FakeStore()
    retriever = _retriever(
        tmp_path,
        store=store,
        project_ids=f"{MOCK_PROJECT_ID},{MOCK_PROJECT_ID_2}",
        default_project_id=MOCK_PROJECT_ID_2,
    )
    retriever.search("查询")
    args = retriever.retrieval_service.args
    assert args["target"].collection_name == store.collection_name_for(MOCK_PROJECT_ID_2)
    assert args["expr"] == (
        f'model_id == "{MOCK_PROJECT_ID_2}" and enabled == true'
    )


def test_records_carry_target_project_model_id(tmp_path) -> None:
    """验证 records 的 model_id 为命中行来源项目（= 目标项目集合）。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；来源项目缺失或取值错误即失败。
    """
    # hits：两条命中（第一条来源默认项目，第二条改写来源为第二项目）。
    hits = [_hit("act_a", 0.8), _hit("act_b", 0.6)]
    hits[1]["entity"]["model_id"] = MOCK_PROJECT_ID_2
    records = _retriever(
        tmp_path,
        store=FakeStore(hits),
        project_ids=f"{MOCK_PROJECT_ID},{MOCK_PROJECT_ID_2}",
    ).search("查询", top_k=2)
    assert [record["model_id"] for record in records] == [MOCK_PROJECT_ID, MOCK_PROJECT_ID_2]


# ===========二、显式项目检索==========
def test_search_with_project_id_targets_that_project(tmp_path) -> None:
    """验证指定合法 project_id 时检索该项目集合（覆盖默认项目）。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；目标项目或表达式不符即失败。
    """
    store = FakeStore()
    retriever = _retriever(
        tmp_path,
        store=store,
        project_ids=f"{MOCK_PROJECT_ID},{MOCK_PROJECT_ID_2}",
    )
    retriever.search("查询", project_id=MOCK_PROJECT_ID_2)
    args = retriever.retrieval_service.args
    assert args["target"].collection_name == store.collection_name_for(MOCK_PROJECT_ID_2)
    assert args["expr"] == (
        f'model_id == "{MOCK_PROJECT_ID_2}" and enabled == true'
    )


def test_search_with_invalid_project_id_raises(tmp_path) -> None:
    """验证 project_id 不在配置列表时抛 ValueError 并列出可选项目。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；非法值穿透到编码或检索即失败。
    """
    embedder = FakeEmbedder()
    store = FakeStore()
    retriever = _retriever(
        tmp_path,
        store=store,
        embedder=embedder,
        project_ids=f"{MOCK_PROJECT_ID},{MOCK_PROJECT_ID_2}",
    )
    with pytest.raises(ValueError, match="project_id"):
        retriever.search("查询", project_id="not-configured")
    assert embedder.texts is None  # 校验先于编码
    assert retriever.retrieval_service.args is None  # 校验先于检索


# ===========三、集合预初始化与精确查询的项目语义==========
def test_ensure_collection_covers_all_projects_once(tmp_path) -> None:
    """验证集合初始化遍历全部配置项目各 ensure 一次（本进程一轮）。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；项目遗漏、顺序错误或重复初始化即失败。
    """
    store = FakeStore()
    retriever = _retriever(
        tmp_path,
        store=store,
        project_ids=f"{MOCK_PROJECT_ID},{MOCK_PROJECT_ID_2}",
    )
    retriever.search("查询")
    retriever.search("第二问")
    # 两个项目各 ensure 一次；多次检索不重复初始化（项目清单不再增长）。
    assert store.ensure_calls == 2
    assert store.ensure_project_ids == [MOCK_PROJECT_ID, MOCK_PROJECT_ID_2]


def test_list_and_get_with_project_id_passthrough(tmp_path) -> None:
    """验证 list_elements 与 get_element 的 project_id 校验与透传。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；非法值未拦截或合法值透传不符即失败。
    """
    ledger = FakeLedger(rows=[], element={"id": "x"})
    retriever = _retriever(
        tmp_path, ledger=ledger, project_ids=f"{MOCK_PROJECT_ID},{MOCK_PROJECT_ID_2}"
    )
    retriever.list_elements(project_id=MOCK_PROJECT_ID_2)
    assert ledger.list_args == (MOCK_PROJECT_ID_2, None, False)  # 指定项目 = 该项目集合
    retriever.get_element("REF_A", project_id=MOCK_PROJECT_ID)
    assert ledger.get_args == (MOCK_PROJECT_ID, "REF_A")
    # 非法项目：list 与 get 都在触达账本前报错。
    with pytest.raises(ValueError, match="project_id"):
        retriever.list_elements(project_id="not-configured")
    with pytest.raises(ValueError, match="project_id"):
        retriever.get_element("REF_A", project_id="not-configured")


def test_list_and_get_default_none_means_all_projects(tmp_path) -> None:
    """验证 list/get 缺省（None）保留「全部配置项目聚合」的管理面语义。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；缺省被改成单项目即失败（语义与语义检索不同，须区分）。
    """
    ledger = FakeLedger(rows=[], element={"id": "x"})
    retriever = _retriever(
        tmp_path, ledger=ledger, project_ids=f"{MOCK_PROJECT_ID},{MOCK_PROJECT_ID_2}"
    )
    retriever.list_elements()
    assert ledger.list_args == (None, None, False)
    retriever.get_element("REF_A")
    assert ledger.get_args == (None, "REF_A")
