"""验证本体同步编排的失败与边界路径：失败标记、契约校验、并发互斥与零元素（不连真实服务）。

主要 Input：带故障注入的替身栈（见 ontology_indexer_fakes）、monkeypatch
注入的校验器意外异常与畸形元素行。
主要 Output：各失败路径 mark_failed 参数与原样抛出、失败后下游停摆、
元素契约违规点名、并发重入互斥与零元素模型跳过编码的断言结果。

全部依赖为进程内替身：不连接真实 Milvus / 向量服务 / 本体平台；
配置与项目 ID 均为假值常量（真实值只进 config.ini，不出现在代码中）。
"""

import pytest

import ingestion.ontology.indexer as indexer_module
from ingestion.ontology.indexer import (
    OntologySyncBusyError,
    OntologyValidationError,
    validate_elements,
)
from ingestion.ontology.metadata_client import MetadataRequestError
from ingestion.ontology.model import ModelIndex
from ingestion.ontology.validate import validate_model
from ontology_indexer_fakes import (
    EXPECTED_INGEST_SEQUENCE,
    MOCK_PROJECT_ID,
    FakeStack,
    _assert_marked_failed,
    _broken_model,
    _element,
    _failed_sync,
    _make,
    _without_key,
)


# ===========一、失败路径参数化==========
# FAILURE_CASES：失败路径用例（用例名、带故障注入的替身栈、期望异常类型、期望消息片段）。
FAILURE_CASES = [
    (
        "fetch",
        FakeStack(client_error=MetadataRequestError("平台不可用")),
        MetadataRequestError,
        "平台不可用",
    ),
    (
        "ensure_collection",
        FakeStack(ensure_error=RuntimeError("集合字段不一致")),
        RuntimeError,
        "集合字段不一致",
    ),
    (
        "encode_count_mismatch",
        FakeStack(wrong_count_batch=0),
        RuntimeError,
        "数量不符",
    ),
    (
        "ledger_replace",
        FakeStack(replace_error=RuntimeError("账本写入失败")),
        RuntimeError,
        "账本写入失败",
    ),
    (
        "ledger_query",
        FakeStack(get_error=RuntimeError("账本查询失败")),
        RuntimeError,
        "账本查询失败",
    ),
    (
        "mark_failed_fails_too",
        FakeStack(
            client_error=RuntimeError("平台故障"),
            mark_error=RuntimeError("Milvus 不可用"),
        ),
        RuntimeError,
        "平台故障",
    ),
]


@pytest.mark.parametrize(
    "name,stack,exc_type,message",
    FAILURE_CASES,
    ids=[case[0] for case in FAILURE_CASES],
)
def test_failure_paths_mark_failed_and_reraise(tmp_path, name, stack, exc_type, message) -> None:
    """验证各失败路径：mark_failed 以项目 ID 与平台地址被调用且原样抛出。

    Args:
        tmp_path: pytest 临时目录。
        name: 用例名（仅参数化标识）。
        stack: 带故障注入的替身栈。
        exc_type: 期望的原始异常类型。
        message: 期望出现在异常消息中的片段。
    Returns:
        None；异常类型改变、消息缺失或误标即失败。
    """
    error, ledger = _failed_sync(tmp_path, stack)
    assert isinstance(error, exc_type)
    assert message in str(error)
    _assert_marked_failed(ledger)


# ===========二、失败后下游停摆与校验失败==========
def test_failures_stop_downstream_writes(tmp_path) -> None:
    """验证失败后下游停摆：编码失败不写 Milvus，清理失败不记账，写入失败不记账。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；失败后继续写库或漏标失败即失败。
    """
    #   1. 编码失败：delete / insert / replace 全部未发生。
    stack = FakeStack(encode_error=RuntimeError("编码失败"))
    _, indexer = _make(tmp_path, stack)
    with pytest.raises(RuntimeError, match="编码失败"):
        indexer.sync()
    _assert_marked_failed(stack)
    assert stack.inserted_rows is None
    assert stack.replaced == []
    #   2. 清理旧行失败：新行可能已写入，但不再写账本（旧行回收由下轮重试）。
    stack = FakeStack(delete_error=RuntimeError("删除失败"))
    _, indexer = _make(tmp_path, stack)
    with pytest.raises(RuntimeError, match="删除失败"):
        indexer.sync()
    _assert_marked_failed(stack)
    assert stack.inserted_rows is not None
    assert stack.replaced == []
    #   3. 写入失败：不写账本（replace 未发生）。
    stack = FakeStack(insert_error=RuntimeError("写入失败"))
    _, indexer = _make(tmp_path, stack)
    with pytest.raises(RuntimeError, match="写入失败"):
        indexer.sync()
    _assert_marked_failed(stack)
    assert stack.replaced == []


def test_index_build_failure_marks_failed_and_reraises(tmp_path, monkeypatch) -> None:
    """验证索引构建与校验步骤意外抛异常：mark_failed 后原样抛出。

    现有校验器对任意畸形输入都收集为错误清单而不抛异常，故用
    monkeypatch 替换 ``ingestion.ontology.indexer.validate_model`` 注入意外异常。

    Args:
        tmp_path: pytest 临时目录。
        monkeypatch: pytest 夹具（替换 indexer 模块的 validate_model 绑定）。
    Returns:
        None；异常被吞、误标或单元化被误触发即失败。
    """
    def _boom(model) -> None:
        """替身校验器：模拟校验器内部意外异常。"""
        raise RuntimeError("校验器内部错误")

    monkeypatch.setattr(indexer_module, "validate_model", _boom)
    error, ledger = _failed_sync(tmp_path)
    assert isinstance(error, RuntimeError)
    assert "校验器内部错误" in str(error)
    _assert_marked_failed(ledger)
    assert ledger.received_model is None  # 校验失败发生在单元化之前


def test_validation_failure_marks_failed_and_raises(tmp_path) -> None:
    """验证校验失败：抛 OntologyValidationError 且 errors 为完整错误列表。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；错误列表缺失、错误文本未进失败标记或单元化被误触发即失败。
    """
    data = _broken_model()
    error, ledger = _failed_sync(tmp_path, FakeStack(data=data))
    expected_errors = validate_model(ModelIndex(data, MOCK_PROJECT_ID)).errors
    assert expected_errors  # 前置：夹具确实带错误
    assert isinstance(error, OntologyValidationError)
    assert error.errors == expected_errors
    assert isinstance(error, ValueError)  # 继承语义：按 ValueError 可捕获
    _assert_marked_failed(ledger)
    assert expected_errors[0] in ledger.failed_args[0][2]
    assert ledger.received_model is None  # 校验失败发生在单元化之前


def test_contract_violation_marks_failed_and_raises(tmp_path) -> None:
    """验证契约违规：抛 ValueError 点名字段，mark_failed 后原样抛出。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；缺键元素未被拦截或误标即失败。
    """
    bad = _without_key(_element("a"), "search_text")
    error, ledger = _failed_sync(tmp_path, FakeStack(elements=[bad]))
    assert isinstance(error, ValueError)
    assert "search_text" in str(error)
    _assert_marked_failed(ledger)


# ===========三、元素契约校验==========
# ELEMENT_CONTRACT_CASES：元素契约违规用例（消息关键词 -> 违规元素列表）。
ELEMENT_CONTRACT_CASES = [
    ("缺少必需键", [_without_key(_element("a"), "name")]),
    ("id 必须为非空字符串", [_element("a", id="   ")]),
    (
        "id 重复",
        [
            _element("dup", id="dup-id"),
            _element("dup2", element_type="function", id="dup-id"),
        ],
    ),
    ("model_id", [_element("a", model_id="other-project")]),
    ("element_type", [_element("a", element_type="widget")]),
    ("enabled", [_element("a", enabled="yes")]),
    ("payload", [_element("a", payload=["not-dict"])]),
]


def test_validate_elements_passes_valid_elements() -> None:
    """验证满足契约的元素列表通过校验。

    Args:
        无。
    Returns:
        None；合法元素被误拒即失败。
    """
    validate_elements(
        [_element("a"), _element("b", element_type="function")],
        MOCK_PROJECT_ID,
    )


@pytest.mark.parametrize(
    "keyword,elements",
    ELEMENT_CONTRACT_CASES,
    ids=[case[0] for case in ELEMENT_CONTRACT_CASES],
)
def test_validate_elements_violations_raise(keyword, elements) -> None:
    """验证各契约违规抛 ValueError 且消息点名违规内容。

    Args:
        keyword: 期望出现在异常消息中的关键词。
        elements: 违规元素列表。
    Returns:
        None；违规未被拦截或未点名即失败。
    """
    with pytest.raises(ValueError, match=keyword):
        validate_elements(elements, MOCK_PROJECT_ID)


# ===========四、并发互斥与零元素==========
def test_sync_reentry_raises_busy_error_then_unlocks(tmp_path) -> None:
    """验证同步期间重入抛 OntologySyncBusyError，结束后锁已释放。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；重入未被拦截或锁未释放即失败。
    """
    call_log: list = []
    holder: dict = {}  # 持有被测实例（回调内重入用）

    def _reenter() -> None:
        """fetch 执行期间再次触发 sync，验证互斥锁生效。"""
        try:
            holder["indexer"].sync()
        except OntologySyncBusyError as exc:
            call_log.append(f"busy:{exc}")

    stack = FakeStack(call_log=call_log, after_call=_reenter)
    _, indexer = _make(tmp_path, stack)
    holder["indexer"] = indexer
    result = indexer.sync()
    assert result["skipped"] is False
    assert call_log[0] == "fetch"
    assert call_log[1].startswith("busy:")  # 重入调用抛出 busy
    second = indexer.sync(force=True)  # 结束后锁已释放，可再次同步
    assert second["skipped"] is False


def test_sync_zero_elements_skips_encode_but_replaces(tmp_path) -> None:
    """验证零元素模型不调用编码，仍执行删旧、写入与账本替换。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；编码被误调或替换链路缺失即失败。
    """
    call_log: list = []
    stack = FakeStack(call_log=call_log, elements=[])
    _, indexer = _make(tmp_path, stack)
    result = indexer.sync()
    assert call_log == [step for step in EXPECTED_INGEST_SEQUENCE if step != "encode"]
    assert stack.batches == []
    assert stack.inserted_rows == []
    assert stack.deleted_ids == [MOCK_PROJECT_ID]
    assert stack.replaced[0]["element_count"] == 0
    per_project = result["projects"][MOCK_PROJECT_ID]
    assert per_project["element_count"] == 0
    assert per_project["counts_by_type"] == {}
