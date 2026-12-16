"""验证 MCP 门面：参数钳制、溯源四元组契约与结构化错误。

主要 Input：直接调用已注册的工具函数（``@mcp.tool`` 装饰器原样返回
函数，注册只影响协议层）。
主要 Output：工具返回字典或结构化 error 的断言结果。

隔离策略：共享检索服务的 ``_ensure_milvus`` 置空、``rag_system.retrieve``
与账本查询替换为可断言的桩函数——单元测试不触碰真实 Milvus；协议层
行为（SSE 握手/工具清单）由真实链路冒烟覆盖。
"""

import json
from datetime import datetime

import pytest

import mcp_server
from sources.documents import query_service as query_service_mod


# ===========一、测试辅助==========
@pytest.fixture()
def stub_env(monkeypatch) -> None:
    """公共隔离：跳过共享检索服务的 Milvus 连接。

    Args:
        monkeypatch: pytest 属性替换工具。
    Returns:
        None。
    """
    monkeypatch.setattr(query_service_mod, "_ensure_milvus", lambda: None)


def _stub_retrieve(monkeypatch, records=None, error=None) -> dict:
    """替换 ``rag_system.retrieve`` 并捕获调用参数。

    Args:
        monkeypatch: pytest 属性替换工具。
        records: 桩返回记录。
        error: 非空时抛出的异常。
    Returns:
        最近一次调用参数字典。
    """
    captured: dict = {}

    def fake_retrieve(
        query, knowledge_id, top_k=None, score_threshold=None, metadata_condition=None
    ):
        captured.update(
            {
                "query": query,
                "knowledge_id": knowledge_id,
                "top_k": top_k,
                "score_threshold": score_threshold,
                "metadata_condition": metadata_condition,
            }
        )
        if error is not None:
            raise error
        return records if records is not None else []

    monkeypatch.setattr(query_service_mod.rag_system, "retrieve", fake_retrieve)
    return captured


def _record() -> dict:
    """构造一条带完整溯源四元组的检索记录。

    Returns:
        records 元素样例。
    """
    return {
        "content": "冷链物流定义原文",
        "score": 0.9871,
        "title": "GBT+28577-2021.pdf",
        "metadata": {"doc_id": "d1", "parent_id": "p1", "score_source": "fusion_normalized"},
    }


# ===========二、search_knowledge 契约==========
def test_search_passes_defaults_and_knowledge_isolation(stub_env, monkeypatch) -> None:
    """验证默认参数与知识库隔离的透传关系。

    Args:
        stub_env: 公共隔离夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；参数变形或隔离丢失即失败。
    """
    captured = _stub_retrieve(monkeypatch, records=[_record()])
    result = mcp_server.search_knowledge("冷链温度要求")
    assert captured["knowledge_id"] == mcp_server.DEFAULT_KNOWLEDGE_ID
    assert captured["top_k"] == 3
    assert captured["score_threshold"] is None
    assert captured["metadata_condition"] is None
    assert result["count"] == 1
    # 溯源四元组完整（调研 §5：不学火山砍掉 score/title/metadata）。
    record = result["records"][0]
    assert {"content", "score", "title", "metadata"} <= set(record.keys())


def test_search_doc_id_filter_and_threshold_passthrough(stub_env, monkeypatch) -> None:
    """验证 doc_id 过滤走平坦条件、阈值大于 0 时透传。

    Args:
        stub_env: 公共隔离夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；过滤条件未生效即失败。
    """
    captured = _stub_retrieve(monkeypatch, records=[])
    mcp_server.search_knowledge("追溯要求", top_k=5, score_threshold=0.6, doc_id="d1")
    assert captured["metadata_condition"] == {"doc_id": "d1"}
    assert captured["score_threshold"] == 0.6


def test_search_clamps_out_of_range_params(stub_env, monkeypatch) -> None:
    """验证 top_k 与阈值越界时钳制到合法区间。

    Args:
        stub_env: 公共隔离夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；越界值透传即失败。
    """
    captured = _stub_retrieve(monkeypatch, records=[])
    mcp_server.search_knowledge("查询", top_k=99, score_threshold=1.5)
    assert captured["top_k"] == query_service_mod.MAX_TOP_K
    assert captured["score_threshold"] == 1.0

    captured.clear()
    mcp_server.search_knowledge("查询", top_k=0)
    assert captured["top_k"] == 1


def test_search_empty_query_returns_error_without_retrieval(
    stub_env, monkeypatch
) -> None:
    """验证空 query 返回结构化 error 且不触发检索。

    Args:
        stub_env: 公共隔离夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；空查询穿透到检索层即失败。
    """
    captured = _stub_retrieve(monkeypatch, records=[])
    result = mcp_server.search_knowledge("   ")
    assert "error" in result
    assert not captured


def test_tool_exception_becomes_structured_error(stub_env, monkeypatch) -> None:
    """验证内部异常被 catch-all 转为结构化 error（MCP 协议约束）。

    Args:
        stub_env: 公共隔离夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；异常穿透为协议错误即失败。
    """
    _stub_retrieve(monkeypatch, error=RuntimeError("Milvus down"))
    result = mcp_server.search_knowledge("任意查询")
    assert "RuntimeError" in result["error"]
    # 工具结果必须可 JSON 序列化（协议层直接编码）。
    json.dumps(result, ensure_ascii=False)


# ===========三、文档工具契约==========
def test_list_documents_trims_fields_and_sanitizes_time(stub_env, monkeypatch) -> None:
    """验证清单只保留白名单字段且时间字段转为 ISO 文本。

    Args:
        stub_env: 公共隔离夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；内部字段（etag 等）泄漏或时间不可序列化即失败。
    """

    def fake_rows(knowledge_id):
        """返回带内部字段与 datetime 的账本行样例。

        Args:
            knowledge_id: 知识库标识。
        Returns:
            账本行列表。
        """
        return [
            {
                "id": "d1",
                "title": "标准一",
                "file_type": "pdf",
                "status": "ingested",
                "chunk_count": 42,
                "error_msg": None,
                "updated_at": datetime(2026, 8, 27, 12, 0, 0),
                "etag": "内部字段不应出现",
                "object_key": "kb/d1/标准一.pdf",
            }
        ]

    monkeypatch.setattr(mcp_server.document_ledger, "get_documents_by_kb", fake_rows)
    result = mcp_server.list_documents()
    assert result["count"] == 1
    doc = result["documents"][0]
    assert set(doc.keys()) == set(mcp_server.LIST_DOC_FIELDS)
    assert doc["updated_at"] == "2026-08-27T12:00:00"
    json.dumps(result, ensure_ascii=False)


def test_document_status_found_and_missing(stub_env, monkeypatch) -> None:
    """验证状态查询命中返回账本行、未命中返回结构化 error。

    Args:
        stub_env: 公共隔离夹具。
        monkeypatch: pytest 属性替换工具。
    Returns:
        None；未知 ID 抛异常而非 error 即失败。
    """

    def fake_get(doc_id):
        """按 ID 返回样例行或 None。

        Args:
            doc_id: 文档标识。
        Returns:
            账本行字典或 None。
        """
        return (
            {"id": doc_id, "status": "failed", "error_msg": "OCR 失败"}
            if doc_id == "d1"
            else None
        )

    monkeypatch.setattr(mcp_server.document_ledger, "get_document_by_id", fake_get)
    found = mcp_server.get_document_status("d1")
    assert found["status"] == "failed"
    missing = mcp_server.get_document_status("nope")
    assert "error" in missing


# ===========四、health 与序列化==========
def test_health_reports_static_config() -> None:
    """验证健康工具返回存活状态与配置回显。

    Returns:
        None；缺少关键字段即失败。
    """
    result = mcp_server.health()
    assert result["status"] == "ok"
    assert result["knowledge_id"] == mcp_server.DEFAULT_KNOWLEDGE_ID
    # 工具清单与模块常量逐项一致：文档库 4 个 + 本体元数据 1 个。
    assert result["tools"] == list(mcp_server.TOOL_NAMES)
    assert len(result["tools"]) == 5


def test_jsonable_handles_nested_datetimes() -> None:
    """验证深层数据结构的 datetime 统一转 ISO 文本。

    Returns:
        None；嵌套时间未转换即失败。
    """
    raw = {"a": [datetime(2026, 1, 1)], "b": {"c": datetime(2026, 1, 2)}}
    converted = mcp_server._jsonable(raw)
    assert converted == {
        "a": ["2026-01-01T00:00:00"],
        "b": {"c": "2026-01-02T00:00:00"},
    }
    json.dumps(converted)
