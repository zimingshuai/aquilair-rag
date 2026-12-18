"""验证检索过程 trace：阶段记录、日志/JSONL 输出、入口包装与响应头。

主要 Input：进程内 trace 对象、检索服务替身与经 TestClient 构造的检索请求。
主要 Output：trace 阶段字段、retrieval_trace 日志行、JSONL 文件内容、
trace_id 回写响应头与异常后上下文恢复的验证结果。

隔离策略：检索力学、Milvus 就绪与检索器全部替换为替身；JSONL 路径指向
``tmp_path``，不触碰真实日志目录与外部服务。
"""

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

import api.admin as admin_mod
import retrieval.knowledge as knowledge_mod
import retrieval.ontology as ontology_mod
import retrieval.service as service_mod
import retrieval.trace as trace_mod
from retrieval.service import RetrievalService, RetrievalTarget
from retrieval.trace import (
    current_trace,
    finish_trace,
    get_last_trace_id,
    start_trace,
)


# ===========一、测试替身==========
class _FakeEmbedder:
    """编码器替身：返回固定的二维稠密向量与单非零稀疏向量。"""

    def encode(self, texts):
        """忽略输入并返回固定双向量。"""
        return [[0.1, 0.2]], [{1: 0.5}]


def _trace_file(tmp_path, monkeypatch) -> str:
    """把 trace 文件重定向到临时路径并返回它。"""
    path = str(tmp_path / "retrieval_trace.jsonl")
    monkeypatch.setattr(trace_mod.config, "RETRIEVAL_TRACE_FILE", path)
    return path


def _read_last(path: str) -> dict:
    """读取 JSONL 文件最后一行并反序列化。"""
    with open(path, encoding="utf-8") as handle:
        return json.loads(handle.read().strip().splitlines()[-1])


# ===========二、trace 对象与落盘==========
def test_trace_writes_log_and_jsonl_and_restores_context(tmp_path, monkeypatch, caplog):
    """trace 结束写入应用日志与 JSONL，并恢复上下文、记录 last_trace_id。"""
    path = _trace_file(tmp_path, monkeypatch)
    caplog.set_level("INFO", logger="rag-servers")
    long_query = "查" * 300
    trace = start_trace(long_query, "knowledge", knowledge_id="kb-1")
    trace.add_stage("encode", elapsed_ms=1.5)
    assert current_trace() is trace
    finish_trace(trace)

    assert current_trace() is None
    assert get_last_trace_id() == trace.trace_id
    payload = _read_last(path)
    assert payload["trace_id"] == trace.trace_id
    assert payload["kind"] == "knowledge"
    assert len(payload["query"]) == 200
    assert payload["filters"] == {"knowledge_id": "kb-1"}
    assert payload["stages"]["encode"]["elapsed_ms"] == 1.5
    assert any(
        record.getMessage().startswith("retrieval_trace ")
        and trace.trace_id in record.getMessage()
        for record in caplog.records
    )


def test_trace_records_failure_summary_but_still_writes(tmp_path, monkeypatch):
    """检索失败时 trace 记录异常摘要并照常落盘。"""
    path = _trace_file(tmp_path, monkeypatch)
    trace = start_trace("q", "knowledge")
    trace.set_error(RuntimeError("检索失败"))
    finish_trace(trace)
    payload = _read_last(path)
    assert payload["error"] == "RuntimeError: 检索失败"


# ===========三、各阶段埋点==========
def test_service_records_encode_and_search_stages(tmp_path, monkeypatch) -> None:
    """统一检索服务在 trace 中记录编码与混合检索阶段。"""
    _trace_file(tmp_path, monkeypatch)
    monkeypatch.setattr(
        service_mod,
        "execute_hybrid_search",
        lambda **kwargs: [{"id": "c1", "score": 0.9, "entity": {}}],
    )
    service = RetrievalService(embedder=_FakeEmbedder())
    target = RetrievalTarget(
        client=object(),
        collection_name="chunks",
        output_fields=("text",),
        metric_type="IP",
    )
    trace = start_trace("查询", "knowledge")
    service.retrieve("查询", target, limit=3)
    finish_trace(trace)
    stages = trace.to_dict()["stages"]
    assert stages["encode"]["dense_dim"] == 2
    assert stages["encode"]["sparse_nonzero"] == 1
    assert stages["search"]["returned"] == 1
    assert stages["search"]["hits"] == [{"id": "c1", "raw_score": 0.9}]


def test_knowledge_final_stage_lists_kept_and_dropped(tmp_path, monkeypatch) -> None:
    """文档库最终阶段记录保留、阈值淘汰与 top_k 淘汰的主键与分数。"""
    _trace_file(tmp_path, monkeypatch)
    parents = [
        {
            "parent_id": f"p{index}",
            "fusion_score": score,
            "content": "正文",
            "metadata": {"title": "标题"},
        }
        for index, score in enumerate([1.0, 0.8, 0.2], start=1)
    ]
    trace = start_trace("查询", "knowledge")
    records = knowledge_mod.rag_system._build_records(
        parents, top_k=3, score_threshold=0.5
    )
    finish_trace(trace)
    final = trace.to_dict()["stages"]["final"]
    assert len(records) == 2
    assert final["returned"] == 2
    assert [item["parent_id"] for item in final["kept"]] == ["p1", "p2"]
    assert [
        item["parent_id"] for item in final["dropped_threshold"]
    ] == ["p3"]


def test_ontology_final_stage_lists_top_k_drops(tmp_path, monkeypatch) -> None:
    """本体检索最终阶段记录被 top_k 淘汰的元素主键。"""
    _trace_file(tmp_path, monkeypatch)
    hits = [
        {"id": "e1", "score": 1.0, "entity": {"name": "一"}},
        {"id": "e2", "score": 0.5, "entity": {"name": "二"}},
    ]
    trace = start_trace("查询", "ontology")
    records = ontology_mod.OntologyRetriever._score_and_build(
        SimpleNamespace(logger=ontology_mod.logger), hits, top_k=1, score_threshold=None
    )
    finish_trace(trace)
    final = trace.to_dict()["stages"]["final"]
    assert [record["element_id"] for record in records] == ["e1"]
    assert [item["element_id"] for item in final["dropped_top_k"]] == ["e2"]


# ===========四、入口包装与响应头==========
def test_search_knowledge_wraps_trace_and_restores_context(
    tmp_path, monkeypatch
) -> None:
    """共享检索入口在执行期间暴露 trace，返回后恢复上下文并落盘。"""
    path = _trace_file(tmp_path, monkeypatch)
    seen = {}
    monkeypatch.setattr(knowledge_mod, "_ensure_milvus", lambda: None)

    def fake_retrieve(query, **kwargs):
        """记录检索执行期间可见的 trace 并返回固定记录。"""
        seen["trace"] = current_trace()
        return [{"content": "x", "score": 0.9, "title": "t", "metadata": {}}]

    monkeypatch.setattr(knowledge_mod.rag_system, "retrieve", fake_retrieve)
    result = knowledge_mod.search_knowledge("冷链要求")
    assert set(result) == {"knowledge_id", "query", "count", "records"}
    assert seen["trace"] is not None
    assert seen["trace"].kind == "knowledge"
    assert current_trace() is None
    assert _read_last(path)["filters"]["knowledge_id"] == result["knowledge_id"]


def test_search_endpoint_returns_trace_id_header(tmp_path, monkeypatch) -> None:
    """HTTP 检索成功后通过 X-Retrieval-Trace-ID 回写 trace_id。"""
    path = _trace_file(tmp_path, monkeypatch)
    monkeypatch.setattr(admin_mod, "ADMIN_API_KEY", "admin-key")
    monkeypatch.setattr(admin_mod, "SEARCH_API_KEY", "search-key")
    monkeypatch.setattr(knowledge_mod, "_ensure_milvus", lambda: None)
    monkeypatch.setattr(
        knowledge_mod.rag_system,
        "retrieve",
        lambda query, **kwargs: [],
    )
    client = TestClient(admin_mod.create_admin_app())
    response = client.post(
        "/api/search/knowledge",
        json={"query": "冷链要求"},
        headers={"Authorization": "Bearer search-key"},
    )
    assert response.status_code == 200
    trace_id = response.headers["x-retrieval-trace-id"]
    assert trace_id == _read_last(path)["trace_id"]
