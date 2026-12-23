"""验证检索过程 trace：阶段记录、日志/JSONL 输出与入口包装。

主要 Input：进程内 trace 对象、检索服务替身与共享检索服务的调用。
主要 Output：trace 阶段字段、retrieval_trace 日志行、JSONL 文件内容与
异常后上下文恢复的验证结果。

隔离策略：检索力学与本体检索器替换为替身；JSONL 路径指向 ``tmp_path``，
不触碰真实日志目录与外部服务。
"""

import json
from pathlib import Path
from types import SimpleNamespace

import retrieval.ontology as ontology_mod
import retrieval.service as service_mod
import retrieval.trace as trace_mod
from base.create_logger import bind_request_id, reset_request_id
from retrieval.service import RetrievalService, RetrievalTarget
from retrieval.trace import (
    close_trace_writer,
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
    """把 trace 基文件重定向到临时目录并返回当日实际文件路径（按日期分目录）。"""
    base_path = str(tmp_path / "retrieval_trace.jsonl")
    monkeypatch.setattr(trace_mod.config, "RETRIEVAL_TRACE_FILE", base_path)
    return trace_mod.current_trace_path()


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
    trace = start_trace(long_query, "ontology", project_id="proj-1")
    trace.add_stage("encode", elapsed_ms=1.5)
    assert current_trace() is trace
    finish_trace(trace)
    trace_mod.flush_trace()

    assert current_trace() is None
    assert get_last_trace_id() == trace.trace_id
    payload = _read_last(path)
    assert payload["trace_id"] == trace.trace_id
    assert payload["kind"] == "ontology"
    assert len(payload["query"]) == 200
    assert payload["filters"] == {"project_id": "proj-1"}
    assert payload["stages"]["encode"]["elapsed_ms"] == 1.5
    assert any(
        record.getMessage().startswith("====检索完成==")
        and trace.trace_id in record.getMessage()
        for record in caplog.records
    )


def test_trace_records_failure_summary_but_still_writes(tmp_path, monkeypatch):
    """检索失败时 trace 记录异常摘要并照常落盘。"""
    path = _trace_file(tmp_path, monkeypatch)
    trace = start_trace("q", "ontology")
    trace.set_error(RuntimeError("检索失败"))
    finish_trace(trace)
    trace_mod.flush_trace()
    payload = _read_last(path)
    assert payload["error"] == "RuntimeError: 检索失败"


# ===========三、各阶段埋点==========
def test_service_records_encode_and_search_stages(tmp_path, monkeypatch) -> None:
    """统一检索服务在 trace 中记录编码、混合检索与分路召回明细阶段。"""
    _trace_file(tmp_path, monkeypatch)
    monkeypatch.setattr(
        service_mod,
        "execute_hybrid_search",
        lambda **kwargs: [{"id": "e1", "score": 0.9, "entity": {}}],
    )
    captured_paths_call: dict = {}

    def _fake_collect(**kwargs):
        """记录分路采集参数并返回两路明细。"""
        captured_paths_call.update(kwargs)
        return {
            "dense": [{"id": "e1", "score": 0.8}],
            "sparse": [{"id": "e1", "score": 0.4}],
        }

    monkeypatch.setattr(service_mod, "collect_path_hits", _fake_collect)
    service = RetrievalService(embedder=_FakeEmbedder())
    target = RetrievalTarget(
        client=object(),
        collection_name="elements_demo",
        output_fields=("name",),
        metric_type="IP",
    )
    trace = start_trace("查询", "ontology")
    service.retrieve("查询", target, limit=3)
    finish_trace(trace)
    trace_mod.flush_trace()
    stages = trace.to_dict()["stages"]
    assert stages["encode"]["dense_dim"] == 2
    assert stages["encode"]["sparse_nonzero"] == 1
    assert stages["search"]["returned"] == 1
    assert stages["search"]["hits"] == [{"id": "e1", "raw_score": 0.9}]
    assert stages["search"]["paths"] == {
        "dense": [{"id": "e1", "score": 0.8}],
        "sparse": [{"id": "e1", "score": 0.4}],
    }
    assert captured_paths_call["collection_name"] == "elements_demo"
    assert captured_paths_call["limit"] == 3


def test_service_records_path_error_without_hiding_hybrid_hits(
    tmp_path, monkeypatch, caplog
) -> None:
    """分路明细采集失败时保留混合检索结果，trace 记 paths_error 并告警。"""
    _trace_file(tmp_path, monkeypatch)
    monkeypatch.setattr(
        service_mod,
        "execute_hybrid_search",
        lambda **kwargs: [{"id": "e1", "score": 0.9, "entity": {}}],
    )

    def _fail_collect(**kwargs):
        """模拟单路检索失败。"""
        raise RuntimeError("单路检索失败")

    monkeypatch.setattr(service_mod, "collect_path_hits", _fail_collect)
    service = RetrievalService(embedder=_FakeEmbedder())
    target = RetrievalTarget(
        client=object(),
        collection_name="elements_demo",
        output_fields=("name",),
        metric_type="IP",
    )
    trace = start_trace("查询", "ontology")
    hits = service.retrieve("查询", target, limit=3)
    finish_trace(trace)
    trace_mod.flush_trace()
    assert [hit["id"] for hit in hits] == ["e1"]
    search_stage = trace.to_dict()["stages"]["search"]
    assert "paths" not in search_stage
    assert "RuntimeError: 单路检索失败" in search_stage["paths_error"]
    assert "====分路召回明细采集失败==" in caplog.text


def test_service_skips_path_details_when_disabled(tmp_path, monkeypatch) -> None:
    """关闭 trace_path_details 时不做单路检索、trace 无 paths 字段。"""
    _trace_file(tmp_path, monkeypatch)
    monkeypatch.setattr(
        service_mod,
        "execute_hybrid_search",
        lambda **kwargs: [{"id": "e1", "score": 0.9, "entity": {}}],
    )
    called = []

    def _fail_if_called(**kwargs):
        """若被调用则记录并抛错。"""
        called.append(kwargs)
        raise AssertionError("不应调用分路采集")

    monkeypatch.setattr(service_mod, "collect_path_hits", _fail_if_called)
    service = RetrievalService(embedder=_FakeEmbedder(), trace_path_details=False)
    target = RetrievalTarget(
        client=object(),
        collection_name="elements_demo",
        output_fields=("name",),
        metric_type="IP",
    )
    trace = start_trace("查询", "ontology")
    service.retrieve("查询", target, limit=3)
    finish_trace(trace)
    trace_mod.flush_trace()
    assert called == []
    assert "paths" not in trace.to_dict()["stages"]["search"]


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
    trace_mod.flush_trace()
    final = trace.to_dict()["stages"]["final"]
    assert [record["element_id"] for record in records] == ["e1"]
    assert [item["element_id"] for item in final["dropped_top_k"]] == ["e2"]


# ===========四、入口包装==========
def test_search_ontology_wraps_trace_and_restores_context(
    tmp_path, monkeypatch
) -> None:
    """共享检索入口在执行期间暴露 trace，返回后恢复上下文并落盘。"""
    path = _trace_file(tmp_path, monkeypatch)
    seen = {}

    def fake_search(query, **kwargs):
        """记录检索执行期间可见的 trace 并返回空结果。"""
        seen["trace"] = current_trace()
        return []

    monkeypatch.setattr(
        ontology_mod,
        "_get_ontology_retriever",
        lambda: SimpleNamespace(search=fake_search),
    )
    project_id = ontology_mod.ontology_config.PROJECT_ID
    result = ontology_mod.search_ontology("库存风险金额", project_id=project_id)
    assert set(result) == {"model_id", "query", "count", "elements"}
    assert seen["trace"] is not None
    assert seen["trace"].kind == "ontology"
    assert current_trace() is None
    trace_mod.flush_trace()
    assert _read_last(path)["filters"]["project_id"] == project_id


def test_direct_search_ontology_trace_readable_without_explicit_flush(
    tmp_path, monkeypatch
) -> None:
    """直接调用 search_ontology（非 HTTP）后不调用 flush 即可读取 trace 文件。"""
    path = _trace_file(tmp_path, monkeypatch)
    monkeypatch.setattr(trace_mod.config, "TRACE_BUFFER_SIZE", 32)
    monkeypatch.setattr(trace_mod.config, "LOG_FLUSH_INTERVAL_SECONDS", 60)

    def fake_search(query, **kwargs):
        """返回空结果的本体检索替身。"""
        return []

    monkeypatch.setattr(
        ontology_mod,
        "_get_ontology_retriever",
        lambda: SimpleNamespace(search=fake_search),
    )
    project_id = ontology_mod.ontology_config.PROJECT_ID
    # 显式绑定非 HTTP 默认上下文，避免其它用例残留的请求标识影响判定。
    token = bind_request_id("-")
    try:
        close_trace_writer()
        assert not Path(path).exists()
        ontology_mod.search_ontology("直接调用查询", project_id=project_id)
        payload = _read_last(path)
        assert payload["trace_id"] == get_last_trace_id()
        assert payload["request_id"] == "-"
        assert payload["filters"]["project_id"] == project_id
    finally:
        reset_request_id(token)
        close_trace_writer()


# ===========五、HTTP 响应后独立消费者读取 trace==========
def test_http_response_consumer_reads_trace_without_explicit_flush(
    tmp_path, monkeypatch
) -> None:
    """HTTP 响应返回后不调用 flush_trace，独立消费者即可直接读到刚完成的 trace。"""
    from api import v1_retrieval
    from tests.v1_test_support import PROJECT_A, build_v1_env, install_admin_key

    path = _trace_file(tmp_path, monkeypatch)
    monkeypatch.setattr(trace_mod.config, "TRACE_BUFFER_SIZE", 32)
    monkeypatch.setattr(trace_mod.config, "LOG_FLUSH_INTERVAL_SECONDS", 60)
    real_search = ontology_mod.search_ontology
    env = build_v1_env(monkeypatch)
    monkeypatch.setattr(
        v1_retrieval.ontology_service, "search_ontology", real_search
    )
    monkeypatch.setattr(
        v1_retrieval, "get_last_trace_id", trace_mod.get_last_trace_id
    )
    monkeypatch.setattr(
        ontology_mod,
        "ontology_config",
        SimpleNamespace(
            PROJECT_IDS=(PROJECT_A,),
            INDEXED_ELEMENT_TYPES=("rule", "action", "function"),
            RETRIEVAL_K=5,
        ),
    )

    class _Retriever:
        """检索器替身：记录 search 阶段并返回一条命中。"""

        def search(self, query, **kwargs):
            """在 trace 中写入 search 阶段并返回固定命中记录。"""
            trace = current_trace()
            if trace is not None:
                trace.add_stage(
                    "search", returned=1, project_id=kwargs.get("project_id")
                )
            return [
                {
                    "element_id": f"{PROJECT_A}:rule:R-1",
                    "model_id": PROJECT_A,
                    "element_type": "rule",
                    "ref_code": "R-1",
                    "name": "规则一",
                    "parent_id": f"{PROJECT_A}:rule:R-1",
                    "enabled": True,
                    "score": 0.9,
                    "score_source": "fusion_normalized",
                    "payload": {"name": "规则一"},
                }
            ]

    monkeypatch.setattr(
        ontology_mod, "_get_ontology_retriever", lambda: _Retriever()
    )
    headers = install_admin_key(monkeypatch)
    try:
        close_trace_writer()
        assert not Path(path).exists()
        response = env.client.post(
            "/v1/retrieval/search",
            headers=headers,
            json={
                "query": "规则",
                "knowledge_ids": [f"ontology:{PROJECT_A}"],
                "include_payload": False,
            },
        )
        assert response.status_code == 200
        data = response.json()["data"]
        assert len(data["trace_ids"]) == 1
        # 不调用 trace_mod.flush_trace()：HTTP 响应返回时 trace 必须已落盘。
        payload = _read_last(path)
        assert payload["trace_id"] == data["trace_ids"][0]
        assert payload["request_id"] == response.headers["x-request-id"]
        assert payload["stages"]["search"]["returned"] == 1
    finally:
        close_trace_writer()
