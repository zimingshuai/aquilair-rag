"""验证只读 trace 查看工具的读取、按 id 选择与渲染（不触碰真实日志）。"""

import json
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR / "scripts"))

from show_trace import load_traces, render_trace


def _write_traces(tmp_path) -> Path:
    """在临时目录写两份按日 trace 文件并返回根目录。"""
    trace_dir = tmp_path / "logs"
    (trace_dir / "2026-12-20").mkdir(parents=True)
    (trace_dir / "2026-12-21").mkdir(parents=True)
    first = {
        "trace_id": "old0000000000001",
        "request_id": "req-1",
        "kind": "ontology",
        "query": "旧查询",
        "filters": {"project_id": "p1"},
        "stages": {"search": {"hits": [], "paths": {}}},
        "started_at": "2026-12-20T01:00:00+00:00",
        "total_ms": 10.0,
    }
    second = {
        "trace_id": "new0000000000002",
        "request_id": "req-2",
        "kind": "ontology",
        "query": "库存金额怎么算",
        "filters": {"project_id": "p1", "top_k": 5},
        "stages": {
            "encode": {"elapsed_ms": 120.5, "dense_dim": 1024, "sparse_nonzero": 9},
            "search": {
                "collection": "elements_p1",
                "limit": 15,
                "returned": 2,
                "elapsed_ms": 12.0,
                "paths_elapsed_ms": 13.0,
                "hits": [
                    {"id": "p1:rule:R1", "raw_score": 0.032},
                    {"id": "p1:rule:R2", "raw_score": 0.016},
                ],
                "paths": {
                    "dense": [{"id": "p1:rule:R1", "score": 0.8}],
                    "sparse": [
                        {"id": "p1:rule:R2", "score": 0.5},
                        {"id": "p1:rule:R1", "score": 0.4},
                    ],
                },
            },
            "final": {"top_k": 5, "threshold": None, "returned": 2,
                      "kept": [], "dropped_threshold": [], "dropped_top_k": []},
        },
        "started_at": "2026-12-21T01:00:00+00:00",
        "total_ms": 150.0,
    }
    for directory, record in (("2026-12-20", first), ("2026-12-21", second)):
        (trace_dir / directory / "retrieval_trace.jsonl").write_text(
            json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return trace_dir


def test_load_traces_reads_all_days_and_filters_by_date(tmp_path) -> None:
    """按开始时间升序返回全部记录；--date 只保留指定日期目录。"""
    trace_dir = _write_traces(tmp_path)
    records = load_traces(trace_dir)
    assert [record["trace_id"] for record in records] == [
        "old0000000000001", "new0000000000002",
    ]
    only_today = load_traces(trace_dir, date="2026-12-21")
    assert [record["trace_id"] for record in only_today] == ["new0000000000002"]
    assert load_traces(tmp_path / "missing") == []


def test_render_trace_marks_path_ranks_for_fused_hits(tmp_path) -> None:
    """渲染包含查询、阶段耗时、融合命中及分路名次标注。"""
    trace_dir = _write_traces(tmp_path)
    record = load_traces(trace_dir)[-1]
    text = render_trace(record)
    assert "trace_id=new0000000000002" in text
    assert "库存金额怎么算" in text
    assert "paths_elapsed_ms=13.0" in text
    # 融合第 1 名 R1：dense 第 1、sparse 第 2；融合第 2 名 R2：dense 未召回、sparse 第 1
    assert "p1:rule:R1  raw_score=0.032  dense#1 sparse#2" in text
    assert "p1:rule:R2  raw_score=0.016  dense#- sparse#1" in text
    assert "dense 分路明细" in text and "sparse 分路明细" in text