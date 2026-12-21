"""验证评估集 v1 的 schema、引用码与类别计数契约（不调用 LLM/检索服务）。"""

import json
import sys
from collections import Counter
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR / "scripts"))

from generate_dataset import CATEGORY_ORDER, load_corpus, validate_record


def test_dataset_v1_valid_against_corpus() -> None:
    """逐条校验 131 条记录的字段、ref_code、过滤条件与去重约束。"""
    corpus = load_corpus(EVAL_DIR / "datasets" / "corpus.v1.json")
    records = [
        json.loads(line)
        for line in (EVAL_DIR / "datasets" / "ontology_queries.v1.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(records) == 131
    ids = [record["id"] for record in records]
    assert len(ids) == len(set(ids))
    for record in records:
        validate_record(record, corpus)
    seen = set()
    for record in records:
        key = (record["project_id"], record["category"], record["query"].strip().lower())
        assert key not in seen, f"同类 query 重复：{record['query']}"
        seen.add(key)
    counts = Counter(record["category"] for record in records)
    assert set(counts) == set(CATEGORY_ORDER)
    assert counts["name"] == 24
    assert counts["semantic"] == 31
    assert counts["detail"] == 22
    assert counts["multi"] == 7
    assert counts["refcode"] == 13
    assert counts["code"] == 13
    assert counts["filtered"] == 6
    assert counts["disabled"] == 3
    assert counts["isolation"] == 8
    assert counts["constraint"] == 4