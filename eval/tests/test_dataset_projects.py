"""验证评估集生成的项目泛化：档位选择、单项目过滤与单项目隔离（全替身，不联网）。"""

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR / "scripts"))

import generate_dataset as gd
from generate_dataset import (
    LARGE_PROFILE_MIN_ELEMENTS,
    LARGE_TARGET_QUOTAS,
    LARGE_TYPE_QUOTAS,
    SMALL_TARGET_QUOTAS,
    SMALL_TYPE_QUOTAS,
    build_dataset,
    load_corpus,
    select_profile,
    validate_record,
)


# ===========一、测试替身与合成语料==========
class _FakeLLMClient:
    """内存 LLM 替身：解析目标 JSON，按类别生成不泄露 refCode 的合法查询。"""

    def __init__(self) -> None:
        """初始化记录器与固定采样参数。"""
        self.model = "fake-model"
        self.temperature = 0.3
        self.calls = 0
        self.usage = Counter()
        self.categories: list[str] = []
        self._counter = 0

    def _next_query(self, prefix: str) -> str:
        """生成全局唯一的短中文查询（不含 refCode）。"""
        self._counter += 1
        return f"{prefix}{self._counter}"

    def chat_messages(self, messages: list[dict]) -> str:
        """按 user 提示里的类别与目标列表返回 JSON 数组。"""
        self.calls += 1
        self.usage["prompt_tokens"] += 1
        self.usage["completion_tokens"] += 1
        user_prompt = messages[-1]["content"]
        category = next(
            name for name in ("name", "semantic", "detail", "filtered", "disabled", "multi")
            if f"类别 {name}：" in user_prompt
        )
        self.categories.append(category)
        targets_text = user_prompt.split("目标列表（JSON）：\n", 1)[1]
        targets = json.loads(targets_text)
        if category == "name":
            items = [
                {
                    "ref_code": target["ref_code"],
                    "query": f"{target['name']}是什么{self._next_query('')}",
                }
                for target in targets
            ]
        elif category == "multi":
            items = [
                {
                    "group_id": target["group_id"],
                    "query": self._next_query("多元素主题查询"),
                }
                for target in targets
            ]
        else:
            prefix = {
                "semantic": "业务场景问法",
                "detail": "定义细节问法",
                "filtered": "过滤条件问法",
                "disabled": "停用元素问法",
            }[category]
            items = [
                {
                    "ref_code": target["ref_code"],
                    "query": self._next_query(prefix),
                }
                for target in targets
            ]
        return json.dumps(items, ensure_ascii=False)


def _element(
    ref_code: str,
    element_type: str,
    name: str,
    enabled: bool = True,
    code: str = "",
    description: str = "",
    details: dict | None = None,
) -> dict:
    """构造一条语料元素画像。"""
    return {
        "ref_code": ref_code,
        "element_type": element_type,
        "name": name,
        "enabled": enabled,
        "code": code,
        "description": description,
        "details": details or {},
    }


def _project_elements(prefix: str, names: tuple[str, str, str, str, str]) -> list[dict]:
    """构造 5 个元素（4 启用 + 1 停用）的迷你项目，含可选 keyword 聚类文本。"""
    rule_a, rule_b, action, function, disabled = names
    return [
        _element(
            f"RULE_{prefix}1", "rule", rule_a, code=f"rule_code_{prefix}_1",
            description="库存控制规则说明",
        ),
        _element(
            f"RULE_{prefix}2", "rule", rule_b, code=f"rule_code_{prefix}_2",
            description="采购计划规则说明",
        ),
        _element(
            f"ACT_{prefix}1", "action", action, code=f"act_code_{prefix}_1",
            description="库存动作说明",
        ),
        _element(
            f"FUNC_{prefix}1", "function", function, code=f"func_code_{prefix}_1",
            description="采购计划函数说明", details={"entry_func": f"entry_{prefix}"},
        ),
        _element(
            f"RULE_{prefix}D", "rule", disabled, enabled=False,
            code=f"rule_code_{prefix}_disabled", description="停用规则说明",
        ),
    ]


def _load_synthetic(tmp_path: Path, projects: dict[str, list[dict]]) -> dict:
    """把合成项目写成临时语料文件并返回 load_corpus 索引。"""
    data = {
        "meta": {
            "corpus_version": "vtest",
            "exported_at": "2026-12-22T00:00:00+00:00",
            "element_count": sum(len(items) for items in projects.values()),
        },
        "projects": {
            project_id: {
                "collection": f"elements_{project_id}",
                "ledger": {},
                "elements": elements,
            }
            for project_id, elements in projects.items()
        },
    }
    corpus_path = tmp_path / "corpus.test.json"
    corpus_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return load_corpus(corpus_path)


def _two_project_corpus(tmp_path: Path) -> dict:
    """构造含 A / B 两个 5 元素项目的合成语料。"""
    return _load_synthetic(
        tmp_path,
        {
            "A": _project_elements(
                "A", ("库存规则甲", "采购规则乙", "库存动作丙", "采购函数丁", "停用规则戊")
            ),
            "B": _project_elements(
                "B", ("库存规则子", "采购规则丑", "库存动作寅", "采购函数卯", "停用规则辰")
            ),
        },
    )


# ===========二、配额档位选择==========
def test_select_profile_uses_element_count_threshold() -> None:
    """元素数达到阈值用大项目档（合计 101），否则用小项目档（合计 30）。"""
    large_project = {"elements": [{} for _ in range(LARGE_PROFILE_MIN_ELEMENTS)]}
    small_project = {"elements": [{} for _ in range(LARGE_PROFILE_MIN_ELEMENTS - 1)]}
    large_targets, large_types = select_profile(large_project)
    small_targets, small_types = select_profile(small_project)
    assert large_targets == LARGE_TARGET_QUOTAS
    assert large_types == LARGE_TYPE_QUOTAS
    assert small_targets == SMALL_TARGET_QUOTAS
    assert small_types == SMALL_TYPE_QUOTAS
    assert sum(large_targets.values()) == 101
    assert sum(small_targets.values()) == 30


# ===========三、单项目与任意项目集生成==========
def test_build_dataset_single_project_filters_records_and_isolation(tmp_path: Path) -> None:
    """只生成目标项目记录；isolation 的 forbidden 来自另一项目；计数符合小档配额。"""
    corpus = _two_project_corpus(tmp_path)
    client = _FakeLLMClient()
    records = build_dataset(corpus, client, 20261222, project_ids=["A"])

    assert records
    assert {record["project_id"] for record in records} == {"A"}
    for record in records:
        validate_record(record, corpus)
    counts = Counter(record["category"] for record in records)
    assert counts["name"] == 4
    assert counts["semantic"] == 4
    assert counts["detail"] == 4
    assert counts["multi"] == 2
    assert counts["refcode"] == 3
    assert counts["code"] == 3
    assert counts["filtered"] == 2
    assert counts["disabled"] == 0
    assert counts["isolation"] == 4
    assert counts["constraint"] == 2

    isolation = [record for record in records if record["category"] == "isolation"]
    assert len(isolation) == 4
    project_b_refs = {element["ref_code"] for element in corpus["projects"]["B"]["elements"]}
    for record in isolation:
        assert record["forbidden_ref_codes"]
        assert set(record["forbidden_ref_codes"]) <= project_b_refs
    assert "disabled" not in client.categories


def test_build_dataset_single_project_corpus_skips_isolation(tmp_path: Path) -> None:
    """语料只有一个项目时不报错、跳过 isolation，记录全属于该项目。"""
    corpus = _load_synthetic(
        tmp_path,
        {
            "A": _project_elements(
                "A", ("库存规则甲", "采购规则乙", "库存动作丙", "采购函数丁", "停用规则戊")
            ),
        },
    )
    client = _FakeLLMClient()
    records = build_dataset(corpus, client, 20261222)
    assert records
    assert {record["project_id"] for record in records} == {"A"}
    assert all(record["category"] != "isolation" for record in records)
    for record in records:
        validate_record(record, corpus)


def test_build_dataset_rejects_unknown_blank_and_empty_projects(tmp_path: Path) -> None:
    """非法项目列表给出中文 ValueError（含非法项与可选项目），空列表直接报错。"""
    corpus = _two_project_corpus(tmp_path)
    client = _FakeLLMClient()
    with pytest.raises(ValueError) as exc_info:
        build_dataset(corpus, client, 20261222, project_ids=["MISSING"])
    message = str(exc_info.value)
    assert "MISSING" in message and "A" in message and "B" in message
    with pytest.raises(ValueError):
        build_dataset(corpus, client, 20261222, project_ids=[])
    with pytest.raises(ValueError):
        build_dataset(corpus, client, 20261222, project_ids=["  "])
    assert client.calls == 0


def test_build_dataset_v2_corpus_default_projects_keep_131_counts() -> None:
    """v2 真实语料不传 project_ids：按规模选档，类别总数保持 101 + 30 = 131。"""
    corpus = load_corpus(EVAL_DIR / "datasets" / "corpus.v1.json")
    client = _FakeLLMClient()
    records = build_dataset(corpus, client, gd.DEFAULT_SEED)
    assert len(records) == 131
    by_project = Counter(record["project_id"] for record in records)
    assert sorted(by_project.values()) == [30, 101]
    for record in records:
        validate_record(record, corpus)