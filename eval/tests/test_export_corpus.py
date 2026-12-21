"""验证语料快照导出：分页只读查询、元素画像与写文件保护（不连真实 Milvus）。"""

import json
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR / "scripts"))

from export_corpus import (
    build_profile,
    default_collection_name,
    export_corpus,
    query_all,
    write_corpus,
)


# ===========一、测试替身==========
class _FakeClient:
    """MilvusClient 替身：按集合返回预设行并记录 query 入参。"""

    def __init__(self, data: dict[str, list[dict]]) -> None:
        """保存集合名 → 行列表的预设数据。"""
        self.data = data
        self.calls: list[dict] = []

    def query(self, collection_name, filter, output_fields, limit, offset=0, consistency_level=None):
        """记录入参并返回对应集合的切片（模拟 offset 分页）。"""
        self.calls.append({
            "collection_name": collection_name,
            "filter": filter,
            "output_fields": list(output_fields),
            "limit": limit,
            "offset": offset,
            "consistency_level": consistency_level,
        })
        rows = self.data.get(collection_name, [])
        return rows[offset : offset + limit]


def _element_rows() -> list[dict]:
    """构造一个项目内 3 条元素行（function / action / rule，payload 含 dict 与 JSON 串）。"""
    function_payload = {
        "definition": {
            "code": "fn_a",
            "description": "函数描述",
            "status": "published",
            "version": "v1.1.0",
            "packageRef": {"entryFunc": "run_a"},
            "inputs": [{"name": "x", "valueType": "integer"}, {"valueType": "string"}],
        }
    }
    action_payload = json.dumps({
        "definition": {
            "code": "act_a",
            "description": "动作描述",
            "executionMode": "serial",
            "parameters": [{"name": "$p"}, {"valueType": "string"}],
            "steps": [
                {
                    "stepType": "function", "name": "调用函数",
                    "function": {
                        "functionRefCode": "FUNC_A", "functionVersion": "v1.0.0",
                        "packageRef": {"entryFunc": "run_a"},
                    },
                },
                {
                    "stepType": "data", "name": "写数据",
                    "data": {"targetEntityRefCode": "OBJ_X", "operation": "update"},
                },
                {"stepType": "notification", "name": "通知", "notification": {"channel": "email"}},
                "非字典步骤",
            ],
        }
    }, ensure_ascii=False)
    rule_payload = {
        "definition": {
            "code": "rule_a",
            "description": "",
            "ruleType": "calculation",
            "outputPropertyName": "库存金额",
            "initializationStrategy": "full_recompute",
            "ruleConfig": {"expression": "a+b"},
        }
    }
    return [
        {"id": "p1:function:FUNC_A", "ref_code": "FUNC_A", "name": "函数A",
         "element_type": "function", "enabled": True, "payload": function_payload},
        {"id": "p1:action:ACT_A", "ref_code": "ACT_A", "name": "动作A",
         "element_type": "action", "enabled": True, "payload": action_payload},
        {"id": "p1:rule:RULE_A", "ref_code": "RULE_A", "name": "规则A",
         "element_type": "rule", "enabled": False, "payload": rule_payload},
    ]


def _settings() -> dict:
    """构造最小导出配置。"""
    return {
        "database": "db_test",
        "project_ids": ["p1"],
        "collection_prefix": "elements",
        "ledger_collection": "ledger",
    }


# ===========二、查询与画像==========
def test_query_all_paginates_with_offset_and_strong_consistency() -> None:
    """分页按 offset 翻页直到不足一页；每次查询都带 Strong 一致性。"""
    client = _FakeClient({"elements_p1": _element_rows()})
    rows = query_all(client, "elements_p1", ["ref_code"], page_size=2)
    assert [row["ref_code"] for row in rows] == ["FUNC_A", "ACT_A", "RULE_A"]
    assert [call["offset"] for call in client.calls] == [0, 2]
    assert all(call["consistency_level"] == "Strong" for call in client.calls)
    assert all(call["filter"] == "" for call in client.calls)


def test_build_profile_extracts_type_specific_details() -> None:
    """画像字段齐全；rule / action / function 各自抽取关键详情并解析引用名称。"""
    rows = _element_rows()
    name_by_ref = {row["ref_code"]: row["name"] for row in rows}
    profiles = {row["ref_code"]: build_profile(row, name_by_ref) for row in rows}

    function = profiles["FUNC_A"]
    assert function["code"] == "fn_a" and function["description"] == "函数描述"
    assert function["details"] == {
        "status": "published", "version": "v1.1.0",
        "entry_func": "run_a", "inputs": ["x"],
    }

    action = profiles["ACT_A"]  # payload 为 JSON 字符串，同样解析
    assert action["details"]["execution_mode"] == "serial"
    assert action["details"]["parameters"] == ["$p"]
    steps = action["details"]["steps"]
    assert len(steps) == 3  # 非字典步骤被跳过
    assert steps[0]["function_name"] == "函数A" and steps[0]["entry_func"] == "run_a"
    assert steps[1]["target_entity"] == "OBJ_X" and steps[1]["operation"] == "update"
    assert steps[2]["channel"] == "email"

    rule = profiles["RULE_A"]
    assert rule["enabled"] is False and rule["description"] == ""
    assert rule["details"] == {
        "rule_type": "calculation", "output_property_name": "库存金额",
        "initialization_strategy": "full_recompute", "expression": "a+b",
    }


# ===========三、导出与写文件==========
def test_export_corpus_builds_meta_ledger_and_sorted_elements() -> None:
    """导出结构含 meta、账本摘要与按类型排序的元素列表。"""
    client = _FakeClient({
        "elements_p1": _element_rows(),
        "ledger": [{
            "id": "p1", "status": "ingested", "revision": 31,
            "element_count": 3, "synced_at": "2026-12-21T00:00:00+00:00",
        }],
    })
    data = export_corpus(
        client,
        _settings(),
        "v2",
        page_size=2,
        collection_name_for=lambda prefix, project_id: f"{prefix}_{project_id}",
    )
    assert data["meta"]["corpus_version"] == "v2"
    assert data["meta"]["element_count"] == 3
    assert data["meta"]["projects"] == ["p1"]
    assert "db_test" in data["meta"]["source"]
    project = data["projects"]["p1"]
    assert project["collection"] == "elements_p1"
    assert project["ledger"]["revision"] == 31
    assert [item["element_type"] for item in project["elements"]] == [
        "action", "function", "rule",
    ]


def test_write_corpus_refuses_overwrite_without_force(tmp_path) -> None:
    """目标文件已存在时拒绝覆盖；加 force 后允许重写。"""
    out_path = tmp_path / "corpus.v2.json"
    write_corpus({"meta": {"corpus_version": "v2"}}, out_path)
    assert json.loads(out_path.read_text(encoding="utf-8"))["meta"]["corpus_version"] == "v2"
    try:
        write_corpus({"meta": {"corpus_version": "v3"}}, out_path)
    except FileExistsError:
        pass
    else:
        raise AssertionError("未加 force 时不应覆盖已存在文件")
    write_corpus({"meta": {"corpus_version": "v3"}}, out_path, force=True)
    assert json.loads(out_path.read_text(encoding="utf-8"))["meta"]["corpus_version"] == "v3"


def test_default_collection_name_matches_service_single_source() -> None:
    """集合命名复用服务侧 project_collection_name（同一规则，不另写一份）。"""
    assert default_collection_name("elements", "01a19ac6-4c5f-7000-8c2d-4cfe7158ca8f") == (
        "elements_01a19ac6_4c5f_7000_8c2d_4cfe7158ca8f"
    )