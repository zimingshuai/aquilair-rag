"""验证 BM25 集合迁移脚本的行复制逻辑（替身客户端，不连 Milvus）。

主要 Input：``scripts/migrate_bm25_collections.py`` 的 ``copy_project`` 与
按 offset 分页返回预设行的替身客户端、记录 upsert 的目标存储替身。
主要 Output：分页复制、整倍数边界、参数校验与字段/一致性参数透传的断言结果。
"""

import importlib.util
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "migrate_bm25_collections.py"


def _load_script():
    """按文件路径加载迁移脚本模块（scripts 目录不是包）。"""
    spec = importlib.util.spec_from_file_location("migrate_bm25_collections", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()


# ===========一、测试替身==========
class _SourceClient:
    """MilvusClient 替身：按 offset/limit 返回预设行并记录查询参数。"""

    def __init__(self, rows: list[dict]) -> None:
        """保存预设行。"""
        self.rows = rows
        self.calls: list[dict] = []

    def query(self, collection_name, filter, output_fields, limit, offset=0, consistency_level=None):
        """记录参数并返回当前页。"""
        self.calls.append({
            "collection_name": collection_name,
            "filter": filter,
            "output_fields": list(output_fields),
            "limit": limit,
            "offset": offset,
            "consistency_level": consistency_level,
        })
        return self.rows[offset : offset + limit]


class _TargetStore:
    """目标存储层替身：记录 upsert 的项目与行。"""

    def __init__(self) -> None:
        """初始化调用轨迹。"""
        self.batches: list[tuple[str, list[dict]]] = []

    def upsert(self, project_id: str, rows: list[dict]) -> int:
        """记录一批写入并返回条数。"""
        self.batches.append((project_id, list(rows)))
        return len(rows)


def _rows(count: int) -> list[dict]:
    """构造带主键与双向量占位的元素行。"""
    return [
        {
            "id": f"p:rule:R{index}", "model_id": "p", "element_type": "rule",
            "ref_code": f"R{index}", "name": f"规则{index}", "enabled": True,
            "parent_id": f"p:rule:R{index}", "search_text": f"规则：规则{index}",
            "payload": {"definition": {}}, "content_hash": "h", "timestamp": 1,
            "dense_vector": [0.1, 0.2], "sparse_vector": {1: 0.5},
        }
        for index in range(count)
    ]


# ===========二、复制逻辑==========
def test_copy_project_paginates_until_short_page() -> None:
    """按批分页读取并整批写入，末页不足一批时停止；行原样透传。"""
    rows = _rows(5)
    client = _SourceClient(rows)
    target = _TargetStore()
    copied = script.copy_project(client, "elements_old", target, "p", batch_size=2)
    assert copied == 5
    assert [call["offset"] for call in client.calls] == [0, 2, 4]
    assert [len(batch) for _, batch in target.batches] == [2, 2, 1]
    assert [project for project, _ in target.batches] == ["p", "p", "p"]
    assert [row for _, batch in target.batches for row in batch] == rows
    assert all(call["output_fields"] == script.ELEMENT_FIELDS for call in client.calls)
    assert all(call["consistency_level"] == "Strong" for call in client.calls)
    assert all(call["filter"] == "" for call in client.calls)


def test_copy_project_stops_on_empty_page_for_exact_multiple() -> None:
    """行数恰为批大小整数倍时，多查一次空页后停止，不重复写。"""
    client = _SourceClient(_rows(4))
    target = _TargetStore()
    copied = script.copy_project(client, "elements_old", target, "p", batch_size=2)
    assert copied == 4
    assert [call["offset"] for call in client.calls] == [0, 2, 4]
    assert [len(batch) for _, batch in target.batches] == [2, 2]


def test_copy_project_rejects_non_positive_batch_size() -> None:
    """批大小非正时抛 ValueError，不触碰客户端。"""
    client = _SourceClient(_rows(1))
    with pytest.raises(ValueError, match="batch_size"):
        script.copy_project(client, "elements_old", _TargetStore(), "p", batch_size=0)
    assert client.calls == []
