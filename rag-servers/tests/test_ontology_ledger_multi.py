"""验证本体账本的多项目聚合查询：跨项目列举、跨项目精确查与模型行列举。

主要 Input：内存 MilvusClient 替身（见 ontology_ledger_fakes）与预置的
双项目元素行 / 模型行（主键不同的同名引用码构造跨项目歧义）。
主要 Output：project_id=None 跨项目聚合的过滤表达式与命中、引用码歧义
报错（列出命中项目）与 list_models 全量行（按主键升序、空账本空列表）
的断言结果。

不连接任何真实服务；本文件承接 ``test_ontology_ledger.py`` 的多项目
维度用例，单项目语义与集合定义用例留在原文件。
"""

import pytest
from pymilvus import CollectionSchema, MilvusClient

from ontology.ledger import MODEL_OUTPUT_FIELDS, build_ledger_fields
from ontology_ledger_fakes import (
    ELEMENT_COLLECTION,
    LEDGER_COLLECTION,
    MOCK_PROJECT_ID,
    OTHER_PROJECT_ID,
    build_element_row,
    build_model_row,
    make_ledger,
    seed_collection,
)
from ontology.schema import build_ontology_fields


# ===========一、测试辅助==========
def _ontology_element_schema():
    """按 ``ontology.schema`` 字段描述构造元素集合 Schema（MilvusClient 方式）。

    Returns:
        已填齐全部定义字段的 ``CollectionSchema``。
    """
    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
        description="ontology metadata elements (dense+sparse hybrid)",
    )
    for field_name, dtype, field_kwargs in build_ontology_fields():
        schema.add_field(field_name=field_name, datatype=dtype, **field_kwargs)
    return schema


def _seed_elements(client, rows=(), loaded: bool = True) -> None:
    """把预置元素行写入替身元素集合。"""
    seed_collection(
        client,
        ELEMENT_COLLECTION,
        _ontology_element_schema(),
        list(rows),
        loaded=loaded,
    )


def _element_rows() -> list[dict]:
    """构造覆盖启用/停用与第二项目隔离的元素行列表（id 乱序）。"""
    return [
        build_element_row("e3", element_type="entity", enabled=True),
        build_element_row("e1", element_type="entity", enabled=True),
        build_element_row("e2", element_type="property", enabled=False),
        build_element_row("e4", element_type="property", enabled=True),
        build_element_row("o1", model_id=OTHER_PROJECT_ID, element_type="entity", enabled=True),
    ]


# ===========五、跨项目聚合查询（多项目支持）==========
def test_list_elements_without_project_lists_all_projects(tmp_path) -> None:
    """验证 project_id=None 时不加项目子句，跨项目聚合列举。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；表达式带项目子句或结果漏项目即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    _seed_elements(client, _element_rows())
    rows = ledger.list_elements(None, include_disabled=True)
    # 跨项目聚合：命中第一项目与第二项目的全部元素，按 id 升序。
    assert [row["id"] for row in rows] == ["e1", "e2", "e3", "e4", "o1"]
    assert client.query_iterator_calls[-1]["filter"] == ""
    # 类型过滤叠加：跨项目按类型过滤仍正确。
    rows = ledger.list_elements(None, element_type="entity", include_disabled=True)
    assert [row["id"] for row in rows] == ["e1", "e3", "o1"]
    assert client.query_iterator_calls[-1]["filter"] == 'element_type == "entity"'


def test_get_element_without_project_cross_project_lookup(tmp_path) -> None:
    """验证 project_id=None 跨项目按引用码查询：单命中返回、无命中 None。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；表达式带项目子句或命中判断不符即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    _seed_elements(client, _element_rows())
    row = ledger.get_element(None, "o1")  # 仅第二项目持有的引用码
    assert row["id"] == "o1"
    assert row["model_id"] == OTHER_PROJECT_ID
    # 表达式只含引用码子句（不带项目限定）。
    assert client.query_calls[-1]["filter"] == 'ref_code == "o1"'
    assert ledger.get_element(None, "no-such-ref") is None


def test_get_element_without_project_ambiguous_raises(tmp_path) -> None:
    """验证同一引用码在多个项目命中时抛 ValueError 并列出项目。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；歧义未拦截或消息缺项目清单即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    # 第二项目的同名引用码行：id 必须不同（主键），ref_code 相同（歧义键）。
    ambiguous = build_element_row("dup-e1", model_id=OTHER_PROJECT_ID, ref_code="e1")
    _seed_elements(client, _element_rows() + [ambiguous])
    with pytest.raises(ValueError) as excinfo:
        ledger.get_element(None, "e1")  # e1 在两个项目都存在
    message = str(excinfo.value)
    assert "多个项目" in message
    assert MOCK_PROJECT_ID in message
    assert OTHER_PROJECT_ID in message
    assert "project_id" in message


def test_list_models_returns_all_rows_sorted(tmp_path) -> None:
    """验证 list_models 返回全部项目账本行（按主键升序、裁剪契约字段）。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；行序、字段集合或空集合语义不符即失败。
    """
    ledger, client, _ = make_ledger(tmp_path)
    seed_collection(
        client,
        LEDGER_COLLECTION,
        CollectionSchema(build_ledger_fields()),
        [
            build_model_row(id=OTHER_PROJECT_ID, revision=8),
            build_model_row(),
        ],
    )
    rows = ledger.list_models()
    assert [row["id"] for row in rows] == [MOCK_PROJECT_ID, OTHER_PROJECT_ID]  # 主键升序
    assert all(set(row) == set(MODEL_OUTPUT_FIELDS) for row in rows)
    assert rows[1]["revision"] == 8
    assert client.query_calls[-1]["filter"] == ""
    assert client.query_calls[-1]["limit"] == 1000
    # 空账本返回空列表（聚合视图语义）。
    ledger2, client2, _ = make_ledger(tmp_path)
    seed_collection(client2, LEDGER_COLLECTION, CollectionSchema(build_ledger_fields()), [])
    assert ledger2.list_models() == []
