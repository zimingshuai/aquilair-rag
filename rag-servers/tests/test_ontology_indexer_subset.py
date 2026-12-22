"""验证本体同步编排的显式项目子集同步（多项目配置下只同步指定项目）。

主要 Input：tmp_path 写出的多项目 INI 配置、注入替身栈的 OntologyIndexer
与 FakeStack 按项目预设的元素数据。
主要 Output：sync(project_ids=(项目B,)) 只触碰项目 B、返回汇总仅含该项目；
单目标子集失败时原样重抛异常的断言结果。

全部依赖为进程内替身：不连接真实 Milvus / 向量服务 / 本体平台。
"""

import pytest

from ontology_indexer_fakes import MOCK_PROJECT_ID, FakeStack, _element, _make


# PROJECT_B：多项目用例的第二个本体项目 ID（全一 UUID 假值）。
PROJECT_B = "11111111-1111-1111-1111-111111111111"


# ===========一、显式子集同步==========
def test_sync_explicit_project_ids_only_touches_target(tmp_path) -> None:
    """多项目配置下 sync(project_ids=(B,)) 只同步 B，其余项目不被触碰。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；触碰了非目标项目或汇总 model_id / 结果集合不符即失败。
    """
    elements_a = [_element("act_a", model_id=MOCK_PROJECT_ID)]
    elements_b = [_element("act_b", model_id=PROJECT_B)]
    stack = FakeStack(
        elements_by_project={MOCK_PROJECT_ID: elements_a, PROJECT_B: elements_b},
    )
    _, indexer = _make(
        tmp_path, stack, project_ids=f"{MOCK_PROJECT_ID},{PROJECT_B}"
    )
    assert indexer.project_ids == (MOCK_PROJECT_ID, PROJECT_B)
    assert indexer.project_id == MOCK_PROJECT_ID
    result = indexer.sync(project_ids=(PROJECT_B,))
    #   1. 各环节只以项目 B 为键，项目 A 完全未被拉取 / 写入 / 记账。
    assert stack.fetched_project_ids == [PROJECT_B]
    assert stack.get_model_ids == [PROJECT_B]
    assert stack.ensured_project_ids == [PROJECT_B]
    assert stack.deleted_ids == [PROJECT_B]
    assert stack.upserted_project_ids == [PROJECT_B]
    assert [row["id"] for row in stack.replaced] == [PROJECT_B]
    #   2. 汇总：model_id 取本轮目标首项，projects / results 仅含项目 B。
    assert result["model_id"] == PROJECT_B
    assert set(result["projects"]) == {PROJECT_B}
    assert [item["model_id"] for item in result["results"]] == [PROJECT_B]
    assert result["failures"] == {}


def test_sync_explicit_single_target_failure_reraises(tmp_path) -> None:
    """显式子集仅一个目标时失败原样重抛（与单项目部署语义一致）。

    Args:
        tmp_path: pytest 临时目录。
    Returns:
        None；异常被吞进 failures 或触碰非目标项目即失败。
    """
    stack = FakeStack(
        elements_by_project={PROJECT_B: [_element("act_b", model_id=PROJECT_B)]},
        encode_error=RuntimeError("编码服务不可用"),
    )
    _, indexer = _make(
        tmp_path, stack, project_ids=f"{MOCK_PROJECT_ID},{PROJECT_B}"
    )
    with pytest.raises(RuntimeError, match="编码服务不可用"):
        indexer.sync(project_ids=(PROJECT_B,))
    assert stack.fetched_project_ids == [PROJECT_B]
    assert [args[0] for args in stack.failed_args] == [PROJECT_B]
