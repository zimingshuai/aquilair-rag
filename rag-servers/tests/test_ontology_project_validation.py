"""验证新项目 ID 注册校验：字符集、长度、集合名冲突与合法通过。

主要 Input：候选项目 ID、集合前缀与已有项目列表。
主要 Output：(状态码, 错误消息) 或 None 的断言结果。
"""

from api.ontology_project_validation import validate_new_project_id


def test_project_id_rejects_path_separators_and_bad_chars() -> None:
    """含斜杠、冒号等字符的项目 ID 在注册前被拒绝。"""
    for bad_id in ("proj/bad", "proj:bad", "中文项目"):
        violation = validate_new_project_id(bad_id, "elements", ("existing",))
        assert violation is not None
        assert violation[0] == 400
        assert "只允许" in violation[1] or "不可包含" in violation[1]


def test_project_id_rejects_normalized_collection_collision() -> None:
    """不同项目 ID 规范化后落到同一集合名时返回 409 防混库。"""
    violation = validate_new_project_id("a_b", "elements", ("a-b",))
    assert violation is not None
    assert violation[0] == 409
    assert "冲突" in violation[1]


def test_project_id_accepts_valid_and_rejects_duplicate() -> None:
    """合法 UUID 形态通过；已存在项目返回 409。"""
    assert validate_new_project_id("new-project_1", "elements", ("existing",)) is None
    duplicate = validate_new_project_id("existing", "elements", ("existing",))
    assert duplicate is not None and duplicate[0] == 409
