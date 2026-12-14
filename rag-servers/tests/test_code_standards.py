"""守护项目代码规范：单文件纯代码行数与文件头说明。

主要 Input：rag-servers 下全部业务 Python 文件。
主要 Output：规范约束的通过或违规清单报告。

口径说明（2026-08-26 澄清，见 docs/superpowers/plans/2026-08-25-python-code-readability.md）：
纯代码行 = 非空、非纯注释行，且物理行不落在任何模块/类/函数 docstring 内；
中文说明、分段注释（``#===========一、…==========``）和空行均不计入上限。
"""

import ast
import pathlib

# PROJECT_ROOT：业务代码根目录（rag-servers）。
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
# MAX_CODE_LINES：单文件纯代码行数上限（约束为小于该值，即 ≤ 299 行合规）。
MAX_CODE_LINES = 300
# EXCLUDED_PARTS：不参与规范统计的目录名（虚拟环境、缓存与随项目分发的模型目录）。
EXCLUDED_PARTS = (".venv", "__pycache__", "nlp_bert_document-segmentation_chinese-base")


# ===========一、纯代码行统计==========
def _docstring_line_numbers(tree: ast.AST) -> set[int]:
    """收集模块、类和函数 docstring 占用的物理行号。

    Args:
        tree: 已解析的 Python 抽象语法树。
    Returns:
        被 docstring 覆盖的行号集合。
    """
    docstring_lines: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        body = node.body
        if not body:
            continue
        first_statement = body[0]
        if (
            isinstance(first_statement, ast.Expr)
            and isinstance(first_statement.value, ast.Constant)
            and isinstance(first_statement.value.value, str)
        ):
            docstring_lines.update(
                range(
                    first_statement.lineno,
                    first_statement.end_lineno + 1,
                )
            )
    return docstring_lines


def count_code_lines(path: pathlib.Path) -> int:
    """按项目口径统计单个文件的纯代码行数。

    Args:
        path: 待统计的 Python 文件路径。
    Returns:
        非空、非注释且不属于 docstring 的物理行总数。
    """
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    docstring_lines = _docstring_line_numbers(tree)

    code_lines = 0
    for number, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or number in docstring_lines:
            continue
        code_lines += 1
    return code_lines


def iter_business_python_files() -> list[pathlib.Path]:
    """枚举参与规范检查的业务 Python 文件。

    Returns:
        排除虚拟环境、缓存和模型分发目录后的文件路径列表。
    """
    return [
        path
        for path in sorted(PROJECT_ROOT.rglob("*.py"))
        if not any(part in EXCLUDED_PARTS for part in path.parts)
    ]


# ===========二、规范守卫测试==========
def test_pure_code_lines_below_limit() -> None:
    """验证所有业务文件的纯代码行数小于 300 行。

    Returns:
        None；超限时由 pytest 报告违规文件及各自纯代码行数。
    """
    violations = []
    for path in iter_business_python_files():
        code_lines = count_code_lines(path)
        if code_lines >= MAX_CODE_LINES:
            relative = path.relative_to(PROJECT_ROOT).as_posix()
            violations.append(f"{relative}: 纯代码 {code_lines} 行")

    assert not violations, "以下文件达到或超过纯代码 {} 行上限:\n{}".format(
        MAX_CODE_LINES, "\n".join(violations)
    )


def test_every_file_starts_with_docstring() -> None:
    """验证所有业务文件都以模块级中文说明开头。

    Returns:
        None；缺失文件头说明时由 pytest 报告违规文件清单。
    """
    missing = []
    for path in iter_business_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        has_docstring = bool(
            tree.body
            and isinstance(tree.body[0], ast.Expr)
            and isinstance(tree.body[0].value, ast.Constant)
            and isinstance(tree.body[0].value.value, str)
        )
        if not has_docstring:
            relative = path.relative_to(PROJECT_ROOT).as_posix()
            missing.append(relative)

    assert not missing, "以下文件缺少模块级文件头说明:\n{}".format("\n".join(missing))
