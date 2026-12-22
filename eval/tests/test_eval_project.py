"""验证一键评估 CLI：版本推断、项目校验、目标文件保护、参数透传与主流程编排。"""

import sys
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR / "scripts"))

import eval_project
from eval_project import (
    ensure_target_files_available,
    next_version,
    run_evaluation,
    target_paths,
    validate_target_projects,
)


# ===========一、版本推断与目标项目校验==========
def test_next_version_scans_corpus_and_dataset_files(tmp_path: Path) -> None:
    """空目录 / 不存在目录返回 v1；按最大 N 递增；忽略无关文件名。"""
    assert next_version(tmp_path) == "v1"
    assert next_version(tmp_path / "missing") == "v1"

    datasets_dir = tmp_path / "datasets"
    datasets_dir.mkdir()
    (datasets_dir / "corpus.v2.json").write_text("{}", encoding="utf-8")
    (datasets_dir / "ontology_queries.v2.jsonl").write_text("", encoding="utf-8")
    (datasets_dir / "ontology_queries.v2.meta.json").write_text("{}", encoding="utf-8")
    (datasets_dir / "corpus.vX.json").write_text("{}", encoding="utf-8")
    (datasets_dir / "other_corpus.v9.json").write_text("{}", encoding="utf-8")
    assert next_version(datasets_dir) == "v3"

    (datasets_dir / "corpus.v10.json").write_text("{}", encoding="utf-8")
    assert next_version(datasets_dir) == "v11"


def test_validate_target_projects_dedupes_and_reports_invalid() -> None:
    """合法项目去重保序并去空白；非法 / 空串 / 空列表给出中文错误。"""
    settings = {"project_ids": ["A", "B"]}
    assert validate_target_projects(settings, [" B ", "A", "B"]) == ["B", "A"]
    assert validate_target_projects(settings, ["A"]) == ["A"]

    with pytest.raises(ValueError) as exc_info:
        validate_target_projects(settings, ["C"])
    message = str(exc_info.value)
    assert "C" in message and "A" in message and "B" in message
    with pytest.raises(ValueError):
        validate_target_projects(settings, [])
    with pytest.raises(ValueError):
        validate_target_projects(settings, ["   "])


# ===========二、目标路径与覆盖保护==========
def test_target_paths_follow_version_naming(tmp_path: Path) -> None:
    """目标路径命名符合 corpus.vN.json / ontology_queries.vN.jsonl / meta.json。"""
    paths = target_paths(tmp_path, "v3")
    assert paths["corpus"] == tmp_path / "corpus.v3.json"
    assert paths["dataset"] == tmp_path / "ontology_queries.v3.jsonl"
    assert paths["meta"] == tmp_path / "ontology_queries.v3.meta.json"


def test_ensure_target_files_available_respects_force(tmp_path: Path) -> None:
    """目标文件已存在且未加 force 时拒绝；加 force 后通过。"""
    paths = target_paths(tmp_path, "v3")
    ensure_target_files_available(paths, force=False)
    paths["dataset"].write_text("", encoding="utf-8")
    with pytest.raises(FileExistsError) as exc_info:
        ensure_target_files_available(paths, force=False)
    message = str(exc_info.value)
    assert "--version" in message and "--force" in message
    ensure_target_files_available(paths, force=True)


# ===========三、run_eval 子进程参数透传==========
class _Completed:
    """subprocess.run 返回值替身。"""

    def __init__(self, returncode: int) -> None:
        """保存退出码。"""
        self.returncode = returncode


def test_run_evaluation_passes_optional_arguments(monkeypatch, tmp_path: Path) -> None:
    """显式传入的透传参数全部转发给 run_eval；未传参数不下传。"""
    captured: list[list[str]] = []

    def fake_run(command, check=False):
        captured.append(list(command))
        return _Completed(0)

    monkeypatch.setattr(eval_project.subprocess, "run", fake_run)
    eval_config = tmp_path / "config.ini"
    dataset_path = tmp_path / "ontology_queries.v3.jsonl"
    corpus_path = tmp_path / "corpus.v3.json"
    run_evaluation(
        eval_config,
        dataset_path,
        corpus_path,
        base_url="http://127.0.0.1:9601",
        trace_dir="logs",
        no_trace=True,
        limit=3,
        out_dir=str(tmp_path / "reports"),
    )
    command = captured[0]
    assert command[0] == sys.executable
    assert command[1].endswith("run_eval.py")
    for flag, value in (
        ("--config", str(eval_config)),
        ("--dataset", str(dataset_path)),
        ("--corpus", str(corpus_path)),
        ("--base-url", "http://127.0.0.1:9601"),
        ("--trace-dir", "logs"),
        ("--limit", "3"),
        ("--out-dir", str(tmp_path / "reports")),
    ):
        assert command[command.index(flag) + 1] == value
    assert "--no-trace" in command
    assert "--baseline" not in command

    run_evaluation(eval_config, dataset_path, corpus_path)
    minimal = captured[1]
    assert "--base-url" not in minimal
    assert "--trace-dir" not in minimal
    assert "--no-trace" not in minimal
    assert "--limit" not in minimal
    assert "--out-dir" not in minimal


def test_run_evaluation_propagates_nonzero_exit(monkeypatch, tmp_path: Path) -> None:
    """run_eval 返回非零时以相同退出码退出，不吞错。"""
    monkeypatch.setattr(
        eval_project.subprocess, "run", lambda command, check=False: _Completed(3)
    )
    with pytest.raises(SystemExit) as exc_info:
        run_evaluation(tmp_path / "c.ini", tmp_path / "d.jsonl", tmp_path / "corpus.json")
    assert exc_info.value.code == 3


# ===========四、main 主流程编排==========
def _write_service_config(path: Path) -> Path:
    """写出只含项目列表与 Milvus 连接项的最小服务配置。"""
    path.write_text(
        "[milvus]\nhost = 127.0.0.1\nport = 19530\n\n"
        "[ontology]\ndatabase_name = test_db\n"
        "project_ids = 01a19ac6-4c5f-7000-8c2d-4cfe7158ca8f, "
        "01a1b05c-36ee-7000-b1a9-1a44242f854e\n",
        encoding="utf-8",
    )
    return path


def test_main_orchestrates_steps_and_auto_version(monkeypatch, tmp_path: Path) -> None:
    """main 按顺序执行导出→生成→评估，自动版本 v3 并透传参数。"""
    project_a = "01a19ac6-4c5f-7000-8c2d-4cfe7158ca8f"
    project_b = "01a1b05c-36ee-7000-b1a9-1a44242f854e"
    service_config = _write_service_config(tmp_path / "service.ini")
    eval_config = tmp_path / "eval.ini"
    eval_config.write_text("", encoding="utf-8")
    datasets_dir = tmp_path / "datasets"
    datasets_dir.mkdir()
    (datasets_dir / "corpus.v2.json").write_text("{}", encoding="utf-8")
    (datasets_dir / "ontology_queries.v2.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(eval_project, "DATASETS_DIR", datasets_dir)

    calls: list[tuple] = []

    def fake_export(settings, version, corpus_path, force):
        calls.append(("export", settings["project_ids"], version, corpus_path, force))
        return {"meta": {}, "projects": {}}

    def fake_generate(
        corpus_path, selected, seed, version, dataset_path, meta_path, eval_config_path
    ):
        calls.append((
            "generate", corpus_path, selected, seed, version, dataset_path,
            meta_path, eval_config_path,
        ))
        return []

    def fake_run_eval(
        eval_config_path, dataset_path, corpus_path, **options
    ):
        calls.append(("run", eval_config_path, dataset_path, corpus_path, options))

    monkeypatch.setattr(eval_project, "export_snapshot", fake_export)
    monkeypatch.setattr(eval_project, "generate_artifacts", fake_generate)
    monkeypatch.setattr(eval_project, "run_evaluation", fake_run_eval)

    eval_project.main([
        "--project-id", project_a,
        "--project-id", f" {project_b} ",
        "--project-id", project_a,
        "--service-config", str(service_config),
        "--eval-config", str(eval_config),
        "--seed", "42",
        "--base-url", "http://127.0.0.1:9601",
        "--trace-dir", "logs",
        "--no-trace",
        "--limit", "3",
        "--out-dir", str(tmp_path / "reports"),
    ])

    assert [call[0] for call in calls] == ["export", "generate", "run"]
    export_call = calls[0]
    assert export_call[1] == [project_a, project_b]
    assert export_call[2] == "v3"
    assert export_call[3] == datasets_dir / "corpus.v3.json"
    assert export_call[4] is False

    generate_call = calls[1]
    assert generate_call[1] == datasets_dir / "corpus.v3.json"
    assert generate_call[2] == [project_a, project_b]
    assert generate_call[3] == 42
    assert generate_call[4] == "v3"
    assert generate_call[5] == datasets_dir / "ontology_queries.v3.jsonl"
    assert generate_call[6] == datasets_dir / "ontology_queries.v3.meta.json"
    assert generate_call[7] == eval_config

    run_call = calls[2]
    assert run_call[1] == eval_config
    assert run_call[2] == datasets_dir / "ontology_queries.v3.jsonl"
    assert run_call[3] == datasets_dir / "corpus.v3.json"
    assert run_call[4] == {
        "base_url": "http://127.0.0.1:9601",
        "trace_dir": "logs",
        "no_trace": True,
        "limit": 3,
        "out_dir": str(tmp_path / "reports"),
    }


def test_main_existing_target_fails_before_any_step(monkeypatch, tmp_path: Path) -> None:
    """目标文件已存在且未加 --force：在导出/生成之前退出，不调用任何步骤。"""
    project_a = "01a19ac6-4c5f-7000-8c2d-4cfe7158ca8f"
    service_config = _write_service_config(tmp_path / "service.ini")
    datasets_dir = tmp_path / "datasets"
    datasets_dir.mkdir()
    (datasets_dir / "corpus.v3.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(eval_project, "DATASETS_DIR", datasets_dir)
    calls: list[str] = []
    monkeypatch.setattr(
        eval_project, "export_snapshot", lambda *args: calls.append("export")
    )
    monkeypatch.setattr(
        eval_project, "generate_artifacts", lambda *args: calls.append("generate")
    )
    monkeypatch.setattr(
        eval_project, "run_evaluation", lambda *args, **kwargs: calls.append("run")
    )
    with pytest.raises(SystemExit) as exc_info:
        eval_project.main([
            "--project-id", project_a,
            "--version", "v3",
            "--service-config", str(service_config),
        ])
    assert calls == []
    assert "--force" in str(exc_info.value)


def test_main_invalid_project_fails_before_any_step(monkeypatch, tmp_path: Path) -> None:
    """目标项目不在服务配置内：在导出与 LLM 之前以中文错误退出。"""
    service_config = _write_service_config(tmp_path / "service.ini")
    monkeypatch.setattr(eval_project, "DATASETS_DIR", tmp_path / "datasets")
    calls: list[str] = []
    monkeypatch.setattr(
        eval_project, "export_snapshot", lambda *args: calls.append("export")
    )
    with pytest.raises(SystemExit) as exc_info:
        eval_project.main([
            "--project-id", "BAD_ID",
            "--service-config", str(service_config),
        ])
    assert calls == []
    message = str(exc_info.value)
    assert "BAD_ID" in message
    assert "01a19ac6-4c5f-7000-8c2d-4cfe7158ca8f" in message