"""守护 CI 工作流配置：语法、集成任务权限与密钥临时文件清理语义。

主要 Input：仓库根 ``.github/workflows/ci.yml`` 文本。
主要 Output：YAML 可解析、workflow_dispatch 手动门禁、独立并发组与集成任务
临时配置目录 / 权限 / cleanup 断言的通过或失败结果。

本测试只读取工作流定义文本，不执行 shell，也不读取或打印任何 Secret 值。
"""

import pathlib

import yaml

# WORKFLOW_PATH：被校验的 CI 工作流文件路径。
WORKFLOW_PATH = (
    pathlib.Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
)


def _load_workflow() -> tuple[dict, str]:
    """读取并解析工作流 YAML。

    Returns:
        二元组 ``(解析后的字典, 原始文本)``；沿用 PyYAML 对 ``on`` 的布尔键行为。
    """
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    return yaml.safe_load(text), text


def _trigger_config(workflow: dict) -> dict:
    """取工作流触发器配置（兼容 PyYAML 把 ``on`` 解析为 True）。"""
    return workflow.get("on") or workflow.get(True) or {}


def _integration_job(workflow: dict) -> dict:
    """取真实 Milvus 集成任务定义。"""
    return workflow["jobs"]["integration-milvus"]


def _integration_step(job: dict, name: str) -> dict:
    """按步骤名称查找集成任务中的步骤。"""
    return next(step for step in job["steps"] if step.get("name") == name)


def test_workflow_yaml_parses_and_keeps_manual_gate() -> None:
    """工作流 YAML 合法、权限最小化，且保留 workflow_dispatch 手动门禁。"""
    workflow, _ = _load_workflow()
    assert workflow["name"] == "ci"
    assert workflow["permissions"] == {"contents": "read"}
    dispatch = _trigger_config(workflow)["workflow_dispatch"]
    assert dispatch["inputs"]["run_milvus_integration"]["default"] is False
    job = _integration_job(workflow)
    assert job["if"] == (
        "github.event_name == 'workflow_dispatch' "
        "&& inputs.run_milvus_integration == true"
    )


def test_integration_job_has_isolated_concurrency() -> None:
    """集成任务使用独立并发组且不自动取消，避免被 push 取消。"""
    workflow, _ = _load_workflow()
    workflow_group = str(workflow["concurrency"]["group"])
    assert "github.event_name" in workflow_group
    job_concurrency = _integration_job(workflow)["concurrency"]
    assert "integration-milvus" in job_concurrency["group"]
    assert job_concurrency["cancel-in-progress"] is False


def test_integration_config_uses_secure_temp_dir_and_cleanup() -> None:
    """真实配置写入 runner 临时目录且 600 权限，Secret 不回显并可靠清理。"""
    workflow, text = _load_workflow()
    job = _integration_job(workflow)
    materialize = _integration_step(job, "Materialize integration config from secrets")
    script = materialize["run"]
    assert "secrets.RAG_CONFIG_INI" in str(materialize["env"]["RAG_CONFIG_INI"])
    assert "mktemp -d" in script
    assert "RUNNER_TEMP" in script
    assert "umask 077" in script
    assert "chmod 600" in script
    assert "trap " in script
    assert "GITHUB_ENV" in script
    assert "set -x" not in script
    assert "echo \"$RAG_CONFIG_INI\"" not in script
    cleanup = _integration_step(job, "Remove materialized integration config")
    assert cleanup["if"] == "always()"
    assert "rm -rf" in cleanup["run"]
    assert "rm -f" in cleanup["run"]
    assert "RAG_INTEGRATION_CONFIG_DIR" in cleanup["run"]
    assert "RAG_INTEGRATION_CONFIG_FILE" in cleanup["run"]
    assert "config.integration.ini" not in text
