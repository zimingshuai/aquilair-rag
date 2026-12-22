"""按项目一键评估：导出语料快照 → 生成单项目评估集 → 跑评估 → 输出报告。

主要 Input：命令行参数（目标项目 ID、可选版本/种子/配置文件路径与透传给
run_eval 的参数）、``rag-servers/config.ini``、``eval/config.ini``、
``eval/.env``（``EVAL_LLM_API_KEY`` / ``EVAL_SERVICE_API_KEY``）以及 Milvus
中已同步的本体元素集合。
主要 Output：``eval/datasets/corpus.v<版本>.json``（全量配置项目语料快照）、
``eval/datasets/ontology_queries.v<版本>.jsonl`` 与
``eval/datasets/ontology_queries.v<版本>.meta.json``（只含目标项目），以及
``eval/reports/`` 下的评估报告（由 run_eval.py 写出）。
"""

import argparse
import configparser
import os
import re
import subprocess
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import export_corpus
import generate_dataset

RAG_SERVERS_DIR = (EVAL_DIR / ".." / "rag-servers").resolve()
DEFAULT_SERVICE_CONFIG = RAG_SERVERS_DIR / "config.ini"
DEFAULT_EVAL_CONFIG = EVAL_DIR / "config.ini"
DEFAULT_ENV = EVAL_DIR / ".env"
DATASETS_DIR = EVAL_DIR / "datasets"
DEFAULT_REPORTS_DIR = EVAL_DIR / "reports"
# VERSION_FILE_PATTERNS：参与版本号扫描的既有产物文件名模式。
VERSION_FILE_PATTERNS = (
    re.compile(r"corpus\.v(\d+)\.json"),
    re.compile(r"ontology_queries\.v(\d+)\.jsonl"),
)


# ===========一、版本、目标项目与目标路径==========
def next_version(datasets_dir: Path) -> str:
    """扫描已有语料快照与评估集文件名，返回下一个版本号。

    Args:
        datasets_dir: 数据集目录（目录不存在时视为没有匹配文件）。
    Returns:
        形如 ``v3`` 的下一个版本号；没有任何匹配文件时返回 ``v1``。
    """
    max_version = 0
    if datasets_dir.exists():
        for path in datasets_dir.iterdir():
            if not path.is_file():
                continue
            for pattern in VERSION_FILE_PATTERNS:
                matched = pattern.fullmatch(path.name)
                if matched:
                    max_version = max(max_version, int(matched.group(1)))
    return f"v{max_version + 1}"


def validate_target_projects(settings: dict, requested: list[str]) -> list[str]:
    """校验目标项目都在服务配置的项目列表内，并去重保序。

    Args:
        settings: ``export_corpus.load_settings`` 的返回值（含 ``project_ids``）。
        requested: 命令行传入的项目 ID 列表（可重复）。
    Returns:
        去除首尾空白并去重保序后的项目 ID 列表。
    Raises:
        ValueError: 未指定项目、项目 ID 为空白、或项目不在配置的项目列表内。
    """
    if not requested:
        raise ValueError("至少指定一个 --project-id")
    selected: list[str] = []
    for raw_project_id in requested:
        project_id = raw_project_id.strip()
        if not project_id:
            raise ValueError("项目 ID 不能为空字符串")
        if project_id not in selected:
            selected.append(project_id)
    available = list(settings.get("project_ids") or [])
    invalid = [project_id for project_id in selected if project_id not in available]
    if invalid:
        raise ValueError(
            f"目标项目不在服务配置 project_ids 中：{invalid}；可选项目：{available}"
        )
    return selected


def target_paths(datasets_dir: Path, version: str) -> dict[str, Path]:
    """按版本号派生语料快照、评估集与 meta 三个目标文件路径。

    Args:
        datasets_dir: 数据集目录。
        version: 版本号（如 ``v3``）。
    Returns:
        含 ``corpus`` / ``dataset`` / ``meta`` 三个路径的字典。
    """
    return {
        "corpus": datasets_dir / f"corpus.{version}.json",
        "dataset": datasets_dir / f"ontology_queries.{version}.jsonl",
        "meta": datasets_dir / f"ontology_queries.{version}.meta.json",
    }


def ensure_target_files_available(paths: dict[str, Path], force: bool) -> None:
    """确认目标文件均不存在（--force 时跳过检查）。

    Args:
        paths: ``target_paths`` 返回的路径字典。
        force: True 时允许覆盖已存在文件。
    Returns:
        None。
    Raises:
        FileExistsError: 存在任一目标文件且未加 --force。
    """
    if force:
        return
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(
            f"目标文件已存在：{', '.join(existing)}；请更换 --version 或加 --force"
        )


# ===========二、评估步骤==========
def export_snapshot(
    settings: dict, version: str, corpus_path: Path, force: bool
) -> dict:
    """从 Milvus 只读导出全部配置项目的语料快照并写入文件。

    Args:
        settings: ``export_corpus.load_settings`` 的返回值。
        version: 语料版本号。
        corpus_path: 语料快照输出路径。
        force: 是否允许覆盖已存在文件。
    Returns:
        导出的语料快照字典。
    Raises:
        SystemExit: 当前解释器缺少 pymilvus 依赖时提示改用 rag-servers 虚拟环境。
    """
    try:
        from pymilvus import MilvusClient
    except ImportError:
        raise SystemExit(
            "缺少 pymilvus 依赖：请使用 rag-servers/.venv 中的 python 运行本脚本"
        ) from None
    client = MilvusClient(
        uri=f"http://{settings['host']}:{settings['port']}",
        db_name=settings["database"],
        timeout=10,
    )
    try:
        data = export_corpus.export_corpus(
            client, settings, version, export_corpus.DEFAULT_PAGE_SIZE
        )
    finally:
        client.close()
    export_corpus.write_corpus(data, corpus_path, force=force)
    return data


def generate_artifacts(
    corpus_path: Path,
    selected: list[str],
    seed: int,
    version: str,
    dataset_path: Path,
    meta_path: Path,
    eval_config_path: Path,
) -> list[dict]:
    """按选定项目生成评估集并写出 JSONL 与 meta。

    Args:
        corpus_path: 语料快照路径。
        selected: 目标项目 ID 列表。
        seed: 抽样随机种子。
        version: 评估集版本号（写入 ``meta.dataset_version``）。
        dataset_path: 评估集 JSONL 输出路径。
        meta_path: meta JSON 输出路径。
        eval_config_path: ``eval/config.ini`` 路径。
    Returns:
        生成的评估集记录列表。
    Raises:
        RuntimeError: 缺少 ``EVAL_LLM_API_KEY`` 时由 LLMClient 抛出。
    """
    generate_dataset.load_dotenv(DEFAULT_ENV)
    config = configparser.ConfigParser()
    config.read(str(eval_config_path), encoding="utf-8")
    client = generate_dataset.LLMClient(
        config, os.environ.get("EVAL_LLM_API_KEY", "")
    )
    corpus = generate_dataset.load_corpus(corpus_path)
    records = generate_dataset.build_dataset(
        corpus, client, seed, project_ids=selected
    )
    meta = generate_dataset.build_meta(
        records, corpus, client, seed, version, corpus_path.name, selected
    )
    generate_dataset.write_outputs(records, meta, dataset_path, meta_path)
    return records


def run_evaluation(
    eval_config_path: Path,
    dataset_path: Path,
    corpus_path: Path,
    *,
    base_url: str | None = None,
    trace_dir: str | None = None,
    no_trace: bool = False,
    limit: int | None = None,
    out_dir: str | None = None,
) -> None:
    """以子进程调用 run_eval.py 执行评估（继承终端输出）。

    Args:
        eval_config_path: 评估配置路径。
        dataset_path: 评估集 JSONL 路径。
        corpus_path: 语料快照路径。
        base_url: 覆盖服务地址；None 时不下传。
        trace_dir: 覆盖 trace 目录；None 时不下传。
        no_trace: 是否不读取 trace 分路明细。
        limit: 只跑前 N 条；None 时不下传。
        out_dir: 报告输出目录；None 时不下传。
    Returns:
        None。
    Raises:
        SystemExit: run_eval.py 返回非零退出码时以相同退出码退出。
    """
    command = [
        sys.executable,
        str(EVAL_DIR / "scripts" / "run_eval.py"),
        "--config",
        str(eval_config_path),
        "--dataset",
        str(dataset_path),
        "--corpus",
        str(corpus_path),
    ]
    if base_url is not None:
        command.extend(["--base-url", base_url])
    if trace_dir is not None:
        command.extend(["--trace-dir", trace_dir])
    if no_trace:
        command.append("--no-trace")
    if limit is not None:
        command.extend(["--limit", str(limit)])
    if out_dir is not None:
        command.extend(["--out-dir", out_dir])
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


# ===========三、命令行参数与主流程==========
def build_parser() -> argparse.ArgumentParser:
    """构建一键评估命令行参数解析器。

    Returns:
        配置好全部参数的 ``argparse.ArgumentParser``。
    """
    parser = argparse.ArgumentParser(
        description="按项目一键评估：导出语料快照 → 生成评估集 → 跑评估 → 输出报告"
    )
    parser.add_argument(
        "--project-id", action="append", required=True,
        help="目标项目 ID（可重复；至少一个）",
    )
    parser.add_argument(
        "--version", default=None,
        help="评估集/语料版本号；缺省自动取下一版本 vN+1",
    )
    parser.add_argument(
        "--seed", type=int, default=generate_dataset.DEFAULT_SEED,
        help="抽样随机种子",
    )
    parser.add_argument(
        "--service-config", default=str(DEFAULT_SERVICE_CONFIG),
        help="rag-servers/config.ini 路径",
    )
    parser.add_argument(
        "--eval-config", default=str(DEFAULT_EVAL_CONFIG),
        help="eval/config.ini 路径",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="允许覆盖已存在的语料快照 / 评估集 / meta 文件",
    )
    parser.add_argument(
        "--base-url", default=None, help="透传给 run_eval：覆盖服务地址",
    )
    parser.add_argument(
        "--trace-dir", default=None, help="透传给 run_eval：覆盖 trace 目录",
    )
    parser.add_argument(
        "--no-trace", action="store_true",
        help="透传给 run_eval：不读取 trace 分路明细",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="透传给 run_eval：只跑前 N 条",
    )
    parser.add_argument(
        "--out-dir", default=None, help="透传给 run_eval：报告输出目录",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """解析参数并编排一键评估全流程（任一步失败立即非零退出）。

    Args:
        argv: 命令行参数列表；None 时由 argparse 读取 ``sys.argv``。
    Returns:
        None。
    Raises:
        SystemExit: 参数/项目校验失败、目标文件冲突或任一步骤非零退出。
    """
    args = build_parser().parse_args(argv)
    #   1. 预校验服务配置与目标项目（在导出与 LLM 调用之前失败）
    try:
        settings = export_corpus.load_settings(Path(args.service_config))
        selected = validate_target_projects(settings, args.project_id)
    except ValueError as exc:
        raise SystemExit(f"预校验失败：{exc}") from None
    #   2. 解析版本并检查目标文件（在建文件之前失败，不留半成品）
    version = args.version or next_version(DATASETS_DIR)
    paths = target_paths(DATASETS_DIR, version)
    try:
        ensure_target_files_available(paths, args.force)
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from None
    #   3. 导出全量配置项目语料快照
    try:
        export_snapshot(settings, version, paths["corpus"], args.force)
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from None
    #   4. 生成只含选定项目的评估集与 meta
    try:
        generate_artifacts(
            paths["corpus"],
            selected,
            args.seed,
            version,
            paths["dataset"],
            paths["meta"],
            Path(args.eval_config),
        )
    except ValueError as exc:
        raise SystemExit(f"生成评估集失败：{exc}") from None
    #   5. 调用 run_eval 跑评估
    run_evaluation(
        Path(args.eval_config),
        paths["dataset"],
        paths["corpus"],
        base_url=args.base_url,
        trace_dir=args.trace_dir,
        no_trace=args.no_trace,
        limit=args.limit,
        out_dir=args.out_dir,
    )
    #   6. 打印完成摘要
    report_dir = Path(args.out_dir) if args.out_dir else DEFAULT_REPORTS_DIR
    print("==== 一键评估完成 ====")
    print(f"版本：{version}")
    print(f"目标项目：{', '.join(selected)}")
    print(f"语料快照：{paths['corpus']}")
    print(f"评估集：{paths['dataset']}")
    print(f"报告输出目录：{report_dir}")


# ===========四、模块入口==========
if __name__ == "__main__":
    main()