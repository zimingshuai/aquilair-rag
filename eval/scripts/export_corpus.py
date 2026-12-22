"""从 Milvus 同步后的本体元素集合只读导出评估语料快照（``corpus.v<版本>.json``）。

主要 Input：``rag-servers/config.ini``（``[milvus] host/port``、``[ontology]
database_name / project_ids / collection_prefix / ledger_collection_name``）
与 Milvus 中各项目的元素集合、共享账本集合。
主要 Output：``eval/datasets/corpus.v<版本>.json``——``meta``（语料版本、导出
时间、来源、项目列表、元素数）+ ``projects[项目ID]{collection, ledger,
elements[]}``；元素字段与 ``corpus.v1.json`` 完全一致（ref_code / element_type /
name / enabled / code / description / details）。

为什么从 Milvus 而不是平台接口导出：评估对比的是「实际入库并被检索的数据」，
平台模型与索引不同步时从平台导出会造成评估假象。全程只读（Strong 一致性
查询、分页 offset），不写 Milvus。

运行要求：用 ``rag-servers/.venv`` 的解释器（依赖 pymilvus，并复用
``vector_store.schemas.project_collection_name`` 这一集合命名单一来源）。
"""

import argparse
import configparser
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
RAG_SERVERS_DIR = (EVAL_DIR / ".." / "rag-servers").resolve()
DEFAULT_CONFIG = RAG_SERVERS_DIR / "config.ini"
DEFAULT_DATASETS_DIR = EVAL_DIR / "datasets"
# ELEMENT_OUTPUT_FIELDS：导出元素行时从 Milvus 取的字段（不取向量）。
ELEMENT_OUTPUT_FIELDS = ["id", "ref_code", "name", "element_type", "enabled", "payload"]
# LEDGER_OUTPUT_FIELDS：导出账本行时取的字段。
LEDGER_OUTPUT_FIELDS = ["id", "status", "revision", "element_count", "synced_at"]
# DEFAULT_PAGE_SIZE：分页查询每页条数（offset 分页，避免一次性拉全量）。
DEFAULT_PAGE_SIZE = 500


# ===========一、配置与集合命名==========
def load_settings(config_path: Path) -> dict:
    """读取 Milvus 连接与本体项目配置。

    Args:
        config_path: ``rag-servers/config.ini`` 路径。
    Returns:
        含 host / port / database / project_ids / collection_prefix /
        ledger_collection 的字典。
    Raises:
        ValueError: 必填项缺失时抛出。
    """
    parser = configparser.ConfigParser()
    parser.read(str(config_path), encoding="utf-8")
    raw_projects = parser.get(
        "ontology",
        "project_ids",
        fallback=parser.get("ontology", "project_id", fallback=""),
    )
    project_ids = [
        item.strip() for item in raw_projects.split(",") if item.strip()
    ]
    settings = {
        "host": parser.get("milvus", "host", fallback="127.0.0.1"),
        "port": parser.get("milvus", "port", fallback="19530"),
        "database": parser.get("ontology", "database_name", fallback=""),
        "project_ids": project_ids,
        "collection_prefix": parser.get("ontology", "collection_prefix", fallback="elements"),
        "ledger_collection": parser.get("ontology", "ledger_collection_name", fallback="ledger"),
    }
    missing = [
        key for key in ("database",) if not settings[key]
    ] + (["project_ids"] if not project_ids else [])
    if missing:
        raise ValueError(f"配置缺失：{missing}（{config_path}）")
    return settings


def default_collection_name(prefix: str, project_id: str) -> str:
    """按项目派生元素集合名（复用服务侧集合命名单一来源）。

    Args:
        prefix: ``[ontology] collection_prefix``。
        project_id: 本体项目 ID。
    Returns:
        该项目的元素集合名。
    """
    if str(RAG_SERVERS_DIR) not in sys.path:
        sys.path.insert(0, str(RAG_SERVERS_DIR))
    from vector_store.schemas import project_collection_name

    return project_collection_name(prefix, project_id)


# ===========二、Milvus 只读查询==========
def query_all(
    client,
    collection_name: str,
    output_fields: list[str],
    page_size: int = DEFAULT_PAGE_SIZE,
) -> list[dict]:
    """分页读取集合全部行（filter 为空、Strong 一致性、offset 翻页）。

    Args:
        client: ``MilvusClient`` 实例或测试替身。
        collection_name: 目标集合名。
        output_fields: 需要返回的字段名列表。
        page_size: 每页条数（正整数）。
    Returns:
        全部行字典列表。
    Raises:
        ValueError: page_size 非正时抛出。
    """
    if page_size <= 0:
        raise ValueError("page_size 必须为正整数")
    rows: list[dict] = []
    offset = 0
    while True:
        page = client.query(
            collection_name=collection_name,
            filter="",
            output_fields=output_fields,
            limit=page_size,
            offset=offset,
            consistency_level="Strong",
        )
        rows.extend(page)
        if len(page) < page_size:
            break
        offset += page_size
    return rows


def _as_definition(payload: object) -> dict:
    """把 Milvus 返回的 payload 统一成 dict 并取其中的 definition。"""
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return {}
    if not isinstance(payload, dict):
        return {}
    definition = payload.get("definition")
    return definition if isinstance(definition, dict) else {}


# ===========三、元素画像==========
def build_profile(row: dict, name_by_ref: dict[str, str]) -> dict:
    """把一条元素行整理为语料快照里的元素画像。

    Args:
        row: Milvus 返回的元素行（含 ref_code / name / element_type / enabled / payload）。
        name_by_ref: 项目内 ref_code → 元素名称（用于把步骤里的函数引用解析成名称）。
    Returns:
        ``{ref_code, element_type, name, enabled, code, description, details}``；
        details 按元素类型抽取关键字段并去掉空值。
    """
    definition = _as_definition(row.get("payload"))
    element_type = row.get("element_type")
    details: dict = {}
    if element_type == "rule":
        rule_config = definition.get("ruleConfig")
        details = {
            "rule_type": definition.get("ruleType"),
            "output_property_name": definition.get("outputPropertyName"),
            "initialization_strategy": definition.get("initializationStrategy"),
            "expression": (
                rule_config.get("expression") if isinstance(rule_config, dict) else None
            ),
        }
    elif element_type == "action":
        steps = []
        for step in definition.get("steps") or []:
            if not isinstance(step, dict):
                continue
            step_type = step.get("stepType")
            item = {"step_type": step_type, "name": step.get("name")}
            if step_type == "function":
                function = step.get("function") or {}
                package_ref = function.get("packageRef") or {}
                function_ref = function.get("functionRefCode")
                item["function_ref"] = function_ref
                item["function_name"] = name_by_ref.get(function_ref)
                item["function_version"] = function.get("functionVersion")
                item["entry_func"] = package_ref.get("entryFunc")
            elif step_type == "data":
                data = step.get("data") or {}
                target_ref = data.get("targetEntityRefCode")
                item["target_entity"] = name_by_ref.get(target_ref) or target_ref
                item["operation"] = data.get("operation")
            elif step_type == "notification":
                item["channel"] = (step.get("notification") or {}).get("channel")
            steps.append(item)
        parameters = [
            parameter.get("name")
            for parameter in definition.get("parameters") or []
            if isinstance(parameter, dict) and parameter.get("name")
        ]
        details = {
            "execution_mode": definition.get("executionMode"),
            "parameters": parameters,
            "steps": steps,
        }
    elif element_type == "function":
        package_ref = definition.get("packageRef") or {}
        inputs = [
            item.get("name")
            for item in definition.get("inputs") or []
            if isinstance(item, dict) and item.get("name")
        ]
        details = {
            "status": definition.get("status"),
            "version": definition.get("version"),
            "entry_func": package_ref.get("entryFunc"),
            "inputs": inputs,
        }
    details = {
        key: value for key, value in details.items() if value not in (None, "", [], {})
    }
    return {
        "ref_code": row.get("ref_code"),
        "element_type": element_type,
        "name": row.get("name"),
        "enabled": bool(row.get("enabled", False)),
        "code": definition.get("code") or "",
        "description": definition.get("description") or "",
        "details": details,
    }


# ===========四、导出与写文件==========
def export_corpus(
    client,
    settings: dict,
    version: str,
    page_size: int = DEFAULT_PAGE_SIZE,
    collection_name_for=default_collection_name,
) -> dict:
    """导出全部配置项目的语料快照结构（只读查询）。

    Args:
        client: ``MilvusClient`` 实例或测试替身。
        settings: ``load_settings`` 的返回值。
        version: 语料版本号（如 ``v2``），写入 meta。
        page_size: 分页查询每页条数。
        collection_name_for: ``(prefix, project_id) -> 集合名`` 的命名函数。
    Returns:
        可直接 JSON 序列化的语料快照字典。
    """
    ledger_rows = query_all(
        client, settings["ledger_collection"], LEDGER_OUTPUT_FIELDS, page_size
    )
    ledger_by_project = {
        row.get("id"): {
            key: row.get(key)
            for key in ("status", "revision", "element_count", "synced_at")
        }
        for row in ledger_rows
    }
    projects: dict[str, dict] = {}
    for project_id in settings["project_ids"]:
        collection_name = collection_name_for(settings["collection_prefix"], project_id)
        rows = query_all(client, collection_name, ELEMENT_OUTPUT_FIELDS, page_size)
        name_by_ref = {row.get("ref_code"): row.get("name") for row in rows}
        profiles = [build_profile(row, name_by_ref) for row in rows]
        profiles.sort(key=lambda item: (item["element_type"], item["ref_code"]))
        projects[project_id] = {
            "collection": collection_name,
            "ledger": ledger_by_project.get(project_id, {}),
            "elements": profiles,
        }
    return {
        "meta": {
            "corpus_version": version,
            "exported_at": datetime.now(UTC).isoformat(),
            "source": (
                f"Milvus {settings['database']} element collections "
                "(read-only query, consistency_level=Strong)"
            ),
            "projects": list(settings["project_ids"]),
            "element_count": sum(len(project["elements"]) for project in projects.values()),
        },
        "projects": projects,
    }


def write_corpus(data: dict, out_path: Path, force: bool = False) -> None:
    """把语料快照写入 JSON 文件（已存在且未加 force 时拒绝覆盖）。

    Args:
        data: ``export_corpus`` 的返回值。
        out_path: 输出文件路径。
        force: True 时允许覆盖已存在文件。
    Returns:
        None。
    Raises:
        FileExistsError: 目标文件已存在且 force 为 False。
    """
    if out_path.exists() and not force:
        raise FileExistsError(f"{out_path} 已存在；如需覆盖请加 --force")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


# ===========五、命令行入口==========
def main() -> None:
    """解析参数、连接 Milvus 只读导出语料快照并打印摘要。"""
    parser = argparse.ArgumentParser(description="从 Milvus 只读导出评估语料快照")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--version", default="v2", help="语料版本号（写入 meta，输出文件名 corpus.v<版本>.json）")
    parser.add_argument("--out", default=None, help="输出路径；缺省 eval/datasets/corpus.v<版本>.json")
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument("--force", action="store_true", help="允许覆盖已存在的输出文件")
    args = parser.parse_args()

    settings = load_settings(Path(args.config))
    out_path = (
        Path(args.out)
        if args.out
        else DEFAULT_DATASETS_DIR / f"corpus.{args.version}.json"
    )
    if out_path.exists() and not args.force:
        raise SystemExit(f"{out_path} 已存在；如需覆盖请加 --force")
    from pymilvus import MilvusClient

    client = MilvusClient(
        uri=f"http://{settings['host']}:{settings['port']}",
        db_name=settings["database"],
        timeout=10,
    )
    try:
        data = export_corpus(client, settings, args.version, args.page_size)
    finally:
        client.close()
    write_corpus(data, out_path, force=args.force)
    print(
        f"导出完成：{out_path}，版本 {args.version}，项目 {len(data['projects'])} 个，"
        f"元素 {data['meta']['element_count']} 个"
    )
    for project_id, project in data["projects"].items():
        print(
            f"  {project_id}: 集合 {project['collection']}，元素 {len(project['elements'])} 个，"
            f"账本 {project['ledger']}"
        )


if __name__ == "__main__":
    main()
