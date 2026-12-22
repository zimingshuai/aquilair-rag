"""把现有本体元素集合迁移到含 BM25 第三路的新 schema（复制行，不重新编码）。

主要 Input：``config.ini``（Milvus 连接、``[ontology] database_name /
project_ids / collection_prefix``）、旧前缀元素集合里的全部行（含双向量）
与命令行给的新前缀。
主要 Output：按新 schema（``search_text`` 开启分词器 + ``bm25_sparse`` 函数
字段）建好的新集合及其全部行；控制台打印每项目的复制条数与校验结果。

为什么复制而不是重新同步：``search_text`` 未变，双向量可直接复用，迁移不
依赖本体平台令牌、不产生向量编码调用；迁移后仍可随时重新同步。脚本只新增
集合：不改旧集合、不动账本、不删任何数据。

切换步骤（脚本只做第 1、2 步）：
1. 运行本脚本（服务可继续运行：只读旧集合、写新集合）；
2. 核对条数，并按 ``eval/README.md`` 用评估实例验证；
3. 改 ``config.ini``：``[ontology] collection_prefix = <新前缀>``、
   ``[retrieval] bm25_enabled = true``；
4. 重启服务（旧集合保留，确认无误后由人工删除）。

用法（在 rag-servers 目录）：
    .venv\\Scripts\\python.exe scripts\\migrate_bm25_collections.py --new-prefix elements_bm25
    .venv\\Scripts\\python.exe scripts\\migrate_bm25_collections.py --new-prefix elements_bm25 --dry-run
"""

import argparse
import sys
from pathlib import Path

# 项目根（rag-servers）加入导入路径：脚本在 scripts/ 下，需能导入项目包。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from base.config import OntologyConfig  # noqa: E402
from base.create_logger import logger  # noqa: E402
from vector_store.ontology_store import OntologyStore  # noqa: E402
from vector_store.schemas import project_collection_name  # noqa: E402

# ELEMENT_FIELDS：迁移要复制的元素行字段（13 个业务/结构字段，含双向量）。
ELEMENT_FIELDS = [
    "id", "model_id", "element_type", "ref_code", "name", "enabled", "parent_id",
    "search_text", "payload", "content_hash", "dense_vector", "sparse_vector", "timestamp",
]
# DEFAULT_BATCH_SIZE：每批复制行数（upsert 批量上限保守取值）。
DEFAULT_BATCH_SIZE = 100


# ===========一、复制==========
def copy_project(
    client,
    source_collection: str,
    target_store: OntologyStore,
    project_id: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """把旧集合的全部行分页读出并批量 upsert 到目标集合。

    Args:
        client: 已连接的 ``MilvusClient``（或测试替身）。
        source_collection: 旧集合名（只读）。
        target_store: 目标存储层（按新 schema 建集合并写入）。
        project_id: 本体项目 ID（写入目标集合时使用）。
        batch_size: 每批行数（正整数）。
    Returns:
        复制的总行数。
    Raises:
        ValueError: batch_size 非正时抛出。
        Exception: Milvus 查询或写入失败时透传。
    """
    if batch_size <= 0:
        raise ValueError("batch_size 必须为正整数")
    copied = 0
    offset = 0
    while True:
        rows = client.query(
            collection_name=source_collection,
            filter="",
            output_fields=ELEMENT_FIELDS,
            limit=batch_size,
            offset=offset,
            consistency_level="Strong",
        )
        if not rows:
            break
        target_store.upsert(project_id, rows)
        copied += len(rows)
        offset += batch_size
        if len(rows) < batch_size:
            break
    return copied


# ===========二、命令行入口==========
def main() -> None:
    """解析参数、逐项目建新集合并复制行、校验条数（dry-run 只打印计划）。"""
    parser = argparse.ArgumentParser(description="迁移本体元素集合到含 BM25 的新 schema")
    parser.add_argument("--new-prefix", required=True, help="新集合名前缀（如 elements_bm25）")
    parser.add_argument("--old-prefix", default=None, help="旧集合名前缀；缺省取 config.ini [ontology] collection_prefix")
    parser.add_argument("--project-id", default=None, help="只迁移指定项目；缺省全部配置项目")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--dry-run", action="store_true", help="只打印迁移计划，不建集合不写数据")
    args = parser.parse_args()

    config = OntologyConfig()
    old_prefix = args.old_prefix or config.COLLECTION_PREFIX
    project_ids = [args.project_id] if args.project_id else list(config.PROJECT_IDS)
    source_store = OntologyStore.from_config(config)
    client = source_store.get_client()
    target_store = OntologyStore(
        collection_prefix=args.new_prefix,
        database_name=config.DATABASE_NAME,
        metric_type=config.METRIC_TYPE,
        client=client,
        bm25_enabled=True,
    )
    for project_id in project_ids:
        source_name = project_collection_name(old_prefix, project_id)
        target_name = project_collection_name(args.new_prefix, project_id)
        if not client.has_collection(source_name):
            raise SystemExit(f"旧集合不存在：{source_name}")
        if client.has_collection(target_name):
            raise SystemExit(f"目标集合已存在：{target_name}（不覆盖，请换前缀或人工处理）")
        if args.dry_run:
            print(f"[dry-run] {source_name} -> {target_name}")
            continue
        target_store.ensure_collection(project_id)
        copied = copy_project(client, source_name, target_store, project_id, args.batch_size)
        client.flush(target_name)
        total = target_store.count(project_id)
        logger.info(
            "====BM25 集合迁移完成==: 项目 %s，旧 %s -> 新 %s，复制 %s 行，目标计数 %s",
            project_id, source_name, target_name, copied, total,
        )
        if total != copied:
            raise SystemExit(f"条数不一致：复制 {copied} 行，目标集合计数 {total}")
    if not args.dry_run:
        print(
            "迁移完成。下一步：改 config.ini 的 [ontology] collection_prefix = "
            f"{args.new_prefix}、[retrieval] bm25_enabled = true，然后重启服务；"
            "旧集合确认无误后人工删除。"
        )


if __name__ == "__main__":
    main()
