"""只读查看检索 trace：按 trace_id 或最近 N 条展示阶段耗时、融合命中与各路召回明细。

主要 Input：服务端写入的 ``rag-servers/logs/<日期>/retrieval_trace.jsonl``。
主要 Output：终端可读摘要（融合命中会标注它在各分路里的名次），``--json``
输出原始 trace 记录。

不发起任何网络请求、不修改日志文件；用于回答「这次检索到底发生了什么」。
"""

import argparse
import json
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TRACE_DIR = (EVAL_DIR / ".." / "rag-servers" / "logs").resolve()


# ===========一、读取与选择==========
def load_traces(trace_dir: Path, date: str | None = None) -> list[dict]:
    """读取 trace 目录下全部按日 JSONL（含旧版单文件），按开始时间升序返回。

    Args:
        trace_dir: trace 日志根目录。
        date: 可选日期目录名（YYYY-MM-DD），只读该日。
    Returns:
        trace 记录列表（解析失败的行跳过）。
    """
    if not trace_dir.exists():
        return []
    files = sorted(trace_dir.glob("*/retrieval_trace.jsonl"))
    legacy = trace_dir / "retrieval_trace.jsonl"
    if legacy.exists():
        files.append(legacy)
    records = []
    for path in files:
        if date and path.parent.name != date:
            continue
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    records.sort(key=lambda record: str(record.get("started_at") or ""))
    return records


def _path_ranks(path_hits: list[dict] | None) -> dict[str, int]:
    """把某一路的命中列表转成 id → 名次映射。"""
    return {
        str(hit.get("id")): rank
        for rank, hit in enumerate(path_hits or [], 1)
    }


# ===========二、渲染==========
def render_trace(record: dict) -> str:
    """把一条 trace 渲染成终端可读文本。

    Args:
        record: 单条 trace 记录。
    Returns:
        多行文本：基本信息、encode/search/final 阶段、融合命中与各分路明细。
    """
    stages = record.get("stages") or {}
    encode = stages.get("encode") or {}
    search = stages.get("search") or {}
    final = stages.get("final") or {}
    lines = [
        (
            f"trace_id={record.get('trace_id')} request_id={record.get('request_id')} "
            f"kind={record.get('kind')} started_at={record.get('started_at')} "
            f"total_ms={record.get('total_ms')}"
        ),
        f"query  : {record.get('query')}",
        f"filters: {json.dumps(record.get('filters') or {}, ensure_ascii=False)}",
    ]
    if record.get("error"):
        lines.append(f"error  : {record['error']}")
    lines.append(
        "[encode] "
        f"elapsed_ms={encode.get('elapsed_ms')} dense_dim={encode.get('dense_dim')} "
        f"sparse_nonzero={encode.get('sparse_nonzero')} error={encode.get('error')}"
    )
    lines.append(
        "[search] "
        f"collection={search.get('collection')} limit={search.get('limit')} "
        f"returned={search.get('returned')} elapsed_ms={search.get('elapsed_ms')} "
        f"paths_elapsed_ms={search.get('paths_elapsed_ms')} "
        f"paths_error={search.get('paths_error')}"
    )
    paths = search.get("paths") or {}
    ranks = {name: _path_ranks(hits) for name, hits in paths.items()}
    lines.append("  融合命中（raw_score 为融合分；右侧标注该元素在各分路的名次，- 表示该路未召回）：")
    for rank, hit in enumerate(search.get("hits") or [], 1):
        hit_id = str(hit.get("id"))
        marks = " ".join(
            f"{name}#{ranks[name].get(hit_id, '-')}" for name in sorted(ranks)
        )
        lines.append(f"   {rank:>2}. {hit_id}  raw_score={hit.get('raw_score')}  {marks}")
    for name in sorted(paths):
        lines.append(f"  {name} 分路明细（score 为该路原始相似度）：")
        for rank, hit in enumerate(paths[name] or [], 1):
            lines.append(f"   {rank:>2}. {hit.get('id')}  score={hit.get('score')}")
    lines.append(
        "[final] "
        f"top_k={final.get('top_k')} threshold={final.get('threshold')} "
        f"returned={final.get('returned')} "
        f"dropped_threshold={len(final.get('dropped_threshold') or [])} "
        f"dropped_top_k={len(final.get('dropped_top_k') or [])}"
    )
    return "\n".join(lines)


# ===========三、命令行入口==========
def main() -> None:
    """解析参数并打印指定 trace_id 或最近 N 条 trace。"""
    parser = argparse.ArgumentParser(description="只读查看检索 trace")
    parser.add_argument("--trace-dir", default=str(DEFAULT_TRACE_DIR))
    parser.add_argument("--trace-id", default=None, help="指定 trace_id（响应体 trace_ids 中的值）")
    parser.add_argument("--last", type=int, default=3, help="未指定 trace_id 时打印最近 N 条")
    parser.add_argument("--date", default=None, help="只读指定日期目录（YYYY-MM-DD）")
    parser.add_argument("--json", action="store_true", help="输出原始 JSON")
    args = parser.parse_args()

    trace_dir = Path(args.trace_dir).resolve()
    records = load_traces(trace_dir, args.date)
    if not records:
        raise SystemExit(f"未找到任何 trace：{trace_dir}")
    if args.trace_id:
        selected = [record for record in records if record.get("trace_id") == args.trace_id]
        if not selected:
            raise SystemExit(f"未找到 trace_id={args.trace_id}（共 {len(records)} 条）")
    else:
        selected = records[-max(1, args.last):]
    for record in selected:
        if args.json:
            print(json.dumps(record, ensure_ascii=False, indent=2))
        else:
            print(render_trace(record))
        print("-" * 80)


if __name__ == "__main__":
    main()
