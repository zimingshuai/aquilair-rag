"""运行本体检索评估集：调用检索 HTTP 接口、计算确定性指标并输出报告。

主要 Input：评估集 JSONL（``eval/datasets/ontology_queries.v2.jsonl``）、
``eval/config.ini`` 与 ``eval/.env``（或环境变量）中的 ``EVAL_SERVICE_API_KEY``、
服务端按日写入的 trace JSONL（用于读取分路召回明细）。
主要 Output：终端 Markdown 报告 + ``eval/reports/`` 下的 JSON / Markdown 报告；
支持 ``--baseline`` 与既有报告对比打印指标变化。

只依赖标准库；本模块不进入 rag-servers 运行时，通过 HTTP 黑盒调用被评估服务。
"""

import argparse
import configparser
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from metrics import (
    summarize_constraints,
    summarize_latency,
    summarize_paths,
    summarize_queries,
)

DEFAULT_CONFIG = EVAL_DIR / "config.ini"
DEFAULT_DATASET = EVAL_DIR / "datasets" / "ontology_queries.v2.jsonl"
DEFAULT_CORPUS = EVAL_DIR / "datasets" / "corpus.v1.json"
DEFAULT_REPORTS_DIR = EVAL_DIR / "reports"
DEFAULT_ENV = EVAL_DIR / ".env"
# CORE_METRICS：基线对比与报告重点展示的核心指标。
CORE_METRICS = (
    "hit@1", "hit@k", "precision@k", "recall@k", "mrr@10", "ndcg@k", "map@k",
    "full_recall@k", "noise_ratio@k",
)


def load_dotenv(path: Path) -> None:
    """读取简单 KEY=VALUE 格式的 .env 并注入未设置的环境变量。"""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def load_dataset(path: Path) -> list[dict]:
    """读取评估集 JSONL。"""
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def load_element_types(corpus_path: Path) -> dict[str, str]:
    """读取语料快照的 ref_code → element_type 映射（用于按期望类型分桶）。"""
    if not corpus_path.exists():
        return {}
    data = json.loads(corpus_path.read_text(encoding="utf-8"))
    mapping = {}
    for project in data.get("projects", {}).values():
        for element in project.get("elements", []):
            mapping[element["ref_code"]] = element["element_type"]
    return mapping


def load_traces(trace_dir: Path) -> dict[str, dict]:
    """扫描 trace 目录下全部按日 JSONL，按 trace_id 建索引。"""
    traces: dict[str, dict] = {}
    if not trace_dir.exists():
        return traces
    for path in sorted(trace_dir.glob("*/retrieval_trace.jsonl")):
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            trace_id = record.get("trace_id")
            if trace_id:
                traces[trace_id] = record
    return traces


def payload_size(payload: object) -> int:
    """计算返回 payload 的紧凑 JSON UTF-8 字节数（缺省为 0）。"""
    if payload is None:
        return 0
    return len(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


def post_search(
    base_url: str,
    api_key: str,
    record: dict,
    top_k: int,
    include_payload: bool,
    timeout: float,
) -> tuple[dict, float]:
    """调用一次 /v1/retrieval/search，返回 (响应 JSON, 客户端耗时毫秒)。"""
    knowledge_id = f"ontology:{record['project_id']}"
    filters = record.get("filters") or {}
    body = {
        "query": record["query"],
        "knowledge_ids": [knowledge_id],
        "top_k": top_k,
        "include_payload": include_payload,
        "filters": {
            "element_types": filters.get("element_types"),
            "include_disabled": bool(filters.get("include_disabled")),
        },
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/retrieval/search",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    latency_ms = (time.perf_counter() - started) * 1000.0
    return data, latency_ms


def run_queries(
    records: list[dict],
    base_url: str,
    api_key: str,
    top_k: int,
    include_payload: bool,
    timeout: float,
    interval_ms: float,
) -> list[dict]:
    """逐条执行评估集检索并收集结果、延迟、trace 响应与错误。"""
    query_results = []
    for record in records:
        result = {
            "id": record["id"],
            "project_id": record["project_id"],
            "category": record["category"],
            "query": record["query"],
            "expected_ref_codes": record.get("expected_ref_codes") or [],
            "acceptable_ref_codes": record.get("acceptable_ref_codes") or [],
            "filters": record.get("filters") or {},
            "forbidden_ref_codes": record.get("forbidden_ref_codes") or [],
            "notes": record.get("notes", ""),
            "results": [],
            "latency_ms": None,
            "trace": None,
            "error": None,
            "trace_id": "",
        }
        try:
            response, latency_ms = post_search(
                base_url, api_key, record, top_k, include_payload, timeout
            )
            result["latency_ms"] = round(latency_ms, 3)
            data = response.get("data") if isinstance(response, dict) else None
            if not isinstance(data, dict):
                result["error"] = f"响应缺少 data：{str(response)[:200]}"
            else:
                trace_ids = data.get("trace_ids") or []
                if trace_ids:
                    result["trace_id"] = str(trace_ids[0])
                items = []
                for item in data.get("results") or []:
                    metadata = item.get("metadata") or {}
                    citation = item.get("citation") or {}
                    items.append({
                        "ref_code": metadata.get("ref_code") or citation.get("locator", ""),
                        "element_type": metadata.get("element_type", ""),
                        "enabled": metadata.get("enabled", True),
                        "model_id": metadata.get("model_id") or record["project_id"],
                        "score": item.get("score"),
                        "item_id": item.get("item_id", ""),
                        "payload_bytes": payload_size(item.get("payload")),
                    })
                result["results"] = items
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")[:200]
            result["error"] = f"HTTP {exc.code}: {body}"
        except Exception as exc:  # noqa: BLE001
            result["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        query_results.append(result)
        if interval_ms > 0:
            time.sleep(interval_ms / 1000.0)
    return query_results


def attach_path_metrics(
    query_results: list[dict], trace_dir: Path
) -> tuple[list[dict], int]:
    """按 trace_id 读取 trace 并挂到每条查询结果；返回 (缺失 trace 数)。"""
    traces = load_traces(trace_dir)
    missing = 0
    for result in query_results:
        trace_id = result.get("trace_id")
        if not trace_id:
            continue
        trace = traces.get(trace_id)
        if trace is None:
            missing += 1
            continue
        result["trace"] = trace
    return query_results, missing


def compare_with_baseline(current: dict, baseline: dict) -> dict:
    """对比当前与基线报告的总览核心指标，返回差值与是否退化。"""
    current_overall = (current.get("summary") or {}).get("overall") or {}
    base_overall = (baseline.get("summary") or {}).get("overall") or {}
    rows = {}
    regressions = []
    for metric in CORE_METRICS:
        new_value = current_overall.get(metric)
        old_value = base_overall.get(metric)
        delta = None
        if new_value is not None and old_value is not None:
            delta = round(new_value - old_value, 4)
            if metric in ("noise_ratio@k",):
                # 噪声率越低越好
                if delta > 0.01:
                    regressions.append(metric)
            elif delta < -0.01:
                regressions.append(metric)
        rows[metric] = {"old": old_value, "new": new_value, "delta": delta}
    return {"metrics": rows, "regressions": regressions}


def render_markdown(report: dict, baseline: dict | None) -> str:
    """把报告渲染为终端可读的 Markdown 摘要。"""
    meta = report["meta"]
    lines = [
        "# 本体知识库检索评估报告",
        "",
        f"- 生成时间：{meta['generated_at']}",
        f"- 被评估服务：{meta['service_base_url']}（top_k={meta['top_k']}）",
        f"- 评估集：{meta['dataset']}（{meta['queries_total']} 条）",
        (
            f"- 分路召回明细：{'可用' if report['paths'].get('available') else '不可用'}"
            f"（覆盖 {report['paths'].get('queries_with_paths', 0)} 条查询）"
        ),
        "",
        "## 一、总览指标（所有检索质量用例）",
        "",
    ]
    overall = report["summary"]["overall"]
    metric_labels = [
        ("hit@1", "Hit@1 / Accuracy@1（top1 准确率）"),
        ("hit@k", "Hit@K（上下文命中）"),
        ("precision@k", "Precision@K（准确率 / 平衡性）"),
        ("recall@k", "Recall@K（召回率）"),
        ("full_recall@k", "FullRecall@K（全部期望命中）"),
        ("mrr@10", "MRR@10（排名相关性）"),
        ("ndcg@k", "NDCG@K（排名相关性）"),
        ("map@k", "MAP@K（排名相关性）"),
        ("noise_ratio@k", "噪声率@K（1-Precision / 平衡性）"),
        ("avg_returned", "平均返回条数（平衡性）"),
        ("avg_context_bytes", "平均上下文 payload 字节（平衡性）"),
        ("bytes_per_relevant_hit", "每相关命中 payload 字节（信息密度）"),
    ]
    baseline_overall = {}

    def cell(metric: str) -> str:
        """格式化单指标表格行（含基线对比列）。"""
        value = overall.get(metric)
        text = "—" if value is None else f"{value:.4f}"
        if baseline_overall:
            old = baseline_overall.get(metric)
            old_text = "—" if old is None else f"{old:.4f}"
            delta = None if value is None or old is None else round(value - old, 4)
            delta_text = "—" if delta is None else f"{delta:+.4f}"
            return f"| {metric_labels_map[metric]} | {old_text} | {text} | {delta_text} |"
        return f"| {metric_labels_map[metric]} | {text} |"

    metric_labels_map = dict(metric_labels)
    if baseline is not None:
        baseline_overall = (baseline.get("summary") or {}).get("overall") or {}
        lines.append("| 指标 | 基线 | 本次 | 变化 |")
        lines.append("| --- | --- | --- | --- |")
    else:
        lines.append("| 指标 | 本次 |")
        lines.append("| --- | --- |")
    for metric, _ in metric_labels:
        lines.append(cell(metric))
    lines += ["", "## 二、按类别", "", "| 类别 | 条数 | Hit@1 | Hit@K | Precision@K | Recall@K | MRR@10 | NDCG@K |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for category, values in report["summary"]["by_category"].items():
        if not values.get("queries"):
            continue
        lines.append(
            f"| {category} | {values['queries']} | {values['hit@1']:.3f} | "
            f"{values['hit@k']:.3f} | {values['precision@k']:.3f} | "
            f"{values['recall@k']:.3f} | {values['mrr@10']:.3f} | {values['ndcg@k']:.3f} |"
        )
    lines += ["", "## 三、按项目与期望类型", "", "| 维度 | 分组 | 条数 | Hit@1 | Hit@K | Precision@K | Recall@K | MRR@10 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for dimension, key in (("项目", "by_project"), ("元素类型", "by_element_type")):
        for group, values in report["summary"][key].items():
            if not values.get("queries"):
                continue
            lines.append(
                f"| {dimension} | {group} | {values['queries']} | {values['hit@1']:.3f} | "
                f"{values['hit@k']:.3f} | {values['precision@k']:.3f} | "
                f"{values['recall@k']:.3f} | {values['mrr@10']:.3f} |"
            )
    lines += ["", "## 四、分路召回指标（trace 明细）", ""]
    if report["paths"].get("available"):
        lines.append("| 分路 | 覆盖查询 | Hit@1 | Hit@K | Recall@K | MRR@10 | 独占命中率@K |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for path, values in report["paths"]["paths"].items():
            lines.append(
                f"| {path} | {values['queries']} | {values['hit@1']:.3f} | "
                f"{values['hit@k']:.3f} | {values['recall@k']:.3f} | "
                f"{values['mrr@10']:.3f} | {values['exclusive_hit@k_rate']:.3f} |"
            )
    else:
        lines.append("分路召回明细不可用（未读取到 trace 或服务未开启 trace_path_details）。")
    constraints = report["constraints"]
    lines += [
        "", "## 五、边界约束与错误", "",
        f"- 查询总数：{constraints['queries']}，错误 {constraints['error_count']}（{constraints['error_rate']:.4f}），空结果 {constraints['empty_result_count']}（{constraints['empty_result_rate']:.4f}）",
        f"- forbidden 泄漏查询数：{constraints['forbidden_leak_queries']} / {constraints['forbidden_queries']}（泄漏率 {constraints['forbidden_leak_rate']:.4f}）",
        f"- 过滤违规数：{constraints['filter_violations']}，跨项目违规数：{constraints['project_violations']}",
    ]
    latency = report["latency"]
    def lat_text(stats: dict) -> str:
        """格式化一组延迟统计。"""
        if not stats.get("count"):
            return "—"
        return f"P50={stats['p50']:.1f}ms / P95={stats['p95']:.1f}ms / P99={stats['p99']:.1f}ms（均值 {stats['mean']:.1f}ms）"
    lines += [
        "", "## 六、延迟（客户端 / 服务端阶段）", "",
        f"- 客户端总延迟：{lat_text(latency['client_ms'])}",
        f"- 服务端 trace 总耗时：{lat_text(latency['server_total_ms'])}",
        f"- 查询编码：{lat_text(latency['encode_ms'])}",
        f"- 混合检索：{lat_text(latency['search_ms'])}",
        f"- 分路明细采集：{lat_text(latency['path_details_ms'])}",
    ]
    failures = [
        detail for detail in report.get("details", [])
        if detail.get("error") or (
            detail.get("expected_ref_codes")
            and not detail.get("hit_k")
        )
    ]
    lines += ["", "## 七、失败 / 异常查询样例", ""]
    if not failures:
        lines.append("无失败样例。")
    else:
        for detail in failures[:15]:
            reason = detail.get("error") or f"未进 top-{report['meta']['top_k']}"
            lines.append(
                f"- `{detail['id']}` [{detail['category']}] {detail['query']} "
                f"→ 期望 {detail['expected_ref_codes']}，实际 top {detail['top_ref_codes']}（{reason}）"
            )
        if len(failures) > 15:
            lines.append(f"- … 其余 {len(failures) - 15} 条见 JSON 报告 details")
    if baseline is not None:
        comparison = compare_with_baseline(report, baseline)
        lines += ["", "## 八、基线对比", ""]
        lines.append(f"- 退化指标（变化 > 0.01）：{comparison['regressions'] or '无'}")
    return "\n".join(lines) + "\n"


def build_report(
    query_results: list[dict],
    dataset_path: Path,
    config_path: Path,
    base_url: str,
    top_k: int,
    include_payload: bool,
    trace_dir: Path,
    baseline_meta: dict,
    element_type_of: dict[str, str],
) -> dict:
    """组合指标、明细与元信息生成完整报告字典。"""
    summary = summarize_queries(query_results, top_k, element_type_of)
    paths = summarize_paths(query_results, top_k)
    constraints = summarize_constraints(query_results)
    latency = summarize_latency(query_results)
    details = []
    for item in query_results:
        ranked = [result.get("ref_code", "") for result in item.get("results") or []]
        expected = item.get("expected_ref_codes") or []
        acceptable = item.get("acceptable_ref_codes") or []
        relevant = set(expected) | set(acceptable)
        details.append({
            "id": item["id"],
            "project_id": item["project_id"],
            "category": item["category"],
            "query": item["query"],
            "expected_ref_codes": expected,
            "acceptable_ref_codes": acceptable,
            "forbidden_ref_codes": item.get("forbidden_ref_codes") or [],
            "top_ref_codes": ranked[:top_k],
            "hit_1": bool(expected or acceptable) and bool(ranked[:1]) and ranked[0] in relevant,
            "hit_k": bool(expected or acceptable) and any(ref in relevant for ref in ranked[:top_k]),
            "latency_ms": item.get("latency_ms"),
            "trace_id": item.get("trace_id", ""),
            "error": item.get("error"),
            "path_results": {
                path: [hit.get("id") for hit in hits[:top_k]]
                for path, hits in (
                    ((item.get("trace") or {}).get("stages") or {}).get("search", {}).get("paths", {}).items()
                )
            },
        })
    return {
        "meta": {
            "generated_at": datetime.now(UTC).isoformat(),
            "service_base_url": base_url,
            "dataset": dataset_path.name,
            "dataset_path": str(dataset_path),
            "top_k": top_k,
            "include_payload": include_payload,
            "queries_total": len(query_results),
            "trace_dir": str(trace_dir),
            "baseline": baseline_meta,
        },
        "summary": summary,
        "paths": paths,
        "constraints": constraints,
        "latency": latency,
        "details": details,
    }


def main() -> None:
    """解析参数、逐条请求评估集、生成 Markdown + JSON 报告。"""
    parser = argparse.ArgumentParser(description="运行本体知识库检索评估集")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--base-url", default=None, help="覆盖 config [service] base_url")
    parser.add_argument("--trace-dir", default=None, help="覆盖 config [service] trace_dir（相对路径按当前目录解析）")
    parser.add_argument("--api-key", default=None, help="覆盖 EVAL_SERVICE_API_KEY")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条（冒烟用）")
    parser.add_argument("--baseline", default=None, help="基线报告 JSON 路径（对比输出）")
    parser.add_argument("--out-dir", default=str(DEFAULT_REPORTS_DIR))
    parser.add_argument("--no-trace", action="store_true", help="不读取 trace 分路明细")
    args = parser.parse_args()

    load_dotenv(DEFAULT_ENV)
    config = configparser.ConfigParser()
    config.read(args.config, encoding="utf-8")
    base_url = args.base_url or config.get("service", "base_url")
    top_k = args.top_k or config.getint("service", "top_k", fallback=5)
    include_payload = config.getboolean("service", "include_payload", fallback=True)
    timeout = config.getfloat("service", "timeout_seconds", fallback=60)
    interval_ms = config.getfloat("service", "request_interval_ms", fallback=0)
    # trace_dir：命令行显式传入时按当前工作目录解析（符合直觉）；缺省取配置值，
    # 配置里的相对路径按 eval 目录解析。
    if args.trace_dir:
        trace_dir = Path(args.trace_dir).expanduser().resolve()
    else:
        trace_dir = (
            EVAL_DIR
            / config.get("service", "trace_dir", fallback="../rag-servers/logs")
        ).resolve()
    api_key = args.api_key or os.environ.get("EVAL_SERVICE_API_KEY", "")
    if not api_key:
        raise SystemExit("未配置 EVAL_SERVICE_API_KEY（写入 eval/.env 或设置环境变量）")

    dataset_path = Path(args.dataset).resolve()
    records = load_dataset(dataset_path)
    if args.limit:
        records = records[: args.limit]
    element_type_of = load_element_types(Path(args.corpus))
    print(f"开始评估：{len(records)} 条，接口 {base_url}，top_k={top_k} ...", flush=True)
    query_results = run_queries(
        records, base_url, api_key, top_k, include_payload, timeout, interval_ms
    )
    missing_traces = 0
    if not args.no_trace:
        query_results, missing_traces = attach_path_metrics(query_results, trace_dir)

    baseline = None
    baseline_meta = {}
    if args.baseline and Path(args.baseline).exists():
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        baseline_meta = {
            "path": str(Path(args.baseline).resolve()),
            "generated_at": (baseline.get("meta") or {}).get("generated_at"),
        }
    report = build_report(
        query_results, dataset_path, Path(args.config), base_url, top_k,
        include_payload, trace_dir, baseline_meta, element_type_of,
    )
    report["meta"]["missing_traces"] = missing_traces

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path = out_dir / f"report-{stamp}.json"
    md_path = out_dir / f"report-{stamp}.md"
    markdown = render_markdown(report, baseline)
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md_path.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"JSON 报告：{json_path}")
    print(f"Markdown 报告：{md_path}")
    if missing_traces:
        print(f"提示：{missing_traces} 条查询未在 trace 目录找到明细：{trace_dir}")
    error_count = report["constraints"]["error_count"]
    if error_count:
        print(f"警告：{error_count} 条查询请求失败，请检查服务与日志")
        raise SystemExit(1)


if __name__ == "__main__":
    main()