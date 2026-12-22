"""用 LLM 生成本体知识库检索评估集（独立于 rag-servers 运行时，仅依赖标准库）。

主要 Input：语料快照 ``eval/datasets/corpus.v1.json``、``eval/config.ini`` 的
``[llm]`` 配置与 ``eval/.env``（或环境变量）中的 ``EVAL_LLM_API_KEY``。
主要 Output：``eval/datasets/ontology_queries.v2.jsonl``（评估集）与
``eval/datasets/ontology_queries.v2.meta.json``（生成元信息）。

设计：
- 自然语言类查询（name / semantic / detail / filtered / disabled / multi）
  由 LLM 按目标元素生成，生成结果逐条校验（ref_code 存在、query 非空且不
  泄露 refCode、过滤条件与期望元素一致、无重复 query），校验失败重试，
  重试仍失败则报错退出（不静默丢弃）；
- 确定性类查询（refcode 完整引用码 / code 编码与入口名、refCode 子串 /
  isolation 跨项目隔离 / constraint 过滤与停用排除边界）由规则直接构造，
  不消耗 LLM 调用；
- 每条记录格式：
  ``{id, project_id, category, query, expected_ref_codes,
  acceptable_ref_codes, filters: {element_types, include_disabled},
  forbidden_ref_codes, notes}``
"""

import argparse
import configparser
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

# ===========一、路径与生成配额==========
EVAL_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = EVAL_DIR / "config.ini"
DEFAULT_DATASETS_DIR = EVAL_DIR / "datasets"
DEFAULT_CORPUS = DEFAULT_DATASETS_DIR / "corpus.v1.json"
DEFAULT_ENV = EVAL_DIR / ".env"
# PROMPT_VERSION：提示词版本（写入 meta，便于评估集迭代追溯）。
PROMPT_VERSION = "v1"
# DEFAULT_SEED：抽样随机种子（固定种子保证元素抽样可复现）。
DEFAULT_SEED = 20261221
# LARGE_PROFILE_MIN_ELEMENTS：项目元素数达到该阈值使用大项目配额档，否则用小项目档。
LARGE_PROFILE_MIN_ELEMENTS = 40
# LARGE_TARGET_QUOTAS：大项目档各分类目标条数（原 v2 项目 1 口径，合计 101）。
LARGE_TARGET_QUOTAS = {
    "name": 20,
    "semantic": 25,
    "detail": 18,
    "multi": 5,
    "refcode": 10,
    "code": 10,
    "filtered": 4,
    "disabled": 3,
    "isolation": 4,
    "constraint": 2,
}
# SMALL_TARGET_QUOTAS：小项目档各分类目标条数（原 v2 项目 2 口径，合计 30）。
SMALL_TARGET_QUOTAS = {
    "name": 4,
    "semantic": 6,
    "detail": 4,
    "multi": 2,
    "refcode": 3,
    "code": 3,
    "filtered": 2,
    "disabled": 0,
    "isolation": 4,
    "constraint": 2,
}
# LARGE_TYPE_QUOTAS：大项目档按 (rule, action, function) 的元素类型抽样配额。
LARGE_TYPE_QUOTAS = {
    "name": (12, 5, 3),
    "semantic": (15, 6, 4),
    "detail": (11, 4, 3),
    "refcode": (6, 2, 2),
    "code": (5, 3, 2),
    "filtered": (2, 1, 1),
}
# SMALL_TYPE_QUOTAS：小项目档按 (rule, action, function) 的元素类型抽样配额。
SMALL_TYPE_QUOTAS = {
    "name": (2, 1, 1),
    "semantic": (4, 1, 1),
    "detail": (2, 1, 1),
    "refcode": (2, 0, 1),
    "code": (2, 0, 1),
    "filtered": (1, 0, 1),
}
# MULTI_KEYWORDS：多期望查询的分组主题关键词（按名称/描述聚类）。
MULTI_KEYWORDS = (
    "物料需求", "采购计划", "参考品", "库存", "BOM", "齐套", "上市",
    "采购订单", "销售订单", "缺口",
)
# CATEGORY_ORDER：输出排序与统计口径（稳定顺序）。
CATEGORY_ORDER = (
    "name", "semantic", "detail", "multi", "refcode", "code",
    "filtered", "disabled", "isolation", "constraint",
)
# ELEMENT_TYPES：入库元素类型顺序。
ELEMENT_TYPES = ("rule", "action", "function")


# ===========二、基础工具==========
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


def load_corpus(path: Path) -> dict:
    """读取语料快照并返回项目 → 元素索引（含按 ref_code 的查找表）。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    projects = {}
    for project_id, project in data["projects"].items():
        elements = project["elements"]
        projects[project_id] = {
            "elements": elements,
            "by_ref": {element["ref_code"]: element for element in elements},
            "by_type": {
                element_type: [
                    element for element in elements
                    if element["element_type"] == element_type
                ]
                for element_type in ELEMENT_TYPES
            },
            "name_groups": {},
        }
        for element in elements:
            if element["enabled"]:
                projects[project_id]["name_groups"].setdefault(
                    element["name"], []
                ).append(element["ref_code"])
    return {"raw": data, "projects": projects}


def select_profile(project: dict) -> tuple[dict, dict]:
    """按项目元素数选择配额档位（>=40 元素用大项目档，否则用小项目档）。

    Args:
        project: ``load_corpus`` 后的单个项目字典（含 ``elements`` 列表）。
    Returns:
        ``(target_quotas, type_quotas)`` 二元组：各分类目标条数配额与按元素类型抽样配额。
    """
    if len(project["elements"]) >= LARGE_PROFILE_MIN_ELEMENTS:
        return LARGE_TARGET_QUOTAS, LARGE_TYPE_QUOTAS
    return SMALL_TARGET_QUOTAS, SMALL_TYPE_QUOTAS


def sample_elements(
    elements: list[dict], quota: int, rng: random.Random
) -> list[dict]:
    """按固定种子从元素列表无放回抽样（不足配额时全部返回）。"""
    if quota <= 0:
        return []
    chosen = rng.sample(elements, min(quota, len(elements)))
    return chosen


def sample_by_type(
    project: dict, type_quotas: tuple[int, int, int], rng: random.Random
) -> list[dict]:
    """按 (rule, action, function) 配额从启用元素分层抽样。"""
    result = []
    for element_type, quota in zip(ELEMENT_TYPES, type_quotas):
        pool = [
            element for element in project["by_type"][element_type]
            if element["enabled"]
        ]
        result.extend(sample_elements(pool, quota, rng))
    return result


def compact_element(element: dict) -> dict:
    """把语料元素压缩为送 LLM 的紧凑字段（保留名称、描述与关键详情）。"""
    return {
        "ref_code": element["ref_code"],
        "type": element["element_type"],
        "name": element["name"],
        "description": element.get("description", ""),
        "details": element.get("details", {}),
    }


# ===========三、LLM 调用与解析==========
class LLMClient:
    """极简火山方舟 OpenAI 兼容对话客户端（标准库 urllib，仅生成评估集用）。"""

    def __init__(self, config: configparser.ConfigParser, api_key: str) -> None:
        """保存接口地址、模型、超时、采样参数与密钥。

        Args:
            config: 已解析的 eval/config.ini（读取 [llm] 段）。
            api_key: 火山方舟 API Key（不从命令行/日志回显）。
        Returns:
            None。
        """
        self.base_url = config.get("llm", "base_url").rstrip("/")
        self.model = config.get("llm", "model")
        self.timeout = config.getint("llm", "timeout_seconds", fallback=120)
        self.temperature = config.getfloat("llm", "temperature", fallback=0.3)
        self.max_tokens = config.getint("llm", "max_tokens", fallback=4096)
        self.thinking = config.get("llm", "thinking", fallback="disabled").strip()
        if not api_key:
            raise RuntimeError(
                "未配置 EVAL_LLM_API_KEY（写入 eval/.env 或设置环境变量）"
            )
        self.api_key = api_key
        # usage：累计 token 用量（写入 meta，便于成本核对）。
        self.usage = Counter()
        self.calls = 0

    def chat_json(self, system_prompt: str, user_prompt: str) -> str:
        """按单轮 system + user 提示调用对话接口并返回助手正文文本。"""
        return self.chat_messages([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ])

    def chat_messages(self, messages: list[dict]) -> str:
        """按给定消息列表调用对话接口并返回助手正文文本（失败按次数重试）。"""
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.thinking in ("disabled", "enabled"):
            payload["thinking"] = {"type": self.thinking}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                self.calls += 1
                usage = data.get("usage") or {}
                self.usage["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                self.usage["completion_tokens"] += int(
                    usage.get("completion_tokens") or 0
                )
                return data["choices"][0]["message"]["content"] or ""
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
                last_error = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM 接口调用失败（已重试 3 次）：{last_error}")


def parse_json_array(text: str) -> list:
    """从模型输出中提取 JSON 数组（容忍 markdown 代码块与前后说明）。"""
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", stripped, re.DOTALL)
    if fence:
        stripped = fence.group(1).strip()
    start = stripped.find("[")
    end = stripped.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"模型未返回 JSON 数组：{text[:200]}")
    value = json.loads(stripped[start : end + 1])
    if not isinstance(value, list):
        raise TypeError("模型返回的 JSON 不是数组")
    return value


# ===========四、记录构造与校验==========
def make_record(
    record_id: str,
    project_id: str,
    category: str,
    query: str,
    expected: list[str],
    acceptable: list[str] | None = None,
    element_types: list[str] | None = None,
    include_disabled: bool = False,
    forbidden: list[str] | None = None,
    notes: str = "",
) -> dict:
    """按统一 schema 构造一条评估集记录。"""
    return {
        "id": record_id,
        "project_id": project_id,
        "category": category,
        "query": query.strip(),
        "expected_ref_codes": list(expected),
        "acceptable_ref_codes": list(acceptable or []),
        "filters": {
            "element_types": list(element_types) if element_types else None,
            "include_disabled": bool(include_disabled),
        },
        "forbidden_ref_codes": list(forbidden or []),
        "notes": notes,
    }


def validate_record(record: dict, corpus: dict) -> None:
    """校验单条记录结构、引用码存在性、过滤一致性与 query 基本约束。"""
    required = (
        "id", "project_id", "category", "query", "expected_ref_codes",
        "acceptable_ref_codes", "filters", "forbidden_ref_codes",
    )
    for key in required:
        if key not in record:
            raise ValueError(f"{record.get('id')}: 缺少字段 {key}")
    project = corpus["projects"].get(record["project_id"])
    if project is None:
        raise ValueError(f"{record.get('id')}: 未知项目 {record['project_id']}")
    if not isinstance(record["query"], str) or not record["query"].strip():
        raise ValueError(f"{record['id']}: query 为空")
    if len(record["query"]) > 160:
        raise ValueError(f"{record['id']}: query 过长")
    if record["category"] not in CATEGORY_ORDER:
        raise ValueError(f"{record['id']}: 未知 category {record['category']}")
    filters = record["filters"]
    allowed_types = filters.get("element_types")
    include_disabled = bool(filters.get("include_disabled"))
    if allowed_types is not None and not isinstance(allowed_types, list):
        raise ValueError(f"{record['id']}: element_types 必须为数组或 null")
    for ref_code in record["expected_ref_codes"] + record["acceptable_ref_codes"]:
        element = project["by_ref"].get(ref_code)
        if element is None:
            raise ValueError(f"{record['id']}: 引用码不存在于项目：{ref_code}")
        if allowed_types is not None and element["element_type"] not in allowed_types:
            raise ValueError(f"{record['id']}: 期望元素类型不符过滤：{ref_code}")
        if not include_disabled and not element["enabled"]:
            raise ValueError(f"{record['id']}: 期望元素已停用但未开启 include_disabled")
    if record["category"] not in ("isolation", "constraint") and not record["expected_ref_codes"]:
        raise ValueError(f"{record['id']}: 检索质量用例必须有期望引用码")
    # query 中不得直接出现 refCode（refcode 类别除外）
    if record["category"] not in ("refcode", "isolation"):
        for element in project["by_ref"].values():
            if element["ref_code"] in record["query"]:
                raise ValueError(f"{record['id']}: query 泄露 refCode")


# ===========五、自然语言类查询生成==========
SYSTEM_PROMPT = (
    "你是本体知识库检索评测集的出题助手。你只能根据给定的候选元素出题，"
    "不得虚构任何 ref_code。只输出严格 JSON 数组，不要输出 markdown 代码块"
    "或任何解释文字。查询使用简体中文，具体、自然，像真实业务用户会问的问题。"
    "semantic 类别的 query 严禁逐字包含目标元素的完整 name（出现即判不合格），"
    "必须改用业务场景、同义描述或部分关键词来指代。"
)

CATEGORY_INSTRUCTIONS = {
    "name": (
        "类别 name：为每个目标元素各生成 1 条业务名称直问查询，query 必须包含"
        "该元素的完整名称，可带「怎么算 / 是什么 / 有哪些 / 规则 / 动作 / 函数」"
        "等自然说法。输出 JSON 数组，每项 {\"ref_code\": 原样引用码, \"query\": 查询}，"
        "覆盖全部目标元素。"
    ),
    "semantic": (
        "类别 semantic：为每个目标元素各生成 1 条自然语言业务问法，模拟业务同学"
        "不知道元素名称时描述业务需求的提问（可结合描述、场景与近义词）。query 中"
        "绝对不能逐字出现该元素的完整 name（校验会拒绝），请只用业务场景、同义描述"
        "或部分关键词指代；也不要出现任何 refCode 或 code。输出 JSON 数组，每项"
        " {\"ref_code\": 原样引用码, \"query\": 查询}，覆盖全部目标元素。"
    ),
    "detail": (
        "类别 detail：根据目标元素给出的描述与详情字段（公式、输出属性、步骤、"
        "入口函数、输入参数、版本状态、初始化策略、数值等），为每个目标各生成 1 条"
        "具体细节问题（例如询问公式、流程步骤、入口函数、某参数、某策略或具体数字）。"
        "问题应只有了解该元素定义细节才能命中；不要出现 refCode。输出 JSON 数组，"
        "每项 {\"ref_code\": 原样引用码, \"query\": 查询}，覆盖全部目标元素。"
    ),
    "filtered": (
        "类别 filtered：为每个目标元素各生成 1 条自然语言查询，query 围绕目标元素"
        "的业务语义提问；不要出现 refCode。评估时会附加按元素类型等过滤条件。"
        "输出 JSON 数组，每项 {\"ref_code\": 原样引用码, \"query\": 查询}，覆盖全部目标。"
    ),
    "disabled": (
        "类别 disabled：为每个目标元素各生成 1 条自然语言查询，query 围绕该停用"
        "元素的业务语义提问；不要出现 refCode。评估时会开启 include_disabled。"
        "输出 JSON 数组，每项 {\"ref_code\": 原样引用码, \"query\": 查询}，覆盖全部目标。"
    ),
    "multi": (
        "类别 multi：每个分组给出一组相关元素与主题。为每个分组生成 1 条自然语言"
        "业务查询，表达该主题需求，理想情况下应能一并召回组内这些相关元素；不要"
        "出现 refCode，也不要罗列两个及以上元素的完整名称（用主题与业务场景描述）。"
        "输出 JSON 数组，每项 {\"group_id\": 分组标识, \"query\": 查询}，覆盖全部分组。"
    ),
}


def call_batch(
    client: LLMClient,
    category: str,
    targets: list[dict],
    expect_field: str,
    expected_keys: set[str],
    validate_item,
) -> dict[str, str]:
    """调用 LLM 为一组目标生成查询并校验（缺项/非法项重试，最终失败抛错）。"""
    target_payload = [
        {"ref_code": item["ref_code"], "type": item["element_type"],
         "name": item["name"], "description": item["description"],
         "details": item["details"]}
        for item in targets
    ] if category != "multi" else targets
    user_prompt = (
        f"{CATEGORY_INSTRUCTIONS[category]}\n\n"
        f"目标列表（JSON）：\n{json.dumps(target_payload, ensure_ascii=False, separators=(',', ':'))}"
    )
    last_error: Exception | None = None
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    for attempt in range(3):
        content = client.chat_messages(messages)
        try:
            items = parse_json_array(content)
            results: dict[str, str] = {}
            for item in items:
                if not isinstance(item, dict):
                    continue
                key = str(item.get(expect_field, "")).strip()
                query = str(item.get("query", "")).strip()
                if key not in expected_keys:
                    continue
                if key in results:
                    continue
                if not (2 <= len(query) <= 120):
                    continue
                validate_item(key, query)
                results[key] = query
            missing = expected_keys - set(results)
            if missing:
                raise ValueError(f"缺少目标结果：{sorted(missing)[:5]}")
            return results
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            # 把上一轮输出与校验失败原因回灌给模型，要求修正后重新完整输出。
            messages = messages + [
                {"role": "assistant", "content": content[:6000]},
                {
                    "role": "user",
                    "content": (
                        f"上一次输出未通过校验：{exc}。请重新输出完整的 JSON 数组"
                        "（覆盖全部目标并修正问题项），不要输出任何解释文字。"
                    ),
                },
            ]
            time.sleep(1.0)
    raise RuntimeError(
        f"类别 {category} LLM 生成校验失败（已重试 3 次）：{last_error}"
    )


def generate_natural_language(
    client: LLMClient,
    corpus: dict,
    project_id: str,
    category: str,
    targets: list[dict],
) -> list[dict]:
    """为指定类别批量生成自然语言查询记录（带过滤/可接受集合处理）。

    Args:
        client: LLM 对话客户端。
        corpus: ``load_corpus`` 返回的语料索引。
        project_id: 目标项目 ID。
        category: 查询类别（name/semantic/detail/filtered/disabled）。
        targets: 抽样得到的目标元素列表；为空时直接返回空列表、不调用 LLM。
    Returns:
        该批目标对应的评估集记录列表。
    """
    #   1. 空目标保护：无样本时不调用 LLM
    if not targets:
        return []
    project = corpus["projects"][project_id]
    element_types = None
    include_disabled = False
    if category == "filtered":
        element_types = sorted({target["element_type"] for target in targets})
        # 过滤条件按目标类型分组：同一批内不同类型时逐类型分批生成
        if len(element_types) > 1:
            records = []
            for element_type in element_types:
                subset = [
                    target for target in targets
                    if target["element_type"] == element_type
                ]
                records.extend(
                    generate_natural_language(
                        client, corpus, project_id, category, subset
                    )
                )
            return records
    elif category == "disabled":
        include_disabled = True
    elif category == "name":
        pass
    target_map = {target["ref_code"]: target for target in targets}

    def validate_query(ref_code: str, query: str) -> None:
        """校验 query 不含 refCode（name 类别允许含元素名称）。"""
        for element in project["by_ref"].values():
            if element["ref_code"] in query:
                raise ValueError("query 泄露 refCode")
        if category == "semantic":
            target = target_map[ref_code]
            if target["name"] in query and len(target["name"]) >= 4:
                raise ValueError(
                    f"{ref_code} 的 semantic 查询复述了完整名称：{query}"
                )
        if category == "detail":
            target = target_map[ref_code]
            if query.strip() == target["name"]:
                raise ValueError("detail 查询不应只复述名称")

    answers = call_batch(
        client,
        category,
        targets,
        "ref_code",
        set(target_map),
        validate_query,
    )
    records = []
    for target in targets:
        ref_code = target["ref_code"]
        same_name = [
            other for other in project["name_groups"].get(target["name"], [])
            if other != ref_code
        ]
        if category == "name":
            expected = [ref_code] + same_name
            acceptable = []
        else:
            expected = [ref_code]
            acceptable = same_name
        # 对 enabled 过滤（filtered / 默认）：同名对照组若不在过滤范围不能列为 acceptable
        if element_types is not None:
            acceptable = [
                ref for ref in acceptable
                if project["by_ref"][ref]["element_type"] in element_types
            ]
        records.append(
            make_record(
                record_id="",  # id 统一在写入前编号
                project_id=project_id,
                category=category,
                query=answers[ref_code],
                expected=expected,
                acceptable=acceptable,
                element_types=element_types,
                include_disabled=include_disabled,
                notes=f"target={ref_code}",
            )
        )
    return records


# ===========六、确定性查询构造==========
def build_refcode_records(
    project_id: str, project: dict, targets: list[dict]
) -> list[dict]:
    """完整 refCode 查询（query 即引用码，expected 即该元素）。"""
    records = []
    for target in targets:
        records.append(
            make_record(
                "", project_id, "refcode", target["ref_code"],
                [target["ref_code"]], notes="query=ref_code",
            )
        )
    return records


def _unique_code_query(project: dict, target: dict) -> str | None:
    """为目标元素选一个在项目内唯一的编码类查询词（code/入口函数/引用码子串）。"""
    candidates = []
    if target.get("code"):
        candidates.append(target["code"])
    entry_func = target.get("details", {}).get("entry_func")
    if entry_func and entry_func not in ("main",):
        candidates.append(entry_func)
    ref_code = target["ref_code"]
    if len(ref_code) > 8:
        candidates.append(ref_code[-8:])
    for candidate in candidates:
        if not candidate or len(candidate) < 4:
            continue
        # 候选词在项目内只能匹配这一个目标元素（code / entry_func / refCode）
        matches = []
        for element in project["elements"]:
            texts = [element.get("code") or "", element["ref_code"]]
            entry = element.get("details", {}).get("entry_func") or ""
            if entry and entry != "main":
                texts.append(entry)
            if any(candidate == text or candidate in text for text in texts if text):
                matches.append(element["ref_code"])
        if matches == [target["ref_code"]]:
            return candidate
    return None


def build_code_records(
    project_id: str, project: dict, targets: list[dict]
) -> list[dict]:
    """编码/入口名/引用码子串查询（为未来 BM25 词法路预留评估用例）。"""
    records = []
    for target in targets:
        query = _unique_code_query(project, target)
        if query is None:
            continue
        records.append(
            make_record(
                "", project_id, "code", query, [target["ref_code"]],
                notes="编码/入口函数/引用码子串查询",
            )
        )
    return records


def build_isolation_records(
    corpus: dict,
    project_id: str,
    other_project_id: str,
    count: int,
    rng: random.Random,
) -> list[dict]:
    """跨项目隔离用例：用另一个项目的元素名称/refCode 在当前项目检索，禁止召回它。"""
    other = corpus["projects"][other_project_id]
    project = corpus["projects"][project_id]
    pool = [
        element for element in other["elements"]
        if element["enabled"]
    ]
    chosen = sample_elements(pool, count, rng)
    records = []
    for index, source in enumerate(chosen):
        if index % 2 == 0:
            query = source["name"]
            # 避免目标项目恰好有同名元素导致期望模糊
            if source["name"] in project["name_groups"]:
                query = source["ref_code"]
        else:
            query = source["ref_code"]
        records.append(
            make_record(
                "", project_id, "isolation", query, [],
                forbidden=[source["ref_code"]],
                notes=f"来自项目 {other_project_id} 的元素不得在本项目召回",
            )
        )
    return records


def build_constraint_records(
    project_id: str, project: dict, count: int, rng: random.Random
) -> list[dict]:
    """边界约束用例：过滤类型/停用排除的禁止项不得出现在结果中。"""
    records = []
    enabled_by_type = {
        element_type: [
            element for element in project["by_type"][element_type]
            if element["enabled"]
        ]
        for element_type in ELEMENT_TYPES
    }
    disabled = [element for element in project["elements"] if not element["enabled"]]
    #   1. 停用排除：有停用元素时占用约一半配额（无停用元素的项目全部做类型过滤）
    disabled_count = min(len(disabled), max(1, count // 2)) if disabled else 0
    type_filter_count = max(1, count - disabled_count)
    #   2. 类型过滤：用 rule 名称做 query，但过滤只允许 action/function
    for rule in sample_elements(enabled_by_type["rule"], type_filter_count, rng):
        records.append(
            make_record(
                "", project_id, "constraint", rule["name"], [],
                element_types=["action", "function"],
                forbidden=[rule["ref_code"]],
                notes="元素类型过滤：被过滤掉的 rule 不得出现在结果中",
            )
        )
    #   3. 停用排除：用停用元素名称做 query，但 include_disabled=false
    for element in sample_elements(disabled, disabled_count, rng):
        records.append(
            make_record(
                "", project_id, "constraint", element["name"], [],
                include_disabled=False,
                forbidden=[element["ref_code"]],
                notes="停用排除：include_disabled=false 时停用元素不得出现",
            )
        )
    return records


def build_multi_groups(
    project: dict, count: int, rng: random.Random
) -> list[dict]:
    """按主题关键词聚类构造多期望分组（组内 2~4 个相关启用元素）。"""
    enabled = [element for element in project["elements"] if element["enabled"]]
    candidates = []
    for keyword in MULTI_KEYWORDS:
        members = [
            element for element in enabled
            if keyword in element["name"] or keyword in (element.get("description") or "")
        ]
        if len(members) >= 2:
            candidates.append((keyword, members))
    rng.shuffle(candidates)
    groups = []
    used_signatures = set()
    for keyword, members in candidates:
        if len(groups) >= count:
            break
        chosen = sample_elements(members, min(4, len(members)), rng)
        signature = tuple(sorted(element["ref_code"] for element in chosen))
        if signature in used_signatures:
            continue
        used_signatures.add(signature)
        groups.append({
            "group_id": f"G{len(groups) + 1}",
            "topic": keyword,
            "ref_codes": [element["ref_code"] for element in chosen],
            "elements": [compact_element(element) for element in chosen],
        })
    return groups


def build_multi_records(
    client: LLMClient, project_id: str, project: dict, groups: list[dict]
) -> list[dict]:
    """调用 LLM 为多期望分组生成主题业务查询。"""
    if not groups:
        return []
    group_map = {group["group_id"]: group for group in groups}

    def validate_group(group_id: str, query: str) -> None:
        """多期望 query 不得泄露 refCode，也不得罗列两个及以上完整元素名称。"""
        for element in project["by_ref"].values():
            if element["ref_code"] in query:
                raise ValueError("query 泄露 refCode")
        named = [
            project["by_ref"][ref_code]["name"]
            for ref_code in group_map[group_id]["ref_codes"]
            if len(project["by_ref"][ref_code]["name"]) >= 6
            and project["by_ref"][ref_code]["name"] in query
        ]
        if len(named) >= 2:
            raise ValueError(f"{group_id} 的 multi 查询罗列了多个完整元素名称：{named}")

    answers = call_batch(
        client,
        "multi",
        [
            {"group_id": group["group_id"], "topic": group["topic"],
             "elements": group["elements"]}
            for group in groups
        ],
        "group_id",
        set(group_map),
        validate_group,
    )
    records = []
    for group in groups:
        ref_codes = group["ref_codes"]
        others = [
            element["ref_code"] for element in project["elements"]
            if element["enabled"] and element["ref_code"] not in ref_codes
            and any(keyword in element["name"] for keyword in [group["topic"]])
        ]
        records.append(
            make_record(
                "", project_id, "multi", answers[group["group_id"]],
                expected=ref_codes, acceptable=others[:4],
                notes=f"topic={group['topic']}",
            )
        )
    return records


# ===========七、主流程==========
def resolve_project_ids(
    corpus: dict, project_ids: list[str] | None = None
) -> list[str]:
    """规整并校验待生成项目列表（缺省为语料快照全部项目，去重保序）。

    Args:
        corpus: ``load_corpus`` 返回的语料索引（含 ``projects`` 映射）。
        project_ids: 显式指定的项目 ID 列表；None 表示语料快照全部项目。
    Returns:
        按传入顺序去重保序的项目 ID 列表；None 时按语料快照项目键顺序。
    Raises:
        ValueError: 列表为空、含空字符串、或包含语料快照中不存在的项目 ID。
    """
    available = list(corpus["projects"].keys())
    if project_ids is None:
        return available
    if not project_ids:
        raise ValueError("project_ids 不能为空列表")
    selected: list[str] = []
    for raw_project_id in project_ids:
        project_id = raw_project_id.strip()
        if not project_id:
            raise ValueError("项目 ID 不能为空字符串")
        if project_id not in available:
            raise ValueError(f"未知项目：{project_id}；可选项目：{available}")
        if project_id not in selected:
            selected.append(project_id)
    return selected


def build_dataset(
    corpus: dict,
    client: LLMClient,
    seed: int,
    project_ids: list[str] | None = None,
) -> list[dict]:
    """按项目规模配额构造评估集记录（自然语言类调 LLM，确定性类规则生成）。

    Args:
        corpus: ``load_corpus`` 返回的语料索引。
        client: LLM 对话客户端。
        seed: 抽样随机种子。
        project_ids: 目标项目 ID 列表；None 表示语料快照全部项目。指定时按传入
            顺序去重保序生成，缺省时按语料快照项目键顺序。
    Returns:
        已编号、校验并按 ``CATEGORY_ORDER`` 排序的评估集记录列表。
    Raises:
        ValueError: 项目列表非法、单条记录校验失败或同类 query 重复。
    """
    rng = random.Random(seed)
    selected_projects = resolve_project_ids(corpus, project_ids)
    all_project_ids = list(corpus["projects"].keys())
    all_records: list[dict] = []
    for project_id in selected_projects:
        project = corpus["projects"][project_id]
        target_quotas, type_quotas = select_profile(project)
        #   1. 各类别随机抽样目标（固定种子，可复现；按项目规模选配额档）
        for category in ("name", "semantic", "detail"):
            quota = target_quotas[category]
            targets = sample_by_type(project, type_quotas[category], rng)[:quota]
            all_records.extend(
                generate_natural_language(client, corpus, project_id, category, targets)
            )
        #   2. 多期望查询（关键词聚类 + LLM 写 query）
        groups = build_multi_groups(project, target_quotas["multi"], rng)
        all_records.extend(build_multi_records(client, project_id, project, groups))
        #   3. 完整 refCode 与编码类查询（确定性）
        refcode_targets = sample_by_type(
            project, type_quotas["refcode"], rng
        )[: target_quotas["refcode"]]
        all_records.extend(build_refcode_records(project_id, project, refcode_targets))
        code_targets = sample_by_type(
            project, type_quotas["code"], rng
        )[: target_quotas["code"]]
        all_records.extend(build_code_records(project_id, project, code_targets))
        #   4. 过滤条件与停用元素查询（LLM 写 query；无样本时不调用 LLM）
        filtered_targets = sample_by_type(
            project, type_quotas["filtered"], rng
        )[: target_quotas["filtered"]]
        if filtered_targets:
            all_records.extend(
                generate_natural_language(
                    client, corpus, project_id, "filtered", filtered_targets
                )
            )
        disabled_quota = target_quotas["disabled"]
        if disabled_quota:
            disabled_pool = [
                element for element in project["elements"] if not element["enabled"]
            ]
            disabled_targets = sample_elements(disabled_pool, disabled_quota, rng)
            if disabled_targets:
                all_records.extend(
                    generate_natural_language(
                        client, corpus, project_id, "disabled", disabled_targets
                    )
                )
        #   5. 跨项目隔离（另一项目为 forbidden 来源；语料只有当前项目时跳过）与边界约束
        other_project_ids = [
            other_id for other_id in all_project_ids if other_id != project_id
        ]
        if other_project_ids:
            all_records.extend(
                build_isolation_records(
                    corpus, project_id, other_project_ids[0],
                    target_quotas["isolation"], rng,
                )
            )
        all_records.extend(
            build_constraint_records(
                project_id, project, target_quotas["constraint"], rng
            )
        )
    #   6. 编号、校验、按类别稳定排序
    category_rank = {category: index for index, category in enumerate(CATEGORY_ORDER)}
    all_records.sort(
        key=lambda record: (
            category_rank[record["category"]],
            record["project_id"],
            record["query"],
        )
    )
    seen_queries: set[tuple[str, str]] = set()
    for index, record in enumerate(all_records, 1):
        record["id"] = f"q{index:03d}"
        validate_record(record, corpus)
        dedupe_key = (
            record["project_id"],
            record["category"],
            record["query"].strip().lower(),
        )
        if dedupe_key in seen_queries:
            raise ValueError(f"{record['id']}: 同类 query 重复：{record['query']}")
        seen_queries.add(dedupe_key)
    return all_records


def build_meta(
    records: list[dict],
    corpus: dict,
    client: LLMClient,
    seed: int,
    dataset_version: str,
    corpus_file: str,
    target_projects: list[str] | None = None,
) -> dict:
    """组装评估集生成元信息（模型、用量、语料来源、计数、schema 与目标项目）。

    Args:
        records: 生成的评估集记录列表。
        corpus: ``load_corpus`` 返回的语料索引。
        client: LLM 客户端（读取 ``model`` / ``temperature`` / ``calls`` / ``usage``）。
        seed: 抽样随机种子。
        dataset_version: 评估集版本号（如 ``v3``）。
        corpus_file: 语料快照文件名（写入 ``meta.corpus.file``）。
        target_projects: 本次评估集覆盖的项目 ID 列表；None 时取语料全部项目。
    Returns:
        可直接写入 meta JSON 的字典。
    """
    counts_by_category = Counter(record["category"] for record in records)
    counts_by_project = Counter(record["project_id"] for record in records)
    if target_projects is None:
        target_projects = list(corpus["projects"].keys())
    return {
        "dataset_version": dataset_version,
        "target_projects": list(target_projects),
        "generated_at": datetime.now(UTC).isoformat(),
        "generator": {
            "model": client.model,
            "temperature": client.temperature,
            "seed": seed,
            "prompt_version": PROMPT_VERSION,
            "llm_calls": client.calls,
            "llm_usage": dict(client.usage),
        },
        "corpus": {
            "file": corpus_file,
            "exported_at": corpus["raw"].get("meta", {}).get("exported_at"),
            "element_count": corpus["raw"].get("meta", {}).get("element_count"),
            "projects": list(corpus["projects"].keys()),
        },
        "counts": {
            "total": len(records),
            "by_category": dict(counts_by_category),
            "by_project": dict(counts_by_project),
        },
        "schema": {
            "fields": [
                "id", "project_id", "category", "query", "expected_ref_codes",
                "acceptable_ref_codes", "filters", "forbidden_ref_codes", "notes",
            ],
            "categories": {
                "name": "业务名称直问",
                "semantic": "自然语言业务语义问法",
                "detail": "定义细节问法",
                "multi": "一个查询多个相关元素（Recall/NDCG）",
                "refcode": "完整 refCode 查询",
                "code": "编码/入口函数/引用码子串查询（为 BM25 预留）",
                "filtered": "带元素类型过滤条件的查询",
                "disabled": "include_disabled=true 的停用元素查询",
                "isolation": "跨项目隔离（forbidden_ref_codes 不得召回）",
                "constraint": "过滤类型/停用排除边界（禁止项不得出现）",
            },
        },
    }


def write_outputs(records: list[dict], meta: dict, output: Path, meta_out: Path) -> None:
    """写出 JSONL 评估集与 meta JSON。

    Args:
        records: 评估集记录列表。
        meta: ``build_meta`` 返回的元信息字典。
        output: 评估集 JSONL 输出路径。
        meta_out: meta JSON 输出路径。
    Returns:
        None。
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    meta_out.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    """解析参数、加载语料与 LLM 配置、生成并校验评估集。"""
    parser = argparse.ArgumentParser(description="LLM 生成本体检索评估集 v2")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument(
        "--version", default="v2",
        help="评估集版本号（决定默认输出文件名与 meta.dataset_version）",
    )
    parser.add_argument("--out", default=None, help="评估集 JSONL 输出路径（缺省按版本号命名）")
    parser.add_argument("--meta-out", default=None, help="meta JSON 输出路径（缺省按版本号命名）")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--project-id", action="append", default=None,
        help="目标项目 ID（可重复）；缺省为语料快照全部项目",
    )
    parser.add_argument(
        "--validate-only", action="store_true",
        help="不调用 LLM，仅校验已有评估集文件",
    )
    args = parser.parse_args()
    config_path = Path(args.config)
    load_dotenv(DEFAULT_ENV)
    corpus = load_corpus(Path(args.corpus))
    out_path = (
        Path(args.out)
        if args.out
        else DEFAULT_DATASETS_DIR / f"ontology_queries.{args.version}.jsonl"
    )
    meta_out_path = (
        Path(args.meta_out)
        if args.meta_out
        else DEFAULT_DATASETS_DIR / f"ontology_queries.{args.version}.meta.json"
    )
    if args.validate_only:
        records = [
            json.loads(line)
            for line in out_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for record in records:
            validate_record(record, corpus)
        print(f"校验通过：{len(records)} 条记录")
        return
    try:
        selected_projects = resolve_project_ids(corpus, args.project_id)
    except ValueError as exc:
        raise SystemExit(f"生成评估集失败：{exc}") from None
    config = configparser.ConfigParser()
    config.read(config_path, encoding="utf-8")
    client = LLMClient(config, os.environ.get("EVAL_LLM_API_KEY", ""))
    print(f"开始生成评估集（LLM 模型：{client.model}）...")
    try:
        records = build_dataset(corpus, client, args.seed, project_ids=selected_projects)
    except ValueError as exc:
        raise SystemExit(f"生成评估集失败：{exc}") from None
    meta = build_meta(
        records, corpus, client, args.seed, args.version,
        Path(args.corpus).name, selected_projects,
    )
    write_outputs(records, meta, out_path, meta_out_path)
    counts_by_category = meta["counts"]["by_category"]
    counts_by_project = meta["counts"]["by_project"]
    print(
        f"生成完成：{len(records)} 条，类别分布 {counts_by_category}，"
        f"项目分布 {counts_by_project}，LLM 调用 {client.calls} 次"
    )


if __name__ == "__main__":
    main()