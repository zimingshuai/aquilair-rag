"""按调用方 API Key 配置解析与请求鉴权上下文（供 /v1 查询接口使用）。

主要 Input：环境变量 ``RAG_API_KEYS`` 的 JSON 文本、请求携带的 Bearer Key
以及管理密钥（未配置 API Key 时兼容放行）。
主要 Output：``ApiKeyRecord`` 记录元组与鉴权通过后的 ``ApiKeyContext``
（调用方名称、允许访问的知识库集合、每分钟限流值）。

配置中的 ``key_sha256`` 是原始 API Key 的 SHA-256 十六进制摘要，不保存明文
Key；同一份配置中 name 与 key_sha256 必须唯一。出现未知字段即报错，防止
配置项拼错后被静默忽略。解析失败抛 ``ValueError``（在 Config 初始化期
fail-fast）。
"""

import hashlib
import hmac
import json
import sys
from dataclasses import dataclass


# KEY_HASH_HEX_LENGTH：SHA-256 十六进制摘要的字符数。
KEY_HASH_HEX_LENGTH = 64
# KEY_HASH_ALPHABET：十六进制摘要允许出现的字符。
KEY_HASH_ALPHABET = frozenset("0123456789abcdef")
# RECORD_FIELDS：一条 API Key 配置记录允许出现的字段（其余字段一律拒绝）。
RECORD_FIELDS = frozenset(
    {"name", "key_sha256", "knowledge_ids", "rate_limit_per_minute", "enabled"}
)


@dataclass(frozen=True)
class ApiKeyRecord:
    """一条经过校验的 API Key 配置记录。

    Input:
        name: 调用方唯一名称（日志归因与限流分桶）。
        key_sha256: 原始 Key 的 SHA-256 十六进制摘要。
        knowledge_ids: 允许访问的知识库规范 ID 集合；None 表示全部知识库。
        rate_limit_per_minute: 该 Key 每分钟请求上限；None 表示取全局缺省值。
        enabled: 是否启用。
    Return:
        供 ``resolve_api_key`` 匹配请求 Key 的只读记录。
    """

    name: str
    key_sha256: str
    knowledge_ids: frozenset[str] | None
    rate_limit_per_minute: int | None
    enabled: bool = True


@dataclass(frozen=True)
class ApiKeyContext:
    """一次请求鉴权成功后的调用方上下文。"""

    # name：调用方名称（限流分桶与日志归因）。
    name: str
    # knowledge_ids：允许访问的知识库规范 ID 集合；None 表示不受限。
    knowledge_ids: frozenset[str] | None
    # rate_limit_per_minute：该调用方每分钟请求上限；None 表示取全局缺省值。
    rate_limit_per_minute: int | None = None


def hash_api_key(token: str) -> str:
    """计算 API Key 的 SHA-256 十六进制摘要。

    Args:
        token: 原始 API Key 字符串。
    Returns:
        64 位小写十六进制摘要。
    """
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _validate_knowledge_ids(raw_value) -> frozenset[str] | None:
    """校验 knowledge_ids 配置字段（None 表示全部知识库）。"""
    if raw_value is None:
        return None
    if not isinstance(raw_value, list) or not all(
        isinstance(item, str) and item.strip() for item in raw_value
    ):
        raise ValueError("knowledge_ids 必须是非空字符串列表或 null")
    return frozenset(item.strip() for item in raw_value)


def _validate_rate_limit(raw_value) -> int | None:
    """校验每 Key 限流值（None 表示取全局缺省值）。"""
    if raw_value is None:
        return None
    if isinstance(raw_value, bool) or not isinstance(raw_value, int) or raw_value < 0:
        raise ValueError("rate_limit_per_minute 必须为非负整数或 null")
    return raw_value


def _parse_record(item, index: int) -> ApiKeyRecord:
    """解析并校验单条 API Key 配置。"""
    if not isinstance(item, dict):
        raise ValueError(f"第 {index} 条 API Key 配置必须是对象")
    unknown = sorted(set(item) - RECORD_FIELDS)
    if unknown:
        raise ValueError(f"第 {index} 条 API Key 配置含未知字段 {unknown}")
    name = item.get("name")
    key_hash = item.get("key_sha256")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"第 {index} 条 API Key 缺少有效 name")
    if (
        not isinstance(key_hash, str)
        or len(key_hash) != KEY_HASH_HEX_LENGTH
        or any(char not in KEY_HASH_ALPHABET for char in key_hash.lower())
    ):
        raise ValueError(f"API Key {name!r} 的 key_sha256 必须是 64 位十六进制")
    enabled = item.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"API Key {name!r} 的 enabled 必须为布尔值")
    return ApiKeyRecord(
        name=name.strip(),
        key_sha256=key_hash.lower(),
        knowledge_ids=_validate_knowledge_ids(item.get("knowledge_ids")),
        rate_limit_per_minute=_validate_rate_limit(
            item.get("rate_limit_per_minute")
        ),
        enabled=enabled,
    )


def parse_api_keys(raw: str) -> tuple[ApiKeyRecord, ...]:
    """从 ``RAG_API_KEYS`` 的 JSON 文本解析 API Key 配置。

    Args:
        raw: JSON 数组文本；空串表示未配置任何 API Key。
    Returns:
        API Key 记录元组。
    Raises:
        ValueError: JSON 非法、字段缺失或 name/key_sha256 重复时抛出。
    """
    if not raw or not raw.strip():
        return ()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"RAG_API_KEYS 不是合法 JSON: {exc}") from exc
    if not isinstance(data, list):
        raise ValueError("RAG_API_KEYS 必须是 JSON 数组")
    records: list[ApiKeyRecord] = []
    names: set[str] = set()
    hashes: set[str] = set()
    for index, item in enumerate(data):
        record = _parse_record(item, index)
        if record.name in names:
            raise ValueError(f"RAG_API_KEYS 中 name 重复: {record.name!r}")
        if record.key_sha256 in hashes:
            raise ValueError(f"RAG_API_KEYS 中 key_sha256 重复: {record.name!r}")
        names.add(record.name)
        hashes.add(record.key_sha256)
        records.append(record)
    return tuple(records)


def resolve_api_key(
    token: str,
    records: tuple[ApiKeyRecord, ...],
    admin_api_key: str = "",
) -> ApiKeyContext | None:
    """解析 Bearer Key 对应的调用方上下文。

    Args:
        token: 请求携带的原始 Key。
        records: 解析后的 API Key 记录。
        admin_api_key: 管理密钥；请求 Key 与之相同时以运维身份放行（不受
            知识库范围限制）。
    Returns:
        匹配成功返回上下文，否则返回 None（调用方统一按 401 处理）。
    """
    token_hash = hash_api_key(token)
    for record in records:
        if record.enabled and hmac.compare_digest(record.key_sha256, token_hash):
            return ApiKeyContext(
                name=record.name,
                knowledge_ids=record.knowledge_ids,
                rate_limit_per_minute=record.rate_limit_per_minute,
            )
    if admin_api_key and hmac.compare_digest(token, admin_api_key):
        return ApiKeyContext(name="admin", knowledge_ids=None)
    return None


if __name__ == "__main__":
    # 调试入口：python -m base.api_keys <原始Key> → 打印该 Key 的 SHA-256 哈希
    if len(sys.argv) != 2:
        print("用法: python -m base.api_keys <API_KEY>")
        raise SystemExit(2)
    print(hash_api_key(sys.argv[1]))
