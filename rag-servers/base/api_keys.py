"""多 API Key 配置解析与租户上下文解析（供 /v1 知识库引擎使用）。

主要 Input：环境变量 ``RAG_API_KEYS`` 的 JSON 文本、调用方 Bearer token，
以及历史兼容的检索/管理静态密钥。
主要 Output：``ApiKeyRecord`` 列表与 ``ApiKeyContext``（名称、权限范围、
允许访问的知识库集合、每分钟限流值）。

配置中的 ``key_sha256`` 是原始 API Key 的 SHA-256 十六进制摘要，不保存
明文密钥；同一份配置中 name 与 key_sha256 必须唯一。解析失败即抛
``ValueError``（在 Config 初始化期 fail-fast）。
"""

import hashlib
import hmac
import json
import sys
from dataclasses import dataclass


# ALLOWED_SCOPES：API Key 可声明的权限范围全集。
ALLOWED_SCOPES = frozenset({"retrieval", "admin"})
# KEY_HASH_HEX_LENGTH：SHA-256 十六进制摘要长度。
KEY_HASH_HEX_LENGTH = 64


@dataclass(frozen=True)
class ApiKeyRecord:
    """一条经过校验的 API Key 配置记录。"""

    name: str
    key_sha256: str
    scopes: frozenset[str]
    knowledge_ids: frozenset[str] | None
    rate_limit_per_minute: int | None
    enabled: bool = True


@dataclass(frozen=True)
class ApiKeyContext:
    """一次请求鉴权成功后的调用方上下文。"""

    name: str
    scopes: frozenset[str]
    knowledge_ids: frozenset[str] | None
    rate_limit_per_minute: int | None = None

    @property
    def can_retrieve(self) -> bool:
        """是否具备检索读取权限（admin 隐含检索权限）。"""
        return "retrieval" in self.scopes or "admin" in self.scopes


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
    """校验每 Key 限流值（None 表示回退全局配置）。"""
    if raw_value is None:
        return None
    if isinstance(raw_value, bool) or not isinstance(raw_value, int) or raw_value < 0:
        raise ValueError("rate_limit_per_minute 必须为非负整数或 null")
    return raw_value


def _parse_record(item, index: int) -> ApiKeyRecord:
    """解析并校验单条 API Key 配置。"""
    if not isinstance(item, dict):
        raise ValueError(f"第 {index} 条 API Key 配置必须是对象")
    name = item.get("name")
    key_hash = item.get("key_sha256")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"第 {index} 条 API Key 缺少有效 name")
    if (
        not isinstance(key_hash, str)
        or len(key_hash) != KEY_HASH_HEX_LENGTH
        or any(char not in "0123456789abcdef" for char in key_hash.lower())
    ):
        raise ValueError(f"API Key {name!r} 的 key_sha256 必须是 64 位十六进制")
    raw_scopes = item.get("scopes")
    if (
        not isinstance(raw_scopes, list)
        or not raw_scopes
        or any(scope not in ALLOWED_SCOPES for scope in raw_scopes)
    ):
        raise ValueError(
            f"API Key {name!r} 的 scopes 必须非空且只含 {sorted(ALLOWED_SCOPES)}"
        )
    enabled = item.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"API Key {name!r} 的 enabled 必须为布尔值")
    return ApiKeyRecord(
        name=name.strip(),
        key_sha256=key_hash.lower(),
        scopes=frozenset(raw_scopes),
        knowledge_ids=_validate_knowledge_ids(item.get("knowledge_ids")),
        rate_limit_per_minute=_validate_rate_limit(
            item.get("rate_limit_per_minute")
        ),
        enabled=enabled,
    )


def parse_api_keys(raw: str) -> tuple[ApiKeyRecord, ...]:
    """从 ``RAG_API_KEYS`` 的 JSON 文本解析 API Key 配置。

    Args:
        raw: JSON 数组文本；空串表示未配置任何多 Key。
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
    legacy_search_key: str = "",
    legacy_admin_key: str = "",
) -> ApiKeyContext | None:
    """解析 Bearer token 对应的调用方上下文。

    Args:
        token: 请求携带的原始 token。
        records: 解析后的多 Key 记录。
        legacy_search_key: 历史检索只读密钥（全知识库检索范围）。
        legacy_admin_key: 历史管理密钥（检索 + 管理范围）。
    Returns:
        匹配成功返回上下文，否则返回 None（调用方统一按 401 处理）。
    """
    token_hash = hash_api_key(token)
    matched: ApiKeyRecord | None = None
    for record in records:
        if record.enabled and hmac.compare_digest(record.key_sha256, token_hash):
            matched = record
    if matched is not None:
        return ApiKeyContext(
            name=matched.name,
            scopes=matched.scopes,
            knowledge_ids=matched.knowledge_ids,
            rate_limit_per_minute=matched.rate_limit_per_minute,
        )
    if legacy_search_key and hmac.compare_digest(token, legacy_search_key):
        return ApiKeyContext(
            name="legacy-search",
            scopes=frozenset({"retrieval"}),
            knowledge_ids=None,
        )
    if legacy_admin_key and hmac.compare_digest(token, legacy_admin_key):
        return ApiKeyContext(
            name="legacy-admin",
            scopes=frozenset({"retrieval", "admin"}),
            knowledge_ids=None,
        )
    return None


if __name__ == "__main__":
    # 调试入口：python -m base.api_keys <原始Key> → 打印 key_sha256
    if len(sys.argv) != 2:
        print("用法: python -m base.api_keys <API_KEY>")
        raise SystemExit(2)
    print(hash_api_key(sys.argv[1]))
