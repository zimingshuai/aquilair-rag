"""解析本体平台 JWT 令牌有效期并输出状态、告警日志与指标。

主要 Input：平台接口令牌字符串、即将过期告警阈值秒数、可注入的日志器与
当前时间（测试注入）。
主要 Output：``token_expiry_status`` 返回的令牌有效期状态字典；
``check_token_expiry`` 在即将过期或已过期时记录中文定界告警日志，并更新
Prometheus 令牌有效期指标。

令牌只解析 JWT payload 的 ``exp`` 声明用于提醒，不做签名校验、不记录令牌原文；
非 JWT 或缺少 ``exp`` 时视为无法判断（configured=True、expires_at=None），
不影响既有鉴权流程。
"""

import base64
import binascii
import json
import time
from datetime import datetime, timezone

from base.create_logger import logger as default_logger
from base.metrics import observe_token_expiry


# ===========一、JWT 有效期解析==========
def decode_jwt_expiry(token: str) -> float | None:
    """从 JWT 令牌中解析 ``exp`` 过期时间戳（Unix 秒）。

    Args:
        token: 平台接口令牌（JWT 字符串，不含 Bearer 前缀）。
    Returns:
        ``exp`` 的 Unix 秒数；非 JWT、解码失败或缺少数值型 exp 时返回 None。
    """
    token_text = (token or "").strip()
    parts = token_text.split(".")
    if len(parts) < 2 or not parts[1]:
        return None
    # padded：补齐 base64url 填充后再解码 payload 片段。
    padded = parts[1] + "=" * (-len(parts[1]) % 4)
    try:
        raw_payload = base64.urlsafe_b64decode(padded.encode("ascii"))
        payload = json.loads(raw_payload.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, binascii.Error, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    exp = payload.get("exp")
    if isinstance(exp, bool) or not isinstance(exp, (int, float)):
        return None
    return float(exp)


def token_expiry_status(
    token: str, warn_seconds: int, now: float | None = None
) -> dict:
    """计算令牌配置状态与剩余有效期（不记日志、不发网络请求）。

    Args:
        token: 平台接口令牌字符串（可为空）。
        warn_seconds: 即将过期告警阈值秒数（0 表示关闭即将过期标记）。
        now: 可选当前 Unix 时间戳（测试注入）；None 时取系统时间。
    Returns:
        状态字典：``configured``（是否已配置令牌）、``expires_at``（ISO 8601
        UTC 字符串或 None）、``seconds_remaining``（整数秒或 None）、
        ``expiring_soon``（是否临近过期）、``expired``（是否已过期）。
    """
    now_value = time.time() if now is None else now
    token_text = (token or "").strip()
    status = {
        "configured": bool(token_text),
        "expires_at": None,
        "seconds_remaining": None,
        "expiring_soon": False,
        "expired": False,
    }
    if not token_text:
        return status
    exp = decode_jwt_expiry(token_text)
    if exp is None:
        return status
    remaining = exp - now_value
    status["expires_at"] = datetime.fromtimestamp(exp, tz=timezone.utc).isoformat()
    status["seconds_remaining"] = int(remaining)
    if remaining <= 0:
        status["expired"] = True
    elif warn_seconds > 0 and remaining <= warn_seconds:
        status["expiring_soon"] = True
    return status


# ===========二、告警日志与指标==========
def check_token_expiry(
    token: str,
    warn_seconds: int,
    logger=None,
    now: float | None = None,
) -> dict:
    """检查平台令牌有效期：更新指标并在即将过期/已过期时记录告警日志。

    Args:
        token: 平台接口令牌字符串（可为空）。
        warn_seconds: 即将过期告警阈值秒数（0 表示不提示即将过期）。
        logger: 日志记录器；None 时使用项目统一日志器。
        now: 可选当前 Unix 时间戳（测试注入）；None 时取系统时间。
    Returns:
        同 ``token_expiry_status`` 的状态字典。
    """
    active_logger = logger if logger is not None else default_logger
    status = token_expiry_status(token, warn_seconds, now=now)
    expires_epoch = None
    if status["expires_at"]:
        expires_epoch = datetime.fromisoformat(status["expires_at"]).timestamp()
    observe_token_expiry(expires_epoch, status["seconds_remaining"])
    if status["expired"]:
        active_logger.error(
            "====本体平台令牌已过期==: 到期时间 %s；请更新 config.ini "
            "[ontology] api_token（或环境变量 RAG_METADATA_API_TOKEN）",
            status["expires_at"],
        )
    elif status["expiring_soon"]:
        remaining_seconds = status["seconds_remaining"] or 0
        active_logger.warning(
            "====本体平台令牌即将过期==: 剩余 %s 秒（约 %.1f 小时），"
            "到期时间 %s；请提前更新 config.ini [ontology] api_token"
            "（或环境变量 RAG_METADATA_API_TOKEN）",
            remaining_seconds,
            remaining_seconds / 3600,
            status["expires_at"],
        )
    return status
