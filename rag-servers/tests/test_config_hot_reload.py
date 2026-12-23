"""验证配置热加载：文件变化检测、共享配置原地刷新、非法配置回滚与日志轮转。

主要 Input：临时配置文件、monkeypatch 隔离的共享配置状态与日志处理器。
主要 Output：Config.reload / reload_shared_config_if_changed 行为、回调触发、
非法配置保留旧值且只告警一次、日志按大小轮转的断言结果。
"""

import logging

import pytest

from base import config as base_config
from base.config import Config, register_reload_callback
from base.create_logger import _DailyDirectoryFileHandler


# ===========一、Config 实例热加载==========
def test_config_reload_refreshes_values_and_preserves_old_on_error(tmp_path) -> None:
    """文件变化可检测并原地刷新；新配置非法时保留旧值。"""
    path = tmp_path / "config.ini"
    path.write_text("[retrieval]\nmax_top_k = 20\n", encoding="utf-8")
    config = Config(str(path))
    assert config.has_changed() is False
    path.write_text("[retrieval]\nmax_top_k = 5\n", encoding="utf-8")
    assert config.has_changed() is True
    config.reload()
    assert config.MAX_TOP_K == 5
    assert config.has_changed() is False

    path.write_text("[logger]\nconsole_level = NOPE\n", encoding="utf-8")
    with pytest.raises(ValueError, match="console_level"):
        config.reload()
    assert config.MAX_TOP_K == 5
    assert config.CONSOLE_LEVEL == "INFO"


# ===========二、共享配置热加载与回调==========
def test_reload_shared_config_if_changed_runs_callbacks_and_isolates_bad_file(
    tmp_path, monkeypatch, caplog
) -> None:
    """共享配置检测到变化时刷新并触发回调；非法内容保留旧值且仅告警一次。"""
    path = tmp_path / "config.ini"
    path.write_text("[retrieval]\nmax_top_k = 20\n", encoding="utf-8")
    shared = Config(str(path))
    monkeypatch.setattr(base_config, "_SHARED_CONFIG", shared)
    monkeypatch.setattr(base_config, "_RELOAD_CALLBACKS", [])
    monkeypatch.setattr(base_config, "_FAILED_RELOAD_SIGNATURE", None)
    seen: list[int] = []
    register_reload_callback(lambda conf: seen.append(conf.MAX_TOP_K))

    assert base_config.reload_shared_config_if_changed() is False
    path.write_text("[retrieval]\nmax_top_k = 5\n", encoding="utf-8")
    assert base_config.reload_shared_config_if_changed() is True
    assert seen == [5]
    assert base_config.shared_config().MAX_TOP_K == 5

    # 非法配置：保留旧值且首次失败记日志；同一无效文件再次请求不重复刷日志。
    path.write_text("[retrieval]\nmax_top_k = -1\n", encoding="utf-8")
    caplog.set_level(logging.ERROR, logger="rag-servers")
    assert base_config.reload_shared_config_if_changed() is False
    assert base_config.reload_shared_config_if_changed() is False
    assert base_config.shared_config().MAX_TOP_K == 5
    failed_messages = [
        record.getMessage()
        for record in caplog.records
        if "配置热加载失败，保留旧配置" in record.getMessage()
    ]
    assert len(failed_messages) == 1

    # 修正配置后重新成功热加载并清空失败标记。
    path.write_text("[retrieval]\nmax_top_k = 7\n", encoding="utf-8")
    assert base_config.reload_shared_config_if_changed() is True
    assert seen == [5, 7]


# ===========三、日志大小轮转==========
def test_daily_handler_rotates_by_size_and_keeps_backup_count(tmp_path) -> None:
    """单个日志文件超过大小上限时轮转为 .1/.2 备份并限制备份数量。"""
    handler = _DailyDirectoryFileHandler(
        str(tmp_path / "logs"),
        "app.log",
        level=logging.DEBUG,
        retention_days=0,
        max_file_bytes=30,
        backup_count=2,
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    test_logger = logging.getLogger("test-rotation-handler")
    test_logger.setLevel(logging.DEBUG)
    test_logger.addHandler(handler)
    try:
        for index in range(5):
            test_logger.info("日志第 %s 条内容填充", index)
    finally:
        test_logger.removeHandler(handler)
        handler.close()
    date_dir = tmp_path / "logs" / handler._today()
    assert (date_dir / "app.log").exists()
    assert (date_dir / "app.log.1").exists()
    assert not (date_dir / "app.log.3").exists()


# ===========四、模块回调刷新运行期快照==========
def test_v1_auth_reload_callback_refreshes_keys_and_limiter(monkeypatch) -> None:
    """v1 鉴权回调刷新 API Key/管理密钥与限流窗口配置。"""
    from types import SimpleNamespace

    import api.v1_auth as v1_auth

    monkeypatch.setattr(v1_auth, "API_KEYS", ())
    monkeypatch.setattr(v1_auth, "ADMIN_API_KEY", "")
    monkeypatch.setattr(v1_auth, "_limiter", v1_auth._limiter)
    conf = SimpleNamespace(
        API_KEYS=(),
        ADMIN_API_KEY="new-admin-key",
        RATE_LIMIT_WINDOW_SECONDS=30.0,
        RATE_LIMIT_MAX_KEYS=128,
    )
    v1_auth._apply_v1_auth_config(conf)
    assert v1_auth.ADMIN_API_KEY == "new-admin-key"
    assert v1_auth._limiter.window == 30.0
    assert v1_auth._limiter._max_keys == 128


def test_retrieval_service_apply_config_refreshes_only_config_driven_fields() -> None:
    """共享检索服务热加载配置驱动参数；显式构造参数保持不变。"""
    from types import SimpleNamespace

    from retrieval.service import RetrievalService

    conf = SimpleNamespace(
        FUSION_STRATEGY="weighted",
        DENSE_WEIGHT=2.0,
        SPARSE_WEIGHT=0.5,
        RRF_K=30,
        TRACE_PATH_DETAILS=False,
        BM25_ENABLED=False,
        BM25_WEIGHT=0.3,
    )
    driven = RetrievalService(embedder=object())
    driven.apply_config(conf)
    assert driven.fusion_strategy == "weighted"
    assert driven.dense_weight == 2.0
    assert driven.sparse_weight == 0.5
    assert driven.rrf_k == 30
    assert driven.trace_path_details is False
    assert driven.bm25_enabled is False
    assert driven.bm25_weight == 0.3

    explicit = RetrievalService(
        embedder=object(),
        fusion_strategy="rrf",
        dense_weight=1.0,
        sparse_weight=0.7,
        rrf_k=60,
        trace_path_details=True,
        bm25_enabled=True,
        bm25_weight=1.0,
    )
    explicit.apply_config(conf)
    assert explicit.fusion_strategy == "rrf"
    assert explicit.rrf_k == 60 and explicit.bm25_enabled is True

