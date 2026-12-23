"""验证配置热加载并发安全：原子提交/回滚、不回滚无关 live 状态与提交钩子。

主要 Input：临时完整配置文件、隔离的共享配置与回调/提交钩子/读线程。
主要 Output：并发读取无属性缺失、回滚不恢复无关模块状态、提交钩子语义断言。
"""

import logging
import sys
import threading
import time
import types

from base import config as base_config
from base.config import register_reload_callback
from test_config_reload_atomic import _full_config_content, _prime_shared


def test_concurrent_readers_never_see_missing_attributes_during_reload_and_rollback(
    tmp_path, monkeypatch
) -> None:
    """reload 成功/失败回滚期间并发读取 Config/OntologyConfig 不出现 AttributeError。"""
    path, shared, ont = _prime_shared(tmp_path, monkeypatch)
    attrs = ("MAX_TOP_K", "EMBEDDING_MODEL", "LOG_DIR", "API_KEYS", "CONFIG_FILE")
    errors: list[str] = []
    stop = threading.Event()

    def reader() -> None:
        while not stop.is_set():
            try:
                for name in attrs:
                    getattr(shared, name)
                getattr(ont, "PROJECT_IDS")
            except AttributeError as exc:
                errors.append(repr(exc))
                return
            time.sleep(0)

    def fail_on_new(conf) -> None:
        if conf.MAX_TOP_K == 7:
            raise RuntimeError("触发失败回滚")

    register_reload_callback(fail_on_new)
    old_dict = shared.__dict__
    threads = [threading.Thread(target=reader) for _ in range(4)]
    for thread in threads:
        thread.start()
    try:
        for index in range(20):
            value = 7 if index % 2 == 0 else 9
            path.write_text(
                _full_config_content({("retrieval", "max_top_k"): str(value)}),
                encoding="utf-8",
            )
            base_config.reload_shared_config_if_changed()
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    assert errors == []
    assert shared.MAX_TOP_K in (20, 7, 9)
    assert shared.__dict__ is not old_dict


def test_rollback_does_not_restore_unrelated_live_callback_module_state(
    tmp_path, monkeypatch
) -> None:
    """回调失败回滚不恢复无关 live 模块对象，只恢复共享配置并重调回调。"""
    path, shared, _ = _prime_shared(tmp_path, monkeypatch)
    fake = types.ModuleType("test_reload_live_state")
    fake.state = types.SimpleNamespace(value="old")
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    entered = threading.Event()
    mutated = threading.Event()

    def live_mutation() -> None:
        assert entered.wait(timeout=2)
        fake.state.value = "live"
        mutated.set()

    def boom(conf) -> None:
        if conf.MAX_TOP_K == 7:
            entered.set()
            assert mutated.wait(timeout=2)
            raise RuntimeError("callback boom")

    boom.__module__ = fake.__name__
    register_reload_callback(boom)
    live_thread = threading.Thread(target=live_mutation)
    live_thread.start()
    path.write_text(
        _full_config_content({("retrieval", "max_top_k"): "7"}), encoding="utf-8"
    )
    assert base_config.reload_shared_config_if_changed() is False
    live_thread.join()
    assert shared.MAX_TOP_K == 20
    assert fake.state.value == "live"


def test_commit_hook_runs_after_callbacks_and_failure_keeps_new_config(
    tmp_path, monkeypatch, caplog
) -> None:
    """成功提交后按序执行 commit hook；钩子失败只记日志且不回滚已提交配置。"""
    path, shared, _ = _prime_shared(tmp_path, monkeypatch)
    events: list[str] = []

    def apply_ok(conf) -> None:
        events.append(f"apply-ok:{conf.MAX_TOP_K}")

    def apply_bad(conf) -> None:
        events.append(f"apply-bad:{conf.MAX_TOP_K}")

    def commit_ok() -> None:
        events.append("commit-ok")

    def commit_bad() -> None:
        events.append("commit-bad")
        raise RuntimeError("释放旧资源失败")

    register_reload_callback(apply_ok, commit=commit_ok)
    register_reload_callback(apply_bad, commit=commit_bad)
    path.write_text(
        _full_config_content({("retrieval", "max_top_k"): "7"}), encoding="utf-8"
    )
    caplog.set_level(logging.ERROR, logger="rag-servers")
    assert base_config.reload_shared_config_if_changed() is True
    assert shared.MAX_TOP_K == 7
    assert events == ["apply-ok:7", "apply-bad:7", "commit-ok", "commit-bad"]
    assert "配置热加载提交钩子失败" in caplog.text
