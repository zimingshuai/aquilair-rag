"""验证统一检索服务：检索目标、编码委托、参数透传与失败行为。

主要 Input：注入替身的 ``RetrievalService``、伪造的编码器与
``execute_hybrid_search`` 替身。
主要 Output：目标字段契约、编码输入与双向量透传、融合参数与分组字段
透传、编码失败记日志并抛出、模块单例存在的验证结果。

全部依赖为进程内替身：不连接真实 Milvus 与向量服务。
"""

import dataclasses

import pytest

from base.config import Config
from pipeline import retriever as retriever_module
from pipeline.retriever import (
    RetrievalService,
    RetrievalTarget,
    retrieval_service,
)


# ===========一、测试替身与辅助==========
class _FakeEmbedder:
    """编码器替身：记录送编码文本，返回固定双向量或抛出预设异常。"""

    def __init__(self, error=None) -> None:
        """初始化预设异常与编码轨迹。

        Args:
            error: 需要模拟的编码异常；None 表示正常返回向量。
        Returns:
            None。
        """
        self.error = error  # 编码失败时抛出的异常
        self.texts = None  # 最近一次 encode 的输入文本列表

    def encode(self, texts: list[str]):
        """记录输入并返回固定双向量。

        Args:
            texts: 待编码文本列表。
        Returns:
            稠密与稀疏向量各一条的二元组。
        Raises:
            Exception: 初始化时注入的预设异常。
        """
        self.texts = list(texts)
        if self.error is not None:
            raise self.error
        return [[0.1, 0.2]], [{1: 0.5}]


def _target(client, group_by_field: str | None = "parent_id") -> RetrievalTarget:
    """构造一个检索目标替身。

    Args:
        client: 目标集合使用的客户端替身。
        group_by_field: 可选服务端分组字段。
    Returns:
        检索目标实例。
    """
    return RetrievalTarget(
        client=client,
        collection_name="chunks",
        output_fields=("text", "parent_id"),
        metric_type="IP",
        group_by_field=group_by_field,
    )


# ===========二、检索目标契约==========
def test_retrieval_target_fields_and_immutability() -> None:
    """验证检索目标字段齐全、分组字段默认 None 且对象不可变。

    Returns:
        None；字段缺失、默认可改或可变即失败。
    """
    client = object()
    target = RetrievalTarget(
        client=client,
        collection_name="chunks",
        output_fields=("text",),
        metric_type="IP",
    )
    assert target.client is client
    assert target.collection_name == "chunks"
    assert target.output_fields == ("text",)
    assert target.metric_type == "IP"
    assert target.group_by_field is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        target.collection_name = "other"  # type: ignore[misc]


# ===========三、统一检索执行==========
def test_retrieve_encodes_and_passes_explicit_params(monkeypatch) -> None:
    """验证检索按编码→执行顺序透传全部目标与融合参数并原样返回命中。

    Args:
        monkeypatch: pytest 属性替换工具（替换共享检索力学）。
    Returns:
        None；参数缺失或编码输入不符即失败。
    """
    embedder = _FakeEmbedder()
    captured: dict = {}
    sentinel = [{"id": "c1", "score": 0.9, "entity": {"text": "片段"}}]
    client = object()

    def _fake_execute(**kwargs) -> list[dict]:
        """记录共享检索力学收到的全部关键字参数。

        Args:
            kwargs: ``execute_hybrid_search`` 关键字参数。
        Returns:
            预设哨兵命中列表。
        """
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(retriever_module, "execute_hybrid_search", _fake_execute)
    service = RetrievalService(
        embedder=embedder,
        fusion_strategy="weighted",
        dense_weight=0.6,
        sparse_weight=0.4,
        rrf_k=30,
    )
    result = service.retrieve(
        "查询文本",
        _target(client),
        limit=7,
        expr='knowledge_id == "kb"',
    )
    assert result is sentinel
    assert embedder.texts == ["查询文本"]
    assert captured == {
        "client": client,
        "collection_name": "chunks",
        "dense_vec": [0.1, 0.2],
        "sparse_vec": {1: 0.5},
        "limit": 7,
        "expr": 'knowledge_id == "kb"',
        "output_fields": ["text", "parent_id"],
        "metric_type": "IP",
        "fusion_strategy": "weighted",
        "dense_weight": 0.6,
        "sparse_weight": 0.4,
        "rrf_k": 30,
        "group_by_field": "parent_id",
    }


def test_retrieve_defaults_read_from_retrieval_config(monkeypatch) -> None:
    """验证未传融合参数与分组字段时取 ``[retrieval]`` 配置并透传 None。

    Args:
        monkeypatch: pytest 属性替换工具（替换共享检索力学）。
    Returns:
        None；缺省值来源或分组字段默认值不符即失败。
    """
    config = Config()
    captured: dict = {}

    def _fake_execute(**kwargs) -> list[dict]:
        """记录共享检索力学收到的全部关键字参数。

        Args:
            kwargs: ``execute_hybrid_search`` 关键字参数。
        Returns:
            空命中列表。
        """
        captured.update(kwargs)
        return []

    monkeypatch.setattr(retriever_module, "execute_hybrid_search", _fake_execute)
    service = RetrievalService(embedder=_FakeEmbedder())
    result = service.retrieve("查询", _target(object(), None), limit=3)
    assert result == []
    assert service.fusion_strategy == config.FUSION_STRATEGY
    assert service.dense_weight == config.DENSE_WEIGHT
    assert service.sparse_weight == config.SPARSE_WEIGHT
    assert service.rrf_k == config.RRF_K
    assert captured["fusion_strategy"] == config.FUSION_STRATEGY
    assert captured["dense_weight"] == config.DENSE_WEIGHT
    assert captured["sparse_weight"] == config.SPARSE_WEIGHT
    assert captured["rrf_k"] == config.RRF_K
    assert captured["group_by_field"] is None
    assert captured["expr"] is None


def test_retrieve_logs_and_raises_on_encode_failure(monkeypatch, caplog) -> None:
    """验证编码失败记录中文日志后原样抛出且不执行混合检索。

    Args:
        monkeypatch: pytest 属性替换工具。
        caplog: pytest 日志捕获夹具。
    Returns:
        None；异常被吞、日志缺失或继续检索即失败。
    """
    execute_called = []

    def _fail_if_called(**kwargs):
        """记录意外的检索调用并返回空命中。

        Args:
            kwargs: 共享检索力学关键字参数。
        Returns:
            空命中列表。
        """
        execute_called.append(kwargs)
        return []

    monkeypatch.setattr(retriever_module, "execute_hybrid_search", _fail_if_called)
    service = RetrievalService(
        embedder=_FakeEmbedder(error=RuntimeError("向量服务不可用"))
    )
    with pytest.raises(RuntimeError, match="向量服务不可用"):
        service.retrieve("查询", _target(object()), limit=3)
    assert "====查询向量编码失败==" in caplog.text
    assert execute_called == []


# ===========四、模块导出==========
def test_module_exports_singleton_service() -> None:
    """验证模块级单例是 RetrievalService 实例。

    Returns:
        None；单例缺失或类型不符即失败。
    """
    assert isinstance(retrieval_service, RetrievalService)
