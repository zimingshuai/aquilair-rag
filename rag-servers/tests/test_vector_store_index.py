"""验证稠密索引一致性防线与重建回滚（不连真实 Milvus）。

主要 Input：伪造的 Milvus 集合句柄与索引对象。
主要 Output：错配阻断/降级、重建前校验、创建失败回滚的验证结果。

覆盖审查提出的缺口：配置改了但未重建时不得把新参数发给旧索引
（fail_fast 阻断 / use_existing 走存量参数）；重建必须先完成本地全量
校验再删旧索引，创建失败要用旧参数回滚，避免新旧索引皆不可用。
"""

import pytest

from core.vector_store import DenseIndexMismatchError, VectorStore


# ===========一、测试替身==========
class _FakeIndex:
    """最小 Milvus 索引对象替身。

    Input:
        params: 索引参数字典（含 index_type / metric_type / params）。
    Return:
        暴露 ``field_name``、``index_name``、``params`` 三个被消费的属性。
    """

    def __init__(self, params: dict, field_name: str = "dense_vector") -> None:
        """记录索引字段与参数。

        Args:
            params: 索引参数字典。
            field_name: 索引所在字段名。
        Returns:
            None。
        """
        self.field_name = field_name
        self.index_name = f"{field_name}_idx"
        self.params = params


class _FakeCollection:
    """最小 Milvus 集合替身，记录索引生命周期调用。

    Input:
        indexes: 初始索引对象列表；num_entities: 实体数。
    Return:
        记录 ``created``/``dropped``/``loaded`` 调用轨迹供断言。
    """

    def __init__(self, indexes: list, num_entities: int = 1000) -> None:
        """初始化集合状态与调用轨迹。

        Args:
            indexes: 初始索引对象列表。
            num_entities: 集合实体总数。
        Returns:
            None。
        """
        self.indexes = list(indexes)
        self.num_entities = num_entities
        self.created: list[dict] = []
        self.dropped: list[str] = []
        self.loaded = 0
        # fail_on_create：为 True 时首次创建索引抛错（模拟 Milvus 拒绝）。
        self.fail_on_create = False

    def release(self) -> None:
        """模拟释放加载态。

        Returns:
            None。
        """
        return None

    def drop_index(self, index_name: str) -> None:
        """记录被删除的索引名。

        Args:
            index_name: 待删除索引名。
        Returns:
            None。
        """
        self.dropped.append(index_name)
        self.indexes = [
            index for index in self.indexes if index.index_name != index_name
        ]

    def create_index(self, field_name: str, params: dict) -> None:
        """记录建索引参数，必要时模拟服务端拒绝。

        Args:
            field_name: 目标字段名。
            params: 索引参数字典。
        Returns:
            None。
        Raises:
            RuntimeError: ``fail_on_create`` 为真时抛出（仅首次）。
        """
        self.created.append(params)
        if self.fail_on_create:
            self.fail_on_create = False
            raise RuntimeError("Milvus 拒绝该索引参数")

    def load(self) -> None:
        """记录重新加载次数。

        Returns:
            None。
        """
        self.loaded += 1


def _store(collection: _FakeCollection, **overrides) -> VectorStore:
    """构造绑定伪集合的存储层实例。

    Args:
        collection: 伪集合对象。
        **overrides: 需覆盖的实例属性（如 index_type / metric_type）。
    Returns:
        已把 ``get_collection`` 指向伪集合的 ``VectorStore``。
    """
    store = VectorStore()
    for name, value in overrides.items():
        setattr(store, name, value)
    store.get_collection = lambda: collection
    return store


def _ivf_index(nlist: int = 93, metric_type: str = "IP") -> _FakeIndex:
    """构造一个存量 IVF_SQ8 索引替身。

    Args:
        nlist: 存量索引的 nlist。
        metric_type: 存量索引的度量方式。
    Returns:
        ``_FakeIndex`` 实例。
    """
    return _FakeIndex(
        {
            "index_type": "IVF_SQ8",
            "metric_type": metric_type,
            "params": {"nlist": nlist},
        }
    )


# ===========二、错配处置==========
def test_mismatch_fail_fast_blocks_service() -> None:
    """验证索引类型不一致时 fail_fast 策略抛错拒绝服务。

    Returns:
        None；断言失败说明会带着错配配置继续检索。
    """
    collection = _FakeCollection([_ivf_index()])
    store = _store(
        collection,
        index_type="HNSW",
        metric_type="COSINE",
        mismatch_action="fail_fast",
    )
    with pytest.raises(DenseIndexMismatchError, match="rebuild_dense_index"):
        store.check_index_freshness(collection)


def test_mismatch_use_existing_only_warns() -> None:
    """验证 use_existing 策略下仅告警，检索继续可用。

    Returns:
        None；断言失败说明降级策略不可用。
    """
    collection = _FakeCollection([_ivf_index()])
    store = _store(
        collection,
        index_type="HNSW",
        metric_type="COSINE",
        mismatch_action="use_existing",
    )
    # 返回动态推荐 (nlist, nprobe)，不抛异常。
    assert store.check_index_freshness(collection)[0] > 0


def test_effective_dense_index_prefers_existing_index() -> None:
    """验证查询期取存量索引的真实类型与度量。

    Returns:
        None；断言失败说明会把新配置参数发给旧索引。
    """
    collection = _FakeCollection([_ivf_index(metric_type="IP")])
    store = _store(collection, index_type="HNSW", metric_type="COSINE")
    assert store.effective_dense_index() == ("IVF_SQ8", "IP")


def test_effective_dense_index_falls_back_to_config() -> None:
    """验证集合尚无稠密索引时回退配置值。

    Returns:
        None；断言失败说明新库首次建索引路径异常。
    """
    collection = _FakeCollection([])
    store = _store(collection, index_type="IVF_SQ8", metric_type="IP")
    assert store.effective_dense_index() == ("IVF_SQ8", "IP")


# ===========三、重建：先校验、失败回滚==========
def test_rebuild_validates_before_dropping_old_index() -> None:
    """验证非法参数在删除旧索引之前就报错。

    Returns:
        None；断言失败说明旧索引会被先删掉再由 Milvus 拒绝新参数。
    """
    collection = _FakeCollection([_ivf_index()])
    store = _store(collection, index_type="IVF_PQ", pq_m=30)
    with pytest.raises(ValueError, match="pq_m"):
        store.rebuild_dense_index()
    assert collection.dropped == []
    assert collection.created == []


def test_rebuild_rolls_back_when_create_fails() -> None:
    """验证新索引创建失败时用旧参数回滚重建并重新加载。

    Returns:
        None；断言失败说明会留下无稠密索引的集合。
    """
    old_index = _ivf_index(nlist=93)
    collection = _FakeCollection([old_index])
    collection.fail_on_create = True
    store = _store(collection, index_type="HNSW", metric_type="COSINE")

    with pytest.raises(RuntimeError, match="Milvus 拒绝"):
        store.rebuild_dense_index()

    assert collection.dropped == [old_index.index_name]
    # 第一次是失败的新参数，第二次是回滚用的旧参数原样重建。
    assert collection.created[0]["index_type"] == "HNSW"
    assert collection.created[1] == old_index.params
    assert collection.loaded == 1


def test_rebuild_succeeds_and_reports_query_nprobe() -> None:
    """验证重建成功时返回的 nprobe 与查询期口径一致。

    手动模式（ivf_auto=false）必须返回 config.ini 的 nprobe，
    而不是动态计算值——否则日志与实际查询参数不符。

    Returns:
        None；断言失败时由 pytest 报告返回值口径错误。
    """
    collection = _FakeCollection([_ivf_index()], num_entities=10000)
    manual = _store(
        collection,
        index_type="IVF_SQ8",
        metric_type="IP",
        ivf_auto=False,
        nlist=128,
        nprobe=7,
    )
    nlist, nprobe = manual.rebuild_dense_index()
    assert (nlist, nprobe) == (128, 7)
    assert collection.created[-1]["params"]["nlist"] == 128

    auto_collection = _FakeCollection([_ivf_index()], num_entities=10000)
    auto = _store(auto_collection, index_type="IVF_SQ8", metric_type="IP")
    auto_nlist, auto_nprobe = auto.rebuild_dense_index()
    assert (auto_nlist, auto_nprobe) == (400, 60)
