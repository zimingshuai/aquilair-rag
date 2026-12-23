"""通用 Milvus 集合底座：Schema/索引构造、漂移校验与集合就绪编排。

主要 Input：集合规格 ``CollectionSpec``（字段定义、集合说明、稠密度量、
标量索引字段与可选一致性级别）与 ``MilvusClient`` 兼容客户端。
主要 Output：可交给 ``create_collection`` 的 Schema 与索引参数、字段/索引
漂移异常，以及幂等完成集合创建、校验、补建与加载的 ``ensure_collection``。

本模块不包含任何具体数据源知识（字段来源、集合命名、度量取值均由调用方
以 ``CollectionSpec`` 注入）；稠密索引固定 ``AUTOINDEX``、稀疏索引固定
``SPARSE_INVERTED_INDEX`` + ``IP``、标量索引固定 ``INVERTED``。
"""

from dataclasses import dataclass
from typing import Any, Callable

from base.dotenv_guard import block_dotenv_autoload as _block_dotenv_autoload  # noqa: F401
from pymilvus import CollectionSchema, DataType
from pymilvus.milvus_client.index import IndexParams

from vector_store.filters import escape_expr


# ===========一、模块常量==========
# DENSE_DIM：Milvus 稠密向量字段维度；须与 config.ini ``[embedding] dimensions``
# 一致（向量客户端构造时校验），各向量集合共用同一维度。
DENSE_DIM = 1024
# DENSE_INDEX_TYPE / SPARSE_INDEX_TYPE：向量索引固定类型（无调参机制）。
DENSE_INDEX_TYPE = "AUTOINDEX"
SPARSE_INDEX_TYPE = "SPARSE_INVERTED_INDEX"
# SPARSE_METRIC_TYPE：稀疏向量度量固定 IP（Milvus 稀疏仅支持内积）。
SPARSE_METRIC_TYPE = "IP"
# BM25_METRIC_TYPE：BM25 函数字段（稀疏）的度量固定 BM25。
BM25_METRIC_TYPE = "BM25"
# SCALAR_INDEX_TYPE：标量过滤字段的倒排索引类型。
SCALAR_INDEX_TYPE = "INVERTED"
# MILVUS_READ_CONSISTENCY_LEVEL：读操作统一一致性级别（强一致，写后立即可见）。
MILVUS_READ_CONSISTENCY_LEVEL = "Strong"


# ===========二、规格与异常==========
class CollectionSchemaMismatchError(RuntimeError):
    """现存集合字段与定义不一致时抛出，调用方需删除集合重建。"""


class CollectionIndexMismatchError(RuntimeError):
    """现存集合向量索引与规格不一致时抛出，调用方需删除集合重建。"""


@dataclass(frozen=True)
class CollectionSpec:
    """Milvus 集合规格（Schema/索引/一致性的单一输入）。

    Input:
        fields: 字段三元组序列（字段名、DataType、add_field 附加参数）。
        description: 集合说明文本（建集合时写入）。
        metric_type: 稠密向量索引的度量方式（IP / COSINE / L2）。
        scalar_index_fields: 需要建倒排索引的标量字段名元组。
        consistency_level: 可选集合级一致性级别；None 表示不传、用 Milvus 默认。
        functions: 建表时附加的函数定义元组（如 BM25：输入文本字段 → 输出稀疏字段）。
        extra_vector_indexes: 额外向量索引三元组（字段名、索引类型、度量），
            如 BM25 稀疏字段的 ``SPARSE_INVERTED_INDEX / BM25``。
    Return:
        作为 ``build_schema`` / ``build_index_params`` / 校验与
        ``ensure_collection`` 的只读规格对象。
    """

    fields: tuple[tuple[str, DataType, dict], ...]
    description: str
    metric_type: str
    scalar_index_fields: tuple[str, ...]
    consistency_level: str | None = None
    functions: tuple[Any, ...] = ()
    extra_vector_indexes: tuple[tuple[str, str, str], ...] = ()


# ===========三、Schema 与索引参数构造==========
def build_schema(client: Any, spec: CollectionSpec) -> CollectionSchema:
    """按集合规格构造 Milvus CollectionSchema。

    Args:
        client: Milvus 客户端（提供 ``create_schema`` 工厂）或测试替身。
        spec: 集合规格（字段三元组与说明文本来源）。
    Returns:
        已填齐全部字段的 ``CollectionSchema``。
    Raises:
        Exception: 字段定义非法时透传客户端 Schema 构造异常。
    """
    # schema：固定主键非自增、关闭动态字段（字段白名单契约）。
    schema = client.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
        description=spec.description,
    )
    # 逐字段构造：字段名/类型/附加参数全部来自调用方规格。
    for field_name, dtype, field_kwargs in spec.fields:
        schema.add_field(field_name=field_name, datatype=dtype, **field_kwargs)
    # 函数定义（如 BM25）：输入字段必须已在上面声明，输出字段也在字段列表里。
    for function in spec.functions:
        schema.add_function(function)
    return schema


def build_index_params(spec: CollectionSpec) -> IndexParams:
    """按集合规格构造全部索引参数（稠密 + 稀疏 + 标量，固定类型）。

    Args:
        spec: 集合规格（稠密度量与标量索引字段来源）。
    Returns:
        可交给 ``create_collection`` / ``create_index`` 的 ``IndexParams``。
    """
    # index_params：稠密 AUTOINDEX + 稀疏倒排 + 规格声明的标量 INVERTED。
    index_params = IndexParams()
    index_params.add_index(
        field_name="dense_vector", index_type=DENSE_INDEX_TYPE, metric_type=spec.metric_type
    )
    index_params.add_index(
        field_name="sparse_vector", index_type=SPARSE_INDEX_TYPE, metric_type=SPARSE_METRIC_TYPE
    )
    for field_name in spec.scalar_index_fields:
        index_params.add_index(field_name=field_name, index_type=SCALAR_INDEX_TYPE)
    # 规格声明的额外向量索引（如 BM25 稀疏字段）：索引类型与度量由规格给出。
    for field_name, index_type, metric_type in spec.extra_vector_indexes:
        index_params.add_index(field_name=field_name, index_type=index_type, metric_type=metric_type)
    return index_params


# ===========四、字段与索引一致性校验==========
def _dtype_name(dtype: Any) -> str:
    """把 DataType 枚举或整数值转换为可读类型名（用于错误消息）。"""
    name = getattr(dtype, "name", None)
    if name is not None:
        return str(name)
    try:
        return DataType(dtype).name
    except ValueError:
        return str(dtype)


def check_schema(
    spec: CollectionSpec, collection_name: str, existing_fields: list[dict]
) -> None:
    """校验现存集合字段与规格完全一致（缺、多、类型与稠密维度漂移均拒绝）。

    Args:
        spec: 集合规格（期望字段定义基准）。
        collection_name: 目标集合名（错误消息定位用）。
        existing_fields: ``describe_collection`` 返回的字段描述列表
            （每项含 ``name`` / ``type`` / ``params``）。
    Returns:
        None。
    Raises:
        CollectionSchemaMismatchError: 缺少字段、多出字段、字段类型漂移或
            ``dense_vector`` 维度漂移时抛出。
    """
    # existing_by_name：现存字段名 → 字段描述 dict。
    existing_by_name = {field["name"]: field for field in existing_fields}
    # expected_fields：期望字段名 → (类型, 附加参数) 映射（按定义顺序）。
    expected_fields = {name: (dtype, kwargs) for name, dtype, kwargs in spec.fields}
    missing = sorted(expected_fields.keys() - existing_by_name.keys())
    extra = sorted(existing_by_name.keys() - expected_fields.keys())
    if missing or extra:
        raise CollectionSchemaMismatchError(
            f"Milvus 集合 {collection_name} 字段与定义不一致："
            f"缺少的字段={missing}，多出的字段={extra}；请删除集合重建"
        )
    for field_name, (dtype, field_kwargs) in expected_fields.items():
        existing_field = existing_by_name[field_name]
        existing_type = existing_field["type"]
        if existing_type != dtype:
            raise CollectionSchemaMismatchError(
                f"Milvus 集合 {collection_name} 字段 {field_name} 类型与定义不一致："
                f"现存 {_dtype_name(existing_type)}，定义 {dtype.name}；请删除集合重建"
            )
        if field_name != "dense_vector":
            continue
        # 稠密向量额外校验 dim 必须等于规格声明值；VARCHAR 长度不比较。
        expected_dim = field_kwargs.get("dim")
        existing_dim = (existing_field.get("params") or {}).get("dim")
        if existing_dim != expected_dim:
            raise CollectionSchemaMismatchError(
                f"Milvus 集合 {collection_name} 字段 dense_vector 维度与定义不一致："
                f"现存 dim={existing_dim}，定义 dim={expected_dim}；请删除集合重建"
            )


def _describe_field_index(
    client: Any, collection_name: str, field_name: str
) -> dict | None:
    """取指定集合中指定字段的索引详情（该字段无索引时返回 None）。"""
    # index_names：该字段的索引名列表（同一字段至多一个索引）。
    index_names = client.list_indexes(collection_name, field_name=field_name)
    return client.describe_index(collection_name, index_names[0]) if index_names else None


def check_indexes(
    spec: CollectionSpec,
    client: Any,
    collection_name: str,
    logger: Any | None = None,
) -> None:
    """校验现存索引与规格一致：向量索引 fail-fast，缺失标量索引幂等补建。

    Args:
        spec: 集合规格（稠密度量与标量索引字段来源）。
        client: Milvus 客户端或测试替身。
        collection_name: 目标集合名。
        logger: 可选日志记录器（记录补建事件）。
    Returns:
        None。
    Raises:
        CollectionIndexMismatchError: 稠密索引缺失、类型/度量不符或稀疏
            索引缺失时抛出。
    """
    #   1. 全无索引（建索引中断的半建状态）：补建全部索引自愈。
    if not client.list_indexes(collection_name):
        client.create_index(collection_name, build_index_params(spec))
        if logger is not None:
            logger.info(
                "====Milvus 集合索引补建完成==: %s（%s/%s）",
                collection_name, DENSE_INDEX_TYPE, spec.metric_type,
            )
        return
    #   2. 稠密索引：必须存在且类型/度量与规格一致，否则拒绝服务。
    dense_info = _describe_field_index(client, collection_name, "dense_vector")
    if dense_info is None:
        raise CollectionIndexMismatchError(
            f"Milvus 集合 {collection_name} 缺少 dense_vector 索引；请删除集合重建"
        )
    if dense_info.get("index_type") != DENSE_INDEX_TYPE or dense_info.get(
        "metric_type"
    ) != spec.metric_type:
        raise CollectionIndexMismatchError(
            f"Milvus 集合 {collection_name} 稠密索引与配置不一致："
            f"现存 {dense_info.get('index_type')}/{dense_info.get('metric_type')}，"
            f"配置 {DENSE_INDEX_TYPE}/{spec.metric_type}；请删除集合重建"
        )
    #   3. 稀疏索引：必须存在（稀疏度量固定 IP）。
    if _describe_field_index(client, collection_name, "sparse_vector") is None:
        raise CollectionIndexMismatchError(
            f"Milvus 集合 {collection_name} 缺少 sparse_vector 索引；请删除集合重建"
        )
    #   4. 规格声明的额外向量索引（如 BM25 稀疏字段）：必须存在且类型/度量一致。
    for field_name, index_type, metric_type in spec.extra_vector_indexes:
        extra_info = _describe_field_index(client, collection_name, field_name)
        if extra_info is None:
            raise CollectionIndexMismatchError(
                f"Milvus 集合 {collection_name} 缺少 {field_name} 索引；请删除集合重建"
            )
        if extra_info.get("index_type") != index_type or extra_info.get(
            "metric_type"
        ) != metric_type:
            raise CollectionIndexMismatchError(
                f"Milvus 集合 {collection_name} 的 {field_name} 索引与定义不一致："
                f"现存 {extra_info.get('index_type')}/{extra_info.get('metric_type')}，"
                f"定义 {index_type}/{metric_type}；请删除集合重建"
            )
    #   5. 标量索引：缺失时逐个幂等补建（只影响过滤性能，不拒绝服务）。
    for field_name in spec.scalar_index_fields:
        if _describe_field_index(client, collection_name, field_name) is not None:
            continue
        # field_params：单字段标量倒排索引参数（每次补建一个字段）。
        field_params = IndexParams()
        field_params.add_index(field_name=field_name, index_type=SCALAR_INDEX_TYPE)
        client.create_index(collection_name, field_params)
        if logger is not None:
            logger.info(
                "====Milvus 集合标量索引补建完成==: %s（%s）",
                collection_name,
                field_name,
            )


# ===========五、集合就绪编排==========
def ensure_collection(
    client: Any,
    collection_name: str,
    spec: CollectionSpec,
    logger: Any | None = None,
) -> None:
    """确保集合存在、结构一致且已加载（幂等）。

    集合不存在时按规格建表并建全部索引；已存在时先做字段一致性校验，
    再做索引一致性校验与标量补建；最后加载集合（load 幂等）。

    Args:
        client: Milvus 客户端或测试替身。
        collection_name: 目标集合名。
        spec: 集合规格。
        logger: 可选日志记录器（记录建集合/补索引/准备完成事件）。
    Returns:
        None。
    Raises:
        CollectionSchemaMismatchError: 现存集合字段与规格不一致。
        CollectionIndexMismatchError: 现存向量索引与规格不一致。
        Exception: Milvus 建集合、建索引或加载失败时透传客户端异常。
    """
    if not client.has_collection(collection_name):
        #   1. 集合不存在：按规格建表（索引随建集合一并创建）。
        create_kwargs: dict[str, Any] = {
            "collection_name": collection_name,
            "schema": build_schema(client, spec),
            "index_params": build_index_params(spec),
        }
        if spec.consistency_level is not None:
            create_kwargs["consistency_level"] = spec.consistency_level
        client.create_collection(**create_kwargs)
        if logger is not None:
            logger.info(
                "====Milvus 集合创建完成==: %s（稠密 %s/%s，稀疏 %s/%s）",
                collection_name,
                DENSE_INDEX_TYPE,
                spec.metric_type,
                SPARSE_INDEX_TYPE,
                SPARSE_METRIC_TYPE,
            )
    else:
        #   2. 集合已存在：字段一致性校验 → 索引一致性校验与标量补建。
        info = client.describe_collection(collection_name)
        check_schema(spec, collection_name, info.get("fields", []))
        check_indexes(spec, client, collection_name, logger=logger)
    #   3. 加载集合（幂等：已加载时服务端直接返回）。
    client.load_collection(collection_name)
    if logger is not None:
        logger.info("====Milvus 集合准备完成==: %s", collection_name)


# ===========六、强一致分页读取==========
def query_all_strong(
    client: Any,
    collection_name: str,
    expression: str = "",
    output_fields: list[str] | None = None,
    batch_size: int = 1000,
    cursor_field: str = "id",
    limit: int | None = None,
    predicate: Callable[[dict], bool] | None = None,
) -> list[dict]:
    """按主键游标分页强一致读取命中行（可选谓词过滤与条数上限）。

    Args:
        client: Milvus 客户端或测试替身。
        collection_name: 目标集合名。
        expression: Milvus 标量过滤表达式（空串表示不过滤）。
        output_fields: 返回字段列表；None 表示由服务端默认返回。
        batch_size: 单页读取条数（来自调用方配置）。
        cursor_field: 分页游标字段（须为集合主键且支持排序）。
        limit: 可选返回条数上限；None 表示不限制，非正整数时抛错。
        predicate: 可选行过滤谓词 ``Callable[[dict], bool]``，在入库前过滤，
            达到 limit 后立即停止后续分页查询。
    Returns:
        命中行列表（按游标字段升序、至多 limit 条）。
    Raises:
        ValueError: batch_size 非正数或 limit 非正整数时抛出。
        TypeError: predicate 非 None 且不可调用时抛出。
        RuntimeError: 返回行缺少游标字段（无法继续安全分页）时抛出。
        Exception: Milvus 查询失败时透传客户端异常。
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size 必须为正整数，当前为 {batch_size}")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise ValueError(f"limit 必须为正整数或 None，当前为 {limit}")
    if predicate is not None and not callable(predicate):
        raise TypeError("predicate 必须为可调用对象")
    # fields：输出字段列表须包含游标字段（调用方未请求时自动补入）。
    fields = list(output_fields) if output_fields else None
    if fields is not None and "*" not in fields and cursor_field not in fields:
        fields.append(cursor_field)
    rows: list[dict] = []
    last_cursor: Any = None
    while True:
        # page_filter：首页用原表达式，后续页追加严格大于上页末游标的条件。
        page_filter = expression
        if last_cursor is not None:
            clause = f'{cursor_field} > "{escape_expr(last_cursor)}"'
            page_filter = f"({expression}) and {clause}" if expression else clause
                # query_limit：有 predicate 时先整页取数再过滤；否则按剩余条数收窄单页查询。
        query_limit = batch_size if predicate is not None or limit is None else min(
            batch_size, limit - len(rows)
        )
        batch = client.query(
            collection_name=collection_name,
            filter=page_filter,
            output_fields=fields,
            limit=query_limit,
            order_by=[f"{cursor_field}:asc"],
            consistency_level=MILVUS_READ_CONSISTENCY_LEVEL,
        )
        if not batch:
            break
        last_cursor = batch[-1].get(cursor_field)
        if last_cursor is None:
            raise RuntimeError(
                f"Milvus 集合 {collection_name} 查询结果缺少游标字段 {cursor_field}，无法分页"
            )
        for row in batch:
            if predicate is not None and not predicate(row):
                continue
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                return rows
        if len(batch) < query_limit:
            break
    return rows


# ===========七、通用集合操作类==========
class VectorCollection:
    """Milvus 集合的统一行级操作封装（upsert/delete/count/drop 唯一实现）。

    Input:
        client: 已连接的 ``MilvusClient`` 实例或测试替身。
        collection_name: 目标集合名。
        spec: 集合规格（字段、索引与一致性级别来源）。
        logger: 可选日志记录器。
    Return:
        提供集合就绪、写入、删除、计数与删除集合能力。
    """

    def __init__(
        self,
        client: Any,
        collection_name: str,
        spec: CollectionSpec,
        logger: Any | None = None,
    ) -> None:
        """保存客户端、集合名与规格（不触发 Milvus 调用）。

        Args:
            client: MilvusClient 实例或测试替身。
            collection_name: 目标集合名。
            spec: 集合规格。
            logger: 可选日志记录器。
        Returns:
            None。
        """
        self._client = client
        self.collection_name = collection_name
        self.spec = spec
        self.logger = logger

    def ensure(self) -> None:
        """确保集合存在、结构与索引一致并加载（委托 ensure_collection）。

        Returns:
            None。
        Raises:
            CollectionSchemaMismatchError: 现存集合字段与规格不一致。
            CollectionIndexMismatchError: 现存向量索引与规格不一致。
            Exception: Milvus 建集合、建索引或加载失败时透传。
        """
        ensure_collection(
            self._client, self.collection_name, self.spec, logger=self.logger
        )

    def has_collection(self) -> bool:
        """判断集合当前是否存在。

        Returns:
            集合存在返回 True，否则返回 False。
        """
        return bool(self._client.has_collection(self.collection_name))

    def upsert(self, rows: list[dict]) -> int:
        """批量 upsert 行（同主键覆盖，不堆积物理重复版本）并返回写入条数。

        Args:
            rows: 待写入的字典行列表（须含集合全部字段，同主键旧行被覆盖）。
        Returns:
            写入行数；空列表返回 0 且不调用客户端。
        Raises:
            Exception: Milvus upsert 失败时透传客户端异常。
        """
        if not rows:
            return 0
        self._client.upsert(collection_name=self.collection_name, data=rows)
        return len(rows)

    def delete(self, expression: str) -> None:
        """按过滤表达式删除行。

        Args:
            expression: Milvus 标量过滤表达式。
        Returns:
            None。
        """
        self._client.delete(collection_name=self.collection_name, filter=expression)

    def query_ids(self, expression: str, batch_size: int = 1000) -> list[str]:
        """按过滤表达式拉取全部主键（强一致读，主键游标分页避免结果窗口上限）。

        Args:
            expression: Milvus 标量过滤表达式。
            batch_size: 单页查询条数（主键游标分页）。
        Returns:
            命中的主键字符串列表（按主键升序）。
        Raises:
            Exception: Milvus 强一致分页查询失败时透传客户端异常。
        """
        rows = query_all_strong(
            self._client,
            self.collection_name,
            expression=expression,
            output_fields=["id"],
            batch_size=batch_size,
        )
        return [str(row.get("id")) for row in rows]

    def count(self) -> int:
        """统计集合实体数量（服务端 count(*)，强一致读）。

        Returns:
            集合实体总数。
        """
        rows = self._client.query(
            collection_name=self.collection_name,
            filter="",
            output_fields=["count(*)"],
            consistency_level=MILVUS_READ_CONSISTENCY_LEVEL,
        )
        return int(rows[0].get("count(*)") or 0) if rows else 0

    def drop(self) -> bool:
        """删除集合（不存在时返回 False，幂等）。

        Returns:
            集合存在并已删除返回 True；不存在返回 False。
        """
        if not self.has_collection():
            return False
        self._client.drop_collection(self.collection_name)
        return True


# ===========八、模块调试入口==========
if __name__ == "__main__":
    # spec：用于人工观察底座产物形态的最小集合规格（主键 + 双向量 + 标量字段）。
    spec = CollectionSpec(
        fields=(
            ("id", DataType.VARCHAR, {"is_primary": True, "max_length": 64}),
            ("dense_vector", DataType.FLOAT_VECTOR, {"dim": 4}),
            ("sparse_vector", DataType.SPARSE_FLOAT_VECTOR, {}),
            ("tenant", DataType.VARCHAR, {"max_length": 64}),
        ),
        description="pipeline store self-check",
        metric_type="IP",
        scalar_index_fields=("tenant",),
    )
    # index_entries：底座构造的索引参数序列化结果（稠密/稀疏/标量三类）。
    index_entries = [param.to_dict() for param in build_index_params(spec)]
    print(index_entries)
    # describe_fields：模拟 describe_collection 返回的一致字段描述。
    describe_fields = [
        {"name": name, "type": dtype, "params": dict(kwargs)}
        for name, dtype, kwargs in spec.fields
    ]
    check_schema(spec, "pipeline_self_check", describe_fields)
    print("check_schema ok")
