"""定义 Milvus 分块 Schema、索引参数和表达式工具。

主要 Input：索引参数、字符串列表、文档和分块编号、分块文本。
主要 Output：Milvus 字段列表、索引配置、表达式值、分块标识和文本哈希。
"""

import hashlib
import json
import math

from pymilvus import DataType, FieldSchema


# ===========一、集合常量==========
# DENSE_DIM：Milvus 稠密向量字段维度；须与 config.ini ``[embedding] dimensions``
# 一致（向量客户端构造时校验）。
DENSE_DIM = 1024
# VALID_DENSE_INDEX_TYPES：config.ini [retrieval] dense_index_type 的合法取值。
# 调参提示：小库(<1万)选 FLAT 暴力精确；中型库 IVF_SQ8 性价比高；
# 极致内存用 IVF_PQ（有损）；高召回低延迟且内存充裕用 HNSW。
VALID_DENSE_INDEX_TYPES = ("FLAT", "IVF_FLAT", "IVF_SQ8", "IVF_PQ", "HNSW")
# SPARSE_METRIC_TYPE：稀疏向量度量固定 IP（Milvus 稀疏仅支持内积）。
SPARSE_METRIC_TYPE = "IP"
# VALID_METRIC_TYPES：config.ini [retrieval] metric_type 的合法取值。
VALID_METRIC_TYPES = ("IP", "COSINE", "L2")
# 各家族数值参数的 Milvus 合法区间（闭区间，越界建索引会被服务端拒绝）。
NLIST_RANGE = (1, 65536)
PQ_BITS_RANGE = (1, 16)
HNSW_M_RANGE = (2, 2048)
HNSW_EF_CONSTRUCTION_RANGE = (8, 4096)

# ===========二、IVF 动态参数==========
# 经验规则默认值（可被 config.ini [retrieval] ivf_list_scale /
# ivf_points_per_list / ivf_max_nlist / nprobe_ratio 覆盖，由调用方注入）：
# nlist ≈ 4×√N（Faiss 社区 √N~16√N 区间的中低档），并施加"每簇至少约
# 10 个点"的碎片簇保护，避免小库簇过密伤召回；
# nprobe ≈ 15%×nlist，处于高召回常用区间（5%~20%）。
IVF_LIST_SCALE = 4.0
IVF_POINTS_PER_LIST = 10
IVF_MAX_NLIST = 4096
NPROBE_RATIO = 0.15
# NO_DATA_DEFAULTS：空集合时的保守默认（与历史配置一致）。
NO_DATA_DEFAULTS = (10, 2)


def compute_ivf_params(
    num_entities: int,
    list_scale: float | None = None,
    points_per_list: int | None = None,
    max_nlist: int | None = None,
    nprobe_ratio: float | None = None,
) -> tuple[int, int]:
    """按实体规模动态计算 IVF 的 nlist 与 nprobe。

    规则（各系数缺省用模块默认，实际由 config.ini 注入）：
    - ``nlist = list_scale×√N``，并以"每簇 ≥points_per_list 点"收敛上界、
      ``max_nlist`` 收敛硬顶；
    - ``nprobe = nprobe_ratio×nlist`` 整型化，夹在 ``[1, nlist]`` 内；
    - 空集合返回保守默认 ``(10, 2)``。

    Args:
        num_entities: 集合当前实体总数。
        list_scale: nlist 相对 √N 的倍数。
        points_per_list: 每个聚类簇至少容纳的点数。
        max_nlist: nlist 硬顶。
        nprobe_ratio: nprobe 相对 nlist 的比例。
    Returns:
        ``(nlist, nprobe)`` 二元组。
    """
    if num_entities <= 0:
        return NO_DATA_DEFAULTS

    scale = IVF_LIST_SCALE if list_scale is None else list_scale
    per_list = IVF_POINTS_PER_LIST if points_per_list is None else points_per_list
    hard_cap = IVF_MAX_NLIST if max_nlist is None else max_nlist
    ratio = NPROBE_RATIO if nprobe_ratio is None else nprobe_ratio

    nlist = int(round(scale * math.sqrt(num_entities)))
    nlist = min(nlist, num_entities // max(1, per_list))
    nlist = max(min(nlist, hard_cap), 1)
    nprobe = max(1, min(nlist, int(nlist * ratio)))
    return nlist, nprobe


# HYBRID_OUTPUT_FIELDS：混合检索需要返回的业务字段。
HYBRID_OUTPUT_FIELDS = [
    "text",
    "parent_id",
    "parent_content",
    "knowledge_id",
    "doc_id",
    "object_key",
    "source",
    "title",
    "content_hash",
]
# SPARSE_INDEX：稀疏向量倒排索引配置。
SPARSE_INDEX = {
    "index_type": "SPARSE_INVERTED_INDEX",
    "metric_type": "IP",
}


# ===========三、索引参数校验==========
def _check_range(
    field: str, value: int, bounds: tuple[int, int], violations: list[str]
) -> None:
    """校验整数参数落在闭区间内。

    Args:
        field: 参数名（用于错误消息）。
        value: 待校验取值。
        bounds: ``(下界, 上界)`` 闭区间。
        violations: 累积违规描述的列表（原地追加）。
    Returns:
        None。
    """
    low, high = bounds
    if not low <= value <= high:
        violations.append(f"{field}={value} 须落在 [{low}, {high}]")


def validate_dense_params(
    index_type: str,
    metric_type: str,
    nlist: int | None = None,
    nprobe: int | None = None,
    pq_m: int | None = None,
    pq_bits: int | None = None,
    hnsw_m: int | None = None,
    ef_construction: int | None = None,
) -> None:
    """全量校验稠密索引与查询参数（须在删除存量索引前调用）。

    只做本地校验，不访问 Milvus——目的是把「参数非法」暴露在删除旧索引
    之前，避免旧索引已删、新索引又被服务端拒绝导致新旧皆不可用。
    仅校验与 ``index_type`` 相关的参数族；``None`` 表示调用方未提供，跳过。

    Args:
        index_type: 索引类型（见 ``VALID_DENSE_INDEX_TYPES``）。
        metric_type: 度量方式（见 ``VALID_METRIC_TYPES``）。
        nlist: IVF 族聚类中心数。
        nprobe: IVF 族查询簇数（须 ≤ nlist）。
        pq_m: IVF_PQ 子量化器数，须整除 ``DENSE_DIM``。
        pq_bits: IVF_PQ 每子量化器位宽。
        hnsw_m: HNSW 每节点连接数。
        ef_construction: HNSW 建图候选队列长度。
    Returns:
        None。
    Raises:
        ValueError: 任一参数非法时抛出，消息含全部违规项。
    """
    violations: list[str] = []
    if index_type not in VALID_DENSE_INDEX_TYPES:
        violations.append(
            f"dense_index_type={index_type!r} 非法，可选：{VALID_DENSE_INDEX_TYPES}"
        )
    if metric_type not in VALID_METRIC_TYPES:
        violations.append(
            f"metric_type={metric_type!r} 非法，可选：{VALID_METRIC_TYPES}"
        )

    if index_type.startswith("IVF"):
        if nlist is not None:
            _check_range("nlist", int(nlist), NLIST_RANGE, violations)
        if nprobe is not None:
            if nprobe < 1:
                violations.append(f"nprobe={nprobe} 须 ≥1")
            elif nlist is not None and nprobe > nlist:
                violations.append(f"nprobe={nprobe} 不可大于 nlist={nlist}")
    if index_type == "IVF_PQ":
        if pq_m is not None:
            if pq_m <= 0 or DENSE_DIM % pq_m != 0:
                violations.append(f"pq_m={pq_m} 须为正数且整除稠密维度 {DENSE_DIM}")
        if pq_bits is not None:
            _check_range("pq_bits", int(pq_bits), PQ_BITS_RANGE, violations)
    if index_type == "HNSW":
        if hnsw_m is not None:
            _check_range("hnsw_m", int(hnsw_m), HNSW_M_RANGE, violations)
        if ef_construction is not None:
            _check_range(
                "hnsw_ef_construction",
                int(ef_construction),
                HNSW_EF_CONSTRUCTION_RANGE,
                violations,
            )

    if violations:
        raise ValueError(
            "稠密索引参数非法（config.ini [retrieval]）：\n- " + "\n- ".join(violations)
        )


# ===========四、Schema 与索引==========
def build_chunk_fields() -> list[FieldSchema]:
    """构造 RAG 分块集合字段 Schema。

    Returns:
        字段列表。其中 ``id`` 为主键，``dense_vector`` 和
        ``sparse_vector`` 为检索向量，``text`` 为子块文本，
        ``parent_id`` 和 ``parent_content`` 为父块信息，
        ``knowledge_id``、``doc_id``、``object_key`` 为溯源标识，
        ``content_hash`` 为文本哈希，``source`` 为业务来源，
        ``title`` 为文档标题，``timestamp`` 为生成时间戳。
    """
    return [
        FieldSchema(
            name="id",
            dtype=DataType.VARCHAR,
            is_primary=True,
            max_length=64,
        ),
        FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=DENSE_DIM),
        FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=8192),
        FieldSchema(name="parent_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(
            name="parent_content",
            dtype=DataType.VARCHAR,
            max_length=16384,
        ),
        FieldSchema(name="knowledge_id", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="object_key", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="content_hash", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="timestamp", dtype=DataType.INT64),
    ]


def build_dense_index(
    index_type: str,
    metric_type: str,
    nlist: int | None = None,
    pq_m: int | None = None,
    pq_bits: int | None = None,
    hnsw_m: int | None = None,
    ef_construction: int | None = None,
) -> dict:
    """按配置的索引类型构造稠密向量索引参数。

    Args:
        index_type: 索引类型（见 ``VALID_DENSE_INDEX_TYPES``）。
        metric_type: 度量方式（L2 / IP / COSINE）。
        nlist: IVF 系列的聚类中心数；FLAT/HNSW 忽略。
        pq_m: IVF_PQ 的子量化器数，须整除向量维度。
        pq_bits: IVF_PQ 每子量化器位宽（默认 8）。
        hnsw_m: HNSW 每节点连接数（图密度）。
        ef_construction: HNSW 建图时的候选队列长度。
    Returns:
        可传给 PyMilvus ``create_index`` 的索引配置字典。
    Raises:
        ValueError: 索引类型、度量方式或家族专属参数非法时抛出
            （委托 ``validate_dense_params`` 全量校验）。
    """
    validate_dense_params(
        index_type,
        metric_type,
        nlist=nlist,
        pq_m=pq_m,
        pq_bits=pq_bits,
        hnsw_m=hnsw_m,
        ef_construction=ef_construction,
    )
    # params_by_family：各索引家族的建索引参数集合。
    if index_type == "FLAT":
        params: dict = {}
    elif index_type == "HNSW":
        params = {"M": int(hnsw_m or 16), "efConstruction": int(ef_construction or 200)}
    else:
        params = {"nlist": int(nlist or 1)}
        if index_type == "IVF_PQ":
            params["m"] = int(pq_m or 32)
            params["nbits"] = int(pq_bits or 8)
    return {
        "index_type": index_type,
        "metric_type": metric_type,
        "params": params,
    }


def build_dense_search_param(
    index_type: str, limit: int, nprobe: int | None = None, hnsw_ef: int | None = None
) -> dict:
    """按索引类型构造查询期搜索参数。

    Args:
        index_type: 与稠密索引一致的类型字符串。
        limit: 本次检索的召回数量上限。
        nprobe: IVF 系列的查询簇数（动态计算值）。
        hnsw_ef: HNSW 的查询候选队列长度（自动抬到 ≥ limit）。
    Returns:
        可放进 ``AnnSearchRequest.param`` 的参数字典：
        IVF* 为 ``{"nprobe": N}``，HNSW 为 ``{"ef": E}``，
        FLAT 为空（暴力检索无需额外参数）。
    """
    if index_type.startswith("IVF"):
        return {"nprobe": max(1, int(nprobe or 1))}
    if index_type == "HNSW":
        return {"ef": max(int(hnsw_ef or limit), limit)}
    return {}


# ===========五、表达式与标识工具==========
def json_list(items: list[str]) -> str:
    """将字符串列表序列化为 Milvus 表达式使用的 JSON 数组。

    Args:
        items: 待序列化的字符串列表。
    Returns:
        正确转义后的 JSON 数组字符串。
    """
    return json.dumps(items, ensure_ascii=False)


def gen_chunk_id(doc_id: str, parent_idx: int, child_idx: int) -> str:
    """生成稳定子块标识。

    Args:
        doc_id: 稳定文档标识。
        parent_idx: 父块顺序编号。
        child_idx: 子块在父块内的顺序编号。
    Returns:
        与设计文档父子块规则一致的子块标识。
    """
    return f"doc_{doc_id}_parent_{parent_idx}_child_{child_idx}"


def chunk_content_hash(text: str) -> str:
    """计算分块文本哈希。

    Args:
        text: 分块文本。
    Returns:
        UTF-8 文本的 SHA-1 十六进制摘要。
    """
    return hashlib.sha1(text.encode("utf-8")).hexdigest()
