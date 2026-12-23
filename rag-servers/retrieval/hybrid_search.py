"""Milvus 双向量混合检索执行与融合分归一化的共享力学函数。

主要 Input：MilvusClient、集合名、稠密/稀疏查询向量、召回与融合策略参数、过滤表达式，
以及可选的 BM25 第三路（原始查询文本与 BM25 稀疏字段名）。
主要 Output：融合排序后的命中列表（id/score/entity）与归一化到 0~1 的分数列表。

检索力学与编排解耦的共享层：统一检索服务 ``retrieval/service.py``
委托本模块完成请求构造、融合排序、命中解析与分数归一化；新增 Milvus
集合（如本体元数据集合）可直接复用同一套逻辑，保证多集合检索行为一致。

调用走 ``MilvusClient.hybrid_search``：过滤表达式放在每个
``AnnSearchRequest`` 上（各路都带），返回 ``List[List[dict]]``，每个 hit
是 dict（键为主键字段名 ``id``、``distance`` 与 ``entity`` 输出字段字典）。
混合检索与分路单路检索均显式传强一致级别（``MILVUS_READ_CONSISTENCY_LEVEL``）。
启用 BM25 时追加第三个 ``AnnSearchRequest``（数据为原始查询文本，
``metric_type=BM25``），RRF 天然支持 N 路，加权融合按三路权重构造。
"""

from base.dotenv_guard import block_dotenv_autoload as _block_dotenv_autoload  # noqa: F401
from pymilvus import AnnSearchRequest, RRFRanker, WeightedRanker

from vector_store.collection import (
    BM25_METRIC_TYPE,
    MILVUS_READ_CONSISTENCY_LEVEL,
    SPARSE_METRIC_TYPE,
)


# ===========一、融合粗排器与分数归一化==========
def make_fusion_ranker(
    fusion_strategy: str,
    dense_weight: float,
    sparse_weight: float,
    rrf_k: int,
    bm25_weight: float | None = None,
):
    """按策略配置构造混合检索的粗排融合器。

    Args:
        fusion_strategy: 融合策略名；``rrf`` 走倒数排名融合，其余值走加权融合。
        dense_weight: 稠密向量召回分数的融合权重。
        sparse_weight: 稀疏向量召回分数的融合权重。
        rrf_k: RRF 倒数排名融合的平滑常数 ``k``。
        bm25_weight: BM25 第三路权重；非 None 表示本次检索启用了第三路
            （加权融合按三路权重构造，RRF 不受影响）。
    Returns:
        ``RRFRanker(k=rrf_k)``（rrf 策略）或
        ``WeightedRanker(dense_weight, sparse_weight[, bm25_weight])``
        （weighted 策略，未知配置值亦回退此默认）。
    """
    if fusion_strategy == "rrf":
        return RRFRanker(k=rrf_k)
    if bm25_weight is not None:
        return WeightedRanker(dense_weight, sparse_weight, bm25_weight)
    return WeightedRanker(dense_weight, sparse_weight)


def normalize_scores(values: list[float]) -> list[float]:
    """把融合分线性压到 0~1（保序，最高分记为 1.0）。

    用最大值归一化而非 min-max：min-max 会把本批最低分强行打成 0，
    在候选数很少时（如 2 条）几乎必被 ``score_threshold`` 过滤掉。
    负分（L2 距离体系下可能出现）先截到 0。

    Args:
        values: 融合分列表（已按降序排列）。
    Returns:
        与输入等长、落在 0~1 的分数列表；空列表或全为非正数时返回全 0。
    """
    # clamped：负分截到 0 后的分数列表（归一化基准）。
    clamped = [max(0.0, float(value)) for value in values]
    # highest：本批最高分；全为非正数时为 0，无法归一化。
    highest = max(clamped, default=0.0)
    if highest <= 0:
        return [0.0] * len(clamped)
    return [min(1.0, value / highest) for value in clamped]


# ===========二、混合检索执行==========
def execute_hybrid_search(
    client,
    collection_name: str,
    dense_vec: list[float],
    sparse_vec: dict[int, float],
    limit: int,
    expr: str | None,
    output_fields: list[str],
    metric_type: str,
    fusion_strategy: str,
    dense_weight: float,
    sparse_weight: float,
    rrf_k: int,
    bm25_query: str | None = None,
    bm25_field: str = "",
    bm25_weight: float | None = None,
) -> list[dict]:
    """对给定集合执行稠密+稀疏双向量混合检索并解析命中。

    Args:
        client: 已连接的 ``MilvusClient`` 实例。
        collection_name: 目标集合名（须含 ``dense_vector`` 与
            ``sparse_vector`` 两个向量字段）。
        dense_vec: 查询的稠密向量。
        sparse_vec: ``{词元索引: 权重}`` 格式的查询稀疏向量。
        limit: 单路召回数量上限（已由调用方按 top_k 放大）。
        expr: 可选的 Milvus 标量过滤表达式；过滤条件必须放在每个
            ``AnnSearchRequest.expr`` 上并两路都带，否则另一路会召回
            无关数据参与融合。
        output_fields: 需要随命中返回的字段名列表。
        metric_type: 稠密向量度量方式（须与集合稠密索引一致）。
        fusion_strategy: 融合策略名（见 ``make_fusion_ranker``）。
        dense_weight: 稠密向量召回分数的融合权重。
        sparse_weight: 稀疏向量召回分数的融合权重。
        rrf_k: RRF 倒数排名融合的平滑常数 ``k``。
        bm25_query: 可选 BM25 第三路的原始查询文本；为空或未给 ``bm25_field`` 时不启用。
        bm25_field: BM25 稀疏向量字段名（如 ``bm25_sparse``）。
        bm25_weight: 启用第三路时加权融合用的权重（RRF 忽略）。
    Returns:
        命中列表，每项为 ``{"id": 元素主键, "score": 混合检索分数,
        "entity": 返回字段字典}``，顺序即融合排序结果。
    Raises:
        Exception: Milvus 检索失败时透传客户端异常；调用前需已完成
            Milvus 连接与集合初始化。
    """
    # requests：各路检索请求；度量方式与过滤表达式由调用方按集合索引与业务
    # 过滤注入（各路共用同一 expr）。
    requests = [
        AnnSearchRequest(
            data=[dense_vec],
            anns_field="dense_vector",
            param={"metric_type": metric_type},
            limit=limit,
            expr=expr,
        ),
        AnnSearchRequest(
            data=[sparse_vec],
            anns_field="sparse_vector",
            param={"metric_type": SPARSE_METRIC_TYPE},
            limit=limit,
            expr=expr,
        ),
    ]
    # bm25_enabled：查询文本与字段名都给出时才追加第三路（否则保持两路）。
    bm25_enabled = bool(bm25_query and bm25_query.strip() and bm25_field)
    if bm25_enabled:
        requests.append(
            AnnSearchRequest(
                data=[bm25_query],
                anns_field=bm25_field,
                param={"metric_type": BM25_METRIC_TYPE},
                limit=limit,
                expr=expr,
            )
        )

    ranker = make_fusion_ranker(
        fusion_strategy,
        dense_weight,
        sparse_weight,
        rrf_k,
        bm25_weight=bm25_weight if bm25_enabled else None,
    )
    search_results = client.hybrid_search(
        collection_name=collection_name,
        reqs=requests,
        ranker=ranker,
        limit=limit,
        output_fields=output_fields,
        consistency_level=MILVUS_READ_CONSISTENCY_LEVEL,
    )
    hits = []
    # merged_result：hybrid_search 返回 List[List[dict]]（外层每项一个
    # 查询），本服务每次只发一个查询，取第一组。
    merged_result = search_results[0] if isinstance(search_results, list) else []
    for hit in merged_result:
        # hit 为 dict：主键字段名（id）、distance（融合分）、entity（输出
        # 字段字典）；entity 缺失时以空字典兜底，保持上层结构稳定。
        hits.append(
            {
                "id": hit["id"],
                "score": hit["distance"],
                "entity": hit.get("entity") or {},
            }
        )
    return hits


def collect_path_hits(
    client,
    collection_name: str,
    dense_vec: list[float],
    sparse_vec: dict[int, float],
    limit: int,
    expr: str | None,
    metric_type: str,
    bm25_query: str | None = None,
    bm25_field: str = "",
) -> dict[str, list[dict]]:
    """分别执行各路单路检索，返回各路召回明细（供 trace 观测）。

    混合检索（``hybrid_search``）只返回融合结果；分路明细由各路独立的
    ``search`` 获取，用于分析各路召回贡献与调参归因。只取主键与原始分数，
    不请求输出字段以减小开销。启用 BM25 时多返回一路 ``bm25``。

    Args:
        client: 已连接的 MilvusClient 实例或测试替身。
        collection_name: 目标集合名。
        dense_vec: 查询的稠密向量。
        sparse_vec: ``{词元索引: 权重}`` 格式的查询稀疏向量。
        limit: 每路召回数量上限（与融合检索的 limit 一致）。
        expr: 可选的 Milvus 标量过滤表达式（各路共用以保证口径一致）。
        metric_type: 稠密向量度量方式。
        bm25_query: 可选 BM25 第三路的原始查询文本；为空或未给 ``bm25_field`` 时不采集。
        bm25_field: BM25 稀疏向量字段名。
    Returns:
        ``{"dense": [...], "sparse": [...]}``（启用 BM25 时多一项 ``bm25``），
        每个元素为按路内排名排序的 ``{"id": 主键, "score": 原始分数}``。
    Raises:
        Exception: Milvus 单路检索失败时透传客户端异常。
    """
    # path_specs：路径名、查询数据、向量字段与检索参数（稀疏固定 IP、BM25 固定 BM25）。
    path_specs = [
        ("dense", [dense_vec], "dense_vector", {"metric_type": metric_type}),
        ("sparse", [sparse_vec], "sparse_vector", {"metric_type": SPARSE_METRIC_TYPE}),
    ]
    if bm25_query and bm25_query.strip() and bm25_field:
        path_specs.append(("bm25", [bm25_query], bm25_field, {"metric_type": BM25_METRIC_TYPE}))
    paths: dict[str, list[dict]] = {}
    for path_name, data, anns_field, search_params in path_specs:
        raw_results = client.search(
            collection_name=collection_name,
            data=data,
            anns_field=anns_field,
            search_params=search_params,
            limit=limit,
            filter=expr or "",
            consistency_level=MILVUS_READ_CONSISTENCY_LEVEL,
        )
        paths[path_name] = [
            {"id": hit["id"], "score": hit["distance"]}
            for hit in (raw_results[0] if raw_results else [])
        ]
    return paths


# ===========三、模块调试入口==========
if __name__ == "__main__":
    # 归一化样例：正分压到 0~1（最高分记 1.0）、负分截零、全零与空列表返回全 0。
    print(normalize_scores([2.0, -1.0, 1.0]))  # → [1.0, 0.0, 0.5]
    print(normalize_scores([0.0, 0.0]))  # → [0.0, 0.0]
    print(normalize_scores([]))  # → []
    # 融合器样例：rrf 策略返回 RRFRanker，其余值（含 weighted）返回加权融合器。
    print(make_fusion_ranker("rrf", 0.7, 0.3, 60))
    print(make_fusion_ranker("weighted", 0.7, 0.3, 60))
