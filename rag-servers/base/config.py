"""读取并解析 RAG 服务配置。

主要 Input：INI 配置文件路径。
主要 Output：包含日志、存储、模型服务和检索参数的 ``Config`` 实例。

初始化即校验（fail-fast）：枚举型与数值型调参项在 ``__init__`` 末尾统一
校验，非法值直接抛 ``ValueError``，避免拼错的策略名被静默回退成默认值、
让调参实验得出错误结论。稠密索引类型/度量方式及 PQ、HNSW 专属参数的
合法区间属 Milvus 事实，由 ``core/vector_schema.validate_dense_params``
在存储层启动时校验（依赖方向：core → base，本模块不反向引用）。
"""

import configparser
import os

from dotenv import load_dotenv


# ===========一、配置路径==========
# PROJECT_ROOT：项目根目录（rag-servers）。
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# DEFAULT_CONFIG_PATH：默认配置文件路径。
DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.ini")
# DOTENV_PATH：敏感凭据文件路径（.env，不提交版本库）。
DOTENV_PATH = os.path.join(PROJECT_ROOT, ".env")
# 敏感配置环境变量名：避免在配置文件和代码中保存凭据。
MINIO_ACCESS_KEY_ENV = "RAG_MINIO_ACCESS_KEY"
MINIO_SECRET_KEY_ENV = "RAG_MINIO_SECRET_KEY"
PG_PASSWORD_ENV = "RAG_PG_PASSWORD"
ARK_API_KEY_ENV = "RAG_ARK_API_KEY"
LLM_API_KEY_ENV = "RAG_LLM_API_KEY"
# EMBEDDING_API_KEY_ENV：向量模型鉴权密钥环境变量名。
EMBEDDING_API_KEY_ENV = "RAG_EMBEDDING_API_KEY"
# ADMIN_API_KEY_ENV：内部管理接口 Bearer 密钥（api/admin.py 校验）。
ADMIN_API_KEY_ENV = "RAG_ADMIN_API_KEY"

# ===========一 A、枚举合法取值==========
# VALID_FUSION_STRATEGIES：[retrieval] fusion_strategy 合法取值。
VALID_FUSION_STRATEGIES = ("weighted", "rrf")
# VALID_SPLIT_STRATEGIES：[retrieval] parent_split_strategy 合法取值。
VALID_SPLIT_STRATEGIES = ("semantic", "recursive")
# VALID_MISMATCH_ACTIONS：[retrieval] index_mismatch_action 合法取值。
# fail_fast=存量索引与配置不一致时拒绝提供服务（默认，安全）；
# use_existing=按存量索引真实类型/度量构造查询参数，服务不中断（调参期用）。
VALID_MISMATCH_ACTIONS = ("fail_fast", "use_existing")
# VALID_MCP_TRANSPORTS：[mcp] transport 合法取值（mcp_server.py 启动方式）。
VALID_MCP_TRANSPORTS = ("stdio", "sse", "streamable-http")

# 模块导入即加载 .env：真实环境变量优先于 .env（可临时覆盖）。
load_dotenv(DOTENV_PATH, override=False)


# ===========二、配置解析==========
class Config:
    """集中管理 RAG 服务配置。

    Input:
        config_file: INI 配置文件路径，默认读取项目根目录的 ``config.ini``。
    Return:
        初始化后通过大写实例属性提供服务连接参数与检索参数。
    """

    def __init__(self, config_file: str = DEFAULT_CONFIG_PATH) -> None:
        """读取配置文件并初始化全部配置字段。

        Args:
            config_file: 待读取的 INI 配置文件路径。
        Returns:
            None。
        """
        # cf：配置解析器，保留原始配置以支持读取扩展字段。
        self.cf = configparser.ConfigParser()
        self.cf.read(config_file, encoding="utf-8")

        #   1. 日志配置
        # LOG_FILE：应用日志文件的绝对路径。
        log_file = self.cf.get("logger", "log_file", fallback="logs/app.log")
        self.LOG_FILE = os.path.join(PROJECT_ROOT, log_file)

        #   2. Milvus 配置
        # MILVUS_*：Milvus 地址、端口、数据库名和集合名。
        self.MILVUS_HOST = self.cf.get("milvus", "host", fallback="127.0.0.1")
        self.MILVUS_PORT = self.cf.get("milvus", "port", fallback="19530")
        self.MILVUS_DATABASE_NAME = self.cf.get(
            "milvus", "database_name", fallback="rag"
        )
        self.MILVUS_COLLECTION_NAME = self.cf.get(
            "milvus", "collection_name", fallback="rag_chunks"
        )

        #   3. MinIO 配置
        # MINIO_*：对象存储连接、桶和默认知识库配置。
        self.MINIO_ENDPOINT = self.cf.get(
            "minio", "endpoint", fallback="192.168.1.150:19000"
        )
        self.MINIO_ACCESS_KEY = os.getenv(
            MINIO_ACCESS_KEY_ENV,
            self.cf.get("minio", "access_key", fallback=""),
        )
        self.MINIO_SECRET_KEY = os.getenv(
            MINIO_SECRET_KEY_ENV,
            self.cf.get("minio", "secret_key", fallback=""),
        )
        self.MINIO_SECURE = self.cf.getboolean("minio", "secure", fallback=False)
        self.MINIO_BUCKET = self.cf.get("minio", "bucket", fallback="rag-docs")
        self.DEFAULT_KNOWLEDGE_ID = self.cf.get(
            "minio", "default_knowledge_id", fallback="kb-supplychain-001"
        )

        #   4. PostgreSQL 配置
        # PG_*：元数据账本的连接参数。
        self.PG_HOST = self.cf.get("postgres", "host", fallback="192.168.1.150")
        self.PG_PORT = self.cf.getint("postgres", "port", fallback=5432)
        self.PG_USER = self.cf.get("postgres", "user", fallback="postgres")
        self.PG_PASSWORD = os.getenv(
            PG_PASSWORD_ENV,
            self.cf.get("postgres", "password", fallback=""),
        )
        self.PG_DATABASE = self.cf.get("postgres", "database", fallback="rag_meta")

        #   5. 同步配置
        # SYNC_*：轮询间隔和同步开关。
        self.SYNC_POLL_INTERVAL = self.cf.getint("sync", "poll_interval", fallback=30)
        self.SYNC_ENABLED = self.cf.getboolean("sync", "enabled", fallback=True)

        #   6. 模型服务配置
        # EMBEDDING_MODEL：向量模型 ID（必填；为空时由向量客户端构造校验报错）。
        self.EMBEDDING_MODEL = self.cf.get("embedding", "model", fallback="").strip()
        # EMBEDDING_BASE_URL：向量模型 API 地址（必填；同上）。
        self.EMBEDDING_BASE_URL = self.cf.get(
            "embedding", "base_url", fallback=""
        ).strip()
        # EMBEDDING_DIMENSIONS：稠密向量输出维度（0 表示未配置，由客户端校验）。
        self.EMBEDDING_DIMENSIONS = self.cf.getint(
            "embedding", "dimensions", fallback=0
        )
        # EMBEDDING_TIMEOUT_SECONDS：单次向量请求超时（秒）。
        self.EMBEDDING_TIMEOUT_SECONDS = self.cf.getint(
            "embedding", "timeout_seconds", fallback=60
        )
        # EMBEDDING_MAX_WORKERS：批量编码并发请求数。
        self.EMBEDDING_MAX_WORKERS = self.cf.getint(
            "embedding", "max_workers", fallback=8
        )

        # RERANK_URL：重排序服务地址。
        self.RERANK_URL = self.cf.get(
            "rerank", "rerank_url", fallback="http://192.168.1.91:8082/rerank"
        )
        # RERANK_TIMEOUT_SECONDS：重排服务单次请求超时（秒）。
        self.RERANK_TIMEOUT_SECONDS = self.cf.getint(
            "rerank", "timeout_seconds", fallback=30
        )

        #   7. OCR 引擎配置（豆包视觉模型，项目唯一 OCR 引擎）
        # ARK_ENDPOINT：火山方舟推理接入点（豆包视觉模型）。
        self.ARK_ENDPOINT = self.cf.get("ocr", "ark_endpoint", fallback="")
        # ARK_BASE_URL：火山方舟 API 地址。
        self.ARK_BASE_URL = self.cf.get(
            "ocr", "ark_base_url", fallback="https://ark.cn-beijing.volces.com/api/v3"
        )
        # ARK_TIMEOUT_SECONDS：单页 VLM OCR 请求超时（秒）。
        self.ARK_TIMEOUT_SECONDS = self.cf.getint("ocr", "timeout_seconds", fallback=90)
        # ARK_API_KEY：火山方舟 API Key（环境变量优先于配置文件）。
        self.ARK_API_KEY = os.getenv(
            ARK_API_KEY_ENV,
            self.cf.get("ocr", "api_key", fallback=""),
        )

        #   8. 检索配置
        # 分块大小、重叠长度、召回数量、权重和 Milvus 索引参数。
        self.PARENT_CHUNK_SIZE = self.cf.getint(
            "retrieval", "parent_chunk_size", fallback=1200
        )
        self.CHILD_CHUNK_SIZE = self.cf.getint(
            "retrieval", "child_chunk_size", fallback=300
        )
        self.PARENT_OVERLAP = self.cf.getint(
            "retrieval", "parent_overlap", fallback=150
        )
        self.CHILD_OVERLAP = self.cf.getint("retrieval", "child_overlap", fallback=50)
        # PARENT_SPLIT_STRATEGY：父块切分策略（semantic=语义+递归兜底，recursive=纯递归）。
        self.PARENT_SPLIT_STRATEGY = (
            self.cf.get("retrieval", "parent_split_strategy", fallback="semantic")
            .strip()
            .lower()
        )
        self.RETRIEVAL_K = self.cf.getint("retrieval", "retrieval_k", fallback=3)
        self.RECALL_RATIO = self.cf.getint("retrieval", "recall_ratio", fallback=3)
        # MAX_SUB_QUERIES：子查询策略的最大子问题数（与提示词约定一致）。
        self.MAX_SUB_QUERIES = self.cf.getint(
            "retrieval", "max_sub_queries", fallback=3
        )

        #   7a. 向量度量 / 索引类型 / 粗排融合（调参项）
        # METRIC_TYPE：稠密向量度量方式 L2/IP/COSINE（向量客户端已做 L2 归一化，建议 IP）。
        self.METRIC_TYPE = (
            self.cf.get("retrieval", "metric_type", fallback="IP").strip().upper()
        )
        # DENSE_INDEX_TYPE：FLAT/IVF_FLAT/IVF_SQ8/IVF_PQ/HNSW。
        self.DENSE_INDEX_TYPE = (
            self.cf.get("retrieval", "dense_index_type", fallback="IVF_SQ8")
            .strip()
            .upper()
        )
        # PQ_M/PQ_BITS：仅 IVF_PQ 使用；PQ_M 必须整除稠密向量维度。
        self.PQ_M = self.cf.getint("retrieval", "pq_m", fallback=32)
        self.PQ_BITS = self.cf.getint("retrieval", "pq_bits", fallback=8)
        # HNSW_*：仅 HNSW 使用——建图连接数、建图候选队列、查询候选队列。
        self.HNSW_M = self.cf.getint("retrieval", "hnsw_m", fallback=16)
        self.HNSW_EF_CONSTRUCTION = self.cf.getint(
            "retrieval", "hnsw_ef_construction", fallback=200
        )
        self.HNSW_EF = self.cf.getint("retrieval", "hnsw_ef", fallback=128)
        # FUSION_STRATEGY：粗排融合策略 weighted=加权分数融合 / rrf=倒数排名融合。
        self.FUSION_STRATEGY = (
            self.cf.get("retrieval", "fusion_strategy", fallback="weighted")
            .strip()
            .lower()
        )
        # RRF_K：RRF 融合平滑常数，越大越偏多路共同命中（加权策略忽略）。
        self.RRF_K = self.cf.getint("retrieval", "rrf_k", fallback=60)
        self.DENSE_WEIGHT = self.cf.getfloat("retrieval", "dense_weight", fallback=1.0)
        self.SPARSE_WEIGHT = self.cf.getfloat(
            "retrieval", "sparse_weight", fallback=0.7
        )
        self.NPROBE = self.cf.getint("retrieval", "nprobe", fallback=2)
        self.NLIST = self.cf.getint("retrieval", "nlist", fallback=10)
        # IVF_AUTO：true=按实体规模动态计算 nlist/nprobe；false=用上方手动值。
        self.IVF_AUTO = self.cf.getboolean("retrieval", "ivf_auto", fallback=True)
        # IVF 动态规则参数（ivf_auto=true 生效）：nlist≈scale×√N，
        # 每簇至少 points_per_list 个点，nlist 硬顶 max_nlist，
        # nprobe≈nprobe_ratio×nlist。
        self.IVF_LIST_SCALE = self.cf.getfloat(
            "retrieval", "ivf_list_scale", fallback=4.0
        )
        self.IVF_POINTS_PER_LIST = self.cf.getint(
            "retrieval", "ivf_points_per_list", fallback=10
        )
        self.IVF_MAX_NLIST = self.cf.getint("retrieval", "ivf_max_nlist", fallback=4096)
        self.NPROBE_RATIO = self.cf.getfloat("retrieval", "nprobe_ratio", fallback=0.15)
        # IVF_STALE_FACTOR：存量 nlist 与推荐值偏差超过该倍数时告警。
        self.IVF_STALE_FACTOR = self.cf.getint(
            "retrieval", "ivf_stale_factor", fallback=3
        )
        # NPROBE_CACHE_SECONDS：查询期动态 nprobe 的缓存时长（秒）。
        self.NPROBE_CACHE_SECONDS = self.cf.getint(
            "retrieval", "nprobe_cache_seconds", fallback=60
        )
        # INDEX_MISMATCH_ACTION：存量稠密索引与配置不一致时的处置策略。
        self.INDEX_MISMATCH_ACTION = (
            self.cf.get("retrieval", "index_mismatch_action", fallback="fail_fast")
            .strip()
            .lower()
        )
        # QUERY_REWRITE_STRATEGY：查询改写策略开关（设计文档 §7.2）；
        # false 时跳过 LLM 策略选择，恒走直接检索。
        self.QUERY_REWRITE_STRATEGY = self.cf.getboolean(
            "retrieval", "query_rewrite_strategy", fallback=True
        )

        #   9. 查询改写 LLM 配置（OpenAI 兼容 Chat Completions 接口）
        # LLM_BASE_URL：服务根地址（不含 /chat/completions）。
        self.LLM_BASE_URL = self.cf.get(
            "llm",
            "base_url",
            fallback="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        # LLM_MODEL：对话模型名称。
        self.LLM_MODEL = self.cf.get("llm", "model", fallback="qwen-plus")
        # LLM_API_KEY：鉴权 Key（环境变量优先于配置文件）；两者皆空时
        # 回退复用火山方舟账号级 ARK_API_KEY——查询改写接入点与 OCR 豆包
        # 视觉同属方舟平台，Key 不区分接入点。
        self.LLM_API_KEY = (
            os.getenv(
                LLM_API_KEY_ENV,
                self.cf.get("llm", "api_key", fallback=""),
            )
            or self.ARK_API_KEY
        )
        # EMBEDDING_API_KEY：向量模型鉴权 Key（环境变量优先于配置文件）；
        # 两者皆空时回退复用火山方舟账号级 ARK_API_KEY（豆包向量同属方舟平台）。
        self.EMBEDDING_API_KEY = (
            os.getenv(
                EMBEDDING_API_KEY_ENV,
                self.cf.get("embedding", "api_key", fallback=""),
            )
            or self.ARK_API_KEY
        )
        # LLM_TEMPERATURE：采样温度（改写类任务用低温度保证输出稳定）。
        self.LLM_TEMPERATURE = self.cf.getfloat("llm", "temperature", fallback=0.1)
        # LLM_TIMEOUT_SECONDS：单次补全请求超时（秒）。
        self.LLM_TIMEOUT_SECONDS = self.cf.getint("llm", "timeout_seconds", fallback=30)

        #   10. 应用配置
        # APP_HOST：服务监听地址（api/admin.py 启动参数读取）。
        self.APP_HOST = self.cf.get("app", "host", fallback="0.0.0.0")
        # ADMIN_PORT：内部管理服务监听端口（api/admin.py，独立部署暴露）。
        self.ADMIN_PORT = self.cf.getint("app", "admin_port", fallback=8001)
        # ADMIN_API_KEY：内部管理接口 Bearer 密钥（环境变量优先于配置文件；
        # 为空时 api 层 fail-closed，拒绝所有 /api/* 请求并提示补配）。
        self.ADMIN_API_KEY = os.getenv(
            ADMIN_API_KEY_ENV,
            self.cf.get("app", "admin_api_key", fallback=""),
        )
        #   12. MCP 门面配置（mcp_server.py）
        # MCP_TRANSPORT：stdio=本地 IDE/Cursor；sse=Dify「工具 → MCP」
        # （/sse 端点）；streamable-http=新协议（/mcp 端点）。
        self.MCP_TRANSPORT = (
            self.cf.get("mcp", "transport", fallback="sse").strip().lower()
        )
        self.MCP_HOST = self.cf.get("mcp", "host", fallback="0.0.0.0")
        # MCP_PORT：SSE/HTTP 传输监听端口（stdio 不占端口；避开 [app] 8000）。
        self.MCP_PORT = self.cf.getint("mcp", "port", fallback=8800)

        #   13. RAGAS 离线评估配置（rag_evaluate，设计文档 §9）
        # EVAL_REPORT_DIR：评估报告 JSON 输出目录（绝对路径）。
        eval_report_dir = self.cf.get("eval", "report_dir", fallback="logs/eval")
        self.EVAL_REPORT_DIR = os.path.join(PROJECT_ROOT, eval_report_dir)
        # EVAL_MAX_RECORDS：单次评估集记录数上限（LLM 裁判按记录×指标计费）。
        self.EVAL_MAX_RECORDS = self.cf.getint("eval", "max_records", fallback=200)
        # EVAL_LLM_*：评估裁判 LLM（LLM-as-judge），与 [llm] 查询改写模型
        # 分开——base_url / api_key 留空时回退复用 [llm] 已解析值（含方舟
        # 账号级 Key 回退链），model 必填方舟接入点。
        self.EVAL_LLM_BASE_URL = (
            self.cf.get("eval", "llm_base_url", fallback="").strip()
            or self.LLM_BASE_URL
        )
        self.EVAL_LLM_MODEL = (
            self.cf.get("eval", "llm_model", fallback="").strip()
            or self.LLM_MODEL
        )
        self.EVAL_LLM_API_KEY = (
            os.getenv(LLM_API_KEY_ENV, self.cf.get("eval", "api_key", fallback=""))
            or self.LLM_API_KEY
        )
        # EVAL_MAX_WORKERS / EVAL_MAX_RETRIES / EVAL_MAX_WAIT / EVAL_TIMEOUT：
        # 透传 ragas RunConfig——并发协程上限、任务失败重试次数、重试退避
        # 上限（秒）与整体任务超时（秒）。
        self.EVAL_MAX_WORKERS = self.cf.getint("eval", "max_workers", fallback=4)
        self.EVAL_MAX_RETRIES = self.cf.getint("eval", "max_retries", fallback=10)
        self.EVAL_MAX_WAIT = self.cf.getint("eval", "max_wait", fallback=60)
        self.EVAL_TIMEOUT = self.cf.getint("eval", "timeout", fallback=1800)

        #   11. 调参项合法性校验（非法值直接抛错，不静默回退）
        self._validate()

    # ===========二 A、配置校验==========
    def _validate(self) -> None:
        """校验枚举型与数值型调参项，非法即抛错。

        Returns:
            None。
        Raises:
            ValueError: 任一调参项取值非法时抛出，消息含字段名与合法范围。
        """
        # violations：全部不合法项，一次性报出便于批量修正。
        violations: list[str] = []
        self._check_enums(violations)
        self._check_numbers(violations)
        if violations:
            raise ValueError(
                "config.ini 配置非法，请修正后重启：\n- " + "\n- ".join(violations)
            )

    def _check_enums(self, violations: list[str]) -> None:
        """收集枚举型配置项的非法取值。

        Args:
            violations: 累积违规描述的列表（原地追加）。
        Returns:
            None。
        """
        enum_items = (
            ("fusion_strategy", self.FUSION_STRATEGY, VALID_FUSION_STRATEGIES),
            (
                "parent_split_strategy",
                self.PARENT_SPLIT_STRATEGY,
                VALID_SPLIT_STRATEGIES,
            ),
            (
                "index_mismatch_action",
                self.INDEX_MISMATCH_ACTION,
                VALID_MISMATCH_ACTIONS,
            ),
            ("mcp transport", self.MCP_TRANSPORT, VALID_MCP_TRANSPORTS),
        )
        for field, value, allowed in enum_items:
            if value not in allowed:
                violations.append(
                    f"[retrieval] {field}={value!r} 非法，可选：{allowed}"
                )

    def _check_numbers(self, violations: list[str]) -> None:
        """收集数值型配置项的非法取值。

        Args:
            violations: 累积违规描述的列表（原地追加）。
        Returns:
            None。
        """
        positive_items = (
            ("retrieval_k", self.RETRIEVAL_K),
            ("recall_ratio", self.RECALL_RATIO),
            ("max_sub_queries", self.MAX_SUB_QUERIES),
            ("rrf_k", self.RRF_K),
            ("ivf_list_scale", self.IVF_LIST_SCALE),
            ("ivf_points_per_list", self.IVF_POINTS_PER_LIST),
            ("ivf_max_nlist", self.IVF_MAX_NLIST),
            ("parent_chunk_size", self.PARENT_CHUNK_SIZE),
            ("child_chunk_size", self.CHILD_CHUNK_SIZE),
            ("rerank timeout_seconds", self.RERANK_TIMEOUT_SECONDS),
            ("embedding timeout_seconds", self.EMBEDDING_TIMEOUT_SECONDS),
            ("embedding max_workers", self.EMBEDDING_MAX_WORKERS),
            ("mcp port", self.MCP_PORT),
            ("eval max_records", self.EVAL_MAX_RECORDS),
            ("eval max_workers", self.EVAL_MAX_WORKERS),
            ("eval max_retries", self.EVAL_MAX_RETRIES),
            ("eval timeout", self.EVAL_TIMEOUT),
        )
        for field, value in positive_items:
            if value <= 0:
                violations.append(f"{field}={value} 必须为正数")

        if self.EVAL_MAX_WAIT < 0:
            violations.append(f"eval max_wait={self.EVAL_MAX_WAIT} 不可为负")

        if self.EMBEDDING_DIMENSIONS < 0:
            violations.append(
                f"embedding dimensions={self.EMBEDDING_DIMENSIONS} 必须为正数"
            )

        if not 0 < self.NPROBE_RATIO <= 1:
            violations.append(f"nprobe_ratio={self.NPROBE_RATIO} 须落在 (0, 1]")
        if self.IVF_STALE_FACTOR < 2:
            violations.append(f"ivf_stale_factor={self.IVF_STALE_FACTOR} 须 ≥2")
        if self.NPROBE_CACHE_SECONDS < 0:
            violations.append(
                f"nprobe_cache_seconds={self.NPROBE_CACHE_SECONDS} 不可为负"
            )
        if self.DENSE_WEIGHT < 0 or self.SPARSE_WEIGHT < 0:
            violations.append("dense_weight / sparse_weight 不可为负")
        if self.DENSE_WEIGHT + self.SPARSE_WEIGHT <= 0:
            violations.append("dense_weight 与 sparse_weight 不可同时为 0")
        if self.PARENT_OVERLAP >= self.PARENT_CHUNK_SIZE:
            violations.append("parent_overlap 必须小于 parent_chunk_size")
        if self.CHILD_OVERLAP >= self.CHILD_CHUNK_SIZE:
            violations.append("child_overlap 必须小于 child_chunk_size")


# ===========三、模块调试入口==========
if __name__ == "__main__":
    # config：用于展示解析结果的配置实例，不输出密钥字段。
    config = Config()
    print("日志文件:", config.LOG_FILE)
    print(
        "Milvus:",
        config.MILVUS_HOST,
        config.MILVUS_PORT,
        config.MILVUS_COLLECTION_NAME,
    )
    print("向量模型:", config.EMBEDDING_MODEL, "维度:", config.EMBEDDING_DIMENSIONS)
    print("稠密/稀疏权重:", config.DENSE_WEIGHT, config.SPARSE_WEIGHT)
