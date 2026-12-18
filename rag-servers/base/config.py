"""读取并解析 RAG 服务配置。

主要 Input：INI 配置文件路径。
主要 Output：包含日志、存储、模型服务和检索参数的 ``Config`` 实例。

初始化即校验（fail-fast）：枚举型与数值型调参项在 ``__init__`` 末尾统一
校验，非法值直接抛 ``ValueError``，避免拼错的策略名被静默回退成默认值、
让调参实验得出错误结论。稠密索引已固定 AUTOINDEX、稀疏索引固定
SPARSE_INVERTED_INDEX + IP，无索引家族调参项；``metric_type`` 的合法取值
（IP/COSINE/L2）在本模块校验，本体元数据侧（``[ontology]`` 段）复用
同一份枚举常量。
"""

import configparser
import os

from dotenv import load_dotenv

from base.config_constants import (
    DEFAULT_CONFIG_PATH,
    DOTENV_PATH,
    PROJECT_ROOT,
    VALID_METRIC_TYPES,
)
from base.api_keys import parse_api_keys
from base.ontology_config import (
    OntologyConfig as OntologyConfig,
    parse_indexed_element_types as parse_indexed_element_types,
    parse_project_ids as parse_project_ids,
)


# ===========一、配置路径==========
# 路径与度量枚举常量来自 base.config_constants（供 Config 与 OntologyConfig 共用）。
# 敏感配置环境变量名：避免在配置文件和代码中保存凭据。
MINIO_ACCESS_KEY_ENV = "RAG_MINIO_ACCESS_KEY"
MINIO_SECRET_KEY_ENV = "RAG_MINIO_SECRET_KEY"
ARK_API_KEY_ENV = "RAG_ARK_API_KEY"
LLM_API_KEY_ENV = "RAG_LLM_API_KEY"
# EMBEDDING_API_KEY_ENV：向量模型鉴权密钥环境变量名。
EMBEDDING_API_KEY_ENV = "RAG_EMBEDDING_API_KEY"
# ADMIN_API_KEY_ENV：内部管理接口 Bearer 密钥（api/admin.py 校验）。
ADMIN_API_KEY_ENV = "RAG_ADMIN_API_KEY"
# SEARCH_API_KEY_ENV：HTTP 检索端点只读 Bearer 密钥（仅从环境变量读取）。
SEARCH_API_KEY_ENV = "RAG_SEARCH_API_KEY"
# API_KEYS_ENV：多 API Key 配置（JSON 数组，/v1 知识库引擎鉴权）。
API_KEYS_ENV = "RAG_API_KEYS"

# ===========一 A、枚举合法取值==========
# VALID_FUSION_STRATEGIES：[retrieval] fusion_strategy 合法取值。
VALID_FUSION_STRATEGIES = ("weighted", "rrf")
# VALID_SPLIT_STRATEGIES：[retrieval] parent_split_strategy 合法取值。
VALID_SPLIT_STRATEGIES = ("semantic", "recursive")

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
            "milvus", "database_name", fallback="text_rag"
        )
        self.MILVUS_COLLECTION_NAME = self.cf.get(
            "milvus", "collection_name", fallback="chunks"
        )
        # DOCUMENT_LEDGER_COLLECTION_NAME：文档库账本在 Milvus 中的集合名
        # （每份文档一行：状态 / ETag 指纹 / 分块数 / 错误信息；知识库登记行
        # 同集合，用 kind 区分；集合带占位向量字段，不参与检索）。
        self.DOCUMENT_LEDGER_COLLECTION_NAME = self.cf.get(
            "milvus", "document_ledger_collection_name", fallback="ledger"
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

        #   4. 同步配置
        # SYNC_*：轮询间隔和同步开关。
        self.SYNC_POLL_INTERVAL = self.cf.getint("sync", "poll_interval", fallback=30)
        self.SYNC_ENABLED = self.cf.getboolean("sync", "enabled", fallback=True)

        #   5. 模型服务配置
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
        # EMBEDDING_QUERY_CACHE_SIZE：查询编码 LRU 缓存条数上限（仅缓存
        # 单条文本（查询）编码；0=禁用；批量写入不缓存）。
        self.EMBEDDING_QUERY_CACHE_SIZE = self.cf.getint(
            "embedding", "query_cache_size", fallback=256
        )

        #   6. OCR 引擎配置（豆包视觉模型，项目唯一 OCR 引擎）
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

        #   7. 检索配置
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

        #   7a. 向量度量 / 粗排融合（调参项）
        # METRIC_TYPE：稠密向量度量方式 L2/IP/COSINE（向量客户端已做 L2 归一化，建议 IP）；
        # 稠密索引固定 AUTOINDEX（metric 即此值），稀疏索引固定 SPARSE_INVERTED_INDEX + IP。
        self.METRIC_TYPE = (
            self.cf.get("retrieval", "metric_type", fallback="IP").strip().upper()
        )
        # FUSION_STRATEGY：粗排融合策略，默认 rrf=倒数排名融合（官方推荐：
        # 没有特别侧重某一路时用 RRF，两路分数尺度不可比时更稳）；
        # weighted=加权分数融合可切回（dense/sparse 权重仅 weighted 生效）。
        self.FUSION_STRATEGY = (
            self.cf.get("retrieval", "fusion_strategy", fallback="rrf")
            .strip()
            .lower()
        )
        # RRF_K：RRF 融合平滑常数，越大越偏多路共同命中（加权策略忽略）。
        self.RRF_K = self.cf.getint("retrieval", "rrf_k", fallback=60)
        self.DENSE_WEIGHT = self.cf.getfloat("retrieval", "dense_weight", fallback=1.0)
        self.SPARSE_WEIGHT = self.cf.getfloat(
            "retrieval", "sparse_weight", fallback=0.7
        )
        # RETRIEVAL_TRACE_FILE：检索过程 trace 的 JSONL 追加文件；留空时只写
        # 应用日志中的 retrieval_trace 行。相对路径按项目根解析。
        trace_file = self.cf.get("retrieval", "trace_file", fallback="").strip()
        self.RETRIEVAL_TRACE_FILE = (
            os.path.join(PROJECT_ROOT, trace_file) if trace_file else ""
        )

        #   8. 通用 LLM 客户端配置（OpenAI 兼容 Chat Completions 接口；
        #      评估裁判缺省回退此段配置）
        # LLM_BASE_URL：服务根地址（不含 /chat/completions）。
        self.LLM_BASE_URL = self.cf.get(
            "llm",
            "base_url",
            fallback="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        # LLM_MODEL：对话模型名称。
        self.LLM_MODEL = self.cf.get("llm", "model", fallback="qwen-plus")
        # LLM_API_KEY：鉴权 Key（环境变量优先于配置文件）；两者皆空时
        # 回退复用火山方舟账号级 ARK_API_KEY——评估裁判缺省回退与 OCR
        # 豆包视觉同属方舟平台，Key 不区分接入点。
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
        # LLM_TEMPERATURE：采样温度（低温度保证输出稳定）。
        self.LLM_TEMPERATURE = self.cf.getfloat("llm", "temperature", fallback=0.1)
        # LLM_TIMEOUT_SECONDS：单次补全请求超时（秒）。
        self.LLM_TIMEOUT_SECONDS = self.cf.getint("llm", "timeout_seconds", fallback=30)

        #   9. 应用配置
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
        # SEARCH_API_KEY：检索端点只读 Bearer 密钥；为空时检索端点回退复用
        # ADMIN_API_KEY（兼容既有调用方）。配置后检索方无需持有管理密钥。
        self.SEARCH_API_KEY = os.getenv(SEARCH_API_KEY_ENV, "")
        # MAX_UPLOAD_MB：单文档上传大小上限（MB）；超出返回 413 且不落存储。
        self.MAX_UPLOAD_MB = self.cf.getint("app", "max_upload_mb", fallback=50)
        # SEARCH_RATE_LIMIT_PER_MINUTE：单进程滑动窗口限流（每调用方每分钟
        # 请求数；0=关闭）。多副本部署应在网关或共享存储层限流。
        self.SEARCH_RATE_LIMIT_PER_MINUTE = self.cf.getint(
            "app", "search_rate_limit_per_minute", fallback=0
        )
        # API_KEYS：/v1 多租户 API Key 配置（环境变量 JSON；配置期 fail-fast）。
        self.API_KEYS = parse_api_keys(os.getenv(API_KEYS_ENV, ""))
        #   10. RAGAS 离线评估配置（rag_evaluate，设计文档 §9）
        # EVAL_REPORT_DIR：评估报告 JSON 输出目录（绝对路径）。
        eval_report_dir = self.cf.get("eval", "report_dir", fallback="logs/eval")
        self.EVAL_REPORT_DIR = os.path.join(PROJECT_ROOT, eval_report_dir)
        # EVAL_MAX_RECORDS：单次评估集记录数上限（LLM 裁判按记录×指标计费）。
        self.EVAL_MAX_RECORDS = self.cf.getint("eval", "max_records", fallback=200)
        # EVAL_LLM_*：评估裁判 LLM（LLM-as-judge），独立配置在 [eval]——
        # base_url / api_key 留空时回退复用 [llm] 已解析值（含方舟账号级
        # Key 回退链），model 必填。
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
            ("metric_type", self.METRIC_TYPE, VALID_METRIC_TYPES),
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
            ("rrf_k", self.RRF_K),
            ("parent_chunk_size", self.PARENT_CHUNK_SIZE),
            ("child_chunk_size", self.CHILD_CHUNK_SIZE),
            ("embedding timeout_seconds", self.EMBEDDING_TIMEOUT_SECONDS),
            ("embedding max_workers", self.EMBEDDING_MAX_WORKERS),
            ("eval max_records", self.EVAL_MAX_RECORDS),
            ("eval max_workers", self.EVAL_MAX_WORKERS),
            ("eval max_retries", self.EVAL_MAX_RETRIES),
            ("eval timeout", self.EVAL_TIMEOUT),
            ("app max_upload_mb", self.MAX_UPLOAD_MB),
        )
        for field, value in positive_items:
            if value <= 0:
                violations.append(f"{field}={value} 必须为正数")

        if self.EVAL_MAX_WAIT < 0:
            violations.append(f"eval max_wait={self.EVAL_MAX_WAIT} 不可为负")

        if self.SEARCH_RATE_LIMIT_PER_MINUTE < 0:
            violations.append(
                "app search_rate_limit_per_minute="
                f"{self.SEARCH_RATE_LIMIT_PER_MINUTE} 不可为负"
            )

        # query_cache_size 允许 0（禁用缓存），仅拒绝负数。
        if self.EMBEDDING_QUERY_CACHE_SIZE < 0:
            violations.append(
                f"embedding query_cache_size={self.EMBEDDING_QUERY_CACHE_SIZE} 不可为负"
            )

        if self.EMBEDDING_DIMENSIONS < 0:
            violations.append(
                f"embedding dimensions={self.EMBEDDING_DIMENSIONS} 必须为正数"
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
