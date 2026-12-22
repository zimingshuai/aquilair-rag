"""读取并解析 RAG 服务配置。

主要 Input：INI 配置文件路径。
主要 Output：包含日志、Milvus 连接、向量模型、检索融合参数与应用参数的
``Config`` 实例。

初始化即校验（fail-fast）：枚举型与数值型调参项在 ``__init__`` 末尾统一
校验，非法值直接抛 ``ValueError``，避免拼错的策略名被静默回退成默认值、
让调参实验得出错误结论。稠密索引已固定 AUTOINDEX、稀疏索引固定
SPARSE_INVERTED_INDEX + IP，无索引家族调参项；稠密度量 ``metric_type``
的合法取值（IP/COSINE/L2）在本体配置 ``OntologyConfig`` 内校验。
"""

import configparser
import os

from dotenv import load_dotenv

from base.config_constants import (
    DEFAULT_CONFIG_PATH,
    DOTENV_PATH,
    PROJECT_ROOT,
    VALID_METRIC_TYPES as VALID_METRIC_TYPES,
)
from base.api_keys import parse_api_keys
from base.ontology_config import (
    OntologyConfig as OntologyConfig,
    append_project_id_to_config as append_project_id_to_config,
    parse_indexed_element_types as parse_indexed_element_types,
    parse_project_ids as parse_project_ids,
    shared_ontology_config as shared_ontology_config,
)


# ===========一、配置路径与环境变量名==========
# 路径常量来自 base.config_constants（供 Config 与 OntologyConfig 共用）；度量枚举
# 在此再导出，供存储层等按 ``from base.config import VALID_METRIC_TYPES`` 引用。
# 敏感配置环境变量名：避免在配置文件和代码中保存凭据。
# ARK_API_KEY_ENV：火山方舟账号级密钥（向量模型的密钥留空时回退复用）。
ARK_API_KEY_ENV = "RAG_ARK_API_KEY"
# EMBEDDING_API_KEY_ENV：向量模型鉴权密钥环境变量名。
EMBEDDING_API_KEY_ENV = "RAG_EMBEDDING_API_KEY"
# ADMIN_API_KEY_ENV：内部管理接口 Bearer 密钥（api/admin.py 校验）。
ADMIN_API_KEY_ENV = "RAG_ADMIN_API_KEY"
# API_KEYS_ENV：按调用方 API Key 配置（JSON 数组，/v1 查询接口鉴权）。
API_KEYS_ENV = "RAG_API_KEYS"
# LOG_DIR_ENV：日志根目录覆盖（非敏感；非空时覆盖 [logger] log_dir，检索 trace
# JSONL 一并迁到该目录，用于评估/临时服务与生产日志隔离）。
LOG_DIR_ENV = "RAG_LOG_DIR"

# ===========一 A、枚举合法取值==========
# VALID_FUSION_STRATEGIES：[retrieval] fusion_strategy 合法取值。
VALID_FUSION_STRATEGIES = ("weighted", "rrf")
# VALID_LOG_LEVELS：日志级别合法取值（[logger] console_level / file_level）。
VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
# VALID_BOOLEAN_TEXTS：布尔配置项合法文本（[retrieval] trace_path_details）。
VALID_BOOLEAN_TEXTS = ("true", "false", "1", "0", "yes", "no", "on", "off")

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
        # LOG_DIR：日志根目录的绝对路径；运行期按本地日期在其下建
        # YYYY-MM-DD/ 子目录存放 app.log / access.log / audit.log。
        # log_dir_override：环境变量 RAG_LOG_DIR 非空时覆盖 [logger] log_dir
        # （相对路径仍按项目根解析）；未设置或为空白时取配置值。
        log_dir_override = os.getenv(LOG_DIR_ENV, "").strip()
        log_dir = log_dir_override or self.cf.get(
            "logger", "log_dir", fallback="logs"
        ).strip()
        self.LOG_DIR = os.path.join(PROJECT_ROOT, log_dir)
        # CONSOLE_LEVEL / FILE_LEVEL：终端输出级别与文件输出级别（大写）。
        self.CONSOLE_LEVEL = (
            self.cf.get("logger", "console_level", fallback="INFO").strip().upper()
        )
        self.FILE_LEVEL = (
            self.cf.get("logger", "file_level", fallback="DEBUG").strip().upper()
        )
        # RETENTION_DAYS：日期日志目录保留天数（0 = 永久保留）。
        self.RETENTION_DAYS = self.cf.getint(
            "logger", "retention_days", fallback=14
        )

        #   2. Milvus 连接配置
        # MILVUS_HOST / MILVUS_PORT：Milvus 地址与端口（本体库的 database 名在
        # [ontology] 段配置）。
        self.MILVUS_HOST = self.cf.get("milvus", "host", fallback="127.0.0.1")
        self.MILVUS_PORT = self.cf.get("milvus", "port", fallback="19530")

        #   3. 向量模型配置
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
        # EMBEDDING_API_KEY：向量模型鉴权 Key（环境变量优先于配置文件）；
        # 两者皆空时回退复用火山方舟账号级密钥（豆包向量属方舟平台）。
        self.EMBEDDING_API_KEY = (
            os.getenv(
                EMBEDDING_API_KEY_ENV,
                self.cf.get("embedding", "api_key", fallback=""),
            )
            or os.getenv(ARK_API_KEY_ENV, "")
        )

        #   4. 检索融合配置（稠密 + 稀疏两路召回结果的融合方式）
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
        # RETRIEVAL_TRACE_FILE：检索过程 trace 的 JSONL 基文件（绝对路径）；
        # 实际写入 <其所在目录>/YYYY-MM-DD/<其文件名>；留空时只写应用日志
        # 中的检索摘要行。日志根目录被 RAG_LOG_DIR 覆盖时，trace JSONL 一并
        # 迁到该目录（只保留配置的文件名）。
        trace_file = self.cf.get("retrieval", "trace_file", fallback="").strip()
        if not trace_file:
            self.RETRIEVAL_TRACE_FILE = ""
        elif log_dir_override:
            self.RETRIEVAL_TRACE_FILE = os.path.join(
                self.LOG_DIR, os.path.basename(trace_file)
            )
        else:
            self.RETRIEVAL_TRACE_FILE = os.path.join(PROJECT_ROOT, trace_file)
        # TRACE_PATH_DETAILS：是否采集分路（稠密/稀疏）召回明细写入 trace；
        # 开启时额外执行两路单路检索（少量附加延迟）。
        raw_path_details = (
            self.cf.get("retrieval", "trace_path_details", fallback="true")
            .strip()
            .lower()
        )
        self.TRACE_PATH_DETAILS = raw_path_details in ("true", "1", "yes", "on")
        self._raw_trace_path_details = raw_path_details
        # BM25_ENABLED：是否在混合检索里追加 BM25 第三路（要求元素集合已含
        # bm25_sparse 函数字段，否则检索会失败）；默认关闭，集合迁移后开启。
        raw_bm25_enabled = (
            self.cf.get("retrieval", "bm25_enabled", fallback="false").strip().lower()
        )
        self.BM25_ENABLED = raw_bm25_enabled in ("true", "1", "yes", "on")
        self._raw_bm25_enabled = raw_bm25_enabled
        # BM25_WEIGHT：BM25 第三路融合权重（仅 weighted 融合生效）。
        self.BM25_WEIGHT = self.cf.getfloat("retrieval", "bm25_weight", fallback=1.0)

        #   5. 应用配置
        # APP_HOST：服务监听地址（api/admin.py 启动参数读取）。
        self.APP_HOST = self.cf.get("app", "host", fallback="0.0.0.0")
        # ADMIN_PORT：内部管理服务监听端口（api/admin.py，独立部署暴露）。
        self.ADMIN_PORT = self.cf.getint("app", "admin_port", fallback=9601)
        # ADMIN_API_KEY：内部管理接口 Bearer 密钥（环境变量优先于配置文件；
        # 为空时 api 层 fail-closed，拒绝所有 /api/* 请求并提示补配）。
        self.ADMIN_API_KEY = os.getenv(
            ADMIN_API_KEY_ENV,
            self.cf.get("app", "admin_api_key", fallback=""),
        )
        # SEARCH_RATE_LIMIT_PER_MINUTE：每个 API Key 每分钟请求上限的缺省值
        # （单进程滑动窗口，按 Key 名称分桶；0=关闭，单 Key 可在 RAG_API_KEYS
        # 中用 rate_limit_per_minute 覆盖）。多副本部署应在网关层限流。
        self.SEARCH_RATE_LIMIT_PER_MINUTE = self.cf.getint(
            "app", "search_rate_limit_per_minute", fallback=0
        )
        # API_KEYS：按调用方 API Key 配置（环境变量 JSON；配置期 fail-fast）。
        self.API_KEYS = parse_api_keys(os.getenv(API_KEYS_ENV, ""))

        #   6. 调参项合法性校验（非法值直接抛错，不静默回退）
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
        if self.CONSOLE_LEVEL not in VALID_LOG_LEVELS:
            violations.append(
                f"[logger] console_level={self.CONSOLE_LEVEL!r} 非法，"
                f"可选：{VALID_LOG_LEVELS}"
            )
        if self.FILE_LEVEL not in VALID_LOG_LEVELS:
            violations.append(
                f"[logger] file_level={self.FILE_LEVEL!r} 非法，"
                f"可选：{VALID_LOG_LEVELS}"
            )
        if self.RETENTION_DAYS < 0:
            violations.append(
                f"[logger] retention_days={self.RETENTION_DAYS} 不可为负"
            )
        if self._raw_trace_path_details not in VALID_BOOLEAN_TEXTS:
            violations.append(
                f"[retrieval] trace_path_details={self._raw_trace_path_details!r} 非法，"
                f"可选：{VALID_BOOLEAN_TEXTS}"
            )
        if self._raw_bm25_enabled not in VALID_BOOLEAN_TEXTS:
            violations.append(
                f"[retrieval] bm25_enabled={self._raw_bm25_enabled!r} 非法，"
                f"可选：{VALID_BOOLEAN_TEXTS}"
            )
        if self.BM25_WEIGHT < 0:
            violations.append(
                f"[retrieval] bm25_weight={self.BM25_WEIGHT} 不可为负"
            )
        if self.FUSION_STRATEGY not in VALID_FUSION_STRATEGIES:
            violations.append(
                f"[retrieval] fusion_strategy={self.FUSION_STRATEGY!r} 非法，"
                f"可选：{VALID_FUSION_STRATEGIES}"
            )
        # positive_items：必须为正数的数值项。
        positive_items = (
            ("rrf_k", self.RRF_K),
            ("embedding timeout_seconds", self.EMBEDDING_TIMEOUT_SECONDS),
            ("embedding max_workers", self.EMBEDDING_MAX_WORKERS),
        )
        for field, value in positive_items:
            if value <= 0:
                violations.append(f"{field}={value} 必须为正数")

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
        if violations:
            raise ValueError(
                "config.ini 配置非法，请修正后重启：\n- " + "\n- ".join(violations)
            )


# ===========三、模块调试入口==========
if __name__ == "__main__":
    # config：用于展示解析结果的配置实例，不输出密钥字段。
    config = Config()
    print("日志目录:", config.LOG_DIR, "保留天数:", config.RETENTION_DAYS)
    print(
        "日志级别:",
        "终端",
        config.CONSOLE_LEVEL,
        "文件",
        config.FILE_LEVEL,
        "分路明细",
        config.TRACE_PATH_DETAILS,
    )
    print("Milvus:", config.MILVUS_HOST, config.MILVUS_PORT)
    print("向量模型:", config.EMBEDDING_MODEL, "维度:", config.EMBEDDING_DIMENSIONS)
    print("稠密/稀疏权重:", config.DENSE_WEIGHT, config.SPARSE_WEIGHT)
