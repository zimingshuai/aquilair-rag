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
    parse_indexed_element_types as parse_indexed_element_types,
    parse_project_ids as parse_project_ids,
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

# ===========一 A、枚举合法取值==========
# VALID_FUSION_STRATEGIES：[retrieval] fusion_strategy 合法取值。
VALID_FUSION_STRATEGIES = ("weighted", "rrf")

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
        # RETRIEVAL_TRACE_FILE：检索过程 trace 的 JSONL 追加文件；留空时只写
        # 应用日志中的 retrieval_trace 行。相对路径按项目根解析。
        trace_file = self.cf.get("retrieval", "trace_file", fallback="").strip()
        self.RETRIEVAL_TRACE_FILE = (
            os.path.join(PROJECT_ROOT, trace_file) if trace_file else ""
        )

        #   5. 应用配置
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
    print("日志文件:", config.LOG_FILE)
    print("Milvus:", config.MILVUS_HOST, config.MILVUS_PORT)
    print("向量模型:", config.EMBEDDING_MODEL, "维度:", config.EMBEDDING_DIMENSIONS)
    print("稠密/稀疏权重:", config.DENSE_WEIGHT, config.SPARSE_WEIGHT)
