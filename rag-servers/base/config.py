"""读取并解析 RAG 服务配置（统一配置文件 ``config.ini``）。

主要 Input：INI 配置文件路径（默认 ``rag-servers/config.ini``，可用环境变量
``RAG_CONFIG_FILE`` 覆盖）；同一文件同时承载非敏感参数与密钥字段。
主要 Output：包含日志、Milvus 连接、向量模型、检索融合参数、应用参数与
密钥解析值的 ``Config`` 实例。

初始化即校验（fail-fast）：枚举型与数值型调参项在 ``__init__`` 末尾统一
校验，非法值直接抛 ``ValueError``，避免拼错的策略名被静默回退成默认值、
让调参实验得出错误结论。密钥字段的环境变量（如 ``RAG_ADMIN_API_KEY``）优先
于配置文件同名值，便于评估实例/容器/测试临时覆盖。稠密索引已固定 AUTOINDEX、
稀疏索引固定 SPARSE_INVERTED_INDEX + IP，无索引家族调参项；稠密度量
``metric_type`` 的合法取值（IP/COSINE/L2）在本体配置 ``OntologyConfig`` 内校验。
"""

import configparser
import hashlib
import logging
import os
from collections.abc import Callable

from base.api_keys import parse_api_keys
from base.config_constants import (
    PROJECT_ROOT,
    VALID_BOOLEAN_TEXTS as VALID_BOOLEAN_TEXTS,
    VALID_FUSION_STRATEGIES as VALID_FUSION_STRATEGIES,
    VALID_LOG_LEVELS as VALID_LOG_LEVELS,
    VALID_METRIC_TYPES as VALID_METRIC_TYPES,
    resolve_config_path,
)
from base.config_reload import (
    RELOAD_STRUCTURAL_CONFIG_FIELDS as RELOAD_STRUCTURAL_CONFIG_FIELDS,
    RELOAD_STRUCTURAL_ONTOLOGY_FIELDS as RELOAD_STRUCTURAL_ONTOLOGY_FIELDS,
    config_reload_lock,
    ensure_structural_unchanged,
    reload_ontology_config_atomic as reload_ontology_config_atomic,
    run_reload_transaction,
)
from base.config_validation import validate_config
from base.ontology_config import (
    OntologyConfig as OntologyConfig,
    append_project_id_to_config as append_project_id_to_config,
    parse_indexed_element_types as parse_indexed_element_types,
    parse_project_ids as parse_project_ids,
    shared_ontology_config as shared_ontology_config,
)

# _config_logger：配置模块专用日志器（不依赖 base.create_logger，避免循环导入；
# 日志器尚未配置时标准 logging 仍可安全输出到 lastResort）。
_config_logger = logging.getLogger("rag-servers")


# ===========一、环境变量覆盖名==========
# 路径常量与度量枚举来自 base.config_constants（供 Config 与 OntologyConfig
# 共用），度量枚举在此再导出供存储层引用。
# 敏感配置环境变量名：同名环境变量优先于 config.ini 中的字段。
# ARK_API_KEY_ENV：火山方舟账号级密钥（向量模型密钥留空时回退复用）。
ARK_API_KEY_ENV = "RAG_ARK_API_KEY"
# EMBEDDING_API_KEY_ENV：向量模型鉴权密钥环境变量名。
EMBEDDING_API_KEY_ENV = "RAG_EMBEDDING_API_KEY"
# ADMIN_API_KEY_ENV：内部管理接口 Bearer 密钥（api/admin.py 校验）。
ADMIN_API_KEY_ENV = "RAG_ADMIN_API_KEY"
# API_KEYS_ENV：按调用方 API Key 配置（JSON 数组，/v1 查询接口鉴权）。
API_KEYS_ENV = "RAG_API_KEYS"
# LOG_DIR_ENV：日志根目录覆盖（非空时覆盖 [logger] log_dir，检索 trace
# JSONL 一并迁到该目录，用于评估/临时服务与生产日志隔离）。
LOG_DIR_ENV = "RAG_LOG_DIR"

# ===========二、配置解析==========
def _file_signature(path: str) -> tuple[int, int, str] | None:
    """返回配置文件的变化指纹（修改时间纳秒 + 大小 + 内容摘要）。

    内容摘要用于覆盖「同大小且时间戳精度内连续改写」的场景，保证检测不漏变更。

    Args:
        path: 配置文件路径。
    Returns:
        ``(st_mtime_ns, st_size, sha256)`` 三元组；文件不可访问或不存在时为 None。
    """
    try:
        with open(path, "rb") as handle:
            content = handle.read()
        stat_result = os.stat(path)
    except OSError:
        return None
    return (
        stat_result.st_mtime_ns,
        stat_result.st_size,
        hashlib.sha256(content).hexdigest(),
    )


class Config:
    """集中管理 RAG 服务配置。

    Input:
        config_file: INI 配置文件路径；None 时依次取环境变量 ``RAG_CONFIG_FILE``
            与项目根目录的 ``config.ini``。
    Return:
        初始化后通过大写实例属性提供服务连接参数、检索参数与密钥值。
    """

    def __init__(self, config_file: str | None = None) -> None:
        """读取配置文件并初始化全部配置字段。

        Args:
            config_file: 待读取的 INI 配置文件路径；None 时按默认规则解析。
        Returns:
            None。
        """
        # CONFIG_FILE：本次读取的配置文件路径（便于排障与测试）。
        self.CONFIG_FILE = resolve_config_path(config_file)
        # cf：配置解析器；关闭插值，允许 api_keys 等 JSON 值原样读取。
        self.cf = configparser.ConfigParser(interpolation=None)
        self.cf.read(self.CONFIG_FILE, encoding="utf-8")

        #   1. 日志与可观测配置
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
        # LOG_MAX_FILE_BYTES：单个日志文件大小上限（字节，超过后轮转备份；
        # 0 = 不按大小轮转）。
        self.LOG_MAX_FILE_BYTES = self.cf.getint(
            "logger", "max_file_bytes", fallback=50 * 1024 * 1024
        )
        # LOG_BACKUP_COUNT：按大小轮转保留的历史备份文件数量（至少 1）。
        self.LOG_BACKUP_COUNT = self.cf.getint("logger", "backup_count", fallback=3)
        # QUERY_PREVIEW_CHARS：检索完成日志中查询预览的最大字符数。
        self.QUERY_PREVIEW_CHARS = self.cf.getint(
            "logger", "query_preview_chars", fallback=30
        )
        # TRACE_QUERY_MAX_CHARS：trace JSONL 中 query 文本的最大保留字符数。
        self.TRACE_QUERY_MAX_CHARS = self.cf.getint(
            "logger", "trace_query_max_chars", fallback=200
        )
        # LOG_FLUSH_INTERVAL_SECONDS：日志落盘 flush 间隔（秒，0=每条立即 flush）。
        self.LOG_FLUSH_INTERVAL_SECONDS = self.cf.getfloat(
            "logger", "flush_interval_seconds", fallback=1.0
        )
        # TRACE_BUFFER_SIZE：trace 写入缓冲条数（至少 1）。
        self.TRACE_BUFFER_SIZE = self.cf.getint(
            "logger", "trace_buffer_size", fallback=32
        )

        #   2. Milvus 连接配置
        # MILVUS_HOST / MILVUS_PORT：Milvus 地址与端口（本体库 database 名在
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
        # EMBEDDING_MAX_RETRIES：向量接口可重试失败（连接错误/超时/429/5xx）
        # 后的额外重试次数（0 = 不重试）。
        self.EMBEDDING_MAX_RETRIES = self.cf.getint(
            "embedding", "max_retries", fallback=2
        )
        # EMBEDDING_RETRY_BACKOFF_SECONDS：向量接口重试基础退避秒数（指数退避）。
        self.EMBEDDING_RETRY_BACKOFF_SECONDS = self.cf.getfloat(
            "embedding", "retry_backoff_seconds", fallback=1.0
        )
        # EMBEDDING_API_KEY：向量模型鉴权 Key；环境变量 RAG_EMBEDDING_API_KEY
        # 优先，其次 config.ini [embedding] api_key；两者皆空时回退火山方舟
        # 账号级密钥（环境变量 RAG_ARK_API_KEY，其次 [embedding] ark_api_key）。
        self.EMBEDDING_API_KEY = (
            os.getenv(EMBEDDING_API_KEY_ENV, "").strip()
            or self.cf.get("embedding", "api_key", fallback="").strip()
            or os.getenv(ARK_API_KEY_ENV, "").strip()
            or self.cf.get("embedding", "ark_api_key", fallback="").strip()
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
        # MAX_TOP_K：单次检索返回条数上限（/v1/retrieval/search 的 top_k 约束）。
        self.MAX_TOP_K = self.cf.getint("retrieval", "max_top_k", fallback=20)
        # MAX_QUERY_CHARS：单次查询文本最大字符数（防御超长查询拖垮编码/检索）。
        self.MAX_QUERY_CHARS = self.cf.getint(
            "retrieval", "max_query_chars", fallback=2000
        )
        # MAX_KNOWLEDGE_IDS：单次检索请求最多可指定的知识库数量。
        self.MAX_KNOWLEDGE_IDS = self.cf.getint(
            "retrieval", "max_knowledge_ids", fallback=20
        )
        # MAX_CONCURRENT_PROJECTS：多项目检索时的并发项目数上限。
        self.MAX_CONCURRENT_PROJECTS = self.cf.getint(
            "retrieval", "max_concurrent_projects", fallback=4
        )
        # MAX_CONCURRENT_SEARCH_TASKS：进程级全局并发检索任务上限
        # （跨请求共享的信号量容量，限制同时在跑的单项目检索任务数）。
        self.MAX_CONCURRENT_SEARCH_TASKS = self.cf.getint("retrieval", "max_concurrent_search_tasks", fallback=16)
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

        #   5. 应用与鉴权配置
        # APP_HOST：服务监听地址（api/admin.py 启动参数读取）。
        self.APP_HOST = self.cf.get("app", "host", fallback="0.0.0.0")
        # ADMIN_PORT：内部管理服务监听端口（api/admin.py，独立部署暴露）。
        self.ADMIN_PORT = self.cf.getint("app", "admin_port", fallback=9601)
        # ADMIN_API_KEY：内部管理接口 Bearer 密钥；环境变量 RAG_ADMIN_API_KEY
        # 优先，其次 config.ini [app] admin_api_key；为空时 api 层 fail-closed。
        self.ADMIN_API_KEY = (
            os.getenv(ADMIN_API_KEY_ENV, "").strip()
            or self.cf.get("app", "admin_api_key", fallback="").strip()
        )
        # SEARCH_RATE_LIMIT_PER_MINUTE：每个 API Key 每分钟请求上限的缺省值
        # （单进程滑动窗口，按 Key 名称分桶；0=关闭，单 Key 可在 api_keys 中
        # 用 rate_limit_per_minute 覆盖）。多副本部署应在网关层限流。
        self.SEARCH_RATE_LIMIT_PER_MINUTE = self.cf.getint(
            "app", "search_rate_limit_per_minute", fallback=0
        )
        # RATE_LIMIT_WINDOW_SECONDS / RATE_LIMIT_MAX_KEYS：限流窗口长度（秒）与
        # 内存限流桶数量上限（单进程滑动窗口）。
        self.RATE_LIMIT_WINDOW_SECONDS = self.cf.getfloat(
            "app", "rate_limit_window_seconds", fallback=60.0
        )
        self.RATE_LIMIT_MAX_KEYS = self.cf.getint(
            "app", "rate_limit_max_keys", fallback=2048
        )
        # READINESS_TIMEOUT_SECONDS：/readyz 检查 Milvus TCP 可达性的超时（秒）。
        self.READINESS_TIMEOUT_SECONDS = self.cf.getfloat(
            "app", "readiness_timeout_seconds", fallback=1.5
        )
        # ELEMENTS_LIST_DEFAULT_LIMIT / ELEMENTS_LIST_MAX_LIMIT：管理面元素
        # 列举接口的默认条数与防御上限。
        self.ELEMENTS_LIST_DEFAULT_LIMIT = self.cf.getint(
            "app", "elements_list_default_limit", fallback=50
        )
        self.ELEMENTS_LIST_MAX_LIMIT = self.cf.getint(
            "app", "elements_list_max_limit", fallback=200
        )
        # DOCS_ENABLED：是否公开 /docs、/redoc 与 /openapi.json（生产可关）。
        raw_docs_enabled = (
            self.cf.get("app", "docs_enabled", fallback="true").strip().lower()
        )
        self.DOCS_ENABLED = raw_docs_enabled in ("true", "1", "yes", "on")
        self._raw_docs_enabled = raw_docs_enabled
        # GZIP_MIN_SIZE：HTTP 响应启用 GZip 压缩的最小字节数（0 表示全部压缩）。
        self.GZIP_MIN_SIZE = self.cf.getint("app", "gzip_min_size", fallback=1024)
        # MAX_REQUEST_BODY_BYTES：请求体大小上限（字节，必须为正数）。
        self.MAX_REQUEST_BODY_BYTES = self.cf.getint(
            "app", "max_request_body_bytes", fallback=1048576
        )
        # CATALOG_CACHE_TTL_SECONDS：知识库目录缓存 TTL 秒数（0 = 禁用缓存）。
        self.CATALOG_CACHE_TTL_SECONDS = self.cf.getfloat(
            "app", "catalog_cache_ttl_seconds", fallback=5.0
        )
        # TOKEN_CHECK_INTERVAL_SECONDS：令牌周期巡检间隔（秒，必须为正数）。
        self.TOKEN_CHECK_INTERVAL_SECONDS = self.cf.getfloat(
            "app", "token_check_interval_seconds", fallback=300.0
        )
        # API_KEYS：按调用方 API Key 配置（环境变量 RAG_API_KEYS 优先，其次
        # config.ini [app] api_keys 的 JSON；配置期 fail-fast）。
        self.API_KEYS = parse_api_keys(
            os.getenv(API_KEYS_ENV, "").strip()
            or self.cf.get("app", "api_keys", fallback="").strip()
        )

        #   6. 调参项合法性校验（非法值直接抛错，不静默回退）
        validate_config(self)
        # _stat_signature：本次加载时的配置文件指纹（热加载变更检测依据）。
        self._stat_signature = _file_signature(self.CONFIG_FILE)

    # ===========二 A、热加载方法==========
    def has_changed(self) -> bool:
        """判断配置文件自本实例加载后是否发生变化。

        Returns:
            文件指纹与加载时不同返回 True；文件不可访问时按未变化处理。
        """
        return _file_signature(self.CONFIG_FILE) != self._stat_signature

    def reload(self) -> None:
        """原地重新读取同一配置文件并刷新全部属性。

        共享配置对象身份保持不变，所有持有引用的模块同步可见新值；
        新配置校验失败时抛出异常且本实例保持旧值不变。

        Returns:
            None。
        Raises:
            ValueError: 新配置校验失败时抛出。
        """
        fresh = Config(self.CONFIG_FILE)
        ensure_structural_unchanged(
            self,
            fresh,
            RELOAD_STRUCTURAL_CONFIG_FIELDS,
            _config_logger,
            self.CONFIG_FILE,
        )
        self.__dict__ = dict(fresh.__dict__)

    # ===========二 B、热加载与共享配置==========
# _SHARED_CONFIG：进程内共享配置实例（首次调用构造并缓存；热加载原地刷新）。
_SHARED_CONFIG: Config | None = None
# _RELOAD_CALLBACKS：配置热加载成功后的回调列表（各模块据此刷新运行期快照）。
_RELOAD_CALLBACKS: list[Callable[[Config], None]] = []
# _RELOAD_VALIDATORS：提交共享配置前执行的预校验（接收 fresh 配置与本体配置）。
_RELOAD_VALIDATORS: list[Callable[[Config, OntologyConfig | None], None]] = []
# _RELOAD_ROLLBACKS：回调可选回滚函数映射（callback id -> 接收旧配置的回滚）。
_RELOAD_ROLLBACKS: dict[int, Callable[[Config, OntologyConfig], None]] = {}
# _RELOAD_COMMITS：回调可选提交钩子映射（callback id -> 成功提交后执行）。
_RELOAD_COMMITS: dict[int, Callable[[], None]] = {}
# _FAILED_RELOAD_SIGNATURE：最近一次热加载失败的配置文件指纹（避免每请求重复报错）。
_FAILED_RELOAD_SIGNATURE: tuple[int, int, str] | None = None


def shared_config(config_file: str | None = None) -> Config:
    """获取进程内共享配置实例（首次调用构造并缓存）。

    Args:
        config_file: INI 配置文件路径，仅首次调用创建实例时使用；None 时
            按默认规则解析（环境变量 RAG_CONFIG_FILE > 项目根 config.ini）。
    Returns:
        进程内唯一共享的 ``Config`` 实例；热加载后原地更新，所有持有者可见。
    Raises:
        ValueError: 配置文件校验不通过时抛出。
    """
    global _SHARED_CONFIG
    if _SHARED_CONFIG is None:
        with config_reload_lock():
            if _SHARED_CONFIG is None:
                _SHARED_CONFIG = Config(config_file)
    return _SHARED_CONFIG


def register_reload_callback(
    callback: Callable[[Config], None],
    *,
    rollback: Callable[[Config, OntologyConfig], None] | None = None,
    commit: Callable[[], None] | None = None,
) -> None:
    """注册配置热加载成功后的刷新回调（兼容原单参数签名）。

    Args:
        callback: 接收刷新后的共享 ``Config`` 实例的回调函数。
        rollback: 可选回滚函数，后续回调失败时接收回滚后的旧配置与本体配置。
        commit: 可选提交钩子，全部回调成功后执行（释放被替换资源/清理待办）。
    Returns:
        None。
    """
    with config_reload_lock():
        _RELOAD_CALLBACKS.append(callback)
        if rollback is not None:
            _RELOAD_ROLLBACKS[id(callback)] = rollback
        if commit is not None:
            _RELOAD_COMMITS[id(callback)] = commit


def register_reload_validator(
    validator: Callable[[Config, OntologyConfig | None], None],
) -> None:
    """注册热加载提交前的预校验函数（抛异常即拒绝本次热加载）。

    Args:
        validator: 接收 fresh Config 与 fresh OntologyConfig（同文件时非 None，
            否则 None）的校验函数；失败时抛出异常。
    Returns:
        None。
    """
    with config_reload_lock():
        _RELOAD_VALIDATORS.append(validator)


def reload_shared_config() -> Config:
    """强制重新读取共享配置文件并原子刷新共享服务配置与本体配置。

    提交前完成结构性字段与全部预校验；回调失败时回滚共享配置与模块状态。
    任一失败都保留旧值并抛异常，不会让运行中的服务半更新。

    Returns:
        刷新后的共享 ``Config`` 实例。
    Raises:
        ValueError: 新配置校验失败或结构性字段变化时抛出（旧配置保持不变）。
        Exception: 回调执行失败时原样抛出（已回滚旧状态）。
    """
    with config_reload_lock():
        conf = shared_config()
        fresh = Config(conf.CONFIG_FILE)
        ont = shared_ontology_config()
        fresh_ont = None
        if os.path.abspath(ont.CONFIG_FILE) == os.path.abspath(conf.CONFIG_FILE):
            fresh_ont = OntologyConfig(conf.CONFIG_FILE)
        run_reload_transaction(
            old_config=conf,
            fresh_config=fresh,
            old_ontology=ont,
            fresh_ontology=fresh_ont,
            callbacks=list(_RELOAD_CALLBACKS),
            validators=list(_RELOAD_VALIDATORS),
            rollbacks=_RELOAD_ROLLBACKS,
            commits=_RELOAD_COMMITS,
            logger=_config_logger,
        )
        return conf


def reload_shared_config_if_changed() -> bool:
    """检测共享配置文件是否变化，变化时原地热加载并触发回调。

    配置文件校验失败时保留旧配置并记错误日志，返回 False。

    Returns:
        True 表示已成功热加载新配置；False 表示文件未变或新配置非法被忽略。
    """
    global _FAILED_RELOAD_SIGNATURE
    with config_reload_lock():
        conf = shared_config()
        if not conf.has_changed():
            return False
        signature = _file_signature(conf.CONFIG_FILE)
        if signature == _FAILED_RELOAD_SIGNATURE:
            return False
        try:
            reload_shared_config()
        except Exception:
            _FAILED_RELOAD_SIGNATURE = signature
            _config_logger.exception(
                "====配置热加载失败，保留旧配置==: 配置文件 %s", conf.CONFIG_FILE
            )
            return False
        _FAILED_RELOAD_SIGNATURE = None
        return True


# ===========三、模块调试入口==========
if __name__ == "__main__":
    # config：用于展示解析结果的配置实例，不输出密钥字段。
    config = Config()
    print("配置文件:", config.CONFIG_FILE)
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
    print("top_k 上限:", config.MAX_TOP_K)
