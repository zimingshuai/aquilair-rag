"""读取并校验本体元数据检索配置（config.ini ``[ontology]`` 段）。

主要 Input：INI 配置文件路径、通用环境变量覆盖项（``RAG_ONTOLOGY_<键>``）
与专用令牌环境变量 ``RAG_METADATA_API_TOKEN``。
主要 Output：包含平台地址、项目标识列表（支持多个本体项目）、主项目标识
（``PROJECT_ID``）、入库元素类型集合（``INDEXED_ELEMENT_TYPES``）、
Milvus database 名（``DATABASE_NAME``，本体知识库独立的 database）
与元素集合前缀（``COLLECTION_PREFIX``，按项目派生独立集合名）、检索调参项的
``OntologyConfig`` 实例。

与 ``base/config.py`` 的 ``Config`` 同构（初始化即校验，fail-fast）：
非法值直接抛 ``ValueError``，不做静默回退。为遵守单文件纯代码 300 行
上限，本体配置实现独立在本模块，由 ``base.config`` 统一再导出
（全仓统一 ``from base.config import OntologyConfig``）。共享路径与
度量枚举来自 ``base.config_constants``（避免循环导入）；可入库元素
类型集合在 ``_validate`` 内延迟导入 ``ingestion.ontology.model``
（base 不在顶层依赖 ingestion 包）。索引固定：稠密 ``AUTOINDEX``
（度量 ``metric_type``）、稀疏 ``SPARSE_INVERTED_INDEX`` + IP，无索引
家族调参项。令牌只进内存属性 ``API_TOKEN``，绝不写入日志、异常消息
或调试输出；令牌为空不属配置期错误（服务其他功能不依赖它），由客户端
在使用时检查。
"""

import logging
import os
import re
import tempfile

from base.config_env import env_name_for, load_config_parser, sync_project_ids_env
# VALID_METRIC_TYPES：度量枚举，本段 metric_type 与全局 [retrieval] 复用同一份
# 合法取值；resolve_config_path：配置文件路径解析（显式 > RAG_CONFIG_FILE > 默认）。
from base.config_constants import VALID_METRIC_TYPES, resolve_config_path
from base.config_reload import (
    RELOAD_STRUCTURAL_ONTOLOGY_FIELDS,
    config_reload_lock,
    ensure_structural_unchanged,
)


# ===========一、模块常量==========
# METADATA_API_TOKEN_ENV：本体平台接口令牌的环境变量名。
METADATA_API_TOKEN_ENV = "RAG_METADATA_API_TOKEN"
# _ontology_logger：本体配置模块日志器（与项目统一日志器同名）。
_ontology_logger = logging.getLogger("rag-servers")


# ===========一 A、项目 ID 解析==========
def parse_project_ids(raw: str) -> tuple[str, ...]:
    """把配置原文解析为项目 ID 元组（逗号分隔、去空白、去空、去重保序）。

    Args:
        raw: ``project_ids`` 配置行原文（如 ``"a, b ,,a"``）；空串表示未配置。
    Returns:
        去重保序后的项目 ID 元组；无有效项时为空元组。
    """
    # seen：已出现过的项目 ID（保序去重集合）。
    seen: set[str] = set()
    project_ids: list[str] = []
    for part in raw.split(","):
        project_id = part.strip()
        if project_id and project_id not in seen:
            seen.add(project_id)
            project_ids.append(project_id)
    return tuple(project_ids)


# ===========一 B、入库元素类型解析==========
def parse_indexed_element_types(raw: str) -> tuple[str, ...]:
    """把配置原文解析为入库元素类型元组（逗号分隔、去空白、小写、去空、去重保序）。

    Args:
        raw: ``indexed_element_types`` 配置行原文（如 ``"Rule, action ,,rule"``）；
            空串表示未配置。
    Returns:
        归一化后的元素类型元组；无有效项时为空元组（合法性由配置校验判定）。
    """
    # seen：已出现过的元素类型（保序去重集合）。
    seen: set[str] = set()
    element_types: list[str] = []
    for part in raw.split(","):
        element_type = part.strip().lower()
        if element_type and element_type not in seen:
            seen.add(element_type)
            element_types.append(element_type)
    return tuple(element_types)


# ===========二、配置解析==========
class OntologyConfig:
    """集中管理本体元数据检索配置。

    Input:
        config_file: INI 配置文件路径，默认读取项目根目录的 ``config.ini``。
    Return:
        初始化后通过大写实例属性提供平台地址（``PLATFORM_BASE_URL``）、
        项目标识列表（``PROJECT_IDS``，支持多个本体项目）、主项目标识
        （``PROJECT_ID``，即 ``PROJECT_IDS[0]``，兼容单项目语义的只读
        惯用入口）、令牌（``API_TOKEN``）、入库元素类型集合
        （``INDEXED_ELEMENT_TYPES``，只入这些类型并参与检索）、Milvus
        database 名（``DATABASE_NAME``，本体知识库独立 database）与元素
        集合前缀（``COLLECTION_PREFIX``，集合名 = 前缀 + 项目 ID 规范化，
        每个项目一个独立集合）、账本集合名（``LEDGER_COLLECTION_NAME``）、
        稠密度量（``METRIC_TYPE``）、检索调参项（``RETRIEVAL_K`` /
        ``RECALL_RATIO`` / ``ENCODE_BATCH_SIZE``）与请求超时
        （``TIMEOUT_SECONDS``）。

    平台地址、项目 ID 列表、入库元素类型与 Milvus database 名是必填
    业务值（只允许配置在 config.ini，代码不内置默认），缺失即抛
    ``ValueError``；其余调参项带默认值。
    """

    def __init__(self, config_file: str | None = None) -> None:
        """读取 ``[ontology]`` 段并初始化全部配置字段。

        ``platform_base_url`` 与 ``project_ids`` 为必填项（代码不内置默认，
        段或键缺失时读为空，校验即抛错）；``project_ids`` 缺省时回退读
        旧键 ``project_id``（单值，向后兼容）。其余调参项在段或键缺失时
        回退默认值。字段全部就绪后统一校验，非法即抛错。

        Args:
            config_file: 待读取的 INI 配置文件路径；None 时依次取环境变量
                ``RAG_CONFIG_FILE`` 与默认 ``config.ini``。
        Returns:
            None。
        Raises:
            ValueError: 任一配置项非法时抛出，消息一次性列出全部违规项。
        """
        # CONFIG_FILE：本实例绑定的配置文件路径（reload / 写配置时复用）。
        self.CONFIG_FILE = resolve_config_path(config_file)
        # cf：配置解析器（关闭插值并叠加环境变量覆盖）；[ontology] 段缺失
        # 时 get 带 fallback 不抛错。
        self.cf = load_config_parser(self.CONFIG_FILE)

        #   1. 本体平台接口配置（必填业务值：只进 config.ini，代码不内置默认）
        # PLATFORM_BASE_URL：接口根地址（网关前缀，不含 /v1/...），去除尾部所有 /。
        self.PLATFORM_BASE_URL = self.cf.get(
            "ontology", "platform_base_url", fallback=""
        ).rstrip("/")
        # PROJECT_IDS：本体项目 ID 列表（逗号分隔，去空白、去空、去重保序）；
        # project_ids 缺省时回退旧键 project_id（单值，向后兼容）。
        self.PROJECT_IDS = parse_project_ids(
            self.cf.get(
                "ontology",
                "project_ids",
                fallback=self.cf.get("ontology", "project_id", fallback=""),
            )
        )
        # PROJECT_ID：主项目 ID（即 PROJECT_IDS 首项；单项目配置下与旧
        # 语义一致，供兼容引用与单项目惯用入口）。
        self.PROJECT_ID = self.PROJECT_IDS[0] if self.PROJECT_IDS else ""
        # API_TOKEN：平台接口令牌（环境变量 RAG_METADATA_API_TOKEN 优先，
        # 其次 config.ini [ontology] api_token；为空不报错，由
        # metadata_client 在使用时 fail-fast）。
        self.API_TOKEN = (
            os.getenv(METADATA_API_TOKEN_ENV, "").strip()
            or self.cf.get("ontology", "api_token", fallback="").strip()
        )
        # INDEXED_ELEMENT_TYPES：入库并参与检索的元素类型（逗号分隔、
        # 去空白、小写、去空、去重保序）；必填项，缺失或空在校验抛错。
        self.INDEXED_ELEMENT_TYPES = parse_indexed_element_types(
            self.cf.get("ontology", "indexed_element_types", fallback="")
        )

        #   2. Milvus 本体集合配置
        # DATABASE_NAME：本体知识库独立的 Milvus database 名；必填项，代码不内置默认。
        self.DATABASE_NAME = self.cf.get("ontology", "database_name", fallback="")
        # COLLECTION_PREFIX：本体元素集合名前缀——集合按项目独立，实际集合
        # 名 = 前缀 + 项目 ID 规范化（命名规则单一来源 vector_store.schemas）。
        self.COLLECTION_PREFIX = self.cf.get(
            "ontology", "collection_prefix", fallback="elements"
        )
        # LEDGER_COLLECTION_NAME：本体模型账本在 Milvus 中的集合名（带占位向量字段）。
        self.LEDGER_COLLECTION_NAME = self.cf.get(
            "ontology", "ledger_collection_name", fallback="ledger"
        )
        # METRIC_TYPE：稠密向量度量（strip 后统一大写；稠密索引固定 AUTOINDEX）。
        self.METRIC_TYPE = (
            self.cf.get("ontology", "metric_type", fallback="IP").strip().upper()
        )

        #   3. 检索调参项与请求超时
        # RETRIEVAL_K：本体检索默认返回条数。
        self.RETRIEVAL_K = self.cf.getint("ontology", "retrieval_k", fallback=5)
        # RECALL_RATIO：召回放大倍数（粗排候选量 ≈ 返回条数 × 放大倍数）。
        self.RECALL_RATIO = self.cf.getint("ontology", "recall_ratio", fallback=3)
        # ENCODE_BATCH_SIZE：同步时每批送编码的元素条数（向量服务批量上限
        # 未在部署记录中记载，遇到批量超限报错时调小）。
        self.ENCODE_BATCH_SIZE = self.cf.getint(
            "ontology", "encode_batch_size", fallback=64
        )
        # TIMEOUT_SECONDS：平台接口请求超时（秒）与 Milvus 账本读写超时。
        self.TIMEOUT_SECONDS = self.cf.getint("ontology", "timeout_seconds", fallback=30)
        # VALIDATION_ERROR_PREVIEW_COUNT：校验失败消息中展开错误详情的最大条数。
        self.VALIDATION_ERROR_PREVIEW_COUNT = self.cf.getint(
            "ontology", "validation_error_preview_count", fallback=5
        )
        # LEDGER_QUERY_BATCH_SIZE：元素全量列举查询迭代器单批条数。
        self.LEDGER_QUERY_BATCH_SIZE = self.cf.getint(
            "ontology", "ledger_query_batch_size", fallback=1000
        )
        # PLATFORM_MAX_RETRIES：平台接口可重试失败（连接错误/超时/429/5xx）
        # 后的额外重试次数（0 = 不重试）。
        self.PLATFORM_MAX_RETRIES = self.cf.getint(
            "ontology", "platform_max_retries", fallback=2
        )
        # PLATFORM_RETRY_BACKOFF_SECONDS：平台接口重试基础退避秒数（指数退避）。
        self.PLATFORM_RETRY_BACKOFF_SECONDS = self.cf.getfloat(
            "ontology", "platform_retry_backoff_seconds", fallback=1.0
        )
        # TOKEN_EXPIRY_WARN_SECONDS：平台令牌剩余有效期低于该秒数时记录
        # 即将过期告警（0 = 关闭即将过期告警，仍检测已过期）。
        self.TOKEN_EXPIRY_WARN_SECONDS = self.cf.getint(
            "ontology", "token_expiry_warn_seconds", fallback=7200
        )
        # DELETE_BATCH_SIZE：同步清理旧元素行时单次 id in [...] 删除的批大小。
        self.DELETE_BATCH_SIZE = self.cf.getint(
            "ontology", "delete_batch_size", fallback=500
        )

        #   4. 调参项合法性校验（非法值直接抛错，不静默回退）
        self._validate()

    def reload(self) -> None:
        """原地重新读取同一配置文件并刷新全部配置属性。

        共享配置对象身份保持不变（所有模块持有的引用同步可见新值）；
        重新构造失败的校验异常按 ``OntologyConfig`` 构造语义原样抛出。

        Returns:
            None。
        Raises:
            ValueError: 重新读取的配置校验不通过时抛出。
        """
        with config_reload_lock():
            # fresh：按同一配置文件路径重新构造的配置（校验失败直接抛出）。
            fresh = OntologyConfig(self.CONFIG_FILE)
            ensure_structural_unchanged(
                self,
                fresh,
                RELOAD_STRUCTURAL_ONTOLOGY_FIELDS,
                _ontology_logger,
                self.CONFIG_FILE,
            )
            self.__dict__ = dict(fresh.__dict__)

    # ===========三、配置校验==========
    def _validate(self) -> None:
        """校验 ``[ontology]`` 段全部调参项，非法即抛错。

        Returns:
            None。
        Raises:
            ValueError: 任一配置项非法时抛出，消息一次性列出全部违规项。
        """
        # violations：全部不合法项，一次性报出便于批量修正。
        violations: list[str] = []
        #   1. 必填项：平台地址未配置或协议前缀非法、项目 ID 列表未配置。
        if not self.PLATFORM_BASE_URL:
            violations.append("[ontology] platform_base_url 未配置")
        elif not self.PLATFORM_BASE_URL.startswith(("http://", "https://")):
            violations.append(
                f"[ontology] platform_base_url={self.PLATFORM_BASE_URL!r} "
                "非法，须以 http:// 或 https:// 开头"
            )
        # PROJECT_IDS：解析后为空即未配置（去空与去重已在解析完成）。
        if not self.PROJECT_IDS:
            violations.append("[ontology] project_ids 未配置")
        # INDEXED_ELEMENT_TYPES：解析后为空即未配置（必填，代码不内置默认）。
        if not self.INDEXED_ELEMENT_TYPES:
            violations.append("[ontology] indexed_element_types 未配置")
        else:
            # 延迟导入：base 不在模块顶层依赖 ingestion 包（避免循环导入）。
            from ingestion.ontology.model import INDEXABLE_ELEMENT_TYPES

            # 每项须在可入库元素类型内：越界值点名报错并列出全部可选类型。
            unknown = [t for t in self.INDEXED_ELEMENT_TYPES if t not in INDEXABLE_ELEMENT_TYPES]
            if unknown:
                violations.append(
                    f"[ontology] indexed_element_types 含非法取值 {unknown}，"
                    f"可选：{list(INDEXABLE_ELEMENT_TYPES)}"
                )
        #   2. 必填名项：Milvus database 名不可为空；集合前缀须为合法集合名。
        if not self.DATABASE_NAME:
            violations.append("[ontology] database_name 未配置")
        if not self.COLLECTION_PREFIX:
            violations.append("[ontology] collection_prefix 不可为空")
        elif not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.COLLECTION_PREFIX):
            violations.append(
                f"[ontology] collection_prefix={self.COLLECTION_PREFIX!r} 非法，"
                "只允许字母/数字/下划线且不以数字开头"
            )
        #   3. 度量方式枚举：必须在 IP / COSINE / L2 内（与全局 [retrieval] 同一份枚举）。
        if self.METRIC_TYPE not in VALID_METRIC_TYPES:
            violations.append(
                f"[ontology] metric_type={self.METRIC_TYPE!r} 非法，"
                f"可选：{VALID_METRIC_TYPES}"
            )
        #   4. 数值项：全部必须为正数。
        positive_items = (
            ("retrieval_k", self.RETRIEVAL_K),
            ("recall_ratio", self.RECALL_RATIO),
            ("encode_batch_size", self.ENCODE_BATCH_SIZE),
            ("timeout_seconds", self.TIMEOUT_SECONDS),
            ("validation_error_preview_count", self.VALIDATION_ERROR_PREVIEW_COUNT),
            ("ledger_query_batch_size", self.LEDGER_QUERY_BATCH_SIZE),
            ("delete_batch_size", self.DELETE_BATCH_SIZE),
        )
        for field, value in positive_items:
            if value <= 0:
                violations.append(f"[ontology] {field}={value} 必须为正数")
        # 非负项：重试次数 / 退避秒数 / 令牌过期告警阈值允许为 0。
        non_negative_items = (
            ("platform_max_retries", self.PLATFORM_MAX_RETRIES),
            ("platform_retry_backoff_seconds", self.PLATFORM_RETRY_BACKOFF_SECONDS),
            ("token_expiry_warn_seconds", self.TOKEN_EXPIRY_WARN_SECONDS),
        )
        for field, value in non_negative_items:
            if value < 0:
                violations.append(f"[ontology] {field}={value} 不可为负")

        if violations:
            raise ValueError(
                "config.ini 配置非法，请修正后重启：\n- " + "\n- ".join(violations)
            )


# ===========四、共享配置与项目追加==========
# _SHARED_ONTOLOGY_CONFIG：进程内共享本体配置实例（首次调用构造并缓存）。
_SHARED_ONTOLOGY_CONFIG: OntologyConfig | None = None


def shared_ontology_config(config_file: str | None = None) -> OntologyConfig:
    """获取进程内共享本体配置实例（首次调用按配置文件构造并缓存）。

    Args:
        config_file: INI 配置文件路径，仅首次调用创建实例时使用；None 时
            按默认规则解析（RAG_CONFIG_FILE > 项目根 config.ini）。
    Returns:
        进程内唯一共享的 ``OntologyConfig`` 实例（reload 后所有持有者
        可见新值）。
    Raises:
        ValueError: 配置文件校验不通过时抛出。
    """
    global _SHARED_ONTOLOGY_CONFIG
    if _SHARED_ONTOLOGY_CONFIG is None:
        _SHARED_ONTOLOGY_CONFIG = OntologyConfig(config_file)
    return _SHARED_ONTOLOGY_CONFIG


def _split_inline_comment(raw_value: str) -> tuple[str, str]:
    """把配置行值拆成值部分与行尾注释（注释标记前须为行首或空白）。

    Args:
        raw_value: 配置行等号 / 冒号之后的原始文本。
    Returns:
        (值部分, 行尾注释部分)，无注释时注释部分为空串。
    """
    # match：值后以空白分隔的 # 或 ; 注释起始位置。
    match = re.search(r"(^|\s+)([#;].*)$", raw_value)
    if match:
        return raw_value[: match.start()], raw_value[match.start():]
    return raw_value, ""


def append_project_id_to_config(
    project_id: str, config_file: str | None = None
) -> tuple[str, ...]:
    """向 config.ini 的 ``[ontology]`` 段追加一个新项目 ID（原子写入）。

    保留其它段、注释、行顺序与原有换行风格（CRLF / LF），仅替换目标行
    的值部分；缺 ``project_ids`` 时兼容改写旧键 ``project_id`` 行；不自动
    新建段或键。写入采用同目录临时文件 + ``os.replace`` 原子覆盖，失败时
    原文件不被破坏。

    Args:
        project_id: 待追加的本体项目 ID（不得已在列表内）。
        config_file: INI 配置文件路径；None 时按默认规则解析
            （RAG_CONFIG_FILE > 项目根 config.ini）。
    Returns:
        追加后的完整项目 ID 元组（去重保序）。
    Raises:
        ValueError: 文件不存在、缺 ``[ontology]`` 段或两个键行、项目 ID
            为空或已在列表内时抛出。
        OSError: 临时文件写入或原子替换失败时原样抛出。
    """
    if not project_id or not project_id.strip():
        raise ValueError("project_id 不可为空")
    config_file = resolve_config_path(config_file)
    #   1. 读取原文（newline="" 保留 CRLF / LF 原貌）。
    try:
        with open(config_file, "r", encoding="utf-8", newline="") as handle:
            original_text = handle.read()
    except FileNotFoundError as exc:
        raise ValueError(f"配置文件不存在：{config_file}") from exc
    # lines：按物理行拆分并保留各行行尾换行符。
    lines = original_text.splitlines(keepends=True)
    #   2. 定位 [ontology] 段与 project_ids / project_id 行。
    found_section = False
    current_section = None
    project_ids_index = None
    legacy_project_id_index = None
    section_pattern = re.compile(r"^\s*\[([^\]]+)\]\s*(?:[;#].*)?$")
    key_pattern = re.compile(r"^(\s*)([A-Za-z0-9_.-]+)(\s*[=:]\s*)(.*)$")
    for index, line in enumerate(lines):
        body = line.rstrip("\r\n")
        section_match = section_pattern.match(body)
        if section_match:
            current_section = section_match.group(1).strip().lower()
            found_section = found_section or current_section == "ontology"
            continue
        if current_section != "ontology":
            continue
        key_match = key_pattern.match(body)
        if not key_match:
            continue
        key = key_match.group(2).lower()
        if key == "project_ids" and project_ids_index is None:
            project_ids_index = index
        elif key == "project_id" and legacy_project_id_index is None:
            legacy_project_id_index = index
    if not found_section:
        raise ValueError(f"配置文件 {config_file} 缺少 [ontology] 段")
    if project_ids_index is None and legacy_project_id_index is None:
        raise ValueError(
            f"配置文件 {config_file} 的 [ontology] 段缺少 project_ids 配置行"
        )
    #   3. 解析现有项目并校验重复，再按原行风格拼出新行。
    target_index = (
        project_ids_index if project_ids_index is not None else legacy_project_id_index
    )
    line = lines[target_index]
    body = line.rstrip("\r\n")
    line_ending = line[len(body):]
    match = key_pattern.match(body)
    leading, old_key, separator, raw_value = match.groups()
    value_part, comment_part = _split_inline_comment(raw_value)
    # 容器环境变量提供 project_ids 时，以运行时（环境变量）列表为基准追加，
    # 避免与文件中的模板项目列表混用。
    env_ids_raw = ""
    for env_key in ("project_ids", "project_id"):
        env_value = os.getenv(env_name_for("ontology", env_key), "").strip()
        if env_value:
            env_ids_raw = env_value
            break
    existing_ids = parse_project_ids(env_ids_raw or value_part)
    if project_id in existing_ids:
        raise ValueError(f"项目 {project_id!r} 已在配置 project_ids 内")
    appended_ids = existing_ids + (project_id,)
    new_key = old_key if project_ids_index is not None else "project_ids"
    comment_text = comment_part.strip()
    comment_suffix = f" {comment_text}" if comment_text else ""
    lines[target_index] = (
        f"{leading}{new_key}{separator}{','.join(appended_ids)}"
        f"{comment_suffix}{line_ending}"
    )
    #   4. 原子写：同目录临时文件写完后 os.replace 覆盖原文件。
    config_dir = os.path.dirname(os.path.abspath(config_file))
    temp_path = None
    try:
        handle_fd, temp_path = tempfile.mkstemp(
            dir=config_dir, prefix=".config.", suffix=".tmp"
        )
        with os.fdopen(handle_fd, "w", encoding="utf-8", newline="") as handle:
            handle.write("".join(lines))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, config_file)
        temp_path = None
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
    # 容器环境变量提供 project_ids 时同步内存值，避免重载后被旧环境变量覆盖。
    sync_project_ids_env(appended_ids)
    return appended_ids


# ===========五、模块调试入口==========
if __name__ == "__main__":
    # config：用于人工核对本段解析结果的本体配置实例。
    config = OntologyConfig()
    print("平台根地址:", config.PLATFORM_BASE_URL)
    print("项目 ID 列表:", ", ".join(config.PROJECT_IDS))
    print("主项目 ID:", config.PROJECT_ID)
    print("入库元素类型:", ", ".join(config.INDEXED_ELEMENT_TYPES))
    print("Milvus database:", config.DATABASE_NAME)
    print("元素集合前缀:", config.COLLECTION_PREFIX)
    print("Milvus 账本集合:", config.LEDGER_COLLECTION_NAME)
    print("稠密度量:", config.METRIC_TYPE)
    print("检索参数 k / 召回放大:", config.RETRIEVAL_K, "/", config.RECALL_RATIO)
    print("编码批大小:", config.ENCODE_BATCH_SIZE)
    print("请求超时（秒）:", config.TIMEOUT_SECONDS)
    # 令牌绝不打印内容，只报告是否已配置。
    print("接口令牌:", "已配置" if config.API_TOKEN else "未配置")
