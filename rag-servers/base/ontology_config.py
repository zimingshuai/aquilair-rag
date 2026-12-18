"""读取并校验本体元数据检索配置（config.ini ``[ontology]`` 段）。

主要 Input：INI 配置文件路径与环境变量 ``RAG_METADATA_API_TOKEN``。
主要 Output：包含平台地址、项目标识列表（支持多个本体项目）、默认检索
项目（``DEFAULT_PROJECT_ID``）、入库元素类型集合（``INDEXED_ELEMENT_TYPES``）、
Milvus database 名（``DATABASE_NAME``，本体知识库独立于文档库的 database）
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

import configparser
import os
import re

# DEFAULT_CONFIG_PATH：默认配置文件路径；VALID_METRIC_TYPES：度量枚举，
# 本段 metric_type 与全局 [retrieval] 复用同一份合法取值。
from base.config_constants import DEFAULT_CONFIG_PATH, DOTENV_PATH, VALID_METRIC_TYPES


# ===========一、模块常量==========
# METADATA_API_TOKEN_ENV：本体平台接口令牌的环境变量名。
METADATA_API_TOKEN_ENV = "RAG_METADATA_API_TOKEN"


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
        惯用入口）、默认检索项目（``DEFAULT_PROJECT_ID``，检索编排缺省
        只查该项目）、令牌（``API_TOKEN``）、入库元素类型集合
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

    def __init__(self, config_file: str = DEFAULT_CONFIG_PATH) -> None:
        """读取 ``[ontology]`` 段并初始化全部配置字段。

        ``platform_base_url`` 与 ``project_ids`` 为必填项（代码不内置默认，
        段或键缺失时读为空，校验即抛错）；``project_ids`` 缺省时回退读
        旧键 ``project_id``（单值，向后兼容）。其余调参项在段或键缺失时
        回退默认值。字段全部就绪后统一校验，非法即抛错。

        Args:
            config_file: 待读取的 INI 配置文件路径。
        Returns:
            None。
        Raises:
            ValueError: 任一配置项非法时抛出，消息一次性列出全部违规项。
        """
        # cf：配置解析器；[ontology] 段缺失时 get 带 fallback 不抛错。
        self.cf = configparser.ConfigParser()
        self.cf.read(config_file, encoding="utf-8")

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
        # API_TOKEN：平台接口令牌（环境变量优先，来自 .env 或 shell；
        # 为空不报错，由 metadata_client 在使用时 fail-fast）。
        self.API_TOKEN = os.getenv(METADATA_API_TOKEN_ENV, "")
        # INDEXED_ELEMENT_TYPES：入库并参与检索的元素类型（逗号分隔、
        # 去空白、小写、去空、去重保序）；必填项，缺失或空在校验抛错。
        self.INDEXED_ELEMENT_TYPES = parse_indexed_element_types(
            self.cf.get("ontology", "indexed_element_types", fallback="")
        )

        #   2. Milvus 本体集合配置
        # DATABASE_NAME：本体知识库独立的 Milvus database 名（文档库在
        # [milvus] database_name，两库隔离互不影响）；必填项，代码不内置默认。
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
        # DEFAULT_PROJECT_ID：默认检索项目（缺省取 project_ids 首项）；
        # 读取顺序必须在 PROJECT_IDS 之后（fallback 依赖它）。
        self.DEFAULT_PROJECT_ID = self.cf.get(
            "ontology", "default_project_id", fallback=""
        ).strip() or (self.PROJECT_IDS[0] if self.PROJECT_IDS else "")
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
        # TIMEOUT_SECONDS：平台接口请求超时（秒）。
        self.TIMEOUT_SECONDS = self.cf.getint("ontology", "timeout_seconds", fallback=30)

        #   4. 调参项合法性校验（非法值直接抛错，不静默回退）
        self._validate()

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
        #   3. 默认检索项目：必须在配置项目列表内（不在则点名并列出可选）。
        if not self.DEFAULT_PROJECT_ID:
            violations.append("[ontology] default_project_id 未配置（project_ids 为空时无默认项目）")
        elif self.DEFAULT_PROJECT_ID not in self.PROJECT_IDS:
            violations.append(
                f"[ontology] default_project_id={self.DEFAULT_PROJECT_ID!r} "
                f"不在 project_ids 内，可选：{list(self.PROJECT_IDS)}"
            )
        #   4. 度量方式枚举：必须在 IP / COSINE / L2 内（与全局 [retrieval] 同一份枚举）。
        if self.METRIC_TYPE not in VALID_METRIC_TYPES:
            violations.append(
                f"[ontology] metric_type={self.METRIC_TYPE!r} 非法，"
                f"可选：{VALID_METRIC_TYPES}"
            )
        #   5. 数值项：全部必须为正数。
        positive_items = (
            ("retrieval_k", self.RETRIEVAL_K),
            ("recall_ratio", self.RECALL_RATIO),
            ("encode_batch_size", self.ENCODE_BATCH_SIZE),
            ("timeout_seconds", self.TIMEOUT_SECONDS),
        )
        for field, value in positive_items:
            if value <= 0:
                violations.append(f"[ontology] {field}={value} 必须为正数")

        if violations:
            raise ValueError(
                "config.ini 配置非法，请修正后重启：\n- " + "\n- ".join(violations)
            )


# ===========四、模块调试入口==========
if __name__ == "__main__":
    # 单独运行本入口时先加载 .env（服务进程由 base.config 加载），否则令牌会被误报为未配置。
    from dotenv import load_dotenv

    load_dotenv(DOTENV_PATH, override=False)
    # config：用于人工核对本段解析结果的本体配置实例。
    config = OntologyConfig()
    print("平台根地址:", config.PLATFORM_BASE_URL)
    print("项目 ID 列表:", ", ".join(config.PROJECT_IDS))
    print("主项目 ID:", config.PROJECT_ID)
    print("默认检索项目:", config.DEFAULT_PROJECT_ID)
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
