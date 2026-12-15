"""读取并校验本体元数据检索配置（config.ini ``[ontology]`` 段）。

主要 Input：INI 配置文件路径与环境变量 ``RAG_METADATA_API_TOKEN``。
主要 Output：包含平台地址、项目标识、Milvus 集合/索引参数与检索
调参项的 ``OntologyConfig`` 实例。

与 ``base/config.py`` 同构（初始化即校验，fail-fast）：非法值直接抛
``ValueError``，不做静默回退。``base/config.py`` 纯代码行余量已尽，
本段配置独立放在本模块，仅复用其路径常量与 ``.env`` 加载副作用。
令牌只进内存属性 ``API_TOKEN``，绝不写入日志、异常消息或调试输出；
令牌为空不属配置期错误（服务其他功能不依赖它），由客户端在使用时检查。
"""

import configparser
import os

# base.config：导入即触发 .env 加载（load_dotenv），必须先于令牌读取执行；
# DEFAULT_CONFIG_PATH：默认配置文件路径，直接复用其常量。
from base.config import DEFAULT_CONFIG_PATH
from core.vector_schema import validate_dense_params


# ===========一、模块常量==========
# METADATA_API_TOKEN_ENV：本体平台接口令牌的环境变量名。
METADATA_API_TOKEN_ENV = "RAG_METADATA_API_TOKEN"
# VALID_ONTOLOGY_INDEX_TYPES：[ontology] dense_index_type 合法取值；
# 元数据集合规模小，只保留 FLAT / IVF_FLAT / HNSW 三类。
VALID_ONTOLOGY_INDEX_TYPES = ("FLAT", "IVF_FLAT", "HNSW")


# ===========二、配置解析==========
class OntologyConfig:
    """集中管理本体元数据检索配置。

    Input:
        config_file: INI 配置文件路径，默认读取项目根目录的 ``config.ini``。
    Return:
        初始化后通过大写实例属性提供平台地址（``PLATFORM_BASE_URL``）、
        项目标识（``PROJECT_ID``）、令牌（``API_TOKEN``）、Milvus
        集合与稠密索引参数（``COLLECTION_NAME`` / ``LEDGER_COLLECTION_NAME`` /
        ``DENSE_INDEX_TYPE`` / ``METRIC_TYPE`` / ``NLIST`` / ``NPROBE`` /
        ``HNSW_*``）、检索调参项（``RETRIEVAL_K`` / ``RECALL_RATIO`` /
        ``ENCODE_BATCH_SIZE``）与请求超时（``TIMEOUT_SECONDS``）。

    平台地址与项目 ID 是必填业务值（只允许配置在 config.ini，代码不内置
    默认），缺失即抛 ``ValueError``；其余调参项带默认值。
    """

    def __init__(self, config_file: str = DEFAULT_CONFIG_PATH) -> None:
        """读取 ``[ontology]`` 段并初始化全部配置字段。

        ``platform_base_url`` 与 ``project_id`` 为必填项（代码不内置默认，
        段或键缺失时读为空，校验即抛错）；其余调参项在段或键缺失时回退
        默认值。字段全部就绪后统一校验，非法即抛错。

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
        # PROJECT_ID：本体项目 ID（接口路径参数）。
        self.PROJECT_ID = self.cf.get("ontology", "project_id", fallback="")
        # API_TOKEN：平台接口令牌（环境变量优先，来自 .env 或 shell；
        # 为空不报错，由 metadata_client 在使用时 fail-fast）。
        self.API_TOKEN = os.getenv(METADATA_API_TOKEN_ENV, "")

        #   2. Milvus 本体集合配置
        # COLLECTION_NAME：本体元数据在 Milvus 中的集合名。
        self.COLLECTION_NAME = self.cf.get(
            "ontology", "collection_name", fallback="rag_ontology"
        )
        # LEDGER_COLLECTION_NAME：本体模型账本在 Milvus 中的集合名（带占位向量字段）。
        self.LEDGER_COLLECTION_NAME = self.cf.get(
            "ontology", "ledger_collection_name", fallback="rag_ontology_ledger"
        )
        # DENSE_INDEX_TYPE：稠密索引类型（strip 后统一大写）。
        self.DENSE_INDEX_TYPE = (
            self.cf.get("ontology", "dense_index_type", fallback="FLAT")
            .strip()
            .upper()
        )
        # METRIC_TYPE：稠密向量度量（strip 后统一大写）。
        self.METRIC_TYPE = (
            self.cf.get("ontology", "metric_type", fallback="IP").strip().upper()
        )

        #   3. 索引家族专属参数（数值项统一 getint）
        # NLIST/NPROBE：仅 IVF_FLAT 生效——聚类中心数与查询簇数。
        self.NLIST = self.cf.getint("ontology", "nlist", fallback=10)
        self.NPROBE = self.cf.getint("ontology", "nprobe", fallback=2)
        # HNSW_M/HNSW_EF_CONSTRUCTION/HNSW_EF：仅 HNSW 生效——建图连接数、
        # 建图候选队列与查询候选队列。
        self.HNSW_M = self.cf.getint("ontology", "hnsw_m", fallback=16)
        self.HNSW_EF_CONSTRUCTION = self.cf.getint(
            "ontology", "hnsw_ef_construction", fallback=200
        )
        self.HNSW_EF = self.cf.getint("ontology", "hnsw_ef", fallback=128)

        #   4. 检索调参项与请求超时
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

        #   5. 调参项合法性校验（非法值直接抛错，不静默回退）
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
        #   1. 必填项：平台地址未配置或协议前缀非法、项目 ID 未配置。
        if not self.PLATFORM_BASE_URL:
            violations.append("[ontology] platform_base_url 未配置")
        elif not self.PLATFORM_BASE_URL.startswith(("http://", "https://")):
            violations.append(
                f"[ontology] platform_base_url={self.PLATFORM_BASE_URL!r} "
                "非法，须以 http:// 或 https:// 开头"
            )
        if not self.PROJECT_ID:
            violations.append("[ontology] project_id 未配置")
        #   2. 必填集合名：collection_name 不可为空。
        if not self.COLLECTION_NAME:
            violations.append("[ontology] collection_name 不可为空")
        #   3. 索引类型枚举：必须在本体集合的三类合法取值内。
        if self.DENSE_INDEX_TYPE not in VALID_ONTOLOGY_INDEX_TYPES:
            violations.append(
                f"[ontology] dense_index_type={self.DENSE_INDEX_TYPE!r} 非法，"
                f"可选：{VALID_ONTOLOGY_INDEX_TYPES}"
            )
        #   4. 稠密索引参数族：委托 core.vector_schema 按索引类型校验。
        self._check_dense_params(violations)
        #   5. 数值项：全部必须为正数（与当前索引类型无关）。
        positive_items = (
            ("retrieval_k", self.RETRIEVAL_K),
            ("recall_ratio", self.RECALL_RATIO),
            ("encode_batch_size", self.ENCODE_BATCH_SIZE),
            ("timeout_seconds", self.TIMEOUT_SECONDS),
            ("nlist", self.NLIST),
            ("nprobe", self.NPROBE),
            ("hnsw_m", self.HNSW_M),
            ("hnsw_ef_construction", self.HNSW_EF_CONSTRUCTION),
            ("hnsw_ef", self.HNSW_EF),
        )
        for field, value in positive_items:
            if value <= 0:
                violations.append(f"[ontology] {field}={value} 必须为正数")

        if violations:
            raise ValueError(
                "config.ini 配置非法，请修正后重启：\n- " + "\n- ".join(violations)
            )

    def _check_dense_params(self, violations: list[str]) -> None:
        """委托 ``core.vector_schema`` 校验稠密索引参数并改写段名。

        ``validate_dense_params`` 的异常消息固定指向 ``[retrieval]`` 段，
        而本段名为 ``[ontology]``——捕获后把段名替换为本段名再并入违规
        清单，避免错误消息指向错误的配置段。FLAT 无家族专属参数，
        对应参数不传（即 None）；IVF_FLAT 传 nlist/nprobe，HNSW 传
        hnsw_m/ef_construction。

        Args:
            violations: 累积违规描述的列表（原地追加）。
        Returns:
            None。
        """
        # family_params：按索引类型决定传入的家族专属参数（FLAT 为空 = 全 None）。
        family_params: dict = {}
        if self.DENSE_INDEX_TYPE == "IVF_FLAT":
            family_params = {"nlist": self.NLIST, "nprobe": self.NPROBE}
        elif self.DENSE_INDEX_TYPE == "HNSW":
            family_params = {
                "hnsw_m": self.HNSW_M,
                "ef_construction": self.HNSW_EF_CONSTRUCTION,
            }
        try:
            validate_dense_params(self.DENSE_INDEX_TYPE, self.METRIC_TYPE, **family_params)
        except ValueError as exc:
            # 段名改写：core 校验消息固定写 [retrieval]，替换为本段名 [ontology]。
            violations.append(
                str(exc).replace("config.ini [retrieval]", "config.ini [ontology]")
            )


# ===========四、模块调试入口==========
if __name__ == "__main__":
    # config：用于人工核对本段解析结果的本体配置实例。
    config = OntologyConfig()
    print("平台根地址:", config.PLATFORM_BASE_URL)
    print("项目 ID:", config.PROJECT_ID)
    print("Milvus 集合:", config.COLLECTION_NAME)
    print("Milvus 账本集合:", config.LEDGER_COLLECTION_NAME)
    print("索引类型 / 度量:", config.DENSE_INDEX_TYPE, "/", config.METRIC_TYPE)
    print("IVF 参数 nlist / nprobe:", config.NLIST, "/", config.NPROBE)
    print(
        "HNSW 参数 m / ef_construction / ef:",
        config.HNSW_M,
        "/",
        config.HNSW_EF_CONSTRUCTION,
        "/",
        config.HNSW_EF,
    )
    print("检索参数 k / 召回放大:", config.RETRIEVAL_K, "/", config.RECALL_RATIO)
    print("编码批大小:", config.ENCODE_BATCH_SIZE)
    print("请求超时（秒）:", config.TIMEOUT_SECONDS)
    # 令牌绝不打印内容，只报告是否已配置。
    print("接口令牌:", "已配置" if config.API_TOKEN else "未配置")
