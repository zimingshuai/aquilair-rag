"""配置模块共用的路径与枚举常量（避免 Config 与 OntologyConfig 循环导入）。

主要 Input：无（模块级只读常量与配置文件路径解析函数）。
主要 Output：项目根目录、默认配置路径、配置文件路径解析与度量枚举常量。
"""

import os


# ===========一、配置路径==========
# PROJECT_ROOT：项目根目录（rag-servers）。
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# DEFAULT_CONFIG_PATH：默认配置文件路径（本地 config.ini，不提交版本库）。
DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.ini")
# CONFIG_FILE_ENV：配置文件路径覆盖环境变量名（测试/临时实例可指向其他配置文件）。
CONFIG_FILE_ENV = "RAG_CONFIG_FILE"


# ===========二、配置文件路径解析==========
def resolve_config_path(config_file: str | None = None) -> str:
    """解析配置文件路径：显式入参 > 环境变量 RAG_CONFIG_FILE > 默认 config.ini。

    Args:
        config_file: 显式传入的配置文件路径；None 时读环境变量与默认路径。
    Returns:
        实际读取的配置文件路径字符串。
    """
    if config_file:
        return config_file
    # env_path：环境变量显式指定的配置文件路径（空串按未配置处理）。
    env_path = os.getenv(CONFIG_FILE_ENV, "").strip()
    return env_path or DEFAULT_CONFIG_PATH


# ===========三、枚举合法取值==========
# VALID_METRIC_TYPES：[retrieval]/[ontology] metric_type 合法取值（稠密向量度量）。
VALID_METRIC_TYPES = ("IP", "COSINE", "L2")
# VALID_FUSION_STRATEGIES：[retrieval] fusion_strategy 合法取值。
VALID_FUSION_STRATEGIES = ("weighted", "rrf")
# VALID_LOG_LEVELS：日志级别合法取值（[logger] console_level / file_level）。
VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
# VALID_BOOLEAN_TEXTS：布尔配置项合法文本（如 trace_path_details/docs_enabled）。
VALID_BOOLEAN_TEXTS = ("true", "false", "1", "0", "yes", "no", "on", "off")
