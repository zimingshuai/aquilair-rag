"""配置模块共用的路径与枚举常量（避免 Config 与 OntologyConfig 循环导入）。

主要 Input：无（模块级只读常量）。
主要 Output：项目根目录、默认配置/凭据路径与度量枚举常量。
"""

import os


# ===========一、配置路径==========
# PROJECT_ROOT：项目根目录（rag-servers）。
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# DEFAULT_CONFIG_PATH：默认配置文件路径。
DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.ini")
# DOTENV_PATH：敏感凭据文件路径（.env，不提交版本库）。
DOTENV_PATH = os.path.join(PROJECT_ROOT, ".env")


# ===========二、枚举合法取值==========
# VALID_METRIC_TYPES：[retrieval]/[ontology] metric_type 合法取值（稠密向量度量）。
VALID_METRIC_TYPES = ("IP", "COSINE", "L2")
