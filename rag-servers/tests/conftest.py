"""pytest 全局环境隔离：日志目录与配置文件均指向测试专用位置。

主要 Input：pytest 启动时的进程环境。
主要 Output：在导入任何业务模块之前设置 ``RAG_LOG_DIR``（临时目录）与
``RAG_CONFIG_FILE``（仓库内测试配置文件），并清除本机环境里的真实密钥变量，
使测试不依赖本地 config.ini/.env、不污染真实日志目录。
"""

import os
import pathlib
import tempfile


# 在任何测试模块导入业务代码（base.create_logger / 配置单例在导入期初始化）
# 之前完成隔离：日志临时目录 + 测试配置 + 清除本机密钥变量。
os.environ["RAG_LOG_DIR"] = tempfile.mkdtemp(prefix="rag-servers-tests-")
os.environ["RAG_CONFIG_FILE"] = str(
    pathlib.Path(__file__).with_name("config.test.ini").resolve()
)
for _secret_env in (
    "RAG_ADMIN_API_KEY",
    "RAG_API_KEYS",
    "RAG_EMBEDDING_API_KEY",
    "RAG_ARK_API_KEY",
    "RAG_METADATA_API_TOKEN",
):
    os.environ.pop(_secret_env, None)
# 阻断 pymilvus 导入时 load_dotenv() 把旧 .env 重新注入进程环境。
import base.dotenv_guard as _dotenv_guard  # noqa: E402, F401
