"""创建 RAG 服务统一日志记录器。

主要 Input：日志记录器名称和日志文件路径。
主要 Output：同时写入控制台与文件的 ``logging.Logger`` 实例。
"""

import logging
import os

from base.config import Config


# ===========一、日志初始化==========
def setup_logger(name: str, log_file: str = "logs/app.log") -> logging.Logger:
    """创建控制台与文件日志记录器。

    Args:
        name: 日志记录器名称。
        log_file: 日志文件路径。
    Returns:
        已设置日志级别、格式和处理器的记录器。
    Raises:
        OSError: 日志目录或日志文件无法创建时抛出。
    """
    # log_dir：日志文件所在目录；相对路径无目录时无需创建。
    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    # app_logger：本服务使用的日志记录器。
    app_logger = logging.getLogger(name)
    app_logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(name)s - %(asctime)s - %(levelname)s - %(message)s"
    )

    #   1. 控制台输出 INFO 及以上日志
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)

    #   2. 文件记录 DEBUG 及以上日志
    file_handler = logging.FileHandler(filename=log_file, encoding="utf-8", mode="a")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)

    # 处理器列表：仅在首次初始化时挂载，避免重复输出。
    if not app_logger.handlers:
        app_logger.addHandler(console_handler)
        app_logger.addHandler(file_handler)

    return app_logger


# ===========二、模块导出==========
# logger：供各业务模块复用的包级日志记录器。
logger = setup_logger("rag-servers", Config().LOG_FILE)
