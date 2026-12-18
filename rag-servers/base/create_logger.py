"""创建 RAG 服务统一日志记录器，并维护请求级日志上下文。

主要 Input：日志记录器名称、日志文件路径与当前请求的 request_id。
主要 Output：同时写入控制台与文件的 ``logging.Logger`` 实例；日志行带
``[request_id]`` 字段，供访问日志与业务日志关联。
"""

import contextvars
import logging
import os

from base.config import Config


# ===========一、日志初始化==========
_request_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "rag_request_id", default="-"
)


def bind_request_id(value: str) -> contextvars.Token:
    """绑定当前异步上下文的请求标识。

    Args:
        value: 已清洗的请求标识。
    Returns:
        ContextVar token，供请求结束后重置。
    """
    return _request_id.set(value)


def reset_request_id(token: contextvars.Token) -> None:
    """恢复绑定前的请求标识。

    Args:
        token: ``bind_request_id`` 返回的 token。
    Returns:
        None。
    """
    _request_id.reset(token)


def get_request_id() -> str:
    """读取当前上下文的请求标识（未绑定时为 ``-``）。

    Returns:
        请求标识字符串。
    """
    return _request_id.get()


class _RequestIdFilter(logging.Filter):
    """为每条日志记录注入当前请求标识，避免格式串缺字段报错。"""

    def filter(self, record: logging.LogRecord) -> bool:
        """注入 ``request_id`` 属性。

        Args:
            record: 待输出的日志记录。
        Returns:
            恒为 True（不丢弃日志）。
        """
        record.request_id = _request_id.get()
        return True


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
        "%(name)s - %(asctime)s - %(levelname)s - [%(request_id)s] - %(message)s"
    )
    request_filter = _RequestIdFilter()

    #   1. 控制台输出 INFO 及以上日志
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)
    console_handler.addFilter(request_filter)

    #   2. 文件记录 DEBUG 及以上日志
    file_handler = logging.FileHandler(filename=log_file, encoding="utf-8", mode="a")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)
    file_handler.addFilter(request_filter)

    # 处理器列表：仅在首次初始化时挂载，避免重复输出。
    if not app_logger.handlers:
        app_logger.addHandler(console_handler)
        app_logger.addHandler(file_handler)

    return app_logger


# ===========二、模块导出==========
# logger：供各业务模块复用的包级日志记录器。
logger = setup_logger("rag-servers", Config().LOG_FILE)
