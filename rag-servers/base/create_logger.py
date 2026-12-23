"""创建 RAG 服务统一日志记录器，并维护请求级日志上下文。

主要 Input：日志记录器名称、日志根目录、终端/文件日志级别、日期目录保留
天数与当前请求的 request_id。
主要 Output：同时输出到控制台与按日期目录分文件（``app.log`` /
``access.log`` / ``audit.log``）的 ``logging.Logger`` 实例；日志记录按
``log_category`` 属性（app / access / audit，缺省 app）分流到对应文件，
日志行带 ``[request_id]`` 字段供访问日志与业务日志关联。

文件布局：``<log_dir>/YYYY-MM-DD/app.log``（业务与系统日志）、
``access.log``（HTTP 访问日志，仅落文件不进终端）、``audit.log``（管理
写操作审计）；跨天自动切换文件，并按保留天数清理过期的日期目录。
"""

import contextvars
import logging
import os
import re
import shutil
import threading
from datetime import datetime, timedelta

from base.config import register_reload_callback, shared_config


# ===========一、日志常量与上下文==========
# LOG_CATEGORY_APP / ACCESS / AUDIT：日志分类属性取值（extra={"log_category": ...}）。
LOG_CATEGORY_APP = "app"
LOG_CATEGORY_ACCESS = "access"
LOG_CATEGORY_AUDIT = "audit"
# _DATE_DIR_PATTERN：可清理的日期目录名格式（只清理 YYYY-MM-DD 目录）。
_DATE_DIR_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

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


# ===========二、日志处理器与分类过滤==========
class _CategoryFilter(logging.Filter):
    """按日志分类放行记录（缺失 ``log_category`` 属性时视为 app）。"""

    def __init__(self, categories: tuple[str, ...]) -> None:
        """保存允许输出的日志分类集合。

        Args:
            categories: 允许通过该处理器的 log_category 取值。
        Returns:
            None。
        """
        super().__init__()
        self.categories = categories

    def filter(self, record: logging.LogRecord) -> bool:
        """判断日志记录分类是否属于本处理器允许集合。

        Args:
            record: 待输出的日志记录。
        Returns:
            属于允许分类时 True。
        """
        return getattr(record, "log_category", LOG_CATEGORY_APP) in self.categories


class _DailyDirectoryFileHandler(logging.Handler):
    """按本地日期分目录写入日志文件（``<log_dir>/YYYY-MM-DD/<filename>``）。

    Input:
        log_dir: 日志根目录（绝对路径）；filename: 日期目录内文件名；
        level: 处理器最低级别；retention_days: 日期目录保留天数（0=不清理）；
        encoding: 文件编码；max_file_bytes: 单文件大小轮转上限（0=不轮转）；
        backup_count: 轮转保留的历史备份文件数（至少 1）；
        flush_interval_seconds: 延迟 flush 间隔秒数（0=每条立即 flush）。
    Return:
        作为 ``logging.Handler`` 挂到记录器；``emit`` 时按当日日期切换文件，
        超过大小上限时轮转为 ``<filename>.1`` 等备份文件。
    """

    def __init__(
        self,
        log_dir: str,
        filename: str,
        level: int = logging.NOTSET,
        retention_days: int = 0,
        encoding: str = "utf-8",
        max_file_bytes: int = 0,
        backup_count: int = 3,
        flush_interval_seconds: float = 0.0,
    ) -> None:
        """保存日志目录、文件名与保留天数，并立即清理一次过期日期目录。

        Args:
            log_dir: 日志根目录（绝对路径）。
            filename: 日期目录内的日志文件名。
            level: 处理器最低级别（logging 数值）。
            retention_days: 日期目录保留天数（0 = 不清理）。
            encoding: 文件编码。
            max_file_bytes: 单文件大小上限（字节；0 = 不按大小轮转）。
            backup_count: 轮转备份文件数（至少 1）。
            flush_interval_seconds: 延迟 flush 间隔秒数（0 = 每条立即 flush）。
        Returns:
            None。
        """
        super().__init__(level)
        self.log_dir = log_dir
        self.filename = filename
        self.retention_days = retention_days
        self.encoding = encoding
        # max_file_bytes / backup_count：单文件大小轮转配置（0 表示关闭轮转）。
        self.max_file_bytes = max_file_bytes
        self.backup_count = backup_count
        # flush_interval_seconds：延迟 flush 间隔（0 表示每条日志立即落盘）。
        self.flush_interval_seconds = max(0.0, float(flush_interval_seconds))
        # _current_date / _stream / _stream_size：当前日期、追加流与当前文件字节数。
        self._current_date: str | None = None
        self._stream = None
        self._stream_size = 0
        # _flush_timer：延迟 flush 定时器（非 None 表示存在待落盘日志）。
        self._flush_timer: threading.Timer | None = None
        os.makedirs(log_dir, exist_ok=True)
        self._prune_old_directories()

    def reconfigure(
        self,
        log_dir: str,
        retention_days: int,
        max_file_bytes: int,
        backup_count: int,
        flush_interval_seconds: float = 0.0,
    ) -> None:
        """热加载时更新日志目录、保留天数与轮转参数（关闭旧流，下次写入重开）。

        Args:
            log_dir: 新的日志根目录。
            retention_days: 新的日期目录保留天数（0 = 不清理）。
            max_file_bytes: 新的单文件大小上限（0 = 不轮转）。
            backup_count: 新的轮转备份文件数。
            flush_interval_seconds: 新的延迟 flush 间隔秒数（0 = 每条立即 flush）。
        Returns:
            None。
        """
        self.acquire()
        try:
            self.log_dir = log_dir
            self.retention_days = retention_days
            self.max_file_bytes = max_file_bytes
            self.backup_count = backup_count
            self.flush_interval_seconds = max(0.0, float(flush_interval_seconds))
            if self._stream is not None:
                self._flush_stream()
                self._stream.close()
                self._stream = None
            self._current_date = None
            self._stream_size = 0
            os.makedirs(log_dir, exist_ok=True)
            self._prune_old_directories()
        finally:
            self.release()

    @staticmethod
    def _today() -> str:
        """返回本地日期字符串（YYYY-MM-DD）。"""
        return datetime.now().strftime("%Y-%m-%d")

    def _prune_old_directories(self) -> None:
        """按保留天数清理日志根目录下过期的 YYYY-MM-DD 日期目录。"""
        if self.retention_days <= 0:
            return
        cutoff = (datetime.now() - timedelta(days=self.retention_days)).strftime(
            "%Y-%m-%d"
        )
        try:
            entries = os.listdir(self.log_dir)
        except OSError:
            return
        for name in entries:
            if not _DATE_DIR_PATTERN.match(name) or name >= cutoff:
                continue
            shutil.rmtree(os.path.join(self.log_dir, name), ignore_errors=True)

    def _open_stream(self, date_text: str) -> None:
        """打开指定日期目录的日志追加流并记录当前文件大小。

        Args:
            date_text: 目标日期字符串（YYYY-MM-DD）。
        Returns:
            None。
        """
        directory = os.path.join(self.log_dir, date_text)
        os.makedirs(directory, exist_ok=True)
        self._stream = open(
            os.path.join(directory, self.filename), "a", encoding=self.encoding
        )
        self._stream_size = os.fstat(self._stream.fileno()).st_size
        self._current_date = date_text

    def _cancel_flush_timer(self) -> None:
        """取消尚未触发的延迟 flush 定时器（锁内调用）。"""
        if self._flush_timer is not None:
            self._flush_timer.cancel()
            self._flush_timer = None

    def _flush_stream(self) -> None:
        """立即把当前流的缓冲落盘并取消延迟 flush 定时器（锁内调用）。"""
        self._cancel_flush_timer()
        if self._stream is not None:
            self._stream.flush()

    def _on_flush_timer(self) -> None:
        """定时器回调：锁内把延迟缓冲写入磁盘（失败抛给线程异常钩子，不静默）。"""
        self.acquire()
        try:
            self._flush_timer = None
            if self._stream is not None:
                self._stream.flush()
        finally:
            self.release()

    def _switch_date(self, date_text: str) -> None:
        """切换到指定日期文件（关闭旧流、清理过期目录、打开新追加流）。

        Args:
            date_text: 目标日期字符串（YYYY-MM-DD）。
        Returns:
            None。
        """
        if self._stream is not None:
            self._flush_stream()
            self._stream.close()
            self._stream = None
        self._prune_old_directories()
        self._open_stream(date_text)

    def _rotate(self, date_text: str) -> None:
        """把当前日期日志文件轮转为编号备份并重新打开空文件。

        Args:
            date_text: 当前日期字符串（YYYY-MM-DD）。
        Returns:
            None。
        """
        if self._stream is not None:
            self._flush_stream()
            self._stream.close()
            self._stream = None
        directory = os.path.join(self.log_dir, date_text)
        base_path = os.path.join(directory, self.filename)
        # 备份编号从旧到新依次后移，丢弃超过 backup_count 的最旧备份。
        for backup_index in range(self.backup_count - 1, 0, -1):
            source = f"{base_path}.{backup_index}"
            target = f"{base_path}.{backup_index + 1}"
            if os.path.exists(source):
                os.replace(source, target)
        if self.backup_count >= 1 and os.path.exists(base_path):
            os.replace(base_path, f"{base_path}.1")
        self._open_stream(date_text)

    def emit(self, record: logging.LogRecord) -> None:
        """把一条日志记录写入当日文件（必要时轮转，异常交 logging.handleError）。

        Args:
            record: 待写入的日志记录。
        Returns:
            None。
        """
        try:
            date_text = self._today()
            if date_text != self._current_date or self._stream is None:
                self._switch_date(date_text)
            # line：格式化后的完整日志行（含换行）。
            line = self.format(record) + "\n"
            # line_size：按 UTF-8 字节计的日志行大小（与 max_file_bytes 同口径）。
            line_size = len(line.encode(self.encoding))
            if (
                self.max_file_bytes > 0
                and self._stream_size > 0
                and self._stream_size + line_size > self.max_file_bytes
            ):
                self._rotate(date_text)
            self._stream.write(line)
            self._stream_size += line_size
            if self.flush_interval_seconds <= 0:
                self._flush_stream()
            elif self._flush_timer is None:
                timer = threading.Timer(
                    self.flush_interval_seconds, self._on_flush_timer
                )
                timer.daemon = True
                self._flush_timer = timer
                timer.start()
        except Exception:
            self.handleError(record)

    def flush(self) -> None:
        """显式 flush：立即把缓冲落盘（取消待触发的延迟 flush 定时器）。

        Returns:
            None。
        """
        self.acquire()
        try:
            self._flush_stream()
        finally:
            self.release()

    def close(self) -> None:
        """关闭已打开的日志流并释放处理器资源（关闭前先落盘缓冲）。

        Returns:
            None。
        """
        self.acquire()
        try:
            self._cancel_flush_timer()
            if self._stream is not None:
                try:
                    self._stream.flush()
                finally:
                    self._stream.close()
                    self._stream = None
        finally:
            self.release()
        super().close()


# ===========三、记录器装配==========
def _resolve_level(level: str) -> int:
    """把日志级别名称转换为 logging 数值。

    Args:
        level: 级别名（DEBUG / INFO / WARNING / ERROR / CRITICAL）。
    Returns:
        logging 级别数值。
    Raises:
        ValueError: 级别名非法时抛出。
    """
    value = getattr(logging, str(level).upper(), None)
    if not isinstance(value, int):
        raise ValueError(f"非法日志级别：{level}")
    return value


def _build_handlers(
    log_dir: str,
    console_level: str,
    file_level: str,
    retention_days: int,
    max_file_bytes: int = 0,
    backup_count: int = 3,
    flush_interval_seconds: float = 0.0,
) -> list[logging.Handler]:
    """构造控制台与分类文件处理器（全部共享格式与请求标识过滤器）。

    Args:
        log_dir: 日志根目录。
        console_level: 终端输出级别名。
        file_level: 文件输出级别名。
        retention_days: 日期目录保留天数。
        max_file_bytes: 单文件大小轮转上限（0 = 不轮转）。
        backup_count: 轮转备份文件数。
        flush_interval_seconds: 延迟 flush 间隔秒数（0 = 每条立即 flush）。
    Returns:
        处理器列表：终端（app + audit）、app.log、access.log、audit.log。
    """
    formatter = logging.Formatter(
        "%(name)s - %(asctime)s - %(levelname)s - [%(request_id)s] - %(message)s"
    )
    handlers: list[logging.Handler] = []

    #   1. 控制台：只输出业务与审计日志（INFO+ 默认），access 只落文件降噪。
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(_resolve_level(console_level))
    console_handler.addFilter(_RequestIdFilter())
    console_handler.addFilter(
        _CategoryFilter((LOG_CATEGORY_APP, LOG_CATEGORY_AUDIT))
    )
    handlers.append(console_handler)

    #   2. 文件：按类别写入日期目录下的独立文件，避免全部混在单一日志里。
    file_level_number = _resolve_level(file_level)
    for filename, categories in (
        ("app.log", (LOG_CATEGORY_APP,)),
        ("access.log", (LOG_CATEGORY_ACCESS,)),
        ("audit.log", (LOG_CATEGORY_AUDIT,)),
    ):
        file_handler = _DailyDirectoryFileHandler(
            log_dir,
            filename,
            level=file_level_number,
            retention_days=retention_days,
            max_file_bytes=max_file_bytes,
            backup_count=backup_count,
            flush_interval_seconds=flush_interval_seconds,
        )
        file_handler.setFormatter(formatter)
        file_handler.addFilter(_RequestIdFilter())
        file_handler.addFilter(_CategoryFilter(categories))
        handlers.append(file_handler)
    return handlers


def setup_logger(
    name: str,
    log_dir: str = "logs",
    console_level: str = "INFO",
    file_level: str = "DEBUG",
    retention_days: int = 14,
    max_file_bytes: int = 0,
    backup_count: int = 3,
    flush_interval_seconds: float = 0.0,
) -> logging.Logger:
    """创建控制台与按日期分文件日志记录器。

    Args:
        name: 日志记录器名称。
        log_dir: 日志根目录。
        console_level: 终端输出级别名。
        file_level: 文件输出级别名。
        retention_days: 日期目录保留天数（0 = 不清理）。
        max_file_bytes: 单文件大小轮转上限（0 = 不轮转）。
        backup_count: 轮转备份文件数。
        flush_interval_seconds: 延迟 flush 间隔秒数（0 = 每条立即 flush）。
    Returns:
        已设置级别与处理器的记录器（已有处理器时不重复挂载）。
    Raises:
        OSError: 日志目录无法创建时抛出。
        ValueError: 日志级别名非法时抛出。
    """
    app_logger = logging.getLogger(name)
    app_logger.setLevel(logging.DEBUG)
    # 处理器列表：仅在首次初始化时挂载，避免重复输出。
    if not app_logger.handlers:
        for handler in _build_handlers(
            log_dir,
            console_level,
            file_level,
            retention_days,
            max_file_bytes=max_file_bytes,
            backup_count=backup_count,
            flush_interval_seconds=flush_interval_seconds,
        ):
            app_logger.addHandler(handler)
    return app_logger


def _apply_logger_config(config) -> None:
    """配置热加载后刷新全局日志器级别、目录与轮转参数。

    Args:
        config: 刷新后的共享配置实例。
    Returns:
        None。
    """
    console_level = _resolve_level(config.CONSOLE_LEVEL)
    file_level = _resolve_level(config.FILE_LEVEL)
    for handler in logger.handlers:
        if isinstance(handler, _DailyDirectoryFileHandler):
            handler.setLevel(file_level)
            handler.reconfigure(
                log_dir=config.LOG_DIR,
                retention_days=config.RETENTION_DAYS,
                max_file_bytes=config.LOG_MAX_FILE_BYTES,
                backup_count=config.LOG_BACKUP_COUNT,
                flush_interval_seconds=config.LOG_FLUSH_INTERVAL_SECONDS,
            )
        else:
            handler.setLevel(console_level)


# ===========四、模块导出==========
# _config：共享配置实例（日志目录、级别、保留天数与轮转参数来源）。
_config = shared_config()
logger = setup_logger(
    "rag-servers",
    log_dir=_config.LOG_DIR,
    console_level=_config.CONSOLE_LEVEL,
    file_level=_config.FILE_LEVEL,
    retention_days=_config.RETENTION_DAYS,
    max_file_bytes=_config.LOG_MAX_FILE_BYTES,
    backup_count=_config.LOG_BACKUP_COUNT,
    flush_interval_seconds=_config.LOG_FLUSH_INTERVAL_SECONDS,
)
register_reload_callback(_apply_logger_config)
