"""屏蔽第三方库（pymilvus）在导入时自动加载旧 .env 文件的副作用。

主要 Input：无（模块导入时执行一次性补丁）。
主要 Output：把 ``dotenv.load_dotenv`` 替换为无操作函数，确保服务配置只来自
``config.ini`` 与进程显式环境变量，不被历史遗留 ``.env`` 注入覆盖；
若当前环境未安装 python-dotenv 则静默跳过（不新增依赖）。

背景：pymilvus 的 ``settings.py`` 在导入时执行 ``load_dotenv()``，会把仓库
残留的旧 ``.env``（统一配置改造前的密钥）重新写入进程环境变量并覆盖
``config.ini``；统一配置后服务不再读取 ``.env``，必须阻断该自动加载。
"""


# ===========一、阻断 dotenv 自动加载==========
def block_dotenv_autoload() -> None:
    """把 python-dotenv 的 ``load_dotenv`` 替换为无操作（幂等）。

    Returns:
        None。
    """
    try:
        import dotenv
        import dotenv.main as dotenv_main
    except ImportError:
        return
    if getattr(dotenv, "_rag_autoload_blocked", False):
        return

    def _disabled_load_dotenv(*_args, **_kwargs) -> bool:
        """替代 load_dotenv 的空操作，返回 False 表示未加载任何变量。"""
        return False

    dotenv.load_dotenv = _disabled_load_dotenv
    dotenv_main.load_dotenv = _disabled_load_dotenv
    dotenv._rag_autoload_blocked = True


block_dotenv_autoload()
