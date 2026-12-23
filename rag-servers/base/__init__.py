"""提供配置与日志基础能力。

主要 Input：具体基础子模块的导入请求。
主要 Output：配置与日志子模块命名空间。
"""

# 导入 base 包即先阻断第三方库的 .env 自动加载（避免旧 .env 覆盖 config.ini）。
from base.dotenv_guard import block_dotenv_autoload as _block_dotenv_autoload

_block_dotenv_autoload()
