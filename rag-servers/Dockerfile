# syntax=docker/dockerfile:1
# rag-servers 运行镜像：本体知识库检索服务（API + 检索 + 存储）。
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

ENV UV_COMPILE_BYTECODE=1     UV_LINK_MODE=copy     PYTHONDONTWRITEBYTECODE=1     PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev

COPY . .
RUN useradd --create-home --uid 1000 rag     && mkdir -p /app/logs     && chown -R rag:rag /app
USER rag

EXPOSE 9601
# 健康检查读取挂载的 config.ini [app] admin_port（缺省 9601）
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3     CMD ["python", "-c", "import configparser, urllib.request; c=configparser.ConfigParser(interpolation=None); c.read('/app/config.ini', encoding='utf-8'); p=c.getint('app','admin_port',fallback=9601); urllib.request.urlopen(f'http://127.0.0.1:{p}/healthz', timeout=3)"]

# 本体同步在请求进程内以后台线程执行：固定单 worker，避免进程内锁失效；
# 通过 python -m api.admin 启动，host/port 读取 config.ini [app]。
CMD ["uv", "run", "--no-sync", "python", "-m", "api.admin"]
