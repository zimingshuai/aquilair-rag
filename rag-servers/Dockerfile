# syntax=docker/dockerfile:1
# rag-servers 运行镜像：本体知识库检索服务（API + 检索 + 存储）。
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV UV_COMPILE_BYTECODE=1     UV_LINK_MODE=copy     PYTHONDONTWRITEBYTECODE=1     PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev

COPY . .
RUN useradd --create-home --uid 1000 rag     && mkdir -p /app/logs     && chown -R rag:rag /app
USER rag

EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3     CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/healthz', timeout=3)"

# 本体同步在请求进程内以后台线程执行：固定单 worker，避免进程内锁失效。
CMD ["uv", "run", "--no-sync", "uvicorn", "api.admin:admin_app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
