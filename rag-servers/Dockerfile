# syntax=docker/dockerfile:1
# rag-servers 运行镜像：默认只安装 API/检索/存储/文档解析依赖；需要本地语义切分或 RAGAS 评估时
# 用构建参数加装（--build-arg UV_EXTRAS="--extra semantic --extra eval"）。
# 语义切分模型目录不随镜像分发：运行时挂载到 /app/nlp_bert_document-segmentation_chinese-base，
# 未挂载时切分链路按既有约定回退递归切分。
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./
ARG UV_EXTRAS=""
RUN uv sync --frozen --no-dev $UV_EXTRAS

COPY . .
RUN useradd --create-home --uid 1000 rag \
    && mkdir -p /app/logs \
    && chown -R rag:rag /app
USER rag

EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/healthz', timeout=3)"

# 管理与触发式同步都在此进程内：固定单 worker，避免进程内锁失效。
CMD ["uv", "run", "--no-sync", "uvicorn", "api.admin:admin_app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
