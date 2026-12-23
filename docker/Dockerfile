ARG PYTHON_BASE_IMAGE=registry.elitescloud.com/library/python:3.13-slim
FROM ${PYTHON_BASE_IMAGE}

# 基础镜像内已提供 uv；镜像源与 .gitlab-ci.yml、pyproject.toml 保持一致
ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
ENV PIP_INDEX_URL=${PIP_INDEX_URL} \
    UV_DEFAULT_INDEX=${PIP_INDEX_URL} \
    UV_INDEX_URL=${PIP_INDEX_URL} \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 依赖层单独在前，uv.lock/依赖不变时可命中 Harbor cache
COPY rag-servers/pyproject.toml rag-servers/uv.lock rag-servers/.python-version ./
# --frozen：严格按 uv.lock 安装，不做解析，构建更快且可复现
RUN uv sync --frozen --no-install-project --no-dev

# 服务代码与配置模板（tests/logs/.env/config.ini 已由根 .dockerignore 排除）
COPY rag-servers/ ./

# 模板复制为可写 config.ini：POST /api/ontology/projects 注册新项目需要写回配置；
# 运行期全部配置由 Chart values.application 展平的环境变量覆盖（RAG_*）。
RUN cp config.example.ini config.ini \
    && chown -R elitescloud:elitescloud /app

USER elitescloud

EXPOSE 9601

# 本体同步在请求进程内以后台线程执行：固定单 worker，避免进程内锁失效；
# 监听地址/端口/网关前缀由 APP_HOST / APP_PORT / APP_ROOT_PATH 注入。
CMD ["sh", "-c", "exec uvicorn api.admin:admin_app --host ${APP_HOST:-0.0.0.0} --port ${APP_PORT:-9601} --root-path ${APP_ROOT_PATH:-/} --workers 1"]
