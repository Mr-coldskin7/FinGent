FROM ghcr.io/astral-sh/uv:0.11.31-python3.12-trixie AS deps
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --group rag --group mysql

FROM python:3.12-slim-trixie AS runtime
ENV PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HOME=/home/fingent USER=fingent LOGNAME=fingent \
    FORWARDED_ALLOW_IPS=""
COPY --from=deps /opt/venv /opt/venv
WORKDIR /app
COPY . .
# Seed the non-root NSS entries and writable directories without account tools on trixie-slim.
RUN printf 'fingent:x:10001:10001:FinGent:/home/fingent:/usr/sbin/nologin\n' >> /etc/passwd \
    && printf 'fingent:x:10001:\n' >> /etc/group \
    && mkdir -p /home/fingent memory .cache logs \
    && chown -R 10001:10001 /home/fingent memory .cache logs
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "api_server:app", "--host", "127.0.0.1", "--port", "8000"]
