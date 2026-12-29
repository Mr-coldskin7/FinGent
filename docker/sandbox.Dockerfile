# Test and evaluation sandbox. Built and run by scripts/sandbox.sh; see docs/TESTING.md.
# The code is owned by root and read-only for the user that runs it. No .env, no .git, no user data.
FROM ghcr.io/astral-sh/uv:0.11.31-python3.12-trixie-slim

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1 \
    PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --group rag --group mysql

COPY . .
USER 65532:65532
ENTRYPOINT ["python", "/app/docker/entrypoint.py"]
