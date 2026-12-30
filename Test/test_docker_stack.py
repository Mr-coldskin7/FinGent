"""Offline checks for the production stack and the separate test sandbox."""

import os
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


# The test sandbox's allowlist excludes production Docker files. The Docker
# workflow runs these checks in the full checkout before building either image.
checkout = pytest.mark.skipif(
    bool(os.getenv("FINGENT_SANDBOX")) and not (ROOT / "docker-compose.yml").exists(),
    reason="Production build files are excluded from the offline sandbox",
)


@checkout
def test_loopback_proxy():
    services = yaml.safe_load(read("docker-compose.yml"))["services"]
    assert set(services) == {"frontend", "backend", "sentinel"}
    web, api = services["frontend"], services["backend"]
    assert web["build"] == {"context": ".", "dockerfile": "Frontend/Dockerfile"}
    assert web["hostname"] == "frontend"
    assert web["ports"] == [
        "${FINGENT_BIND_HOST:-127.0.0.1}:${FINGENT_WEB_PORT:-5173}:80",
        "${FINGENT_BIND_HOST:-127.0.0.1}:${API_PORT:-8000}:8000",
    ]
    assert api["network_mode"] == "service:frontend"
    assert api["depends_on"] == ["frontend"]
    assert "ports" not in api and "ports" not in services["sentinel"]
    assert api["environment"]["API_HOST"] == "127.0.0.1"
    assert api["environment"]["API_PORT"] == "8000"
    assert api["environment"]["FORWARDED_ALLOW_IPS"] == ""


@checkout
def test_shared_storage_and_watch_process():
    services = yaml.safe_load(read("docker-compose.yml"))["services"]
    api, watcher = services["backend"], services["sentinel"]
    assert api["image"] == watcher["image"]
    for service in (api, watcher):
        assert service["build"] == {"context": ".", "dockerfile": "Dockerfile"}
        assert service["env_file"] == [{"path": ".env", "required": False}]
        assert set(service["volumes"]) == {
            "fingent_memory:/app/memory",
            "fingent_cache:/app/.cache",
            "fingent_logs:/app/logs",
        }
        env = service["environment"]
        assert env["FINGENT_MEMORY_DB"] == "/app/memory/l3_memory.db"
        assert env["FINGENT_SENTINEL_DB"] == "/app/memory/sentinel.db"
        assert env["PYTHONUNBUFFERED"] == "1"
    assert watcher["depends_on"]["backend"]["condition"] == "service_healthy"
    assert watcher["command"] == [
        "python",
        "-m",
        "Sentinel.runner",
        "--watch",
        "--interval",
        "${SENTINEL_INTERVAL:-900}",
        "--enable-all",
        "--relations",
        "config/relations.yaml",
    ]
    probe = watcher["healthcheck"]["test"]
    assert probe[:3] == ["CMD", "python", "-c"]
    assert "/proc/1/cmdline" in probe[3] and "Sentinel.runner" in probe[3]
    assert "8000" not in probe[3]


@checkout
def test_nginx_streams_and_static_pages():
    conf = " ".join(re.sub(r"#.*", "", read("nginx.conf")).split())
    assert "listen frontend:8000;" in conf
    assert "map $http_upgrade $connection_upgrade" in conf
    assert "default upgrade; '' close;" in conf
    for route in ("/site/", "/replay/", "/health"):
        assert route in conf
    api = conf.split("location /api/ {", 1)[1].split("}", 1)[0]
    for directive in (
        "proxy_pass http://127.0.0.1:8000/api/;",
        "proxy_http_version 1.1;",
        "proxy_set_header Connection $connection_upgrade;",
        "proxy_buffering off;",
        "proxy_cache off;",
        "chunked_transfer_encoding on;",
        "proxy_read_timeout 300s;",
        "proxy_send_timeout 300s;",
    ):
        assert directive in api


@checkout
def test_build_context_and_images():
    rules = set(read(".dockerignore").splitlines())
    assert {
        ".git",
        ".github",
        ".env",
        ".env.*",
        "!.env.example",
        "memory/*.db",
        "memory/*.db-*",
        "memory/backups",
        "Frontend/node_modules",
        "Frontend/dist",
    } <= rules
    runtime = read("Dockerfile").rsplit("FROM ", 1)[1]
    assert not re.search(r"\b(?:useradd|groupadd|adduser|addgroup)\b", runtime)
    assert "HOME=/home/fingent" in runtime and "/home/fingent" in runtime
    assert re.findall(r"^USER (.+)$", runtime, re.M) == ["10001:10001"]
    assert "http://127.0.0.1:8000/health" in runtime
    frontend = read("Frontend/Dockerfile")
    assert "VITE_API_BASE_URL=. npm run build && npm run build:site" in frontend
    assert "COPY --from=build /build/dist /usr/share/nginx/html" in frontend
    assert "COPY nginx.conf /etc/nginx/conf.d/default.conf" in frontend


def test_sandbox_still_checks_isolation_before_exec():
    sandbox = read("docker/sandbox.Dockerfile")
    assert 'ENTRYPOINT ["python", "/app/docker/entrypoint.py"]' in sandbox
    entrypoint = read("docker/entrypoint.py")
    assert 'mode = os.environ.get("FINGENT_SANDBOX", "")' in entrypoint
    check = entrypoint.index("found = problems(mode)")
    abort = entrypoint.index('sys.exit("sandbox check failed:')
    assert check < abort < entrypoint.index("os.execvp(")
