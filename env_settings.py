"""Read and write the options of `.env` for the settings page.

`FIELDS` is the whole list the page can touch. Secrets are write-only: the API says whether one
is set, never what it is. A saved value goes to the env file, `os.environ` and the shared
Settings object, so options that are read on use take effect at once; the ones marked `restart`
are read while the server starts.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import threading
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Optional
from urllib.parse import urlsplit

from dotenv import dotenv_values, set_key, unset_key

import config
from api_auth import validate_token
from Sentinel.email_push import ADDRESS, MAX_TO, recipients

_lock = threading.Lock()


@dataclass(frozen=True)
class Field:
    key: str
    group: str
    kind: str = (
        "text"  # text | secret | number | int | bool | select | url | date | json
    )
    default: str = ""
    options: tuple[str, ...] = ()
    low: Optional[float] = None
    high: Optional[float] = None
    restart: bool = False


def _f(key: str, group: str, kind: str = "text", default: Any = "", **kw: Any) -> Field:
    return Field(key, group, kind, str(default), **kw)


FIELDS: tuple[Field, ...] = (
    _f("QIANWEN_API_KEY", "model", "secret"),
    _f(
        "MODEL_BASE_URL",
        "model",
        "url",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    ),
    _f("MODEL_NAME", "model", "text", "qwen-max"),
    _f("MODEL_TEMPERATURE", "model", "number", 0.5, low=0, high=2),
    _f("FMP_API_KEY", "data", "secret"),
    _f("TIINGO_API_KEY", "data", "secret"),
    _f("BOCHA_API_KEY", "data", "secret"),
    _f("FRED_API_KEY", "data", "secret"),
    _f("SEC_USER_AGENT", "data"),
    _f("FINGENT_RISK_PANEL", "risk", default=config.DEFAULT_RISK_PANEL),
    _f("FINGENT_MACRO_PANEL", "risk", default=config.DEFAULT_MACRO_PANEL),
    _f("FINGENT_RISK_DEBATE", "risk", "bool", "true"),
    _f("FINGENT_AGENT_TIMEOUT_S", "risk", "int", 180, low=10, high=290),
    _f("VOTE_STRONG_THRESHOLD", "risk", "number", 0.75, low=0, high=1),
    _f("VOTE_MAJORITY_THRESHOLD", "risk", "number", 0.4, low=0, high=1),
    _f("VOTE_REDUCE_THRESHOLD", "risk", "number", 0.4, low=0, high=1),
    _f(
        "FINGENT_ENGINE",
        "engine",
        "select",
        "langgraph",
        options=("langgraph", "agentic"),
    ),
    _f("FINGENT_AGENTIC_THINKING", "engine", "bool", "true"),
    _f("FINGENT_AGENTIC_PERSIST_SKILLS", "engine", "bool", "true"),
    _f("FINGENT_AGENTIC_MAX_CONCURRENCY", "engine", "int", 4, low=1, high=16),
    _f("FINGENT_AGENTIC_TIME_BUDGET_S", "engine", "int", 270, low=30, high=290),
    _f("BACKTEST_MAX_CONCURRENT", "backtest", "int", 5, low=1, high=20),
    _f("BACKTEST_TIMEOUT", "backtest", "int", 7200, low=60, high=86400),
    _f("BACKTEST_MAX_MODEL_CALLS", "backtest", "int", 800, low=1, high=100000),
    _f("BACKTEST_MAX_MODEL_CALLS_LIMIT", "backtest", "int", 5000, low=1, high=100000),
    _f("BACKTEST_MODEL_CUTOFFS", "backtest", "json"),
    _f("BACKTEST_CACHE_DIR", "backtest", default=".cache/backtest"),
    _f("FEISHU_WEBHOOK_URL", "push", "secret"),
    _f("FEISHU_WEBHOOK_SECRET", "push", "secret"),
    _f("WECOM_WEBHOOK_URL", "push", "secret"),
    _f("SMTP_USER", "push"),
    _f("SMTP_PASSWORD", "push", "secret"),
    _f("PUSH_EMAIL_TO", "push"),
    _f("SMTP_HOST", "push"),
    _f("SMTP_PORT", "push", "int", 465, low=1, high=65535),
    _f("ILINK_BRIDGE_PATH", "push"),
    _f("ILINK_DATA_DIR", "push", default="./memory/ilink"),
    _f("OLLAMA_BASE_URL", "rag", "url", "http://localhost:11434"),
    _f("RAG_EMBED_MODEL", "rag", default="bge-m3"),
    # A database URL carries its password.
    _f("FINGENT_DATABASE_URL", "storage", "secret"),
    _f(
        "CACHE_BACKEND",
        "storage",
        "select",
        "memory",
        options=("memory", "sqlite", "redis"),
        restart=True,
    ),
    _f("CACHE_DEFAULT_TTL", "storage", "int", 300, low=0, high=86400, restart=True),
    _f("CACHE_REDIS_TTL", "storage", "int", 600, low=0, high=86400, restart=True),
    # A Redis URL can carry a password.
    _f("REDIS_URL", "storage", "secret", restart=True),
    _f(
        "FINGENT_CHECKPOINTER",
        "storage",
        "select",
        "memory",
        options=("memory", "redis"),
        restart=True,
    ),
    _f("FINGENT_MEMORY_DB", "storage", default="./memory/l3_memory.db", restart=True),
    _f("FINGENT_SENTINEL_DB", "storage", default="./memory/sentinel.db", restart=True),
    _f("FINGENT_AGENTIC_DB", "storage", restart=True),
    _f("API_HOST", "server", default="127.0.0.1", restart=True),
    _f("API_PORT", "server", "int", 8000, low=1, high=65535, restart=True),
    _f(
        "CORS_ORIGINS",
        "server",
        default="http://localhost:5173,http://127.0.0.1:5173",
        restart=True,
    ),
    _f("FINGENT_API_TOKEN", "server", "secret"),
    _f("FINGENT_REQUIRE_LOGIN", "server", "bool", "true"),
    _f("FINGENT_OTEL", "debug", "bool", "true", restart=True),
    _f("FINGENT_OTEL_INCLUDE_CONTENT", "debug", "bool", "true", restart=True),
    _f("FINGENT_OTEL_TRACE_DIR", "debug", default="./Eval/traces", restart=True),
    _f("OTEL_EXPORTER_OTLP_ENDPOINT", "debug", "url", restart=True),
    _f("FINGENT_SIMULATED_DATE", "debug", "date", restart=True),
)
BY_KEY = {f.key: f for f in FIELDS}
_TRUE, _FALSE = {"1", "true", "yes", "on"}, {"0", "false", "no", "off"}


class SettingsError(ValueError):
    def __init__(self, key: str, message: str) -> None:
        super().__init__(f"{key}：{message}")


def _flag(raw: str) -> str:
    return "true" if raw.strip().lower() in _TRUE else "false"


def describe() -> list[dict[str, Any]]:
    """Every option for the page. `value` is absent for secrets."""
    out = []
    for f in FIELDS:
        raw = os.environ.get(f.key, "").strip()
        item: dict[str, Any] = {
            "key": f.key,
            "group": f.group,
            "kind": f.kind,
            "set": bool(raw),
            "restart": f.restart,
        }
        if f.kind != "secret":
            value = raw or f.default
            item["value"] = _flag(value) if f.kind == "bool" else value
            item["default"] = f.default
        if f.options:
            item["options"] = list(f.options)
        if f.low is not None:
            item["min"], item["max"] = f.low, f.high
        out.append(item)
    return out


def _check(f: Field, raw: str) -> str:
    """Normalised value, or SettingsError with a reason a person can act on."""
    value = raw.strip()
    if f.key == "ILINK_BRIDGE_PATH" and Path(value).name != "ilink.py":
        raise SettingsError(f.key, "请指定文件名为 ilink.py 的桥接脚本")
    checked = raw if f.key in ("ILINK_DATA_DIR", "ILINK_BRIDGE_PATH") else value
    if any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in checked):
        raise SettingsError(f.key, "不能包含换行或控制字符")
    if f.kind in ("number", "int"):
        try:
            number = int(value) if f.kind == "int" else float(value)
        except ValueError:
            raise SettingsError(
                f.key, "必须是整数" if f.kind == "int" else "必须是数字"
            ) from None
        if f.low is not None and f.high is not None and not f.low <= number <= f.high:
            raise SettingsError(f.key, f"必须在 {f.low:g} 到 {f.high:g} 之间")
    elif f.kind == "bool":
        if value.lower() not in _TRUE | _FALSE:
            raise SettingsError(f.key, "必须是 true 或 false")
        value = _flag(value)
    elif f.kind == "select" and value not in f.options:
        raise SettingsError(f.key, f"只能是 {'、'.join(f.options)}")
    elif f.kind == "url" or f.key.endswith("_WEBHOOK_URL"):
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise SettingsError(f.key, "必须是 http 或 https 开头的地址")
    elif f.key in ("SMTP_USER", "PUSH_EMAIL_TO"):
        found = recipients(value)
        limit = MAX_TO if f.key == "PUSH_EMAIL_TO" else 1
        if not 1 <= len(found) <= limit or not all(map(ADDRESS.fullmatch, found)):
            raise SettingsError(f.key, "邮箱地址不对，多个收件人用逗号隔开，最多 10 个")
        value = ",".join(found)
    elif f.key == "SMTP_HOST" and not re.fullmatch(r"[A-Za-z0-9.\-]{1,253}", value):
        raise SettingsError(f.key, "只填服务器名，例如 smtp.qq.com")
    elif f.kind == "date":
        try:
            date.fromisoformat(value)
        except ValueError:
            raise SettingsError(f.key, "日期格式是 YYYY-MM-DD") from None
    elif f.kind == "json":
        try:
            days = json.loads(value)
            if not isinstance(days, dict):
                raise ValueError
            for day in days.values():
                date.fromisoformat(day)
        except (ValueError, TypeError):
            raise SettingsError(f.key, '格式是 {"模型名": "YYYY-MM-DD"}') from None
    elif f.key == "FINGENT_API_TOKEN":
        try:
            validate_token(value)
        except ValueError:
            raise SettingsError(f.key, "至少 16 位") from None
    elif f.key == "FINGENT_DATABASE_URL":
        from sqlalchemy.exc import SQLAlchemyError

        from Data.history import History

        try:
            History(value).engine.dispose()  # connects and creates the tables
        except ModuleNotFoundError as e:
            raise SettingsError(f.key, f"缺少数据库驱动 {e.name}") from None
        except (SQLAlchemyError, ValueError, OSError) as e:
            raise SettingsError(f.key, f"连不上（{type(e).__name__}）") from None
    elif f.key.endswith("_PANEL"):
        from LLM.registry import all_agents

        names = [n.strip() for n in value.split(",") if n.strip()]
        if unknown := [n for n in names if n not in all_agents()]:
            raise SettingsError(f.key, f"没有这些角色：{'、'.join(unknown)}")
        value = ",".join(names)
    return value


def save(changes: Mapping[str, Optional[str]]) -> list[str]:
    """Write the changes to the env file; None or "" removes a key, back to its default.

    All values are checked before anything is written. Returns the keys that need a restart.
    """
    clean: dict[str, Optional[str]] = {}
    for key, raw in changes.items():
        if key not in BY_KEY:
            raise SettingsError(key, "不是可以修改的设置")
        clean[key] = (
            (_check(BY_KEY[key], raw) or None)
            if raw and (raw.strip() or key == "ILINK_DATA_DIR")
            else None
        )
    if "QIANWEN_API_KEY" in clean and clean["QIANWEN_API_KEY"] is None:
        raise SettingsError("QIANWEN_API_KEY", "不能清空，请直接填新的")
    if os.environ.get("SMTP_PASSWORD", "").strip() and not clean.get("SMTP_PASSWORD"):
        for key in ("SMTP_HOST", "SMTP_USER"):
            # Otherwise the stored code would be sent to another server.
            if clean.get(key, "") and clean[key] != os.environ.get(key, "").strip():
                raise SettingsError(key, "换发件邮箱或服务器时请同时填写它的授权码")
    if "MODEL_BASE_URL" in clean and not clean.get("QIANWEN_API_KEY"):
        target = clean["MODEL_BASE_URL"] or BY_KEY["MODEL_BASE_URL"].default
        if target.rstrip("/") != config.get_settings().model_base_url.rstrip("/"):
            # Otherwise the stored key would be sent to a new address.
            raise SettingsError("MODEL_BASE_URL", "换接口地址时请同时填写它的 API Key")

    with _lock:
        path = config.ENV_FILE
        _write(path, clean)
        for key, value in clean.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        config.reload_settings()
    return [k for k in clean if BY_KEY[k].restart]


def _restrict_env_file(path: str) -> None:
    """Restrict the final file after dotenv's atomic rewrite, including on NTFS."""
    if os.name != "nt":
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
        return

    # Windows chmod only changes the read-only attribute. Use the process SID
    # so local and domain users work regardless of the system language.
    system = os.path.join(os.environ["SystemRoot"], "System32")
    user = subprocess.check_output(
        [os.path.join(system, "whoami.exe"), "/user", "/fo", "csv", "/nh"],
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    sid = user.strip().rsplit(b",", 1)[-1].strip(b'"').decode("ascii")
    subprocess.run(
        [
            os.path.join(system, "icacls.exe"),
            os.path.abspath(path),
            "/inheritance:r",
            "/grant:r",
            f"*{sid}:(F)",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def _write(path: str, changes: Mapping[str, Optional[str]]) -> None:
    """Edit a private copy next to the file, then swap it in: a crash never leaves half a file."""
    tmp = f"{path}.tmp"
    if os.path.exists(path):
        shutil.copy2(path, tmp)
    else:
        open(tmp, "w", encoding="utf-8").close()
    os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
    try:
        present = dotenv_values(tmp, interpolate=False)
        for key, value in changes.items():
            if value is not None:
                set_key(tmp, key, value, quote_mode="auto", encoding="utf-8")
            elif key in present:
                unset_key(tmp, key, encoding="utf-8")
        _restrict_env_file(tmp)
        os.replace(tmp, os.path.realpath(path))
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
