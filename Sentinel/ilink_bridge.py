"""Owner-only iLink notifications. Never log the bridge's raw output or arguments."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import sys
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from Sentinel.schemas import RiskAlert

DEFAULT_MONITOR = "https://mr-coldskin7.github.io/FinGent/#/monitor"
CONTEXT_TTL = 16_200
REFRESH = (
    "iLink context_token 可能已过期（约 4.5h），请在微信向机器人发送任意一条消息刷新"
)
ERRORS = {
    "NO_TOKEN": "iLink 未登录，请先扫码",
    "NO_CONTEXT_TOKEN": "iLink 缺少会话，请在微信向机器人发消息并轮询",
    "TOKEN_EXPIRED": "iLink 登录已过期，请重新扫码",
    "TOKEN_STALE": "iLink 登录暂不可用，请稍后重试",
    "LEDGER_CORRUPT": "iLink 发送记录损坏",
    "LEDGER_ERROR": "iLink 发送记录写入失败",
    "KEY_BINDING_MISMATCH": "iLink 幂等键冲突",
}


def monitor_link() -> str:
    url = os.getenv("FINGENT_MONITOR_URL", "").strip()
    if not re.fullmatch(r"https://[^/\s]+[^\s<>]*", url):
        url = DEFAULT_MONITOR
    return f"实时监控台：{url}"


def build_ilink_text(alert: RiskAlert) -> str:
    symbol = alert.symbol or "宏观事件"
    lines = [
        f"【{alert.risk_level} 风险预警】{symbol} — {alert.title or '异常风险触发'}",
        f"影响摘要：{alert.impact_analysis or '请查看详情'}",
        "",
        "受影响组合",
    ]
    for relation, label in (("direct", "直接持仓"), ("indirect", "供应链间接传导")):
        items = [
            f"{h.portfolio_name}（{h.portfolio_id}，{h.symbol} {h.weight:.1%}）"
            for h in alert.affected_holdings
            if h.relation == relation
        ]
        lines.append(f"{label}：" + ("、".join(items) or "暂无"))
    lines.extend(["", "建议动作"])
    actions = alert.action_recommendations or ["请关注后续行情与公告进展"]
    lines.extend(f"{n}. {action}" for n, action in enumerate(actions, 1))
    lines.extend(["", "待人工确认"])
    lines.extend(f"- [ ] {item.text}" for item in alert.human_confirm_items)
    if not alert.human_confirm_items:
        lines.append("暂无")
    lines.extend(
        ["", f"预警编号：{alert.alert_id} | 事件编号：{alert.event_id}", monitor_link()]
    )
    return re.sub(r"</?[a-zA-Z][^>\n]*>", "", "\n".join(lines))


def ilink_paths(
    bridge: str | Path | None = None, data: str | Path | None = None
) -> tuple[Path | None, Path]:
    defaults: dict[str, str | None] = {}
    if (
        bridge is None
        and "ILINK_BRIDGE_PATH" not in os.environ
        and "PYTEST_CURRENT_TEST" not in os.environ
    ):
        from config import ENV_FILE

        defaults = dotenv_values(ENV_FILE)
    if bridge is None:
        bridge = os.environ.get("ILINK_BRIDGE_PATH", defaults.get("ILINK_BRIDGE_PATH"))
    if data is None:
        data = os.environ.get("ILINK_DATA_DIR", defaults.get("ILINK_DATA_DIR"))
    script = str(bridge or "").strip()
    return Path(script) if script else None, Path(
        str(data or "").strip() or "./memory/ilink"
    )


@dataclass(frozen=True)
class ILinkState:
    logged_in: bool
    owner_ids: list[str] = field(repr=False)
    # Missing entry = no cached token. None = token present but age unknown.
    ages: dict[str, float | None] = field(repr=False)


def _read_object(path: Path) -> dict[str, Any]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return obj if isinstance(obj, dict) else {}


def has_ilink_files(data: Path) -> bool:
    """Recognize a legacy iLink directory before removing common JSON filenames."""
    return (
        "bot_token" in _read_object(data / "session.json")
        or bool({"owner_id", "owner_ids"} & _read_object(data / "owner.json").keys())
        or "owner_id" in _read_object(data / "bind_state.json")
        or any(
            isinstance(contact, dict) and "context_token" in contact
            for contact in _read_object(data / "contacts.json").values()
        )
    )


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def inspect_ilink_state(data_dir: Path, *, now_ts: float | None = None) -> ILinkState:
    logged_in = _nonempty(_read_object(data_dir / "session.json").get("bot_token"))
    owner = _read_object(data_dir / "owner.json")
    ids = owner.get("owner_ids") or []
    if not isinstance(ids, list):
        return ILinkState(logged_in, [], {})
    owners = list(
        dict.fromkeys(
            i.strip()
            for i in [*ids, owner.get("owner_id")]
            if isinstance(i, str) and i.strip()
        )
    )
    contacts = _read_object(data_dir / "contacts.json")
    now = time.time() if now_ts is None else now_ts
    ages: dict[str, float | None] = {}
    for uid in owners:
        contact = contacts.get(uid)
        if not isinstance(contact, dict) or not _nonempty(contact.get("context_token")):
            continue
        ages[uid] = None
        with suppress(TypeError, ValueError, OverflowError):
            ts = float(contact["updated_at"]) if "updated_at" in contact else math.nan
            if math.isfinite(ts):
                ages[uid] = max(0.0, now - ts)
    return ILinkState(logged_in, owners, ages)


def driver_dir(data: Path) -> Path:
    return Path(
        os.getenv("ILINK_HOOK_STATE_DIR") or os.getenv("ILINK_HOOK_STATE") or data
    )


async def run_bridge(
    script: Path,
    data_dir: Path,
    *args: str,
    text: str = "",
    python_executable: str = sys.executable,
    timeout_s: float = 25.0,
) -> tuple[int, bytes]:
    """Capture machine output privately. Negative codes are local execution failures."""
    try:
        # Windows venv executables are launchers. Spawn the interpreter directly
        # so kill/wait and bind.lock refer to the actual bridge process.
        env = os.environ.copy()
        if sys.platform == "win32" and python_executable == sys.executable:
            env["__PYVENV_LAUNCHER__"] = sys.executable
            python_executable = getattr(sys, "_base_executable", sys.executable)
        proc = await asyncio.create_subprocess_exec(
            python_executable,
            str(Path(__file__).with_name("ilink_child.py")),
            str(script.resolve()),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env={
                **env,
                "ILINK_DATA_DIR": str(data_dir.resolve()),
                "ILINK_HOOK_STATE_DIR": str(driver_dir(data_dir).resolve()),
                "PYTHONUTF8": "1",
            },
        )
        try:
            out, _ = await asyncio.wait_for(
                proc.communicate(
                    input=(json.dumps(args) + "\n" + text).encode("utf-8")
                ),
                timeout=timeout_s,
            )
            return await proc.wait(), out
        finally:
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
                if args[0] == "bind":
                    lock = data_dir / "bind.lock"
                    if _read_object(lock).get("pid") == proc.pid:
                        lock.unlink(missing_ok=True)
    except TimeoutError:
        return -1, b""
    except (OSError, ValueError, RuntimeError):
        return -2, b""


def bridge_error(code: int, output: bytes) -> str:
    if code == -1:
        return "iLink 调用超时"
    if code == -2:
        return "iLink 桥接启动失败"
    marker = output.strip().partition(b":")[0].decode("utf-8", errors="replace")
    return ERRORS.get(marker, "iLink 桥接调用失败")


async def send_ilink_proactive(
    bridge_script: Path,
    data_dir: Path,
    owner_ids: list[str],
    text: str,
    *,
    idempotency_key: str,
    python_executable: str = sys.executable,
    timeout_s: float = 25.0,
) -> tuple[bool, str | None]:
    sent = False
    reason = "iLink 未绑定 Owner"
    for idx, owner_id in enumerate(owner_ids):
        code, out = await run_bridge(
            bridge_script,
            data_dir,
            "proactive",
            owner_id,
            "-",
            "--key",
            f"{idempotency_key}_{idx}",
            text=text,
            python_executable=python_executable,
            timeout_s=timeout_s,
        )
        if code == 0:
            sent = True
        else:
            reason = bridge_error(code, out)
    if sent:
        return True, None
    ages = inspect_ilink_state(data_dir).ages
    if any((ages.get(uid) or 0) >= CONTEXT_TTL for uid in owner_ids):
        reason = REFRESH
    return False, reason


async def push_ilink(
    script: Path, data_dir: Path, alert: RiskAlert, key: str
) -> tuple[bool, str | None]:
    if not script.is_file():
        return False, "iLink 桥接脚本不存在"
    state = inspect_ilink_state(data_dir)
    if not state.logged_in:
        return False, ERRORS["NO_TOKEN"]
    if not state.owner_ids:
        return False, "iLink 未绑定 Owner"
    return await send_ilink_proactive(
        script, data_dir, state.owner_ids, build_ilink_text(alert), idempotency_key=key
    )
