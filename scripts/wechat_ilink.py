"""Local iLink operator CLI. Run one poller per session, after the Owner has bound."""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import ENV_FILE
from Sentinel.ilink_bridge import (
    CONTEXT_TTL,
    ilink_paths,
    inspect_ilink_state,
    run_bridge,
)
from Sentinel.ilink_child import lock_driver as lock_driver
from Sentinel.ilink_ops import demo_alert, poll_once
from Sentinel.notifier import notify_alert
from Sentinel.store import SentinelStore


async def push_test(dry_run: bool) -> int:
    script, data = ilink_paths()
    if not script:
        print("未配置 ILINK_BRIDGE_PATH")
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        logs = await notify_alert(
            demo_alert(),
            SentinelStore(Path(tmp) / "demo.db"),
            feishu_url="",
            wecom_url="",
            ilink_bridge_path=script,
            ilink_data_dir=data,
            dry_run=dry_run,
        )
    for log in logs:
        print(f"status={log.status} sent_at={log.sent_at}")
        if log.error:
            print(log.error)
    return (
        0
        if logs
        and all(log.status == ("dry_run" if dry_run else "sent") for log in logs)
        else 1
    )


async def status(script: Path | None, data: Path) -> int:
    state = inspect_ilink_state(data)
    print(
        f"bridge={'OK' if script and script.is_file() else 'MISSING'} logged_in={state.logged_in} owners={len(state.owner_ids)}"
    )
    for n, uid in enumerate(state.owner_ids, 1):
        age = state.ages.get(uid)
        label = "时间未知" if uid in state.ages else "未缓存"
        if age is not None:
            label = f"{age / 3600:.2f}h"
            if age >= CONTEXT_TTL:
                label += " 可能已过期"
            elif age >= CONTEXT_TTL - 1800:
                label += " 即将过期"
        print(f"Owner {n} 会话年龄={label}（参考窗口 4.5h）")
    if not script or not script.is_file():
        return 1
    code, _ = await run_bridge(script, data, "health", "--offline")
    verdict = {0: "OK", 1: "WARNINGS", 2: "BAD"}.get(code, "ERROR")
    print(f"health_offline={verdict}")
    return code if code >= 0 else 1


async def main() -> int:
    load_dotenv(ENV_FILE, override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    commands.add_parser("push-test").add_argument("--dry-run", action="store_true")
    commands.add_parser("poll-once")
    commands.add_parser("watch").add_argument("--interval", type=int, default=5)
    args = parser.parse_args()
    script, data = ilink_paths()
    if args.command == "status":
        return await status(script, data)
    if args.command == "push-test":
        return await push_test(args.dry_run)
    if not script or not script.is_file():
        print("请配置有效的 ILINK_BRIDGE_PATH")
        return 1
    if args.command == "poll-once":
        return await poll_once(script, data)
    if args.interval < 1:
        parser.error("--interval 必须为正整数")
    while True:
        started = time.monotonic()
        code = await poll_once(script, data)
        if code == 2:
            return code
        # Long polls may already have occupied the whole interval. Back off on failures.
        await asyncio.sleep(
            args.interval
            if code
            else max(0, args.interval - (time.monotonic() - started))
        )


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception:
        sys.exit("iLink 操作失败，请检查本地配置和会话状态")
