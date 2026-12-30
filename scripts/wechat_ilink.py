"""Local iLink operator CLI. Run one poller per session, after the Owner has bound."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import ENV_FILE
from Sentinel.ilink_bridge import (
    CONTEXT_TTL,
    MONITOR,
    bridge_error,
    ilink_paths,
    inspect_ilink_state,
    run_bridge,
)
from Sentinel.notifier import SHANGHAI, notify_alert
from Sentinel.portfolios import load_portfolios
from Sentinel.schemas import AffectedHolding, HumanConfirmItem, RiskAlert
from Sentinel.store import SentinelStore, default_sentinel_db_path


def demo_alert() -> RiskAlert:
    # Separate operator-initiated demonstrations, even if they happen within a second.
    suffix = uuid4().hex[:12]
    return RiskAlert(
        alert_id=f"demo_alert_{suffix}",
        event_id=f"demo_event_{suffix}",
        symbol="NVDA",
        risk_level="HIGH",
        title="【FinGent 演示】半导体出口许可审查情景",
        created_at=datetime.now(SHANGHAI).isoformat(timespec="seconds"),
        impact_analysis="模拟监管公告触发。若高端芯片交付需额外审批，NVDA 订单确认可能延后，并影响上游晶圆代工排产。仅供演练。",
        affected_holdings=[
            AffectedHolding(
                portfolio_id="pf_tech_growth",
                portfolio_name="北美科技成长组合",
                symbol="NVDA",
                weight=0.14,
                relation="direct",
            ),
            AffectedHolding(
                portfolio_id="pf_semi_supply",
                portfolio_name="半导体产业链组合",
                symbol="TSM",
                weight=0.13,
                relation="indirect",
                transmission_path=["NVDA", "TSM", "pf_semi_supply"],
            ),
        ],
        action_recommendations=[
            "核对监管原文与受限产品范围。",
            "测算交付延迟对两组持仓的影响，提交风控复核。",
        ],
        human_confirm_items=[
            HumanConfirmItem(id="scope", text="确认公告是否覆盖在手订单"),
            HumanConfirmItem(id="exposure", text="确认供应链敞口是否触及组合限额"),
        ],
    )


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


def risk_summary() -> str:
    """SentinelStore.__init__ migrates the DB. Use mode=ro and its public scope only."""
    lines = ["FinGent 监控摘要", f"监控组合：{len(load_portfolios())} 个"]
    path = default_sentinel_db_path()
    try:
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as conn:
            rows = conn.execute(
                "SELECT risk_level, payload, COUNT(*) OVER () FROM alerts "
                "WHERE owner = '' AND status = 'pending' AND risk_level IN ('HIGH','MEDIUM') "
                "ORDER BY risk_level, created_at DESC, alert_id DESC LIMIT 5"
            ).fetchall()
        lines.append(
            f"待确认 HIGH / MEDIUM：{rows[0][2] if rows else 0} 条（最多展示 5 条）"
        )
        for level, payload, _ in rows:
            alert = RiskAlert.model_validate_json(payload)
            lines.append(f"· {level} {alert.symbol or '宏观'} {alert.title[:70]}")
    except (sqlite3.Error, ValueError, OSError):
        lines.append("暂时无法读取本地哨兵预警库")
    return "\n".join([*lines, MONITOR])


def lock_driver(directory: Path) -> BinaryIO:
    """Use the same lock file as the upstream daemon/bind. Closing releases the lock."""
    handle = (directory / "ilink-driver.lock").open("a+b")
    try:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except OSError:
        handle.close()
        raise


async def poll_once(script: Path, data: Path) -> int:
    lock_dir = Path(
        os.getenv("ILINK_HOOK_STATE_DIR") or os.getenv("ILINK_HOOK_STATE") or data
    )
    try:
        handle = lock_driver(lock_dir)
    except OSError:
        print("无法取得轮询锁，请检查会话目录或其他绑定、轮询进程")
        return 1
    with handle:
        return await _poll_locked(script, data)


async def _poll_locked(script: Path, data: Path) -> int:
    state = inspect_ilink_state(data)
    if not state.logged_in or not state.owner_ids:
        print("请先扫码登录并绑定 Owner")
        return 1
    code, raw = await run_bridge(script, data, "poll", timeout_s=55)
    if code:
        print(bridge_error(code, raw))
        return code if code > 0 else 1
    # One response per owner per batch, using the first message ID and latest context.
    replies: dict[str, tuple[str, str]] = {}
    try:
        batch = json.loads(raw)
        msgs, commit = batch["msgs"], batch["commit"]
        if not (
            isinstance(msgs, list)
            and isinstance(commit, dict)
            and isinstance(commit.get("ids"), list)
            and isinstance(commit.get("cursor"), str)
        ):
            raise ValueError
        for msg in msgs:
            if not isinstance(msg, dict):
                raise ValueError
            uid = msg.get("from_user_id")
            if uid not in state.owner_ids:
                continue
            token, mid = msg.get("context_token"), msg.get("message_id")
            if (
                not isinstance(token, str)
                or not token.strip()
                or not isinstance(mid, (str, int))
                or not str(mid).strip()
            ):
                raise ValueError
            first = replies[uid][0] if uid in replies else str(mid)
            replies[uid] = first, token
    except (KeyError, TypeError, ValueError):
        print("轮询数据不完整，未提交游标")
        return 1

    if replies:
        summary = risk_summary()
        for uid, (first, token) in replies.items():
            code, out = await run_bridge(
                script,
                data,
                "send",
                uid,
                token,
                "-",
                "--key",
                f"reply_{first}",
                text=summary,
            )
            if code:
                print("回复失败，未提交游标", bridge_error(code, out))
                return 1
    code, out = await run_bridge(script, data, "commit", text=json.dumps(commit))
    if code:
        print("提交游标失败", bridge_error(code, out))
        return 1
    print(f"poll=OK replies={len(replies)} commit=OK", flush=True)
    return 0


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
