"""Shared operator actions for settings and the local CLI."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from Sentinel.ilink_bridge import (
    bridge_error,
    driver_dir,
    inspect_ilink_state,
    monitor_link,
    run_bridge,
)
from Sentinel.ilink_child import lock_driver
from Sentinel.notifier import SHANGHAI
from Sentinel.portfolios import load_portfolios
from Sentinel.schemas import AffectedHolding, HumanConfirmItem, RiskAlert
from Sentinel.store import default_sentinel_db_path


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
    return "\n".join([*lines, monitor_link()])


async def poll_once(
    script: Path, data: Path, report: Callable[[str], None] = print
) -> int:
    lock_dir = driver_dir(data)
    try:
        handle = lock_driver(lock_dir)
    except OSError:
        report("无法取得轮询锁，请检查会话目录或其他绑定、轮询进程")
        return 1
    with handle:
        return await _poll_locked(script, data, report)


async def _poll_locked(script: Path, data: Path, report: Callable[[str], None]) -> int:
    state = inspect_ilink_state(data)
    if not state.logged_in or not state.owner_ids:
        report("请先扫码登录并绑定 Owner")
        return 1
    code, raw = await run_bridge(script, data, "poll", timeout_s=55)
    if code:
        report(bridge_error(code, raw))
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
        report("轮询数据不完整，未提交游标")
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
                report("回复失败，未提交游标" + bridge_error(code, out))
                return 1
    code, out = await run_bridge(script, data, "commit", text=json.dumps(commit))
    if code:
        report("提交游标失败" + bridge_error(code, out))
        return 1
    report(f"poll=OK replies={len(replies)} commit=OK")
    return 0
