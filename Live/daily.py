"""每日运行：拉行情 → 逐个待决策交易日算量化决策 → 写决策日志与快照 →（CLI）打分、简报。

用法：
    uv run python -m Live.daily                      # 正常运行（launchd 每天北京时间 06:30 调用）
    uv run python -m Live.daily --now 2026-11-17T22:30:00Z
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, cast
from zoneinfo import ZoneInfo

import pandas as pd

from Data.providers.yahoo_us import fetch_daily_bars
from Journal.snapshots import write_snapshot
from Journal.store import Decision, JournalStore
from Live.collect import ET, Fetcher, collect
from Live.config import LiveConfig, load_config
from Quant.features import compute_features
from Quant.params import strategy_version
from Quant.risk import apply_risk
from Quant.signal import base_signal
from Quant.simulator import simulate

MODE = "live"
SHANGHAI = ZoneInfo("Asia/Shanghai")
SCHEDULE_LOCAL = time(6, 30)  # 北京时间 06:30 计划运行
SNAPSHOT_BARS = 260


@dataclass
class RunReport:
    run_id: int
    status: str
    trading_day: str | None
    decided: list[str] = field(default_factory=list)
    backfilled: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    scored: int = 0
    reason: str | None = None


# ───────────────────────── 袖子目标（模拟器输入） ─────────────────────────
def sleeve_targets(decisions: list[Decision]) -> dict[date, float]:
    """决策 → 模拟器目标。buy_hold 只在首个决策日买入；quant 跳过"不调仓"的决策（避免随价格漂移反复微调）。"""
    if not decisions:
        return {}
    if decisions[0].strategy == "buy_hold":
        return {date.fromisoformat(decisions[0].trading_day): 1.0}
    return {
        date.fromisoformat(d.trading_day): d.target_position
        for d in decisions
        if (d.payload.get("risk") or {}).get("rebalance", True)
    }


def is_late(trading_day: date, now_utc: datetime, late_hours: float) -> bool:
    """计划运行时刻 = 交易日次日北京时间 06:30；晚于它超过 late_hours 小时即 late。"""
    scheduled = datetime.combine(
        trading_day + timedelta(days=1), SCHEDULE_LOCAL, tzinfo=SHANGHAI
    )
    return now_utc > scheduled + timedelta(hours=late_hours)


def _clean(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    item = getattr(v, "item", None)
    if callable(item):  # numpy 标量
        return _clean(item())
    return v


def _row_dict(row: pd.Series | None, day: date | None = None) -> dict | None:
    if row is None:
        return None
    out = {k: _clean(v) for k, v in row.items()}
    if day is not None:
        out["date"] = day.isoformat()
    return out


def _bars_records(df: pd.DataFrame) -> list[dict]:
    tail = df.iloc[-SNAPSHOT_BARS:]
    return [
        {"date": cast(date, d).isoformat(), **{k: _clean(v) for k, v in r.items()}}
        for d, r in tail.iterrows()
    ]


def _features_at(df: pd.DataFrame, d: date) -> pd.Series | None:
    """只用 ≤ d 的 bar 计算特征，取 d 那一行。d 无 bar 返回 None。"""
    upto = df.loc[:d]
    if upto.empty or upto.index[-1] != d:
        return None
    return compute_features(upto).iloc[-1]


def _pending_days(spy: pd.DataFrame, last: str | None, max_days: int) -> list[date]:
    latest = spy.index[-1]
    if last is None:
        return [latest]
    last_d = date.fromisoformat(last)
    days = [d for d in spy.index if d > last_d]
    return days[-max_days:] if max_days > 0 else []


def _now_iso(now_utc: datetime) -> str:
    return now_utc.astimezone(timezone.utc).isoformat(timespec="seconds")


async def run_daily(
    cfg: LiveConfig,
    now_utc: datetime,
    fetch: Fetcher = fetch_daily_bars,
    store: JournalStore | None = None,
) -> tuple[RunReport, dict[str, pd.DataFrame]]:
    store = store or JournalStore(cfg.journal_db)
    params = cfg.params
    version = strategy_version(params)
    run_id = store.start_run(_now_iso(now_utc))

    symbols = list(dict.fromkeys([*cfg.universe, cfg.market_ref, cfg.sector_ref]))
    # 模拟袖子从第一次实时决策起重放：窗口要覆盖首个决策日之前 lookback_days 天（特征历史）
    lookback = cfg.lookback_days
    first = store.first_trading_day(MODE, "quant", version)
    if first:
        lookback += max(
            0, (now_utc.astimezone(ET).date() - date.fromisoformat(first)).days
        )
    frames, failed = await collect(symbols, now_utc, lookback, fetch)
    missing = [s for s in cfg.universe if s in failed]

    def finish(report: RunReport) -> tuple[RunReport, dict[str, pd.DataFrame]]:
        detail = asdict(report)
        detail.pop("run_id")
        if failed:
            detail["failed_fetch"] = failed
        store.finish_run(
            run_id,
            report.status,
            report.trading_day,
            detail,
            finished_at=_now_iso(now_utc),
        )
        return report, frames

    spy = frames.get(cfg.market_ref)
    if spy is None:
        return finish(
            RunReport(
                run_id, "aborted", None, missing=missing, reason="market_ref missing"
            )
        )

    latest = spy.index[-1]
    pending = _pending_days(
        spy, store.last_trading_day(MODE, "quant", version), cfg.backfill_max_days
    )
    if not pending:
        return finish(
            RunReport(
                run_id,
                "noop",
                latest.isoformat(),
                missing=missing,
                reason="no new trading day",
            )
        )

    holdings = {h.symbol: h for h in cfg.holdings}
    sector = frames.get(cfg.sector_ref)
    decided: list[str] = []
    backfilled: list[str] = []
    decided_at = _now_iso(now_utc)

    for d in pending:
        spy_row = _features_at(spy, d)
        sector_row = _features_at(sector, d) if sector is not None else None
        is_backfill = d != latest
        late = (not is_backfill) and is_late(d, now_utc, cfg.late_hours)
        any_decided = False
        for sym in cfg.universe:
            df = frames.get(sym)
            if df is None:
                continue
            row = _features_at(df, d)
            if row is None:
                continue
            bars_d = df.loc[:d]
            sig = base_signal(row, spy_row, params)

            prior = [
                x
                for x in store.decisions(
                    MODE, symbol=sym, strategy="quant", version=version
                )
                if x.trading_day < d.isoformat()
            ]
            sim = simulate(bars_d, sleeve_targets(prior), params)
            current = float(sim.position.iloc[-1])
            drawdown = float((sim.equity / sim.equity.cummax() - 1).iloc[-1])
            vol20 = _clean(row.get("vol20"))
            risk = apply_risk(sig.position, vol20, drawdown, current, params)

            h = holdings.get(sym)
            snapshot = {
                "symbol": sym,
                "trading_day": d.isoformat(),
                "bars": _bars_records(bars_d),
                "features": _row_dict(row, d),
                "spy": _row_dict(spy_row, d),
                "sector": _row_dict(sector_row, d),
                "params": asdict(params),
                "holding": asdict(h) if h else None,
            }
            snap_id = write_snapshot(snapshot, cfg.snapshot_dir)
            flags = [f"unavailable:{c}" for c in sig.unavailable]
            quant = Decision(
                mode=MODE,
                symbol=sym,
                trading_day=d.isoformat(),
                strategy="quant",
                version=version,
                base_position=sig.position,
                target_position=risk.position,
                snapshot_id=snap_id,
                decided_at=decided_at,
                late=late,
                backfilled=is_backfill,
                flags=flags,
                payload={
                    "signal": asdict(sig),
                    "risk": asdict(risk),
                    "sleeve": {"current_position": current, "drawdown": drawdown},
                },
            )
            store.record_decision(quant)
            store.record_decision(
                replace(
                    quant,
                    strategy="buy_hold",
                    base_position=1.0,
                    target_position=1.0,
                    flags=list(flags),
                    payload={},
                    id=None,
                )
            )
            any_decided = True
            if not is_backfill:
                decided.append(sym)
        if is_backfill and any_decided:
            backfilled.append(d.isoformat())

    return finish(
        RunReport(run_id, "ok", latest.isoformat(), decided, backfilled, missing)
    )


# ───────────────────────── CLI ─────────────────────────
def _parse_now(s: str | None) -> datetime:
    if not s:
        return datetime.now(timezone.utc)
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


async def main_async(
    config: Path, profile: Path, now_utc: datetime, fetch: Fetcher = fetch_daily_bars
) -> tuple[RunReport, list[Path]]:
    """每日运行 → 到期打分 → 每日简报；本地（北京时间）周六另写周报。"""
    from Live.reports import daily_brief, weekly_brief, write_report
    from Live.scoring import score_matured

    cfg = load_config(config, profile)
    store = JournalStore(cfg.journal_db)
    report, frames = await run_daily(cfg, now_utc, fetch=fetch, store=store)
    report.scored = await score_matured(
        store, cfg, fetch, now_utc.astimezone(ET).date()
    )

    local_day = now_utc.astimezone(SHANGHAI).date()
    day = report.trading_day or local_day.isoformat()
    written = []
    daily_path = cfg.reports_dir / "daily" / f"{day}.md"
    # 同一天的 noop 重跑不覆盖已有简报（那份记录了真正产生决策的那次运行）
    if not (report.status == "noop" and daily_path.exists()):
        written.append(
            write_report(
                daily_brief(store, cfg, frames, report.trading_day, report),
                cfg,
                "daily",
                day,
            )
        )
    if local_day.weekday() == 5:
        written.append(
            write_report(weekly_brief(store, cfg, frames, day), cfg, "weekly", day)
        )
    return report, written


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="每日实时量化决策（只写决策日志，不下单）")
    ap.add_argument("--config", type=Path, default=Path("config/live.yaml"))
    ap.add_argument("--profile", type=Path, default=Path("memory/profile.yaml"))
    ap.add_argument(
        "--now", default=None, help="ISO8601 时间（默认当前 UTC），用于补跑 / 调试"
    )
    args = ap.parse_args(argv)
    report, written = asyncio.run(
        main_async(args.config, args.profile, _parse_now(args.now))
    )
    print(
        json.dumps(
            {**asdict(report), "reports": [str(p) for p in written]},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
