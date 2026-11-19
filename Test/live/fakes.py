"""确定性假行情：SPY / AAA / BBB 各 400 个工作日，截止 2026-11-13（周五）。"""

from __future__ import annotations

import math
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from Live.config import LiveConfig
from Quant.params import QuantParams

LAST_DAY = date(2026, 11, 13)
DAYS = list(pd.bdate_range(end=LAST_DAY, periods=400).date)


def _series(sym: str) -> list[dict]:
    out = []
    for i, d in enumerate(DAYS):
        if sym == "BBB":
            c = 200 * math.exp(-0.001 * i) * (1 + 0.03 * math.sin(i / 7))
        elif sym in ("SPY", "^GSPC", "SMH"):
            c = 400 * math.exp(0.0004 * i) * (1 + 0.01 * math.sin(i / 11))
        else:
            c = 50 * math.exp(0.0015 * i) * (1 + 0.04 * math.sin(i / 5))
        o = c * (1 + 0.002 * math.cos(i))
        out.append(
            {
                "date": d,
                "open": o,
                "close": c,
                "high": max(o, c) * 1.01,
                "low": min(o, c) * 0.99,
                "volume": 1e6 + 1e4 * (i % 13),
            }
        )
    return out


SERIES = {s: _series(s) for s in ("SPY", "AAA", "BBB", "SMH", "^GSPC")}


def make_fetch(
    fail: frozenset[str] | set[str] = frozenset(),
    until: date | None = None,
    calls: list | None = None,
):
    async def fetch(sym, start, end):
        if calls is not None:
            calls.append(sym)
        if sym in fail or sym not in SERIES:
            return []
        stop = min(end, until) if until else end
        return [b for b in SERIES[sym] if start <= b["date"] <= stop]

    return fetch


def et_evening(d: date) -> datetime:
    """美东 18:00（11 月为 EST，UTC-5）。"""
    return datetime(d.year, d.month, d.day, 23, 0, tzinfo=timezone.utc)


def make_cfg(tmp: Path, universe=("AAA", "BBB"), holdings=()) -> LiveConfig:
    return LiveConfig(
        universe=list(universe),
        holdings=list(holdings),
        journal_db=tmp / "journal.db",
        snapshot_dir=tmp / "snapshots",
        reports_dir=tmp / "Reports",
        params=QuantParams(),
    )
