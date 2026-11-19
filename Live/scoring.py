"""到期打分：对 quant 决策补 5 日 / 20 日的个股收益、基准收益、超额与按波动率标准化的超额。

入场 / 出场口径复用 Data.outcome.compute_outcome（下一交易日开盘入场，第 h 个交易日收盘出场）。
"""

from __future__ import annotations

import math
from datetime import date, timedelta

from Data.outcome import compute_outcome
from Data.providers.yahoo_us import fetch_daily_bars
from Journal.snapshots import read_snapshot
from Journal.store import JournalStore
from Live.collect import Fetcher
from Live.config import LiveConfig


def vol_normalized(excess: float, vol20: float | None, horizon: int) -> float | None:
    if vol20 is None or not math.isfinite(vol20) or vol20 <= 0:
        return None
    return excess / (vol20 * math.sqrt(horizon / 252))


def _vol20(snapshot_id: str, cfg: LiveConfig) -> float | None:
    try:
        v = (read_snapshot(snapshot_id, cfg.snapshot_dir).get("features") or {}).get(
            "vol20"
        )
        return None if v is None else float(v)
    except (OSError, ValueError):
        return None


async def score_matured(
    store: JournalStore,
    cfg: LiveConfig,
    fetch: Fetcher = fetch_daily_bars,
    now: date | None = None,
    mode: str = "live",
) -> int:
    now = now or date.today()
    work = {h: store.unscored(mode, h) for h in cfg.params.horizons}
    pending = [d for ds in work.values() for d in ds]
    if not pending:
        return 0

    start = min(date.fromisoformat(d.trading_day) for d in pending) - timedelta(days=7)
    cache: dict[str, list[dict]] = {}

    async def bars(sym: str) -> list[dict]:
        if sym not in cache:
            try:
                cache[sym] = await fetch(sym, start, now)
            except Exception:
                cache[sym] = []
        return cache[sym]

    written = 0
    for h, decisions in work.items():
        for d in decisions:
            stock, bench = await bars(d.symbol), await bars(cfg.score_benchmark)
            if not stock or not bench:
                continue
            out = compute_outcome(stock, bench, date.fromisoformat(d.trading_day), h)
            if out is None:
                continue
            out["vol_norm_excess"] = vol_normalized(
                out["excess_return"], _vol20(d.snapshot_id, cfg), h
            )
            assert d.id is not None
            store.record_outcome(d.id, h, out)
            written += 1
    return written
