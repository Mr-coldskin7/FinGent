"""行情采集：拉取日线、转 DataFrame、丢弃尚未收盘的当日 bar。"""

from __future__ import annotations

import asyncio
from datetime import datetime, time, timedelta
from typing import Any, Awaitable, Callable
from zoneinfo import ZoneInfo

import pandas as pd

from Data.providers.yahoo_us import fetch_daily_bars

Fetcher = Callable[[Any, Any, Any], Awaitable[list[dict]]]

ET = ZoneInfo("America/New_York")
SESSION_FINAL = time(16, 15)  # 美东 16:15 之前，当日 bar 视为未完成
COLUMNS = ["open", "high", "low", "close", "volume"]
_CONCURRENCY = 4
_RETRY_WAIT_S = 0.5


def bars_to_frame(bars: list[dict]) -> pd.DataFrame:
    rows = [{c: b.get(c) for c in ["date", *COLUMNS]} for b in bars]
    df = pd.DataFrame(rows, columns=["date", *COLUMNS])
    df = df.drop_duplicates("date", keep="last").sort_values("date").set_index("date")
    df[COLUMNS] = df[COLUMNS].apply(pd.to_numeric, errors="coerce").astype(float)
    return df


def drop_unfinished(df: pd.DataFrame, now_utc: datetime) -> pd.DataFrame:
    if df.empty:
        return df
    now_et = now_utc.astimezone(ET)
    if df.index[-1] == now_et.date() and now_et.time() < SESSION_FINAL:
        return df.iloc[:-1]
    return df


async def collect(
    symbols: list[str],
    now_utc: datetime,
    lookback_days: int,
    fetch: Fetcher = fetch_daily_bars,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    end = now_utc.astimezone(ET).date()
    start = end - timedelta(days=lookback_days)
    sem = asyncio.Semaphore(_CONCURRENCY)

    async def one(sym: str) -> pd.DataFrame | None:
        async with sem:
            bars = None
            for attempt in range(2):  # Yahoo drops the odd request; one retry fixes it
                if attempt:
                    await asyncio.sleep(_RETRY_WAIT_S)
                try:
                    bars = await fetch(sym, start, end)
                except Exception:
                    bars = None
                if bars:
                    break
        if not bars:
            return None
        df = drop_unfinished(bars_to_frame(bars), now_utc)
        return None if df.empty else df

    results = await asyncio.gather(*(one(s) for s in symbols))
    frames = {s: df for s, df in zip(symbols, results) if df is not None}
    failed = [s for s, df in zip(symbols, results) if df is None]
    return frames, failed
