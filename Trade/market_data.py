"""Price history for backtests: one source (Yahoo daily bars) for US, HK and A shares.

Yahoo prices are adjusted for every split up to today. That is right for computing returns, but a
2024-01 NVDA price of 48 (it traded near 480) tells an agent that a split is coming. `view(day)`
therefore restates prices as they looked on that day, using only splits already effective.

Dividends are not credited: strategy, buy-and-hold and index are all price returns.
"""

from __future__ import annotations

import asyncio
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional

import httpx
import numpy as np
import pandas as pd

from Data.outcome import yahoo_symbol
from Data.providers.yahoo_us import _HEADERS, CHART_URL, parse_history

WARMUP_DAYS = 420  # calendar days before the start, enough for a 252-day lookback
BAR_COLUMNS = ["open", "high", "low", "close", "volume"]

ChartFetcher = Callable[[str, date], Awaitable[Mapping[str, Any]]]


@dataclass(frozen=True)
class Market:
    code: str
    currency: str
    benchmark: str
    benchmark_label: str
    lot: int  # shares per order unit
    buy_tax: float = 0.0  # charged on top of the configurable commission
    sell_tax: float = 0.0


# Taxes: HK stamp duty 0.1% on both sides, A-share stamp duty 0.05% on sales.
# HK board lots differ per stock and Yahoo does not publish them, so HK trades single shares here.
MARKETS: dict[str, Market] = {
    "US": Market("US", "USD", "^GSPC", "标普500", 1),
    "HK": Market("HK", "HKD", "^HSI", "恒生指数", 1, 0.001, 0.001),
    # Yahoo no longer serves history for 000300.SS, so the ETF stands in for the index.
    "CN": Market("CN", "CNY", "510300.SS", "沪深300ETF(510300)", 100, 0.0, 0.0005),
}

_HK_CODE = re.compile(r"(?:HK)?0*(\d{1,5})(?:\.HK)?")
_CN_PREFIXED = re.compile(r"(?:SH|SZ)(\d{6})")
_CN_CODE = re.compile(r"\d{6}")
_CN_SUFFIXED = re.compile(r"\d{6}\.(?:SS|SZ)")
_US_TICKER = re.compile(r"\^?[A-Z][A-Z0-9]{0,5}(?:[.\-][A-Z]{1,2})?")
_HK_INDICES = {"^HSI", "^HSCE", "HSTECH.HK"}
_CSI300 = {"000300", "000300.SS", "000300.SZ"}


@dataclass(frozen=True)
class SymbolInfo:
    symbol: str  # Yahoo symbol
    market: Market


def resolve_symbol(text: str) -> SymbolInfo:
    """Map a code or name to a Yahoo symbol and its market."""
    raw = "".join((text or "").split())
    key = raw.upper()
    if key in _CSI300:
        return SymbolInfo(MARKETS["CN"].benchmark, MARKETS["CN"])
    if key in _HK_INDICES:
        return SymbolInfo(key, MARKETS["HK"])
    if (m := _HK_CODE.fullmatch(key)) and len(key.strip("HK.")) <= 5:
        return SymbolInfo(f"{int(m.group(1)):04d}.HK", MARKETS["HK"])
    if _CN_SUFFIXED.fullmatch(key):
        return SymbolInfo(key, MARKETS["CN"])
    if m := _CN_PREFIXED.fullmatch(key):
        key = m.group(1)
    if _CN_CODE.fullmatch(key):
        mapped = yahoo_symbol(key)
        market = "CN" if mapped.endswith((".SS", ".SZ")) else "US"
        return SymbolInfo(mapped, MARKETS[market])
    if _US_TICKER.fullmatch(key):
        return SymbolInfo(yahoo_symbol(key).replace(".", "-"), MARKETS["US"])

    # Company names: reuse the lookup of the live data service.
    from Data.service import InfoService

    market, code = InfoService()._resolve(raw)
    return SymbolInfo(yahoo_symbol(code), MARKETS[market])


@dataclass
class PriceHistory:
    """Split-adjusted daily bars (index: date) plus the split events needed to undo them."""

    symbol: str
    bars: pd.DataFrame
    splits: dict[date, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._days: list[date] = list(self.bars.index)  # ascending
        self._values = self.bars[BAR_COLUMNS].to_numpy(dtype=float)

    def future_split_factor(self, day: date) -> float:
        factor = 1.0
        for effective, ratio in self.splits.items():
            if effective > day:
                factor *= ratio
        return factor

    def view(self, day: date) -> pd.DataFrame:
        """An independent copy of the bars up to and including `day`, priced as on `day`."""
        n = bisect_right(self._days, day)
        factor = self.future_split_factor(day)
        # Multiplying allocates a new array, so the caller holds no reference to later rows.
        values = self._values[:n] * np.array([factor] * 4 + [1 / factor])
        return pd.DataFrame(values, index=self.bars.index[:n], columns=BAR_COLUMNS)


async def fetch_chart(symbol: str, start: date) -> Mapping[str, Any]:
    """Yahoo chart payload from `start` to now. Always up to now: a split after the backtest
    window still rescales the prices inside it, and is only listed if the range covers it."""
    begin = datetime(start.year, start.month, start.day, tzinfo=timezone.utc)
    params = {
        "period1": int(begin.timestamp()),
        "period2": int(datetime.now(timezone.utc).timestamp()),
        "interval": "1d",
        "events": "split",
    }
    last: Optional[Exception] = None
    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        for attempt in range(3):
            try:
                r = await client.get(
                    CHART_URL.format(symbol=symbol), params=params, headers=_HEADERS
                )
                if r.status_code == 404:
                    raise ValueError(f"Yahoo 没有 {symbol} 的行情")
                r.raise_for_status()
                return r.json()
            except httpx.HTTPError as e:
                last = e
                await asyncio.sleep(1.5 * (attempt + 1))
    raise ValueError(f"获取 {symbol} 行情失败: {type(last).__name__}")


def parse_payload(symbol: str, payload: Mapping[str, Any]) -> PriceHistory:
    rows = parse_history(dict(payload))
    result = ((payload.get("chart") or {}).get("result") or [{}])[0]
    offset = int((result.get("meta") or {}).get("gmtoffset") or 0)

    def local_day(ts: float) -> date:
        return datetime.fromtimestamp(ts + offset, tz=timezone.utc).date()

    # Today's bar may still be forming, so it is never used.
    today = local_day(datetime.now(timezone.utc).timestamp())
    rows = [r for r in rows if r["date"] < today and min(r["open"], r["close"]) > 0]
    if not rows:
        raise ValueError(f"没有 {symbol} 的历史行情")
    df = pd.DataFrame(rows).drop_duplicates("date", keep="last").set_index("date")
    df = df.sort_index()[BAR_COLUMNS].astype(float)
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)
    df["volume"] = df["volume"].fillna(0.0)

    splits: dict[date, float] = {}
    for event in ((result.get("events") or {}).get("splits") or {}).values():
        denominator = float(event.get("denominator") or 0)
        if denominator:
            ratio = float(event.get("numerator") or 0) / denominator
            if ratio > 0:
                splits[local_day(event["date"])] = ratio
    return PriceHistory(symbol, df, splits)


async def load_history(
    symbol: str, start: date, fetch: Optional[ChartFetcher] = None
) -> PriceHistory:
    """Bars from WARMUP_DAYS before `start` up to yesterday."""
    fetch = fetch or fetch_chart
    payload = await fetch(symbol, start - timedelta(days=WARMUP_DAYS))
    return parse_payload(symbol, payload)
