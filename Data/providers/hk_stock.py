"""
Hong Kong market data (Yahoo Finance direct, same v8 chart client as yahoo_us).

Covers daily bars, quotes and basic info. Yahoo's chart endpoint has no company
description or financials, so those stay unsupported for Hong Kong.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Optional

import httpx

from Data.hk_symbols import HK_MARKET_SYMBOLS, hk_display_name, is_hk_index
from Data.models import BasicInfo, PriceData
from Data.providers import yahoo_us

CURRENCY = "HKD"


async def get_prices(
    symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None
) -> list[PriceData]:
    """Daily bars in [start_date, end_date] (default: the past year), oldest first."""
    end = date.fromisoformat(end_date) if end_date else date.today()
    start = date.fromisoformat(start_date) if start_date else end - timedelta(days=365)
    bars = await yahoo_us.fetch_daily_bars(symbol, start, end)
    return [
        PriceData(
            symbol=symbol,
            date=b["date"].isoformat(),
            open=b["open"],
            high=b["high"],
            low=b["low"],
            close=b["close"],
            volume=int(b.get("volume") or 0),
            adjusted_close=None,
            market_type="HK",
        )
        for b in bars
        # Yahoo can return today's bar for an old range (seen on HSTECH.HK): never let it through
        if start <= b["date"] <= end
        and b.get("high") is not None
        and b.get("low") is not None
    ]


async def _fetch_meta(symbol: str) -> dict[str, Any]:
    """Chart metadata, or an empty dict when the symbol is unknown or Yahoo fails."""
    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
        try:
            r = await client.get(
                yahoo_us.CHART_URL.format(symbol=symbol),
                params={"range": "1d", "interval": "1d"},
                headers=yahoo_us._HEADERS,
            )
            if r.status_code != 200:
                return {}
            result = (r.json().get("chart") or {}).get("result") or []
            return (result[0].get("meta") or {}) if result else {}
        except (httpx.HTTPError, ValueError):
            return {}


async def get_basic_info(symbol: str) -> Optional[BasicInfo]:
    meta = await _fetch_meta(symbol)
    if not meta:
        return None
    return BasicInfo(
        symbol=symbol,
        name=hk_display_name(symbol)
        or meta.get("longName")
        or meta.get("shortName")
        or symbol,
        currency=meta.get("currency") or CURRENCY,
        exchange="HKEX",
        exchange_full_name="香港交易所",
        market_type="HK",
        sector="指数" if is_hk_index(symbol) else None,
        country="HK",
    )


async def get_market_quotes() -> list[dict[str, Any]]:
    """Quotes for the market page: indices first, then stocks by absolute daily change."""
    quotes = await yahoo_us.fetch_us_quotes(HK_MARKET_SYMBOLS)
    for q in quotes:
        q["name"] = hk_display_name(q["symbol"]) or q["name"]
    indices = [q for q in quotes if is_hk_index(q["symbol"])]
    stocks = [q for q in quotes if not is_hk_index(q["symbol"])]
    stocks.sort(key=lambda q: abs(q["changePercent"]), reverse=True)
    return indices + stocks
