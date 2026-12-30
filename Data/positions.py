"""Prices and values for a person's holdings."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from Data.accounts import get_accounts, weights_of
from Data.providers.yahoo_us import fetch_us_quotes

# Units per dollar until a rate has been fetched; only the relative weights depend on them.
_rates: dict[str, float] = {"USD": 1.0, "HKD": 7.8, "CNY": 7.1}


# Yahoo drops a request now and then. A quote is reused for a minute, and stands in for a
# failed one for ten.
FRESH_S, USABLE_S = 60, 600
_recent: dict[str, tuple[float, dict[str, Any]]] = {}


async def _quotes(symbols: list[str]) -> dict[str, dict[str, Any]]:
    now = time.monotonic()

    def kept(max_age: float) -> dict[str, dict[str, Any]]:
        return {
            s: dict(_recent[s][1])
            for s in symbols
            if s in _recent and now - _recent[s][0] < max_age
        }

    fresh = kept(FRESH_S)
    if missing := [s for s in symbols if s not in fresh]:
        for q in await fetch_us_quotes(missing):
            _recent[q["symbol"]] = (now, q)
    return kept(USABLE_S)


def currency_of(symbol: str) -> str:
    if symbol.endswith(".HK") or symbol in {"^HSI", "^HSCE"}:
        return "HKD"
    return "CNY" if symbol.endswith((".SS", ".SZ", ".BJ")) else "USD"


async def quotes_of(symbols: list[str]) -> dict[str, dict[str, Any]]:
    """Quotes by symbol, each with `price_usd` added. Missing = could not be fetched."""
    if not symbols:
        return {}
    foreign = {currency_of(s) for s in symbols} - {"USD"}
    pairs = {f"{c}=X": c for c in sorted(foreign)}
    found = await _quotes([*symbols, *pairs])
    for pair, currency in pairs.items():
        if rate := found.pop(pair, {}).get("price"):
            _rates[currency] = rate
    for symbol, q in found.items():
        q["price_usd"] = q["price"] / _rates[currency_of(symbol)]
    return found


async def positions(user_id: str) -> list[dict[str, Any]]:
    """Holdings with today's prices. A price that cannot be fetched is None, but the last
    known one still counts for the weights."""
    rows = await asyncio.to_thread(lambda: get_accounts().holdings(user_id))
    if not rows:
        return []
    quotes = await quotes_of([r["symbol"] for r in rows])
    fresh = {s: q["price_usd"] for s, q in quotes.items()}
    await asyncio.to_thread(lambda: get_accounts().update_prices(user_id, fresh))
    for r in rows:
        q = quotes.get(r["symbol"], {})
        r["price_usd"] = q.get("price_usd") or r["price_usd"]
        r["price"], r["change_pct"] = q.get("price"), q.get("changePercent")
        r["currency"] = currency_of(r["symbol"])
        known = r["shares"] and r["price"]
        r["value"] = round(r["shares"] * r["price"], 2) if known else None
    weights = weights_of(rows)
    for r in rows:
        r["weight"] = weights[r["symbol"]] if r["shares"] else None
    return rows
