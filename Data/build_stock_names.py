"""Rebuild Data/stock_names.csv, the offline name list behind search: python -m Data.build_stock_names

Rows are market,symbol,name,name_en. Within a market the bigger company comes first, which
search uses to order equally good matches. Run it now and then to pick up new listings.
"""

from __future__ import annotations

import asyncio
import csv

from Data.providers.stock_pages import (
    MARKETS,
    PAGE_SIZE,
    SourceError,
    fetch_count,
    fetch_page,
)
from Data.stock_search import NAMES_FILE

US_PAGES = 100  # by market value; the tail is warrants and tiny funds


async def _page(market: str, page: int) -> list[dict]:
    # A list ranked by a live number moves while we page and loses stocks; by code it stays put
    sort = "mktcap" if market == "us" else "symbol"
    for wait in (2, 10, 0):
        try:
            return (await fetch_page(market, page, sort))[0]
        except SourceError:
            if not wait:
                raise
            await asyncio.sleep(wait)
    return []


async def load(market: str) -> dict[str, dict]:
    """Every listed stock of a market by symbol, biggest first."""
    total = US_PAGES * PAGE_SIZE if market == "us" else await fetch_count(market)
    rows, page = [], 0
    while True:
        page += 1
        got = await _page(market, page)
        rows += got
        # Sina's Hong Kong count is too low, so there only a short page ends the list
        if page * PAGE_SIZE >= total and (market != "hk" or len(got) < PAGE_SIZE):
            break
        await asyncio.sleep(0.3)  # be polite
    # Hong Kong comes without market value: turnover is the closest there is
    rows.sort(key=lambda r: r["marketCap"] or r["turnover"], reverse=True)
    found = {r["symbol"]: r for r in reversed(rows)}
    print(market, len(found), flush=True)
    return dict(reversed(found.items()))


async def main() -> None:
    markets = {m: await load(m) for m in MARKETS}
    with NAMES_FILE.open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(("market", "symbol", "name", "name_en"))
        for market, stocks in markets.items():
            for symbol, row in stocks.items():
                en = "" if row["nameEn"] == row["name"] else row["nameEn"]
                out.writerow((market, symbol, row["name"], en))


if __name__ == "__main__":
    asyncio.run(main())
