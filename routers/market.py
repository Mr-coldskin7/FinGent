"""Browse every stock of a market page by page, and search all three markets.

Protected on purpose (not in api_auth.PUBLIC_PATH_PATTERNS): each call can go out to a data source.
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from typing import Any, Literal, Optional

from fastapi import APIRouter, Query

from Data import stock_search
from Data.hk_symbols import HK_INDEX_NAMES
from Data.providers import stock_pages, yahoo_us
from Data.providers.stock_pages import PAGE_SIZE, SourceError

router = APIRouter(prefix="/api/v1/stocks", tags=["market"])

PAGE_TTL_S = 60
COUNT_TTL_S = 3600
SEARCH_TTL_S = 30
STALE_LIMIT_S = 24 * 3600
SEARCH_LIMIT = 20
SOURCE_DOWN = "行情来源暂时连不上，请稍后重试"


class Cache:
    """Small LRU that remembers when each value was stored."""

    def __init__(self, size: int):
        self._size = size
        self._data: OrderedDict[Any, tuple[float, Any]] = OrderedDict()

    def get(self, key: Any, max_age: float) -> Any:
        found = self._data.get(key)
        if not found or time.time() - found[0] > max_age:
            return None
        self._data.move_to_end(key)
        return found[1]

    def put(self, key: Any, value: Any) -> None:
        self._data[key] = (time.time(), value)
        self._data.move_to_end(key)
        while len(self._data) > self._size:
            self._data.popitem(last=False)


_pages = Cache(300)
_counts = Cache(3)
_searches = Cache(300)
_locks: dict[tuple[str, int], asyncio.Lock] = {}  # bounded: 3 markets x 400 pages
_outbound = asyncio.Semaphore(4)


async def _count(market: str) -> Optional[int]:
    if (known := _counts.get(market, COUNT_TTL_S)) is not None:
        return known
    try:
        total = await stock_pages.fetch_count(market)
    except SourceError:
        return _counts.get(market, STALE_LIMIT_S)
    _counts.put(market, total)
    return total


async def _hk_indices() -> list[dict[str, Any]]:
    try:
        quotes = await stock_pages.fetch_quotes(HK_INDEX_NAMES)
    except SourceError:
        return []  # nice to have: the list itself still shows
    return [quotes[s] for s in HK_INDEX_NAMES if s in quotes]


async def _live_page(market: str, page: int) -> dict[str, Any]:
    if market == "us":
        rows, total = await stock_pages.fetch_page(market, page)
    else:
        (rows, _), total = await asyncio.gather(
            stock_pages.fetch_page(market, page), _count(market)
        )
    # An empty page is the end of the list only where the list should have ended
    if not rows and (page == 1 or total is None or (page - 1) * PAGE_SIZE < total):
        raise SourceError("empty page")
    if market == "hk":
        total = (
            None  # Sina's count is a few hundred too low: only good as a lower bound
        )
    more = page * PAGE_SIZE < total if total else len(rows) == PAGE_SIZE
    return {"source": "sina", "total": total, "hasMore": more, "stocks": rows}


async def _listed_page(market: str, page: int) -> dict[str, Any]:
    """The live list is down: our own name list, priced by the other source."""
    listed, total = stock_search.biggest(market, page, PAGE_SIZE)
    quotes = await stock_pages.fetch_quotes(s.symbol for s in listed)
    if listed and not quotes:
        raise SourceError("no quotes")
    return {
        "source": "tencent",
        "total": total,
        "hasMore": page * PAGE_SIZE < total,
        "stocks": [quotes[s.symbol] for s in listed if s.symbol in quotes],
    }


async def _load_page(market: str, page: int) -> dict[str, Any]:
    async with _outbound:
        try:
            data = await _live_page(market, page)
        except SourceError as e:
            print(f"[market] sina {market} page {page}: {e}")
            data = await _listed_page(market, page)
        if market == "hk" and page == 1:
            data["indices"] = await _hk_indices()
    return {**data, "asOf": time.time()}


@router.get("")
async def list_stocks(
    market: Literal["zh", "us", "hk"] = "zh", page: int = Query(1, ge=1, le=400)
) -> dict[str, Any]:
    """One page of a market: A-shares and Hong Kong by turnover, US by market value."""
    key = (market, page)
    async with _locks.setdefault(key, asyncio.Lock()):
        data, stale = _pages.get(key, PAGE_TTL_S), False
        if data is None:
            try:
                data = await _load_page(market, page)
                _pages.put(key, data)
            except SourceError as e:
                print(f"[market] tencent {market} page {page}: {e}")
                data, stale = _pages.get(key, STALE_LIMIT_S), True
    if data is None:
        return {"success": False, "error": SOURCE_DOWN}
    return {"success": True, "market": market, "page": page, "stale": stale, **data}


async def _prices(symbols: list[str]) -> dict[str, dict[str, Any]]:
    try:
        return await stock_pages.fetch_quotes(symbols)
    except SourceError as e:
        print(f"[market] tencent quotes: {e}")
    # Yahoo writes A-shares as 600519.SS and has no Beijing listings
    names = {}
    for s in symbols:
        if s[:2] in ("sh", "sz"):
            names[s[2:] + (".SS" if s[:2] == "sh" else ".SZ")] = s
        elif s[:2] != "bj":
            names[s] = s
    try:
        async with asyncio.timeout(8):
            rows = await yahoo_us.fetch_us_quotes(names, timeout=5)
    except TimeoutError:
        return {}
    return {names[r["symbol"]]: r for r in rows}


@router.get("/search")
async def search_stocks(q: str = Query(max_length=40)) -> dict[str, Any]:
    """Match a code or a name in all markets.

    `lookupFailed`: only our own list was searched, so an empty answer is not proof.
    `quotesFailed`: the stocks are right but no source had prices.
    """
    key = stock_search.squash(q)
    if not key:
        return {"success": True, "query": q, "stocks": []}
    if (cached := _searches.get(key, SEARCH_TTL_S)) is not None:
        return {**cached, "query": q}

    async with _outbound:
        lookup_failed = False
        found = stock_search.search(q, SEARCH_LIMIT)
        # The online lookup only adds something when our own list has no clear answer
        exact = bool(found) and key in found[0].codes
        if not exact and len(found) < SEARCH_LIMIT:
            try:
                suggested = await stock_pages.suggest(q.strip())
                found = stock_search.search(q, SEARCH_LIMIT, suggested)
            except SourceError as e:
                print(f"[market] sina suggest: {e}")
                lookup_failed = True
        quotes = await _prices([s.symbol for s in found]) if found else {}

    blank = dict.fromkeys(("price", "change", "changePercent", "volume"))
    rows = [
        {
            **blank,
            **quotes.get(s.symbol, {}),
            "market": s.market,
            "symbol": s.symbol,
            "name": s.name,
            "nameEn": s.name_en,
        }
        for s in found
    ]
    data = {
        "success": True,
        "stocks": rows,
        "capped": len(rows) == SEARCH_LIMIT,
        "lookupFailed": lookup_failed,
        "quotesFailed": bool(found) and not quotes,
    }
    if not lookup_failed and not data["quotesFailed"]:
        _searches.put(key, data)
    return {**data, "query": q}
