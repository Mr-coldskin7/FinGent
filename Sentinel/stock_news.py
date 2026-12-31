"""News and filings of the stocks one person follows.

The sentinel keeps only news that hits a risk keyword; a person wants to read all of it, so
everything is listed here and risky items are marked. Every item carries a ready event, so one
click can start a consultation.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

from Sentinel.intelligence import article_keys, fingerprint, normalized
from Sentinel.markets import region_for
from Sentinel.news_monitor import (
    NewsItem,
    default_yahoo_rss_fetcher,
    match_risk_keywords,
    news_item_to_event,
    parse_rss_xml,
)
from Sentinel.schemas import Event
from Sentinel.sec_8k import fetch_8k_events

TTL_S = 600
NEWS_DAYS, FILING_DAYS = 14, 30
PER_SYMBOL, LIMIT = 20, 120
_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}


def is_us(symbol: str) -> bool:
    return region_for(symbol) == "US" and not symbol.strip().startswith("^")


def _plain_event(item: NewsItem) -> Event:
    day = item.published_at[:10]
    key = hashlib.sha256(f"{item.symbol}|{item.title}".encode()).hexdigest()[:8]
    return Event(
        event_id=f"evt_{day.replace('-', '')}_{item.symbol}_news_{key}",
        event_type="news_event",
        symbol=item.symbol,
        related_symbols=[item.symbol],
        title=f"{item.symbol} 新闻：{item.title}",
        summary=item.summary[:400],
        occurred_at=item.published_at,
        detected_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        source_name=item.source_name,
        source_url=item.url,
        raw_data={"trading_day": day, "headline": item.title, "triggers": []},
    )


def _news(item: NewsItem) -> dict[str, Any]:
    event = news_item_to_event(item) or _plain_event(item)
    # NewsStore uses the id as a primary key. Keep editions of a rolling headline.
    event.event_id += "_" + fingerprint(normalized(item.summary))
    event.raw_data["region"] = region_for(item.symbol)
    if len(item.published_at) == 10:
        event.raw_data.update(time_precision="unknown", latency_eligible=False)
    return {
        "id": event.event_id,
        "kind": "news",
        "symbols": [item.symbol],
        "title": item.title,
        "url": item.url if item.url.startswith(("https://", "http://")) else "",
        "published_at": item.published_at,
        "risk": match_risk_keywords(f"{item.title} {item.summary}")[1] != "NONE",
        "event": event.model_dump(mode="json"),
    }


def _filing(event: Event) -> dict[str, Any]:
    return {
        "id": event.event_id,
        "kind": "filing",
        "symbols": [event.symbol],
        "title": event.title,
        "url": event.source_url,
        "published_at": event.occurred_at,
        "risk": bool(event.raw_data.get("high_materiality")),
        "event": event.model_dump(mode="json"),
    }


async def _news_of(symbol: str) -> list[dict[str, Any]] | None:
    xml = await default_yahoo_rss_fetcher(symbol)
    if not xml:
        return None
    items = parse_rss_xml(symbol, xml, lookback_days=NEWS_DAYS)
    items.sort(key=lambda i: i.published_at, reverse=True)
    return [_news(i) for i in items[:PER_SYMBOL]]


def _merged_items(symbols: list[str]) -> list[dict[str, Any]]:
    """Resolve article aliases within this watchlist, keeping the symbol cache untouched."""
    aliases: dict[str, int] = {}
    groups: dict[int, list[dict[str, Any]]] = {}
    for symbol in symbols:
        for item in _cache.get(symbol, (0.0, []))[1]:
            keys = (
                article_keys(Event.model_validate(item["event"]))
                if item["kind"] == "news"
                else ["filing:" + (item["url"] or item["id"])]
            )
            matches = sorted({aliases[key] for key in keys if key in aliases})
            group = matches[0] if matches else len(aliases)
            copies = groups.setdefault(group, [])
            # A new copy may link one group's headline to another group's URL.
            for other in matches[1:]:
                copies.extend(groups.pop(other))
                for key, owner in aliases.items():
                    if owner == other:
                        aliases[key] = group
            copies.append(item)
            aliases.update(dict.fromkeys(keys, group))

    result = []
    for copies in groups.values():
        first = deepcopy(copies[0])
        related = list(dict.fromkeys(s for copy in copies for s in copy["symbols"]))
        ids = list(dict.fromkeys(copy["id"] for copy in copies))
        first["risk"] = any(copy["risk"] for copy in copies)
        first["symbols"] = related
        first["event"]["related_symbols"] = related.copy()
        first["event"]["raw_data"].update(merged_ids=ids, merged_count=len(ids))
        result.append(first)
    return result


async def stock_news(
    symbols: list[str], refresh: bool = False
) -> tuple[list[dict[str, Any]], list[str]]:
    """Newest first, plus the symbols whose news could not be fetched."""
    now = time.monotonic()
    stale = [
        s for s in symbols if refresh or s not in _cache or now - _cache[s][0] > TTL_S
    ]
    failed: list[str] = []
    if stale:
        slots = asyncio.Semaphore(4)

        async def one(symbol: str) -> list[dict[str, Any]] | None:
            async with slots:
                return await _news_of(symbol)

        us = [s for s in stale if is_us(s)]
        news, (filings, no_filings) = await asyncio.gather(
            asyncio.gather(*map(one, stale)),
            fetch_8k_events(us, lookback_days=FILING_DAYS),
        )
        for symbol, found in zip(stale, news):
            own = [_filing(e) for e in filings if e.symbol == symbol]
            if found is None or symbol in no_filings:
                failed.append(symbol)  # shown now, tried again on the next visit
                old = _cache.get(symbol, (0.0, []))[1]
                _cache[symbol] = (float("-inf"), (found or []) + own or old)
            else:
                _cache[symbol] = (now, found + own)

    out = sorted(_merged_items(symbols), key=lambda i: i["published_at"], reverse=True)
    return out[:LIMIT], failed
