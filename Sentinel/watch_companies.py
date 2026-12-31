"""Checks the companies that accounts imported: news, 8-K filings and SEC statements.

The patrol follows the shared portfolios. An imported list belongs to one account, so what
is found for it is stored as private alerts of that account.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any

from Sentinel.financials import fetch_financial_events
from Sentinel.imports import ImportStore, owners_with_companies
from Sentinel.news_monitor import SHANGHAI, fetch_news_events
from Sentinel.portfolios import DEFAULT_RELATIONS_PATH, followed, load_relations
from Sentinel.schemas import Event, Portfolio, RelationEdge, RiskAlert
from Sentinel.sec_8k import fetch_8k_events
from Sentinel.store import SentinelStore, owner_suffix

MAX_COMPANIES = 50

Analyzer = Callable[[Event, list[Portfolio], list[RelationEdge]], Awaitable[RiskAlert]]
Find = Callable[[list[str]], Awaitable[tuple[list[Event], list[str]]]]


async def find_events(symbols: list[str]) -> tuple[list[Event], list[str]]:
    """(events, sources that could not be read)"""
    failed: list[dict[str, Any]] = []
    today = datetime.now(SHANGHAI).date()
    results = await asyncio.gather(
        fetch_news_events(symbols, target_day=today),
        fetch_8k_events(symbols, target_day=today),
        fetch_financial_events(
            symbols=symbols, target_day=today, failed_sources=failed
        ),
        return_exceptions=True,
    )
    events: list[Event] = []
    lost = [str(f["source_id"]) for f in failed]
    for name, found in zip(("news", "sec_8k", "sec_financials"), results):
        if isinstance(found, BaseException):
            lost.append(name)
        elif isinstance(found, tuple):
            events += found[0]
            lost += [f"{name}:{s}" for s in found[1]]
        else:
            events += found
    return events, lost


async def check_companies(
    owner: str, analyzer: Analyzer, find: Find = find_events
) -> tuple[int, list[str]]:
    """New alerts for the companies of one account."""
    rows = await asyncio.to_thread(ImportStore(owner).rows, "companies")
    symbols = [r["symbol"] for r in rows][:MAX_COMPANIES]
    if not symbols:
        return 0, []
    events, failed = await find(symbols)
    store, shared = SentinelStore(owner=owner), SentinelStore()
    portfolios = (await asyncio.to_thread(followed, owner))[0]
    relations = load_relations(DEFAULT_RELATIONS_PATH)
    tail, new = owner_suffix(owner), 0
    for event in events:
        if owner and shared.alert_for_event(event.event_id):
            continue  # the patrol reported it to everybody
        event = event.model_copy(update={"event_id": event.event_id + tail})
        if store.alert_for_event(event.event_id):
            continue
        alert = await analyzer(event, portfolios, relations)
        if alert is None:
            continue
        if not alert.alert_id.endswith(tail):
            alert.alert_id += tail
        store.save_event(event)
        new += store.save_alert(alert)
    return new, failed


async def check_all(analyzer: Analyzer) -> tuple[int, list[str]]:
    """One round over every account with an imported list."""
    total, failed = 0, []
    for owner in owners_with_companies():
        try:
            new, lost = await check_companies(owner, analyzer)
        except Exception as e:  # one account must not stop the others
            failed.append(type(e).__name__)
            continue
        total += new
        failed += lost
    return total, failed
