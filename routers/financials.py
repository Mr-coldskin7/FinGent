"""经营监测：持仓、供应商和贷后观察名单的 SEC 财报快照。规则见 docs/FINANCIALS.md。"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

from fastapi import APIRouter

from Data.accounts import owner
from Sentinel.financials import (
    SHANGHAI,
    fetch_financial_events,
    load_credit_watch,
    snapshot_to_event,
)
from Sentinel.portfolios import followed, universe_symbols
from Sentinel.store import SentinelStore

router = APIRouter(prefix="/api/v1/risk", tags=["financials"])


@router.get("/financials")
async def list_financials() -> dict[str, Any]:
    user_id = owner()
    portfolios, own = await asyncio.to_thread(followed, user_id)
    names = {h.symbol: h.name for p in portfolios for h in p.holdings}
    watch = load_credit_watch()
    watched = {c["symbol"]: c["name"] for c in watch["companies"]}
    snapshots: list[dict[str, Any]] = []
    now = datetime.now(SHANGHAI)
    await fetch_financial_events(
        symbols=[*universe_symbols(portfolios), *watched],
        target_day=now.date(),
        failed_sources=[],
        snapshots=snapshots,
    )
    store = SentinelStore(owner=user_id)
    rows = []
    for snap in snapshots:
        symbol = snap["symbol"]
        # The patrol leaves old filings alone; here a person may still ask about them.
        event = (
            snapshot_to_event(snap, now.isoformat(timespec="seconds"))
            if snap["findings"]
            else None
        )
        alert = store.alert_for_event(event.event_id) if event else None
        rows.append(
            {
                **snap,
                "name": names.get(symbol) or watched.get(symbol) or snap["company"],
                "held": symbol in names,
                "watched": symbol in watched,
                "alert_id": alert.alert_id if alert else None,
                "event": event.model_dump(mode="json") if event else None,
            }
        )
    order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    rows.sort(key=lambda r: (r["status"] != "ok", order.get(r["risk_level"], 3)))
    return {
        "success": True,
        "own": own,
        "watch": {"demo": watch["demo"], "notice": watch["notice"]},
        "companies": rows,
    }
