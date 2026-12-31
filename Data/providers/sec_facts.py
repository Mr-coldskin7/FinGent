"""US financial statements as they were known on a given day (SEC XBRL company facts).

Every fact carries the date its filing was submitted, so filtering on `filed` gives the numbers a
reader had that day: later quarters and later restatements are both excluded.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Mapping, Optional

import httpx

from config import get_settings
from Data.providers.us_stock import _cik10, get_cik_code_by_symbol0rName

FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

# Output line -> us-gaap tags, first match with data wins (companies switch tags over time).
LINES: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ),
    "gross_profit": ("GrossProfit",),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("NetIncomeLoss",),
    "eps_diluted": ("EarningsPerShareDiluted",),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "capital_expenditure": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ),
    "total_assets": ("Assets",),
    "total_liabilities": ("Liabilities",),
    "shareholders_equity": ("StockholdersEquity",),
    "cash": ("CashAndCashEquivalentsAtCarryingValue",),
}
PERIODS_PER_LINE = 6


async def fetch_company_facts(symbol: str) -> Mapping[str, Any]:
    cik = get_cik_code_by_symbol0rName(symbol)
    if cik is None:
        raise ValueError(f"找不到 {symbol} 的 SEC CIK")
    return await fetch_facts_by_cik(cik)


async def fetch_facts_by_cik(cik: str) -> Mapping[str, Any]:
    headers = {"User-Agent": get_settings().sec_user_agent}
    async with httpx.AsyncClient(timeout=30.0, headers=headers) as client:
        r = await client.get(FACTS_URL.format(cik=_cik10(cik)))
        r.raise_for_status()
        return r.json()


def _line(gaap: Mapping[str, Any], tag: str, as_of: str) -> list[dict[str, Any]]:
    latest: dict[tuple[Optional[str], str], dict[str, Any]] = {}
    for unit, facts in ((gaap.get(tag) or {}).get("units") or {}).items():
        for fact in facts:
            filed, end = fact.get("filed"), fact.get("end")
            if not filed or not end or filed > as_of or end > as_of:
                continue
            key = (fact.get("start"), end)
            if key not in latest or filed > latest[key]["filed"]:
                latest[key] = {
                    "start": fact.get("start"),
                    "end": end,
                    "value": fact.get("val"),
                    "unit": unit,
                    "form": fact.get("form"),
                    "filed": filed,
                }
    rows = sorted(latest.values(), key=lambda f: (f["end"], f["start"] or ""))
    return rows[-PERIODS_PER_LINE:]


def statements_as_of(facts: Mapping[str, Any], as_of: date) -> dict[str, Any]:
    """The last periods of each statement line, using only filings up to `as_of`."""
    gaap = (facts.get("facts") or {}).get("us-gaap") or {}
    day = as_of.isoformat()
    lines: dict[str, list[dict[str, Any]]] = {}
    for name, tags in LINES.items():
        candidates = [rows for tag in tags if (rows := _line(gaap, tag, day))]
        if candidates:
            # The tag still in use has the most recent period.
            lines[name] = max(candidates, key=lambda rows: rows[-1]["end"])
    return lines
