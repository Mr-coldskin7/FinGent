"""Public data sources of the macro page, with fallbacks. None of them needs a key.

Every indicator has an ordered list of sources. The first one that answers with recent data
wins. When all answers are old, the newest is used and the page shows its date.
"""

from __future__ import annotations

import asyncio
import csv
import io
import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx

Point = dict[str, Any]  # {"date": "YYYY-MM-DD", "value": float}
SHANGHAI = ZoneInfo("Asia/Shanghai")
TIMEOUT = 8.0

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
BLS_URL = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
NYFED_URL = "https://markets.newyorkfed.org/api/rates/unsecured/effr/last/250.json"
TREASURY_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all"
)
HKMA_BULLETIN_URL = (
    "https://api.hkma.gov.hk/public/market-data-and-statistics/"
    "monthly-statistical-bulletin/er-ir/hk-interbank-ir-daily"
)
EASTMONEY_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
CHINAMONEY_URL = "https://www.chinamoney.com.cn/ags/ms/cm-u-bk-currency/LprHis"
OECD_CN_CPI_URL = (
    "https://sdmx.oecd.org/public/rest/data/"
    "OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,1.0/CHN.M.N.CPI.PA._T.N.GY"
)


@dataclass(frozen=True)
class Source:
    name: str
    url: str  # a page for people, shown next to the number
    fetch: Callable[[], Awaitable[Sequence[Point]]]
    timeout: float = TIMEOUT


@dataclass(frozen=True)
class LiveSeries:
    points: list[Point]
    source_name: str
    source_url: str


def today() -> date:
    return datetime.now(SHANGHAI).date()


async def first_available(
    sources: Sequence[Source], *, max_age_days: int
) -> LiveSeries | None:
    """Try the sources in order. An outdated answer is only used if nothing newer exists."""
    best: LiveSeries | None = None
    oldest_ok = (today() - timedelta(days=max_age_days)).isoformat()
    for source in sources:
        try:
            async with asyncio.timeout(source.timeout):
                points = list(await source.fetch())
        except Exception:  # one broken source must not take the page down
            continue
        if not points:
            continue
        found = LiveSeries(points, source.name, source.url)
        if points[-1]["date"] >= oldest_ok:
            return found
        if best is None or points[-1]["date"] > best.points[-1]["date"]:
            best = found
    return best


def series(pairs: Any) -> list[Point]:
    """Ascending points without gaps, from (date, value) pairs in any order."""
    found: dict[str, float] = {}
    for day, raw in pairs:
        try:
            value = float(raw)
            key = date.fromisoformat(str(day)[:10]).isoformat()
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            found[key] = round(value, 4)
    return [{"date": d, "value": v} for d, v in sorted(found.items())]


def rate_changes(points: Sequence[Point]) -> list[Point]:
    """A policy rate stays flat for weeks: keep each change, and the latest day."""
    kept = [
        p
        for i, p in enumerate(points)
        if i == 0 or p["value"] != points[i - 1]["value"]
    ]
    if points and kept[-1]["date"] != points[-1]["date"]:
        # Date the current level today, but remember when it took effect.
        kept[-1] = {**points[-1], "since": kept[-1]["date"]}
    return kept


# ───────────────────────── parsers ─────────────────────────
def parse_fred_csv(text: str) -> list[Point]:
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or rows[0][0] not in ("observation_date", "DATE"):
        return []
    return series((r[0], r[1]) for r in rows[1:] if len(r) > 1)


def parse_bls(payload: dict[str, Any]) -> dict[str, list[Point]]:
    if payload.get("status") != "REQUEST_SUCCEEDED":
        return {}
    return {
        item["seriesID"]: series(
            (f"{row['year']}-{row['period'][1:]}-01", row["value"])
            for row in item["data"]
            if row["period"] != "M13"  # yearly average
        )
        for item in payload["Results"]["series"]
    }


def parse_nyfed(payload: dict[str, Any]) -> list[Point]:
    return series(
        (r.get("effectiveDate"), r.get("targetRateTo")) for r in payload["refRates"]
    )


def parse_treasury(text: str, column: str) -> list[Point]:
    pairs = []
    for row in csv.DictReader(io.StringIO(text)):
        month, day, year = row["Date"].split("/")
        pairs.append((f"{year}-{month}-{day}", row.get(column)))
    return series(pairs)


def parse_eastmoney(payload: dict[str, Any], day: str, value: str) -> list[Point]:
    rows = (payload.get("result") or {}).get("data") or []
    return series((r.get(day), r.get(value)) for r in rows)


def parse_hkma_bulletin(payload: dict[str, Any], tenor: str) -> list[Point]:
    rows = (payload.get("result") or {}).get("records") or []
    return series((r.get("end_of_day"), r.get(f"ir_{tenor}")) for r in rows)


def parse_chinamoney(payload: dict[str, Any], tenor: str) -> list[Point]:
    return series(
        (r.get("showDateCN"), r.get(tenor)) for r in payload.get("records") or []
    )


def parse_oecd(text: str) -> list[Point]:
    return series(
        (f"{r.get('TIME_PERIOD')}-01", r.get("OBS_VALUE"))
        for r in csv.DictReader(io.StringIO(text))
    )


# ───────────────────────── one refresh ─────────────────────────
class Feeds:
    """Requests of a single refresh. Indicators that share a response share the request."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        # Keep httpx's own User-Agent: FRED stalls requests that claim to be a browser.
        self.client = client
        self._shared: dict[str, asyncio.Task[Any]] = {}

    async def shared(self, key: str, make: Callable[[], Awaitable[Any]]) -> Any:
        if key not in self._shared:

            async def run() -> Any:
                return await make()

            self._shared[key] = asyncio.create_task(run())
        # Shielded: the time limit of one indicator must not cancel it for the others.
        return await asyncio.shield(self._shared[key])

    async def close(self) -> None:
        for task in self._shared.values():
            task.cancel()
        await asyncio.gather(*self._shared.values(), return_exceptions=True)

    async def _get(self, url: str, params: dict[str, Any] | None = None):
        response = await self.client.get(url, params=params)
        response.raise_for_status()
        return response

    async def fred_csv(self, series_id: str, days: int) -> list[Point]:
        start = (today() - timedelta(days=days)).isoformat()
        reply = await self._get(FRED_CSV_URL, {"id": series_id, "cosd": start})
        return parse_fred_csv(reply.text)

    async def bls(self, series_id: str) -> list[Point]:
        async def load() -> dict[str, list[Point]]:
            # One request for all: without a key BLS allows 25 a day.
            response = await self.client.post(
                BLS_URL,
                json={
                    "seriesid": ["CUSR0000SA0", "CES0000000001", "LNS14000000"],
                    "startyear": str(today().year - 2),
                    "endyear": str(today().year),
                },
            )
            response.raise_for_status()
            return parse_bls(response.json())

        return (await self.shared("bls", load)).get(series_id, [])

    async def nyfed_target(self) -> list[Point]:
        return parse_nyfed((await self._get(NYFED_URL)).json())

    async def treasury(self, kind: str, column: str) -> list[Point]:
        async def year(y: int) -> list[Point]:
            reply = await self._get(
                TREASURY_URL.format(year=y),
                {"type": kind, "field_tdr_date_value": y, "_format": "csv"},
            )
            return parse_treasury(reply.text, column)

        now = today()
        points = await year(now.year)
        if len(points) < 2:  # the first days of January
            points = [*await year(now.year - 1), *points]
        return points

    async def hibor_bulletin(self, tenor: str) -> list[Point]:
        async def load() -> Any:
            reply = await self._get(
                HKMA_BULLETIN_URL,
                {
                    "segment": "hibor.fixing",
                    "pagesize": 60,
                    "sortby": "end_of_day",
                    "sortorder": "desc",
                },
            )
            return reply.json()

        return parse_hkma_bulletin(await self.shared("hibor", load), tenor)

    async def _eastmoney(self, report: str, columns: str, by: str, **extra: Any) -> Any:
        params = {
            "reportName": report,
            "columns": columns,
            "sortColumns": by,
            "sortTypes": -1,
            "pageNumber": 1,
            "pageSize": 30,
            **extra,
        }
        return (await self._get(EASTMONEY_URL, params)).json()

    async def hibor_eastmoney(self, indicator: str) -> list[Point]:
        payload = await self._eastmoney(
            "RPT_IMP_INTRESTRATEN",
            "REPORT_DATE,IR_RATE",
            "REPORT_DATE",
            filter=f'(MARKET_CODE="005")(CURRENCY_CODE="HKD")(INDICATOR_ID="{indicator}")',
        )
        return parse_eastmoney(payload, "REPORT_DATE", "IR_RATE")

    async def cn_cpi_eastmoney(self) -> list[Point]:
        payload = await self._eastmoney(
            "RPT_ECONOMY_CPI", "REPORT_DATE,NATIONAL_SAME", "REPORT_DATE"
        )
        return parse_eastmoney(payload, "REPORT_DATE", "NATIONAL_SAME")

    async def cn_cpi_oecd(self) -> list[Point]:
        reply = await self._get(
            OECD_CN_CPI_URL, {"lastNObservations": 24, "format": "csvfile"}
        )
        return parse_oecd(reply.text)

    async def lpr_eastmoney(self, column: str) -> list[Point]:
        payload = await self.shared(
            "lpr-eastmoney",
            lambda: self._eastmoney(
                "RPTA_WEB_RATE", "TRADE_DATE,LPR1Y,LPR5Y", "TRADE_DATE"
            ),
        )
        return parse_eastmoney(payload, "TRADE_DATE", column)

    async def lpr_chinamoney(self, tenor: str) -> list[Point]:
        async def load() -> Any:
            now = today()  # the site serves at most one year
            reply = await self._get(
                CHINAMONEY_URL,
                {
                    "lang": "CN",
                    "strStartDate": (now - timedelta(days=364)).isoformat(),
                    "strEndDate": now.isoformat(),
                },
            )
            return reply.json()

        return parse_chinamoney(await self.shared("lpr-chinamoney", load), tenor)
