"""Fallback order, freshness and the parsers of the macro sources. No network."""

from __future__ import annotations

import asyncio
import json
from datetime import timedelta

import httpx
import pytest

from Data.providers import macro_dashboard as md
from Data.providers import macro_sources as ms
from Data.providers.macro_sources import Feeds, LiveSeries, Source


def _day(ago: int) -> str:
    return (ms.today() - timedelta(days=ago)).isoformat()


def _source(name: str, points=None, error: Exception | None = None, wait: float = 0):
    async def fetch():
        await asyncio.sleep(wait)
        if error:
            raise error
        return points or []

    return Source(name, f"https://{name}.example", fetch, timeout=0.05)


async def test_the_next_source_is_used_after_an_error_a_timeout_or_no_data():
    good = [{"date": _day(1), "value": 1.0}]
    found = await ms.first_available(
        [
            _source("broken", error=RuntimeError("offline")),
            _source("slow", good, wait=1),
            _source("empty"),
            _source("good", good),
            _source("unused", [{"date": _day(0), "value": 9.0}]),
        ],
        max_age_days=10,
    )
    assert found == LiveSeries(good, "good", "https://good.example")


async def test_old_data_is_replaced_by_newer_data_and_else_kept():
    old, older = (
        _source("old", [{"date": _day(40), "value": 1.0}]),
        _source("older", [{"date": _day(90), "value": 2.0}]),
    )
    fresh = _source("fresh", [{"date": _day(2), "value": 3.0}])
    first = await ms.first_available([old, fresh], max_age_days=10)
    assert first and first.source_name == "fresh"
    best = await ms.first_available([older, old], max_age_days=10)
    assert best and best.source_name == "old"
    assert await ms.first_available([_source("empty")], max_age_days=10) is None


def test_every_indicator_has_at_least_two_independent_sources():
    feeds = Feeds(httpx.AsyncClient())
    for spec in md._INDICATOR_SPECS:
        chain, age = md._sources_for(feeds, spec)
        assert len({s.name for s in chain}) >= 2, spec["id"]
        assert age >= 10


def test_a_missing_month_gives_no_wrong_yearly_or_monthly_change():
    points = ms.series(
        [(f"2025-{m:02d}-01", 100 + m) for m in range(1, 13) if m != 10]
        + [(f"2026-{m:02d}-01", 110 + m) for m in range(1, 13)]
    )
    yearly = {p["date"]: p["value"] for p in md.transform_fred_series(points, "pc1")}
    assert "2026-10-01" not in yearly
    assert yearly["2026-11-01"] == round((121 / 111 - 1) * 100, 2)
    monthly = {p["date"] for p in md.transform_fred_series(points, "chg")}
    assert "2025-11-01" not in monthly
    assert "2025-12-01" in monthly


def test_later_rate_changes_extend_the_timeline():
    raw = ms.series(
        [
            ("2026-01-20", 3.75),
            ("2026-09-16", 3.75),
            ("2026-09-17", 4.0),
            ("2026-12-10", 4.25),
            ("2026-12-30", 4.25),
        ]
    )
    points = ms.rate_changes(raw)
    assert [p["value"] for p in points] == [3.75, 4.0, 4.25]
    assert points[-1]["date"] == "2026-12-30"
    steps = md.build_rate_timeline(LiveSeries(points, "FRED", ""))
    added = steps[len(md.FOMC_RATE_TIMELINE) :]
    assert [(s["date"], s["action"], s["bps"]) for s in added] == [
        ("2026-09-17", "hike", 25),
        ("2026-12-10", "hike", 25),
    ]
    assert md.build_rate_timeline(None) == md.FOMC_RATE_TIMELINE
    # The first known day already differs: when it changed is unknown, so no step.
    late = LiveSeries([{"date": "2026-10-01", "value": 4.0}], "FRED", "")
    assert md.build_rate_timeline(late) == md.FOMC_RATE_TIMELINE


BODIES = {
    "fredgraph.csv": "observation_date,X\n2026-11-01,.\n2026-10-01,4.1\n",
    "api.bls.gov": json.dumps(
        {
            "status": "REQUEST_SUCCEEDED",
            "Results": {
                "series": [
                    {
                        "seriesID": "LNS14000000",
                        "data": [
                            {"year": "2026", "period": "M11", "value": "4.0"},
                            {"year": "2025", "period": "M13", "value": "9.9"},
                            {"year": "2025", "period": "M10", "value": "-"},
                        ],
                    }
                ]
            },
        }
    ),
    "newyorkfed": json.dumps(
        {"refRates": [{"effectiveDate": "2026-12-29", "targetRateTo": 4.25}]}
    ),
    "home.treasury.gov": 'Date,"3 Mo","10 Yr"\n12/29/2026,4.47,5.07\n12/28/2026,4.5,5.04\n',
    "hk-interbank-ir-daily": json.dumps(
        {"result": {"records": [{"end_of_day": "2026-11-30", "ir_3m": 3.5}]}}
    ),
    "RPT_IMP_INTRESTRATEN": json.dumps(
        {"result": {"data": [{"REPORT_DATE": "2026-12-30 00:00:00", "IR_RATE": 3.7}]}}
    ),
    "RPT_ECONOMY_CPI": json.dumps(
        {
            "result": {
                "data": [{"REPORT_DATE": "2026-11-01 00:00:00", "NATIONAL_SAME": 0.6}]
            }
        }
    ),
    "RPTA_WEB_RATE": json.dumps(
        {
            "result": {
                "data": [
                    {"TRADE_DATE": "2026-12-21 00:00:00", "LPR1Y": 3, "LPR5Y": 3.5}
                ]
            }
        }
    ),
    "chinamoney": json.dumps(
        {"records": [{"showDateCN": "2026-12-21", "1Y": "3.00", "5Y": "3.50"}]}
    ),
    "sdmx.oecd.org": "REF_AREA,TIME_PERIOD,OBS_VALUE\nCHN,2026-11,0.6\n",
}


@pytest.fixture
async def feeds():
    asked: list[str] = []

    def reply(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        asked.append(url)
        assert "Mozilla" not in request.headers["user-agent"]  # FRED stalls on it
        return httpx.Response(
            200, text=next(body for key, body in BODIES.items() if key in url)
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        value = Feeds(client)
        yield value, asked
        await value.close()


async def test_each_format_is_read(feeds):
    f, _ = feeds
    assert await f.fred_csv("X", 90) == [{"date": "2026-10-01", "value": 4.1}]
    assert await f.bls("LNS14000000") == [{"date": "2026-11-01", "value": 4.0}]
    assert await f.nyfed_target() == [{"date": "2026-12-29", "value": 4.25}]
    assert (await f.treasury("k", "10 Yr"))[-1] == {"date": "2026-12-29", "value": 5.07}
    assert await f.hibor_bulletin("3m") == [{"date": "2026-11-30", "value": 3.5}]
    assert await f.hibor_eastmoney("203") == [{"date": "2026-12-30", "value": 3.7}]
    assert await f.cn_cpi_eastmoney() == [{"date": "2026-11-01", "value": 0.6}]
    assert await f.cn_cpi_oecd() == [{"date": "2026-11-01", "value": 0.6}]


async def test_both_lpr_terms_share_one_request(feeds):
    f, asked = feeds
    one, five = await asyncio.gather(f.lpr_chinamoney("1Y"), f.lpr_chinamoney("5Y"))
    assert (one[0]["value"], five[0]["value"]) == (3.0, 3.5)
    assert (await f.lpr_eastmoney("LPR5Y"))[0]["value"] == 3.5
    assert len(asked) == 2
