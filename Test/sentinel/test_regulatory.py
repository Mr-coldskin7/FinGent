"""离线模拟四类监管源的公开返回结构，不向站外发送请求。"""

import json
from datetime import date

import pytest

from Sentinel.regulatory import HKEX, PRESS, fetch_regulatory_events

DAY = date(2026, 4, 15)
NOW = "2026-04-15T18:00:00+08:00"


def _rss(agency: str, published: str) -> str:
    return f"""<rss><channel><item>
        <guid>{agency}01</guid><title> New &amp; updated framework </title>
        <link>https://{agency}/press/01</link>
        <pubDate>{published}</pubDate><description />
        </item></channel></rss>"""


def _disclosure(code: str, minute: int) -> dict:
    return {
        "stock": [{"sc": code, "sn": "样本"}],
        "relTime": f"15/04/2026 17:{minute:02d}",
        "title": "股東會決議\n公告",
        "webPath": f"/listedco/listconews/test/{code}_{minute}.pdf",
        "newsId": int(code) * 100 + minute,
    }


def _feeds() -> dict[str, str | Exception]:
    return {
        PRESS["hkma"]: json.dumps(
            {
                "header": {"success": True},
                "result": {
                    "records": [
                        {
                            "date": "2026-04-15",
                            "title": "一般资讯",
                            "link": "https://www.hkma.gov.hk/news/1",
                        }
                    ]
                },
            }
        ),
        PRESS["sfc"]: _rss("apps.sfc.hk", "Wed, 15 Apr 2026 13:00:00 +0800"),
        PRESS["sec_press"]: _rss("www.sec.gov", "Tue, 14 Apr 2026 21:21:12 -0400"),
        HKEX.format(board="sehk", page=1): json.dumps(
            {
                "newsInfoLst": [
                    _disclosure("00700", 30),
                    _disclosure("00700", 30),
                    _disclosure("09988", 9),
                ],
                "maxNumOfFile": 1,
            }
        ),
        HKEX.format(board="gem", page=1): json.dumps(
            {"newsInfoLst": [_disclosure("08507", 18)]}
        ),
    }


async def _run(fixtures, **kwargs):
    failed = []

    async def fetch(url):
        value = fixtures[url]
        if isinstance(value, Exception):
            raise value
        return value

    results = await fetch_regulatory_events(
        target_day=DAY, detected_at=NOW, failed_sources=failed, fetcher=fetch, **kwargs
    )
    return results, failed


@pytest.mark.asyncio
async def test_formats_timezone_and_identity():
    rows, failed = await _run(_feeds())
    assert not failed and len(rows) == 6
    assert all(e.detected_at == NOW for e in rows)
    assert len({e.event_id for e in rows}) == len(rows)
    assert {e.symbol for e in rows if e.event_type == "filing_event"} == {
        "0700.HK",
        "9988.HK",
        "8507.HK",
    }
    assert (
        rows[0].source_url
        == "https://www1.hkexnews.hk/listedco/listconews/test/00700_30.pdf"
    )
    assert rows[0].occurred_at == "2026-04-15T17:30:00+08:00"
    sources = {e.raw_data["source_id"]: e for e in rows}
    assert set(sources) == {"hkex", "hkma", "sfc", "sec_press"}
    assert sources["sec_press"].occurred_at == "2026-04-15T09:21:12+08:00"
    assert sources["sec_press"].raw_data["region"] == "US"
    assert sources["sfc"].raw_data["region"] == "HK"
    assert sources["sfc"].title == "New & updated framework"
    assert sources["hkma"].occurred_at == DAY.isoformat()
    assert sources["hkma"].raw_data["latency_eligible"] is False
    assert rows == (await _run(_feeds()))[0]


@pytest.mark.asyncio
async def test_cutoff_and_partial_failures_without_data_leaks():
    feeds = _feeds()
    feeds[PRESS["sec_press"]] = _rss("www.sec.gov", "Wed, 15 Apr 2026 06:00:01 -0400")
    feeds[PRESS["sfc"]] = "<html>blocked</html>"
    feeds[PRESS["hkma"]] = TimeoutError("private-url?secret")
    feeds[HKEX.format(board="gem", page=1)] = json.dumps(
        {"newsInfoLst": [{}, _disclosure("08507", 11)]}
    )
    rows, failures = await _run(feeds)
    assert {e.symbol for e in rows} == {"0700.HK", "9988.HK", "8507.HK"}
    assert {f["source_id"]: (f["status"], f["error"]) for f in failures} == {
        "hkex": ("partial", "invalid_records:1"),
        "hkma": ("failed", "timeout"),
        "sfc": ("failed", "invalid_response"),
    }
    assert "private-url" not in str(failures)


@pytest.mark.asyncio
async def test_hkex_pagination_and_portfolio_symbol_alignment():
    feeds = _feeds()
    feeds[HKEX.format(board="sehk", page=1)] = json.dumps(
        {
            "newsInfoLst": [_disclosure("09988", 10)],
            "maxNumOfFile": 2,
        }
    )
    feeds[HKEX.format(board="sehk", page=2)] = json.dumps(
        {
            "newsInfoLst": [_disclosure("00700", 3)],
            "maxNumOfFile": 2,
        }
    )
    rows, failures = await _run(feeds, symbols=["00700.HK", "AAPL"])
    assert not failures
    assert [e.symbol for e in rows if e.event_type == "filing_event"] == ["00700.HK"]


@pytest.mark.asyncio
async def test_unfiltered_batch_limits_disclosures_but_not_press():
    feeds = _feeds()
    feeds[HKEX.format(board="sehk", page=1)] = json.dumps(
        {
            "newsInfoLst": [_disclosure("00700", i) for i in range(30)],
            "maxNumOfFile": 3,
        }
    )
    rows, failures = await _run(feeds)
    assert not failures
    assert rows[0].occurred_at == "2026-04-15T17:29:00+08:00"
    assert len(rows) == 20 + len(PRESS)


@pytest.mark.asyncio
async def test_multiple_issuers_and_page_failure_keep_usable_disclosures():
    feeds = _feeds()
    row = _disclosure("00700", 31)
    row["stock"].append({"sc": "09988", "sn": "样本乙"})
    feeds[HKEX.format(board="sehk", page=1)] = json.dumps(
        {"newsInfoLst": [row], "maxNumOfFile": 2}
    )
    feeds[HKEX.format(board="sehk", page=2)] = TimeoutError("untrusted")
    rows, failures = await _run(feeds, symbols=["0700.HK", "9988.HK"])
    assert failures == [
        {"source_id": "hkex", "board": "sehk", "status": "partial", "error": "timeout"}
    ]
    assert rows[0].symbol is None
    assert rows[0].related_symbols == ["0700.HK", "9988.HK"]
    assert "样本乙" in rows[0].summary


@pytest.mark.asyncio
async def test_explicit_non_hk_watchlist_skips_hkex_and_keeps_regulators():
    feeds = {url: _feeds()[url] for url in PRESS.values()}
    rows, failures = await _run(feeds, symbols=["600519", "BTC-USD", "AAPL"])
    assert not failures
    assert {e.raw_data["source_id"] for e in rows} == set(PRESS)
