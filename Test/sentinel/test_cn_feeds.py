"""东财公开接口的离线契约测试。"""

import json
from datetime import date
from urllib.parse import parse_qs, urlsplit

import pytest

from Sentinel.cn_feeds import fetch_cn_events

DAY = date(2025, 2, 12)
NOW = "2025-02-12T10:10:00+08:00"


def _news(code, ts, symbols=None):
    return {
        "code": code,
        "title": "日常消息",
        "summary": "测试摘要",
        "showTime": ts,
        "stockList": symbols or [],
    }


def _filing(code, article):
    return {
        "art_code": article,
        "codes": [{"stock_code": code}],
        "title": "公司公告",
        "display_time": "2025-02-12 09:30:01:123",
        "notice_date": "2025-02-13 00:00:00",
    }


async def test_news_retains_neutral_items_and_respects_publication_cutoff():
    async def fake(url):
        assert "req_trace=" in url and "biz=web_724" in url
        first = _news("01", "2025-02-12 09:00:00", ["105.NVDA", "105.AMD"])
        return json.dumps(
            {
                "code": "1",
                "data": {
                    "fastNewsList": [
                        first,
                        first,
                        _news("02", "2025-02-12 10:00:00"),
                        _news("03", "2025-02-12 10:11:00"),
                        _news("04", "2025-02-11 23:59:59"),
                    ]
                },
            }
        )

    failures = []

    async def run(ts):
        return await fetch_cn_events(
            symbols=["NVDA", "AMD"],
            target_day=DAY,
            detected_at=ts,
            failed_sources=failures,
            fetcher=fake,
        )

    original = await run(NOW)
    repeated = await run("2025-02-12T02:10:00Z")
    assert [e.event_id for e in original] == [e.event_id for e in repeated]
    assert not failures and len(original) == 2
    first, second = original
    assert first.related_symbols == ["NVDA", "AMD"] and first.symbol is None
    assert first.raw_data["region"] == "US"
    assert second.related_symbols == [] and second.event_type == "news_event"
    assert second.occurred_at == "2025-02-12T10:00:00+08:00"
    assert second.detected_at == NOW
    assert second.source_url.endswith("/02.html")


async def test_filings_preserve_portfolio_symbols_and_use_display_time():
    async def fake(url):
        query = parse_qs(urlsplit(url).query)
        if "biz" in query:
            return json.dumps(
                {
                    "code": "1",
                    "data": {
                        "fastNewsList": [
                            _news(
                                "10",
                                "2025-02-12 09:00:00",
                                ["116.00700", "1.600519", "90.BK1288"],
                            )
                        ]
                    },
                }
            )
        assert query["begin_time"] == [DAY.isoformat()]
        code = query["stock_list"][0]
        assert (query["ann_type"][0], code) in {("A", "600519"), ("H", "00700")}
        return json.dumps(
            {
                "success": 1,
                "data": {
                    "list": [_filing(code, "AN" + code), _filing("000000", "AN000000")]
                },
            }
        )

    failed = []
    news, cn, hk = await fetch_cn_events(
        symbols=["600519.SS", "0700.HK", "BTC-USD"],
        target_day=DAY,
        detected_at=NOW,
        failed_sources=failed,
        fetcher=fake,
    )
    assert not failed
    assert news.related_symbols == ["0700.HK", "600519.SS"]
    assert cn.symbol == "600519.SS" and hk.symbol == "0700.HK"
    for event, region in ((cn, "CN"), (hk, "HK")):
        assert event.event_type == "filing_event"
        assert event.raw_data["region"] == region
        assert event.occurred_at == "2025-02-12T09:30:01+08:00"
        assert event.source_url.endswith("/" + event.raw_data["article_id"] + ".html")


@pytest.mark.parametrize(
    "bad",
    [None, "", "<html>", '{"code":"0","data":{"fastNewsList":[]}}', '{"data":{}}'],
)
async def test_failures_are_isolated_and_redacted(bad):
    async def fake(url):
        if "biz=" in url:
            return bad
        if "ann_type=H" in url:
            raise RuntimeError("https://example.com/?key=secret")
        return json.dumps({"data": {"list": [_filing("600519", "AN0001"), {}]}})

    failed = []
    events = await fetch_cn_events(
        symbols=["600519", "00700"],
        target_day=DAY,
        detected_at=NOW,
        failed_sources=failed,
        fetcher=fake,
    )
    assert [e.symbol for e in events] == ["600519"]
    assert {f["source_id"]: f["status"] for f in failed} == {
        "eastmoney_724": "failed",
        "eastmoney_cn": "partial",
        "eastmoney_hk": "failed",
    }
    assert "secret" not in str(failed)


async def test_announcement_pagination_and_hk_mirror_switch():
    async def fake(url):
        if "biz=" in url:
            return '{"data":{"fastNewsList":[]}}'
        assert "ann_type=A" in url
        page = parse_qs(urlsplit(url).query)["page_index"][0]
        return json.dumps(
            {"data": {"list": [_filing("600519", "AN" + page)], "total_hits": 101}}
        )

    failures = []
    events = await fetch_cn_events(
        symbols=["sh600519", "0700.HK"],
        target_day=DAY,
        detected_at=NOW,
        failed_sources=failures,
        fetcher=fake,
        include_hk=False,
    )
    assert not failures
    assert [e.raw_data["article_id"] for e in events] == ["AN1", "AN2"]
