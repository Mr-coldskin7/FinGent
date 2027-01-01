"""Offline provider fixtures for price, stablecoin and funding signals."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest

from Sentinel import stock_news
from Sentinel.markets import fetch_market_events, region_for


NOW = "2026-01-12T15:01:00+00:00"
TS = int(datetime.fromisoformat(NOW).timestamp())
START = TS - 360


@pytest.mark.parametrize(
    "symbol,region,sec",
    [
        ("BTC-USD", "CRYPTO", False),
        ("eth-usd", "CRYPTO", False),
        (" USDT ", "CRYPTO", False),
        ("USDC-USD", "CRYPTO", False),
        ("BRK-B", "US", True),
        ("BTC", "US", True),
        ("ETH", "US", True),
        ("AAPL", "US", True),
        ("^GSPC", "US", False),
        ("0700.HK", "HK", False),
        ("600519", "CN", False),
        ("000001.SZ", "CN", False),
    ],
)
def test_market_routing(symbol, region, sec):
    assert region_for(symbol) == region
    assert stock_news.is_us(symbol) is sec


async def test_crypto_not_queried_as_sec_filing(monkeypatch):
    filings = AsyncMock(return_value=([], []))
    monkeypatch.setattr(stock_news, "_cache", {})
    monkeypatch.setattr(stock_news, "fetch_8k_events", filings)
    monkeypatch.setattr(stock_news, "_news_of", AsyncMock(return_value=[]))
    await stock_news.stock_news(["BTC-USD", "AAPL", "USDT-USD", "000001.SZ"])
    assert filings.await_args is not None
    assert filings.await_args.args[0] == ["AAPL"]


async def test_article_aliases_and_related_symbols_are_scoped_to_watchlist(monkeypatch):
    published = datetime.now(timezone.utc).isoformat()

    def item(title, url=""):
        return (
            f"<item><title>{title}</title><link>{url}</link>"
            f"<pubDate>{published}</pubDate></item>"
        )

    feeds = {
        "AAPL": item("Shared update", "https://example.org/a?utm_medium=feed")
        + "<item><title>Other news</title></item>" * 2,
        "MSFT": item("Export ban", "https://example.org/a?utm_source=feed"),
        "NVDA": item("Shared update!", "https://example.org/a"),
    }
    rss = AsyncMock(side_effect=lambda s: f"<rss><channel>{feeds[s]}</channel></rss>")
    monkeypatch.setattr(stock_news, "_cache", {})
    monkeypatch.setattr(stock_news, "default_yahoo_rss_fetcher", rss)
    monkeypatch.setattr(stock_news, "fetch_8k_events", AsyncMock(return_value=([], [])))

    symbols = list(feeds)
    items, failed = await stock_news.stock_news(symbols)
    assert not failed
    shared, other = items
    assert shared["symbols"] == shared["event"]["related_symbols"] == symbols
    assert shared["event"]["raw_data"]["merged_count"] == 3
    assert shared["risk"] is True
    assert other["title"] == "Other news"
    assert other["event"]["raw_data"]["merged_count"] == 1
    assert other["event"]["raw_data"]["time_precision"] == "unknown"
    assert other["event"]["raw_data"]["latency_eligible"] is False

    shared["event"]["raw_data"]["triggers"].append("private")
    single, _ = await stock_news.stock_news(["AAPL"])
    assert rss.await_count == 3
    assert len(single) == 2
    for article in single:
        assert article["symbols"] == article["event"]["related_symbols"] == ["AAPL"]
        assert article["event"]["raw_data"]["merged_count"] == 1
        assert article["event"]["raw_data"]["triggers"] == []
        assert article["risk"] is False


def bars(price, opening=1, start=START):
    # Final row is still forming. Its extreme value must not contribute.
    return {
        "error": [],
        "result": {
            "pair": [[start, opening, 1, 1, price], [start + 300, price, 1, 1, 1000]],
            "last": start,
        },
    }


def funding(pair="BTCUSDT", rate="0.0001", observed=TS - 4):
    return {
        "symbol": pair,
        "time": observed * 1000,
        "nextFundingTime": (TS + 3600) * 1000,
        "lastFundingRate": rate,
    }


async def run(fetcher, crypto=True, intraday=False, symbols=None):
    failed, quotes = [], []
    events = await fetch_market_events(
        symbols=symbols or [],
        target_day=None,
        detected_at=NOW,
        failed_sources=failed,
        crypto=crypto,
        intraday=intraday,
        quotes=quotes,
        fetcher=fetcher,
    )
    return events, failed, quotes


async def test_prices_peg_and_funding_are_independent_and_idempotent():
    async def fetch(url):
        if "premiumIndex" in url:
            return funding(url.split("=")[-1], "-0.0012" if "BTC" in url else "0.001")
        if "USDTUSD" in url:
            return bars("0.9949")
        if "USDCUSD" in url:
            return bars("1.005")
        if "XBTUSD" in url:
            return bars("9700", 10000)
        return bars("2000", 2000)

    events, failed, quotes = await run(fetch)
    assert not failed
    assert [q["symbol"] for q in quotes] == [
        "BTC-USD",
        "ETH-USD",
        "USDT-USD",
        "USDC-USD",
    ]
    assert quotes[0]["price"] == 9700
    assert quotes[0]["funding_rate"] == -0.0012
    assert len(events) == 3
    assert all(
        e.event_type == "crypto_event"
        and e.raw_data["region"] == "CRYPTO"
        and e.occurred_at <= e.detected_at
        for e in events
    )
    assert {e.raw_data["triggers"][0] for e in events} == {
        "stablecoin_depeg",
        "funding_rate_anomaly",
        "intraday_move",
    }
    depeg = next(e for e in events if e.symbol == "USDT-USD")
    assert depeg.raw_data["risk_level"] == "HIGH"
    assert depeg.occurred_at == "2026-01-12T15:00:00+00:00"
    assert (events, failed, quotes) == await run(fetch)


@pytest.mark.parametrize(
    "price,alarm", [(0.995, False), (1.005, False), (1.006, True), (0.994, True)]
)
async def test_depeg_strictly_exceeds_half_percent(price, alarm):
    async def fetch(url):
        if "premiumIndex" in url:
            return funding(url.split("=")[-1])
        return bars(price if "USDCUSD" in url else 1)

    events, failed, _ = await run(fetch)
    assert not failed
    assert bool(events) == alarm


async def test_intraday_uses_only_completed_bars_and_skips_stale_data():
    calls = []

    async def fetch(url):
        calls.append(url)
        return {
            "chart": {
                "result": [
                    {
                        "timestamp": [START - 3600, START, START + 300],
                        "indicators": {
                            "quote": [
                                {"open": [100, 100, 100], "close": [90, 103, 120]}
                            ]
                        },
                    }
                ]
            }
        }

    events, failed, quotes = await run(fetch, False, True, ["AAPL", "aapl", "BTC-USD"])
    assert len(calls) == 1 and "/AAPL?" in calls[0] and "interval=5m" in calls[0]
    assert not failed and len(events) == 1 and len(quotes) == 1
    e = events[0]
    assert e.raw_data["interval"] == "5m" and e.raw_data["return_5m"] == pytest.approx(
        0.03
    )
    assert (
        e.event_type == "price_volume_anomaly"
        and e.occurred_at == "2026-01-12T15:00:00+00:00"
    )


async def test_failures_are_isolated_and_do_not_leak_exception_text():
    async def fetch(url):
        if "USDTUSD" in url:
            return bars(1.03, start=START - 3600)
        if "ETHUSD" in url:
            raise RuntimeError("private proxy data")
        if "premiumIndex" in url:
            return funding(observed=TS + 40, rate="0.1")
        if "USDCUSD" in url:
            return bars("NaN")
        return bars(105, 100)

    events, failed, quotes = await run(fetch)
    assert len(quotes) == len(events) == 1 and events[0].symbol == "BTC-USD"
    assert len(failed) == 5
    assert {x["source_id"] for x in failed} == {
        "kraken:ETH-USD",
        "kraken:USDT-USD",
        "kraken:USDC-USD",
        "binance:ETH-USD",
        "binance:BTC-USD",
    }
    assert all(set(x) == {"source_id", "status", "error"} for x in failed)
    assert "private" not in str(failed)


async def test_live_receipt_time_even_with_injected_fetcher():
    before = datetime.now().astimezone()

    async def fetch(_url):
        return {
            "chart": {
                "result": [
                    {
                        "timestamp": [int(before.timestamp()) - 360],
                        "indicators": {"quote": [{"open": [100], "close": [105]}]},
                    }
                ]
            }
        }

    failed = []
    events = await fetch_market_events(
        symbols=["AAPL"],
        target_day=None,
        detected_at=None,
        failed_sources=failed,
        crypto=False,
        intraday=True,
        fetcher=fetch,
    )
    assert not failed
    detected = datetime.fromisoformat(events[0].detected_at)
    assert before <= detected <= datetime.now().astimezone()
    assert detected.utcoffset() == before.utcoffset()
