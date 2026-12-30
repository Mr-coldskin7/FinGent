"""Offline checks for upstream discovery and the live patrol's input universe."""

from datetime import date, datetime
from pathlib import Path

from Sentinel.portfolios import (
    load_portfolio_preset,
    load_relations_preset,
    match_affected_holdings,
    supplier_watchlist,
    universe_symbols,
)
from Sentinel.runner import run_sentinel_cycle
from Sentinel.schemas import Event, RelationEdge
from Sentinel.store import SentinelStore


def supplier(source: str, target: str) -> RelationEdge:
    return RelationEdge(
        edge_id=f"{source}_{target}",
        source_id=source,
        source_label=source,
        source_type="company",
        target_id=target,
        target_label=target,
        target_type="company",
        relation_type="supplier_of",
        relation_label="供货",
    )


def test_watchlist_follows_only_upstream_edges_and_limits_depth():
    edges = [
        supplier("TSM", "NVDA"),
        supplier("TSM", "NVDA"),
        supplier("ASML", "TSM"),
        supplier("THIRD", "ASML"),
        supplier("NVDA", "TSM"),
        supplier("NVDA", "CUSTOMER"),
    ]
    holdings = ["nvda", "NVDA"]
    assert supplier_watchlist(holdings, edges, 0) == ["NVDA"]
    assert supplier_watchlist(holdings, edges, 1) == ["NVDA", "TSM"]
    for graph in (edges, edges[::-1]):
        assert supplier_watchlist(holdings, graph) == ["NVDA", "TSM", "ASML"]
    assert holdings == ["nvda", "NVDA"]


def test_hk_presets_and_multiple_news_symbols():
    portfolios = load_portfolio_preset("hk")
    relations = load_relations_preset("hk")
    holdings = universe_symbols(portfolios)
    watched = supplier_watchlist(holdings, relations)
    assert watched[: len(holdings)] == holdings
    assert set(watched) - set(holdings) == {"ASML", "AMAT", "LRCX"}

    event = Event(
        event_id="multi",
        event_type="news_event",
        symbol="0700.HK",
        related_symbols=["0700.HK", "9988.HK", "asml", "ASML"],
        occurred_at="2026-04-15T14:00:00+08:00",
        detected_at="2026-04-15T14:05:00+08:00",
    )
    hits = match_affected_holdings(event, portfolios, relations)
    assert [h.symbol for h in hits if h.relation == "direct"] == ["0700.HK", "9988.HK"]
    (smic,) = [h for h in hits if h.symbol == "0981.HK"]
    assert smic.relation == "indirect"
    assert smic.transmission_path == ["ASML", "0981.HK", "pf_hk_crossborder"]


async def test_unheld_supplier_monitored_live_but_not_added_to_frozen_pack(
    tmp_path: Path,
):
    config = tmp_path / "portfolios.yaml"
    config.write_text(
        """portfolios:
  - portfolio_id: sample
    name: Sample
    holdings: [{symbol: NVDA, name: NVIDIA, weight: 0.1}]
""",
        encoding="utf-8",
    )
    graph = tmp_path / "relations.json"
    graph.write_text(
        "[" + supplier("TSM", "NVDA").model_dump_json() + "]", encoding="utf-8"
    )
    prices, feeds, filings = [], [], []

    async def bars(symbol, start, end):
        prices.append(symbol)
        return [dict(date=date(2026, 4, 14), open=1, high=1, low=1, close=1, volume=10)]

    async def rss(symbol):
        feeds.append(symbol)
        if symbol != "TSM":
            return "<rss><channel /></rss>"
        return """<rss><channel><item>
        <title>Supplier reports production halt</title>
        <link>https://example.org/tsm</link>
        <pubDate>Wed, 15 Apr 2026 06:00:00 GMT</pubDate>
        </item></channel></rss>"""

    async def submissions(cik):
        filings.append(cik)
        return {"filings": {"recent": {"form": []}}}

    db = SentinelStore(tmp_path / "live.db")
    report = await run_sentinel_cycle(
        portfolios_path=config,
        relations_path=graph,
        target_day=date(2026, 4, 15),
        now_utc=datetime.fromisoformat("2026-04-15T07:00:00+00:00"),
        store=db,
        fetch=bars,
        enable_news=True,
        rss_fetcher=rss,
        enable_8k=True,
        sec_fetcher=submissions,
        dry_run_push=True,
    )
    assert report.scanned_symbols == 2
    assert sorted(prices) == sorted(feeds) == ["NVDA", "TSM"]
    assert sorted(filings) == ["0001045810", "0001046179"]
    (alert,) = db.list_alerts()
    assert alert.symbol == "TSM"
    (hit,) = alert.affected_holdings
    assert hit.relation == "indirect"
    assert hit.transmission_path == ["TSM", "NVDA", "sample"]

    pack = tmp_path / "pack"
    pack.mkdir()
    replay = await run_sentinel_cycle(
        portfolios_path=config,
        relations_path=graph,
        target_day=date(2026, 4, 15),
        data_dir=pack,
        store=SentinelStore(tmp_path / "offline.db"),
        dry_run_push=True,
    )
    assert replay.scanned_symbols == 1
