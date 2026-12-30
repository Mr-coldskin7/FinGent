"""Offline contracts for the 2022-09-13 CPI case, including both replay scopes."""

import csv
import json
from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock
from urllib.parse import urlsplit

import yaml

from Eval.risk_blind.evaluate import rounded
from Risk.assess import assess, macro_node
from Risk.schemas import MarketEvent, Portfolio, RelationEdge
from Sentinel import runner
from Sentinel.detector import detect_anomalies_batch, load_bars_from_dir
from Sentinel.export_replay import audit_replay_payload
from Sentinel.macro_calendar import detect_macro_events
from Sentinel.portfolios import (
    load_portfolios,
    load_relations,
    match_affected_holdings,
    universe_symbols,
)
from Sentinel.schemas import RelationEdge as SentinelEdge
from Sentinel.schemas import ReplayBundle
from Sentinel.sec_8k import load_8k_events_from_file, load_cik_map
from Sentinel.store import SentinelStore
from scripts import build_cpi_pack as pack

DAY = date(2022, 9, 13)
ROOT = Path(__file__).resolve().parents[2]
GRAPH = ROOT / "config/relations.yaml"
PORTFOLIOS = ROOT / "config/portfolios.yaml"
PACK = ROOT / "Data/cpi_20220913_pack"
FILINGS = PACK / "filings_8k.json"
TECH, SEMI = "pf_tech_growth", "pf_semi_supply"
DIRECT = {"META", "NVDA", "MSFT", "AAPL", "AVGO", "AMD"}


def coverage(holdings):
    direct = {h.portfolio_id for h in holdings if h.relation == "direct"}
    indirect = {h.portfolio_id for h in holdings if h.relation == "indirect"}
    return direct, indirect - direct


def test_graph_contract():
    raw = yaml.safe_load(GRAPH.read_bytes())["relations"]
    edges = load_relations(GRAPH)
    assert len(raw) == len(edges) == len({e.edge_id for e in edges}) == 39
    sectors = {
        h.symbol: h.sector for p in load_portfolios(PORTFOLIOS) for h in p.holdings
    }
    with (ROOT / "Data/us_stock_cik_map.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        ciks = {
            r["ticker"]: int(r["cik"])
            for r in csv.DictReader(f)
            if r["ticker"] in sectors
        }
    assert ciks.keys() == sectors.keys()
    mapping = load_cik_map()
    assert {s: str(n).zfill(10) for s, n in ciks.items()} == {
        s: mapping[s] for s in sectors
    }
    for row, edge in zip(raw, edges, strict=True):
        assert row.keys() == SentinelEdge.model_fields.keys()
        assert RelationEdge.model_validate(row).model_dump() == edge.model_dump() == row
        url = urlsplit(edge.source_url)
        assert url.scheme == "https" and url.hostname in {
            "www.sec.gov",
            "www.bls.gov",
            "www.federalreserve.gov",
        }
        assert (
            edge.evidence_source.strip()
            and "..." not in url.path
            and "…" not in url.path
        )
        if edge.source_type == "company":
            assert url.hostname == "www.sec.gov"
            cik = int(url.path.split("/")[4])
            assert cik in {ciks.get(edge.source_id), ciks.get(edge.target_id)}
        if edge.relation_type == "supplier_of":
            assert edge.strength == ("medium" if edge.source_id == "MU" else "high")
    assert {
        (e.source_id, e.target_id) for e in edges if e.relation_type == "belongs_to"
    } == set(sectors.items())
    assert {
        (e.source_id, e.target_id) for e in edges if e.relation_type == "supplier_of"
    } == {
        ("TSM", "NVDA"),
        ("TSM", "AMD"),
        ("TSM", "AAPL"),
        ("TSM", "AVGO"),
        ("ASML", "TSM"),
        ("AMAT", "TSM"),
        ("LRCX", "TSM"),
        ("KLAC", "TSM"),
        ("MU", "NVDA"),
        ("NVDA", "MSFT"),
        ("NVDA", "META"),
        ("AVGO", "AAPL"),
    }
    common = {"Semiconductors", "Cloud & Software", "Internet & AI", "NVDA", "MSFT"}
    for node, targets in {
        "US_CPI": common | {"META"},
        "US_FOMC": common,
        "US_NFP": {"Consumer Tech", "Cloud & Software", "AAPL", "MSFT"},
    }.items():
        assert {
            e.target_id
            for e in edges
            if e.source_id == node
            and e.source_type == "macro"
            and e.relation_type == "impacts"
        } == targets


def test_pack_and_no_lookahead():
    symbols = universe_symbols(load_portfolios(PORTFOLIOS))
    stored = (PACK / "manifest.json").read_text(encoding="utf-8")
    assert not audit_replay_payload(stored)
    result = pack.manifest(PACK, symbols)
    assert result == json.loads(stored)
    frames = load_bars_from_dir(PACK)
    assert set(frames) == {*symbols, "SPY", "QQQ"}
    truncated = {s: df.loc[:DAY] for s, df in frames.items()}
    events = detect_anomalies_batch(truncated, target_day=DAY)
    assert len(events) == 14
    for event in events:
        assert event.raw_data["trading_day"] == DAY.isoformat()
        assert event.raw_data["dd252"] is not None
        assert {k: event.raw_data[k] for k in pack.METRICS} == result["metrics"][
            event.symbol
        ]


def test_real_filing_window_and_accessions():
    events = load_8k_events_from_file(FILINGS, target_day=DAY, lookback_days=19)
    assert len(events) == 7
    assert {(e.symbol, e.raw_data["accession_number"]) for e in events} == {
        ("NVDA", "0001045810-22-000146"),
        ("NVDA", "0001045810-22-000151"),
        ("TSM", "0001564590-22-030076"),
        ("TSM", "0001564590-22-031240"),
        ("AMAT", "0001193125-22-230188"),
        ("AMAT", "0001193125-22-238999"),
        ("AVGO", "0001730168-22-000091"),
    }
    assert [
        (e.symbol, e.raw_data["trading_day"])
        for e in load_8k_events_from_file(FILINGS, target_day=DAY)
    ] == [("AMAT", "2022-09-06"), ("TSM", "2022-09-08")]


def test_sec_history_fallback(monkeypatch):
    # Exercise archival columns with the two real AMAT submissions.
    rows = [
        r for r in json.loads(FILINGS.read_bytes())["filings"] if r["symbol"] == "AMAT"
    ]
    archive = {
        col: [r[field] for r in rows]
        for col, field in {
            "filingDate": "filing_date",
            "reportDate": "report_date",
            "form": "form",
            "accessionNumber": "accession_number",
            "primaryDocument": "primary_document",
            "items": "items",
            "primaryDocDescription": "description",
        }.items()
    }
    name = "CIK0000006951-submissions-001.json"
    pages = {
        "CIK0000006951.json": {
            "filings": {
                "recent": {"filingDate": ["2024-01-01"]},
                "files": [
                    {"name": name, "filingFrom": "2020-01-01", "filingTo": "2023-12-31"}
                ],
            }
        },
        name: archive,
    }
    monkeypatch.setattr(pack, "read_sec", lambda key, agent: pages[key])
    assert pack.filings_for("AMAT", "0000006951", "offline") == rows


async def test_cpi_and_stock_exposures():
    portfolios = load_portfolios(PORTFOLIOS)
    relations = load_relations(GRAPH)
    risk_pf = [Portfolio.model_validate(p.model_dump()) for p in portfolios]
    risk_graph = [RelationEdge.model_validate(e.model_dump()) for e in relations]
    (cpi,) = await detect_macro_events(target_day=DAY, include_upcoming=False)
    assert cpi.event_id == "evt_20220913_US_CPI"
    assert set(cpi.related_symbols) == DIRECT
    assert cpi.raw_data["macro_node_id"] == "US_CPI" and cpi.raw_data["actual"] == 8.3
    prices = detect_anomalies_batch(
        load_bars_from_dir(PACK, symbols=sorted(DIRECT)), target_day=DAY
    )
    assert {e.symbol for e in prices} == DIRECT
    for event in [cpi, *prices]:
        sent = match_affected_holdings(event, portfolios, relations, max_hops=2)
        assert coverage(sent) == ({TECH}, {SEMI})
        assert {h.symbol for h in sent if h.relation == "direct"} == (
            DIRECT if not event.symbol else {event.symbol}
        )
        if event.symbol == "META":
            assert next(h.transmission_path for h in sent if h.symbol == "TSM") == [
                "META",
                "NVDA",
                "TSM",
                SEMI,
            ]
        market = MarketEvent.model_validate(event.model_dump())
        risk = assess(
            {}, "HOLD", market.symbol, market, risk_pf, risk_graph
        ).affected_holdings
        if event.symbol:
            assert coverage(risk) == ({TECH}, {SEMI})
        else:
            # Risk treats macro tags as indirect, unlike Sentinel (docs/RISK.md).
            assert macro_node(market) == "US_CPI"
            assert coverage(risk) == (set(), {TECH, SEMI})
            assert all(h.transmission_path[0] == "US_CPI" for h in risk)
            assert next(h.transmission_path for h in risk if h.symbol == "TSM") == [
                "US_CPI",
                "NVDA",
                "TSM",
                SEMI,
            ]


def checked_replay(path):
    text = path.read_text(encoding="utf-8")
    assert audit_replay_payload(text) == []
    actual = json.loads(text)
    fixture = json.loads((ROOT / "Frontend/tests/fixtures" / path.name).read_bytes())
    # The wall-clock export timestamp is the only non-deterministic field.
    actual["meta"].pop("exported_at")
    fixture["meta"].pop("exported_at")
    assert rounded(actual) == rounded(fixture)
    return ReplayBundle.model_validate_json(text)


async def test_cpi_cycle_repeat_and_story(tmp_path):
    store = SentinelStore(tmp_path / "cycle.db")
    original = tmp_path / "replay_20220913.json"
    ids = None
    for expected_new in [15, 0]:
        report = await runner.run_sentinel_cycle(
            portfolios_path=PORTFOLIOS,
            relations_path=GRAPH,
            data_dir=PACK,
            target_day=DAY,
            enable_macro=True,
            filings_8k_file=FILINGS,
            dry_run_push=True,
            store=store,
            export_replay_path=original,
            evaluation_path=ROOT / "Eval/risk_blind/evaluation_report.json",
        )
        assert report.scanned_symbols == 12 and not report.failed_symbols
        assert report.detected_events == 15
        assert report.new_events == report.new_alerts == expected_new
        assert audit_replay_payload(original.read_text(encoding="utf-8")) == []
        cycle = ReplayBundle.model_validate_json(original.read_bytes())
        current = {e.event_id for e in cycle.events}
        assert len(current) == len(cycle.alerts) == len(cycle.events) == 15
        assert ids is None or current == ids
        ids = current
    full = tmp_path / "replay_20220913_full.json"
    original.rename(full)
    raw = checked_replay(full)
    assert {e.event_id for e in raw.events if e.event_type == "macro_event"} == {
        "evt_20220913_US_CPI"
    }
    assert all(p.status == "dry_run" for p in raw.push_logs)
    # The complete monitor includes the supply portfolio's own filings and moves.
    assert coverage([h for a in raw.alerts for h in a.affected_holdings]) == (
        {TECH, SEMI},
        set(),
    )
    pack.export_cpi_story(full, original)
    story = checked_replay(original)
    assert story.evaluation is not None and story.evaluation == raw.evaluation
    assert {e.event_id for e in story.events} == {
        "evt_20220913_US_CPI",
        *(f"evt_20220913_{s}_anomaly" for s in DIRECT),
    }
    assert len(story.alerts) == 7 and all(a in raw.alerts for a in story.alerts)
    assert coverage([h for a in story.alerts for h in a.affected_holdings]) == (
        {TECH},
        {SEMI},
    )


def test_cli_graph_default_and_override(monkeypatch, tmp_path):
    from Sentinel.runner import SentinelCycleReport

    cycle = AsyncMock(
        return_value=SentinelCycleReport("test", "historical_pack", 0, 0, 0, 0, 0)
    )
    monkeypatch.setattr(runner, "run_sentinel_cycle", cycle)
    runner.main(["--once", "--dry-run-push"])
    assert cycle.await_args is not None
    assert cycle.await_args.kwargs["relations_path"] == GRAPH
    other = tmp_path / "other.yaml"
    runner.main(["--once", "--relations", str(other), "--dry-run-push"])
    assert cycle.await_args is not None
    assert cycle.await_args.kwargs["relations_path"] == other
