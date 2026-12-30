"""港股 / 跨境金融机构样例组合与传导图谱契约测试。"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from Data.hk_symbols import hk_display_name, resolve_hk
from Risk.assess import assess, limit_breaches
from Risk.schemas import MarketEvent, Portfolio as RiskPortfolio
from Risk.schemas import RelationEdge as RiskRelationEdge
from Sentinel.export_replay import audit_replay_payload
from Sentinel.portfolios import (
    DEFAULT_HK_PORTFOLIOS_PATH,
    DEFAULT_HK_RELATIONS_PATH,
    load_portfolio_preset,
    load_portfolios,
    load_relations,
    load_relations_preset,
    match_affected_holdings,
    universe_symbols,
)
from Sentinel.schemas import Event, RelationEdge as SentinelRelationEdge

EXPECTED_HK_SYMBOLS = {
    "0700.HK",
    "0005.HK",
    "9988.HK",
    "0388.HK",
    "1299.HK",
    "0981.HK",
}


def test_hk_portfolio_and_relations_contract():
    assert DEFAULT_HK_PORTFOLIOS_PATH.is_file()
    assert DEFAULT_HK_RELATIONS_PATH.is_file()
    assert (
        audit_replay_payload(DEFAULT_HK_PORTFOLIOS_PATH.read_text(encoding="utf-8"))
        == []
    )
    assert (
        audit_replay_payload(DEFAULT_HK_RELATIONS_PATH.read_text(encoding="utf-8"))
        == []
    )

    portfolios = load_portfolios(DEFAULT_HK_PORTFOLIOS_PATH)
    assert len(portfolios) == 1
    pf = portfolios[0]
    assert pf.portfolio_id == "pf_hk_crossborder"
    assert set(universe_symbols(portfolios)) == EXPECTED_HK_SYMBOLS

    # 每个港股代码均可被 HK 符号解析器识别并具备中文展示名，且基线不触发超限
    risk_pf = [RiskPortfolio.model_validate(p.model_dump()) for p in portfolios]
    for h in pf.holdings:
        assert resolve_hk(h.symbol) == h.symbol
        assert hk_display_name(h.symbol)
        assert limit_breaches(h.symbol, risk_pf) == []

    raw_edges = yaml.safe_load(DEFAULT_HK_RELATIONS_PATH.read_bytes())["relations"]
    edges = load_relations(DEFAULT_HK_RELATIONS_PATH)
    assert len(raw_edges) == len(edges) == len({e.edge_id for e in edges})
    for row, edge in zip(raw_edges, edges, strict=True):
        assert row.keys() == SentinelRelationEdge.model_fields.keys()
        assert (
            RiskRelationEdge.model_validate(row).model_dump()
            == edge.model_dump()
            == row
        )
        parsed = urlsplit(edge.source_url)
        assert parsed.scheme == "https" and parsed.hostname in {
            "www.hkma.gov.hk",
            "www.hkex.com.hk",
            "www.bls.gov",
            "www.pbc.gov.cn",
            "www.sec.gov",
        }
        assert edge.evidence_source.strip()
        if edge.relation_type in {"impacts", "supplier_of"}:
            assert "Equities-Quote" not in edge.source_url, edge.edge_id
            assert (
                "项目假设" in edge.evidence_source or "项目设定" in edge.evidence_source
            ), edge.edge_id
        if edge.edge_id in {
            "supplier_of_asml_0981",
            "supplier_of_amat_0981",
            "supplier_of_lrcx_0981",
        }:
            assert "未单独点名中芯国际采购份额" in edge.evidence_source, edge.edge_id

    sectors = {h.symbol: h.sector for h in pf.holdings}
    assert {
        (e.source_id, e.target_id) for e in edges if e.relation_type == "belongs_to"
    } == set(sectors.items())


def test_fomc_to_hibor_two_hop_transmission_into_hk_holdings():
    portfolios = load_portfolio_preset("hk")
    relations = load_relations_preset("hk")

    fomc_event = Event(
        event_id="evt_20261230_US_FOMC",
        event_type="macro_event",
        symbol=None,
        related_symbols=[],
        title="美联储 FOMC 意外鹰派表态",
        occurred_at="2026-12-30T03:00:00+08:00",
        detected_at="2026-12-30T03:01:00+08:00",
        raw_data={"macro_node_id": "US_FOMC"},
    )
    sent_hits = match_affected_holdings(fomc_event, portfolios, relations, max_hops=2)
    by_sym = {h.symbol: h for h in sent_hits}
    assert {"0005.HK", "0388.HK", "1299.HK", "0700.HK"} <= set(by_sym)
    assert by_sym["0005.HK"].relation == "indirect"
    assert by_sym["0005.HK"].transmission_path == [
        "US_FOMC",
        "HK_HIBOR",
        "0005.HK",
        "pf_hk_crossborder",
    ]

    # Risk 引擎的 assess 同样沿 US_FOMC -> HK_HIBOR 传导至香港金融/科技持仓
    risk_pf = [RiskPortfolio.model_validate(p.model_dump()) for p in portfolios]
    risk_edges = [RiskRelationEdge.model_validate(e.model_dump()) for e in relations]
    risk_ev = MarketEvent.model_validate(fomc_event.model_dump())
    alert = assess(
        {"macro-analyst": {"vote": "REDUCE", "confidence": 0.72}},
        "REDUCE",
        None,
        risk_ev,
        risk_pf,
        risk_edges,
        now=datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc),
    )
    risk_by_sym = {h.symbol: h for h in alert.affected_holdings}
    assert risk_by_sym["0005.HK"].transmission_path == [
        "US_FOMC",
        "HK_HIBOR",
        "0005.HK",
        "pf_hk_crossborder",
    ]


def test_cross_border_semicap_supply_chain_hits_smic():
    portfolios = load_portfolio_preset("all")
    relations = load_relations_preset("all")

    asml_event = Event(
        event_id="evt_20261230_ASML_export",
        event_type="news_event",
        symbol="ASML",
        title="荷兰与美国收紧光刻机出口许可审查",
        occurred_at="2026-12-30T10:00:00+08:00",
        detected_at="2026-12-30T10:02:00+08:00",
    )
    hits = match_affected_holdings(asml_event, portfolios, relations, max_hops=2)
    by_sym = {h.symbol: h for h in hits}
    assert by_sym["ASML"].relation == "direct"
    assert by_sym["ASML"].portfolio_id == "pf_semi_supply"
    assert by_sym["0981.HK"].relation == "indirect"
    assert by_sym["0981.HK"].portfolio_id == "pf_hk_crossborder"
    assert by_sym["0981.HK"].transmission_path == [
        "ASML",
        "0981.HK",
        "pf_hk_crossborder",
    ]


def test_presets_keep_us_default_untouched():
    us_default = load_portfolios(Path("config/portfolios.yaml"))
    us_preset = load_portfolio_preset("us")
    hk_preset = load_portfolio_preset("hk")
    all_preset = load_portfolio_preset("all")

    assert len(us_default) == len(us_preset) == 2
    assert len(universe_symbols(us_default)) == 12
    assert len(hk_preset) == 1
    assert len(all_preset) == 3
    assert len(universe_symbols(all_preset)) == 18
    assert len(load_relations_preset("us")) == 39
    assert len(load_relations_preset("all")) > 39
