"""Deterministic risk rules and the team data contract (统一数据格式契约 v1.0)."""

from datetime import datetime, timezone
from typing import Any

import pytest
from pydantic import ValidationError

from Risk.assess import affected_holdings, assess
from Risk.attribution import check_causes
from Risk.schemas import MarketEvent, NodeType, Portfolio, RelationEdge
from Risk.transcript import consultation_steps

NOW = datetime(2026, 12, 30, tzinfo=timezone.utc)
PF = Portfolio.model_validate(
    {
        "portfolio_id": "pf_a",
        "name": "组合甲",
        "max_single_weight": 0.15,
        "max_sector_weight": 0.35,
        "holdings": [
            {"symbol": "nvda", "weight": 0.22, "sector": "Semi"},
            {"symbol": "TSM", "weight": 0.10, "sector": "Semi"},
        ],
    }
)
REL = RelationEdge(source_id="TSM", target_id="NVDA", relation_type="supplier_of")
CONTRACT_KEYS = {
    "alert_id",
    "event_id",
    "symbol",
    "title",
    "risk_level",
    "confidence",
    "created_at",
    "affected_holdings",
    "impact_analysis",
    "action_recommendations",
    "human_confirm_items",
    "evidence",
    "agent_votes",
    "consultation_steps",
    "status",
    "resolution",
}


def rep(vote, conf=0.8, **kw) -> dict[str, Any]:
    return {"vote": vote, "confidence": conf, "reason": f"{vote} 理由", **kw}


def ev(sigma=None, vol=None, **kw):
    return MarketEvent.model_validate(
        {
            "event_id": "evt_20261230_NVDA_anomaly",
            "event_type": "price_volume_anomaly",
            "symbol": "NVDA",
            "raw_data": {
                "trading_day": "2026-12-30",
                "sigma_multiple": sigma,
                "vol_ratio": vol,
                "ma20": 1.0,
            },
            **kw,
        }
    )


def codes(alert):
    return {i.code for i in alert.human_confirm_items}


def test_alert_matches_the_contract():
    a = assess(
        {"anomaly-attribution": rep("SELL"), "risk-manager": rep("REDUCE")},
        "SELL",
        "NVDA",
        ev(3.4, 2.6),
        [PF],
        [REL],
        now=NOW,
        seq=2,
    ).model_dump(mode="json")
    assert CONTRACT_KEYS <= set(a)
    assert a["alert_id"] == "alt_20261230_NVDA_002" and a["status"] == "pending"
    assert a["created_at"].endswith("+08:00")
    assert (a["risk_level"], a["risk_score"]) == ("HIGH", 7)
    direct, indirect = a["affected_holdings"]
    assert direct["relation"] == "direct"
    assert direct["transmission_path"] == ["NVDA", "pf_a"]
    assert indirect["relation"] == "indirect"
    assert indirect["transmission_path"] == ["NVDA", "TSM", "pf_a"]
    assert all(isinstance(x, str) for x in a["action_recommendations"])
    items = a["human_confirm_items"]
    assert [i["id"] for i in items] == [f"hc_{n + 1}" for n in range(len(items))]
    assert {i["code"] for i in items} >= {"HIGH_RISK", "LIMIT_BREACH"}
    assert a["agent_votes"][0]["agent_label"] == "异动归因分析师"
    assert "1 个直接持仓组合" in a["title"]


def test_quiet_event_is_low_without_forced_confirmation():
    pf = Portfolio.model_validate(
        {"portfolio_id": "p", "holdings": [{"symbol": "NVDA", "weight": 0.22}]}
    )
    a = assess({"x": rep("HOLD")}, "HOLD", "NVDA", ev(0.5, 1), [pf], now=NOW, stress=[])
    assert a.risk_level == "LOW" and codes(a) == set()


@pytest.mark.parametrize("z, points", [(1.9, 0), (2, 1), (-3, 2), (4, 3)])
def test_sigma_bands_ignore_direction(z, points):
    assert (
        assess({"x": rep("HOLD")}, "HOLD", "NVDA", ev(z), now=NOW).risk_score == points
    )


def test_failed_analysis_never_reads_as_safe():
    a = assess({"x": rep("HOLD", error=True)}, "HOLD", "NVDA", ev(0.1), now=NOW)
    assert a.risk_level == "MEDIUM" and "ANALYSIS_INCOMPLETE" in codes(a)
    assert a.agent_votes[0].degraded


def test_strong_sell_is_at_least_high():
    a = assess({"x": rep("STRONG_SELL")}, "STRONG_SELL", "NVDA", now=NOW)
    assert a.risk_level == "HIGH"


def test_confirm_items_cover_each_trigger():
    a = assess(
        {
            "bull": rep("BUY", 0.3, data_gaps=["没有盘前数据"]),
            "bear": rep(
                "SELL",
                citations={"invalid": ["E99"]},
                causes=[{"claim": "传闻", "evidence": [], "supported": False}],
            ),
        },
        "HOLD",
        "NVDA",
        ev(raw_data={"trading_day": "2022-09-13"}),
        now=NOW,
    )
    assert {
        "AGENT_DISAGREEMENT",
        "LOW_CONFIDENCE",
        "DATA_MISSING",
        "UNSUPPORTED_CAUSE",
        "INVALID_CITATION",
        "NO_PORTFOLIO",
        "HISTORICAL_REPLAY",
    } <= codes(a)
    assert {i.reason_type for i in a.human_confirm_items} == {
        "agent_disagreement",
        "low_confidence",
        "missing_data",
    }


def edge(s, t, kind, st: NodeType = "company", tt: NodeType = "company"):
    return RelationEdge(
        source_id=s, target_id=t, relation_type=kind, source_type=st, target_type=tt
    )


def test_macro_event_travels_through_sectors():
    event = MarketEvent(event_id="evt_20220913_US_CPI", event_type="macro_event")
    a = assess(
        {"x": rep("REDUCE")},
        "REDUCE",
        None,
        event,
        [PF],
        [
            edge("US_CPI", "Semi", "impacts", "macro", "sector"),
            edge("NVDA", "Semi", "belongs_to", "company", "sector"),
        ],
        now=NOW,
        betas={"TSM": 1.3},
    )
    assert a.symbol is None
    paths = {h.symbol: h.transmission_path for h in a.affected_holdings}
    assert paths == {
        "NVDA": ["US_CPI", "Semi", "NVDA", "pf_a"],
        "TSM": ["US_CPI", "TSM", "pf_a"],
    }


def test_one_company_does_not_infect_its_whole_sector():
    rel = [
        edge("NVDA", "Semi", "belongs_to", tt="sector"),
        edge("TSM", "Semi", "belongs_to", tt="sector"),
    ]
    assert [h.symbol for h in affected_holdings("NVDA", [PF], rel)] == ["NVDA"]


def test_event_day_uses_the_market_time_zone():
    def day(symbol, at):
        return str(MarketEvent(event_id="e", symbol=symbol, occurred_at=at).day())

    late = datetime.fromisoformat("2026-12-30T04:00:00+08:00")
    assert day("NVDA", late) == "2026-12-29" and day("0700.HK", late) == "2026-12-30"


def test_input_is_normalized_and_validated():
    e = MarketEvent(event_id="e", symbol=" nvda ", related_symbols=["海力士", "00700"])
    assert e.symbol == "NVDA" and e.related_symbols == ["SKHY", "0700.HK"]
    with pytest.raises(ValidationError):
        Portfolio.model_validate(
            {"portfolio_id": "p", "holdings": [{"symbol": "NVDA", "weight": 22}]}
        )


def test_text_event_id_is_stable():
    assert (
        MarketEvent.from_text("某公司公告", NOW).event_id
        == MarketEvent.from_text(" 某公司公告\n", NOW).event_id
    )


def test_causes_need_traceable_evidence():
    out = check_causes(
        [
            {"claim": "a", "evidence": ["https://x.com/1"], "confidence": 2},
            {"claim": "b", "evidence": ["https://made.up/"]},
            {"claim": "c", "evidence": ["[E12]", "EVENT"]},
            {"claim": "d", "evidence": []},
            {"claim": "", "evidence": ["EVENT"]},
            "junk",
        ],
        ['{"url": "https:\\/\\/x.com\\/1"}'],
        ["E12"],
        ev(1),
    )
    assert [(c["claim"], c["supported"]) for c in out] == [
        ("a", True),
        ("b", False),
        ("c", True),
        ("d", False),
    ]
    assert out[0]["confidence"] == 1.0 and check_causes(None, []) == []


def test_steps_hide_local_paths_and_keys():
    at = "2026-12-30T00:00:00+00:00"
    base = {"at": at, "agent": "risk-manager"}
    out = consultation_steps(
        [
            {
                **base,
                "kind": "tool_error",
                "tool": "search_filings",
                "error": "no file /Users/someone/x.db key sk-abcdefgh12345",
            },
            {**base, "kind": "tool_end", "tool": "read_file", "output": "skill"},
            {**base, "kind": "agent_report", "vote": "HOLD", "reason": "见 [E12][E9]"},
        ],
        ["E12"],
    )
    assert [s["step_id"] for s in out] == ["cs_01", "cs_02"]
    assert "/Users" not in out[0]["detail"] and "sk-" not in out[0]["detail"]
    assert out[1]["evidence_ids"] == ["E12"]
    assert out[1]["timestamp"] == "2026-12-30T08:00:00+08:00"


@pytest.mark.parametrize("daily, points", [(0.0243, 0), (0.0462, 1), (None, 0)])
def test_high_volatility_counts_towards_the_grade(daily, points):
    from Risk.assess import grade
    from Risk.schemas import MarketEvent

    event = MarketEvent.model_validate(
        {"event_id": "x", "symbol": "0981.HK", "raw_data": {"daily_vol20_prev": daily}}
    )
    assert grade(event, {"a": {"vote": "HOLD"}}, "HOLD", [])[1] == points
