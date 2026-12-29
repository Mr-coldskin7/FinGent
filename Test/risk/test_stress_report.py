"""Stress test arithmetic, macro snapshot, report rendering and the batch entry point."""

import json
import math
from datetime import date, datetime, timedelta, timezone

import pytest

import LLM.macro_tools as macro_mod
from RAG.point_in_time import bind_as_of, reset_as_of
from Risk.assess import assess
from Risk.consult import RiskRequest, analyze
from Risk.report import render_report
from Risk.schemas import MarketEvent, Portfolio
from Risk.stress import run_stress

NOW = datetime(2026, 12, 30, 12, tzinfo=timezone.utc)
PF = Portfolio.model_validate(
    {
        "portfolio_id": "pf",
        "name": "甲",
        "holdings": [
            {"symbol": "AAA", "weight": 0.2},
            {"symbol": "BBB", "weight": 0.1},
            {"symbol": "NEW", "weight": 0.1},
            {"symbol": "0700.HK", "weight": 0.1},
        ],
    }
)
# Daily moves as a multiple of the index move, so betas are known exactly.
MULT = {"^GSPC": 1.0, "AAA": 2.0, "BBB": 1.0, "^HSI": 1.0, "0700.HK": 1.5}


async def fake_fetch(symbol: str, start: date, end: date, timeout: float = 15.0):
    if symbol not in MULT:
        return []
    out, price, d = [], 100.0, start
    while d <= end:
        price *= 1 + MULT[symbol] * 0.01 * math.sin(d.toordinal())
        out.append(
            dict(date=d, open=price, high=price, low=price, close=price, volume=1.0)
        )
        d += timedelta(days=1)
    return out


async def test_stress_impacts_follow_beta_and_list_what_is_missing():
    res = {
        (r.kind, r.shock_pct, r.scenario): r
        for r in await run_stress([PF], "AAA", fake_fetch, NOW)
    }
    stock = next(r for k, r in res.items() if k[:2] == ("stock", -0.10))
    # AAA: 0.2 x 1 x -10%; BBB moves half as much: 0.1 x 0.5 x -10%
    assert stock.portfolio_impact_pct == pytest.approx(-0.025, abs=1e-4)
    assert set(stock.not_counted) == {"NEW", "0700.HK"}
    us = next(r for k, r in res.items() if k[1] == -0.10 and "^GSPC" in k[2])
    assert us.portfolio_impact_pct == pytest.approx(-0.05, abs=1e-4)
    hk = next(r for k, r in res.items() if k[1] == -0.10 and "^HSI" in k[2])
    assert [i.symbol for i in hk.impacts] == ["0700.HK"]


async def test_stress_never_reads_past_the_event_date():
    seen = []

    async def spy(symbol, start, end, timeout=15.0):
        seen.append(end)
        return await fake_fetch(symbol, start, end)

    token = bind_as_of("2022-09-13")
    try:
        await run_stress([PF], "AAA", spy, NOW)
    finally:
        reset_as_of(token)
    assert max(seen) == date(2022, 9, 13)


async def test_macro_snapshot_reports_changes_and_gaps(monkeypatch):
    monkeypatch.setattr(macro_mod, "fetch_daily_bars", fake_fetch)
    out = json.loads(
        await macro_mod.get_macro_snapshot.ainvoke({"as_of_date": "2022-09-13"})
    )
    assert out["as_of"] == "2022-09-13" and "^VIX" in out["missing"]
    assert {s["date"] for s in out["series"]} == {"2022-09-13"}


async def fake_run(_input, _thread, *, event: MarketEvent, alert_seq: int, **kw):
    if event.event_id == "bad":
        raise RuntimeError("boom")
    alert = assess(
        {"risk-manager": {"vote": "REDUCE", "confidence": 0.8, "reason": "理由|竖线"}},
        "REDUCE",
        "NVDA",
        event,
        kw["portfolios"],
        seq=alert_seq,
        now=NOW,
    )
    return {"risk_alert": alert.model_dump(mode="json"), "event": {}, "transcript": []}


async def test_batch_accepts_text_and_reports_failures():
    req = RiskRequest.model_validate(
        {
            "portfolios": [PF.model_dump()],
            "events": [
                {"event_id": "a", "symbol": "NVDA"},
                {"event_id": "bad"},
                {"event_id": "c", "symbol": "NVDA"},
                "纯文本外部事件",
            ],
        }
    )
    saved = []
    out = await analyze(req, fake_run, saved.append)
    assert out["success"] and len(saved) == 3
    ids = [a["alert_id"] for a in out["alerts"]]
    assert ids[0].endswith("_001") and ids[1].endswith("_002")
    assert [f["event_id"] for f in out["failed"]] == ["bad"]


async def test_report_renders_every_section():
    result = await fake_run(
        "",
        "",
        event=MarketEvent(event_id="a", title="标题"),
        alert_seq=1,
        portfolios=[PF],
    )
    result["risk_alert"]["stress_tests"] = [
        r.model_dump(mode="json")
        for r in await run_stress([PF], "AAA", fake_fetch, NOW)
    ]
    text = render_report(result)
    for heading in ("分级依据", "受影响持仓", "压力测试", "建议动作", "需人工确认"):
        assert f"## {heading}" in text
    assert "- [ ] " in text and "不构成投资建议" in text


async def test_missing_benchmark_is_reported_not_shown_as_zero_loss():
    async def no_index(symbol, start, end, timeout=15.0):
        return [] if symbol.startswith("^") else await fake_fetch(symbol, start, end)

    stress = await run_stress([PF], "AAA", no_index, NOW)
    event = MarketEvent(event_id="e", symbol="AAA")
    votes = {"risk-manager": {"vote": "HOLD", "confidence": 0.8, "reason": "r"}}
    alert = assess(votes, "HOLD", "AAA", event, [PF], stress=stress, now=NOW)
    asked = next(i for i in alert.human_confirm_items if "压力情景缺少行情" in i.text)
    assert "^GSPC" in asked.text
    dump = alert.model_dump(mode="json")
    report = render_report({"risk_alert": dump, "event": event.model_dump(mode="json")})
    assert "数据不足" in report
