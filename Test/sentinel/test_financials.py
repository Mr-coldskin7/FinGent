"""Operating trouble from SEC company facts. Small hand-made facts only: no network."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from Sentinel import financials
from Sentinel.financials import (
    build_snapshot,
    fetch_financial_events,
    load_credit_watch,
)
from Sentinel.runner import _screened_analyzer, default_rule_analyzer
from Sentinel.store import SentinelStore

Q_NOW, Q_BEFORE = ("2024-04-01", "2024-06-30"), ("2023-04-01", "2023-06-30")
YTD_NOW, YTD_BEFORE = ("2024-01-01", "2024-06-30"), ("2023-01-01", "2023-06-30")
FY_NOW, FY_BEFORE = ("2024-01-01", "2024-12-31"), ("2023-01-01", "2023-12-31")
AS_OF = date(2024, 8, 10)
NOW = {"filed": "2024-08-01", "accn": "0000000001-24-000002", "form": "10-Q"}
BEFORE = {"filed": "2023-08-01", "accn": "0000000001-23-000002", "form": "10-Q"}


class Facts:
    def __init__(self, taxonomy: str = "us-gaap", unit: str = "USD") -> None:
        self.taxonomy, self.unit = taxonomy, unit
        self.data: dict[str, Any] = {
            "cik": 1,
            "entityName": "Test Corp",
            "facts": {taxonomy: {}},
        }

    def add(
        self,
        tag: str,
        period: tuple[str | None, str],
        value: float,
        filing: dict[str, str] = NOW,
        unit: str | None = None,
    ) -> Facts:
        row = {"end": period[1], "val": value, **filing}
        if period[0]:
            row["start"] = period[0]
        units = self.data["facts"][self.taxonomy].setdefault(tag, {"units": {}})
        units["units"].setdefault(unit or self.unit, []).append(row)
        return self

    def drop(self, tag: str) -> Facts:
        del self.data["facts"][self.taxonomy][tag]
        return self


def quarter(**now: float) -> Facts:
    """A healthy second quarter; keywords replace this year's values."""
    value = {
        "Revenues": 1000,
        "OperatingIncomeLoss": 200,
        "NetIncomeLoss": 150,
        "cash": 320,
        "Assets": 5000,
        "Liabilities": 2500,
        "AssetsCurrent": 1500,
        "LiabilitiesCurrent": 1000,
        "profit_ytd": 300,
        **now,
    }
    facts = Facts()
    for tag, before in (
        ("Revenues", 1000),
        ("OperatingIncomeLoss", 200),
        ("NetIncomeLoss", 150),
    ):
        facts.add(tag, Q_NOW, value[tag] * 1e6)
        facts.add(tag, Q_BEFORE, before * 1e6, BEFORE)
    facts.add("NetIncomeLoss", YTD_NOW, value["profit_ytd"] * 1e6)
    facts.add("NetIncomeLoss", YTD_BEFORE, 300e6, BEFORE)
    cash_tag = "NetCashProvidedByUsedInOperatingActivities"
    facts.add(cash_tag, YTD_NOW, value["cash"] * 1e6)
    facts.add(cash_tag, YTD_BEFORE, 320e6, BEFORE)
    for tag, before in (
        ("Assets", 5000),
        ("Liabilities", 2500),
        ("AssetsCurrent", 1500),
        ("LiabilitiesCurrent", 1000),
    ):
        facts.add(tag, (None, Q_NOW[1]), value[tag] * 1e6)
        facts.add(tag, (None, Q_BEFORE[1]), before * 1e6, BEFORE)
    return facts


def metric(snapshot: dict[str, Any], name: str) -> dict[str, Any]:
    return next(m for m in snapshot["metrics"] if m["metric"] == name)


def reason(snapshot: dict[str, Any], name: str) -> str:
    return next(m["reason"] for m in snapshot["not_computed"] if m["metric"] == name)


def flagged(snapshot: dict[str, Any]) -> set[str]:
    return {f["metric"] for f in snapshot["findings"]}


def test_healthy_company_has_figures_and_no_finding() -> None:
    snap = build_snapshot(quarter().data, AS_OF, "AAA")
    assert snap["status"] == "ok"
    assert snap["risk_level"] is None
    assert snap["findings"] == snap["not_computed"] == []
    assert len(snap["metrics"]) == 6
    assert snap["source_url"] == (
        "https://www.sec.gov/Archives/edgar/data/1/000000000124000002/"
        "0000000001-24-000002-index.htm"
    )


def test_income_uses_three_months_and_cash_flow_year_to_date() -> None:
    facts = quarter()
    facts.add("Revenues", YTD_NOW, 9e9).add("Revenues", YTD_BEFORE, 1e9, BEFORE)
    snap = build_snapshot(facts.data, AS_OF)
    assert metric(snap, "revenue")["period"] == "2024-04-01 至 2024-06-30"
    assert metric(snap, "revenue")["current"] == 1e9
    cash = metric(snap, "operating_cash_flow")
    assert cash["period"] == "2024-01-01 至 2024-06-30"
    assert cash["previous_period"] == "2023-01-01 至 2023-06-30"


def test_year_to_date_is_never_compared_with_three_months() -> None:
    tag = "NetCashProvidedByUsedInOperatingActivities"
    facts = quarter().drop(tag)
    facts.add(tag, YTD_NOW, 1e8).add(tag, Q_BEFORE, 9e8, BEFORE)
    snap = build_snapshot(facts.data, AS_OF)
    assert "时间长度相同" in reason(snap, "operating_cash_flow")


def test_grading_needs_more_than_one_area_for_high() -> None:
    weak = build_snapshot(quarter(Revenues=880, OperatingIncomeLoss=176).data, AS_OF)
    assert (flagged(weak), weak["risk_level"]) == ({"revenue"}, "LOW")
    one_area = build_snapshot(
        quarter(OperatingIncomeLoss=-600, NetIncomeLoss=-700).data, AS_OF
    )
    assert flagged(one_area) == {"operating_margin", "net_income"}
    assert one_area["risk_level"] == "MEDIUM"
    two_weak = build_snapshot(
        quarter(
            Revenues=880, OperatingIncomeLoss=176, AssetsCurrent=900, cash=310
        ).data,
        AS_OF,
    )
    assert flagged(two_weak) == {"revenue", "current_ratio"}
    assert two_weak["risk_level"] == "MEDIUM"
    broad = build_snapshot(
        quarter(NetIncomeLoss=-300, cash=-500, profit_ytd=-600, Liabilities=5500).data,
        AS_OF,
    )
    assert flagged(broad) == {
        "net_income",
        "operating_cash_flow",
        "liabilities_to_assets",
    }
    assert broad["risk_level"] == "HIGH"


def test_profit_without_cash_is_flagged() -> None:
    snap = build_snapshot(quarter(cash=100).data, AS_OF)
    assert flagged(snap) == {"operating_cash_flow"}
    assert "同期净利润 3.00 亿美元" in snap["findings"][0]["text"]


def test_later_filings_change_nothing() -> None:
    before = build_snapshot(quarter().data, AS_OF)
    late = {"filed": "2024-08-11", "accn": "0000000001-24-000009", "form": "10-Q/A"}
    facts = quarter()
    facts.add("Revenues", Q_NOW, 1e6, late).add("Revenues", Q_BEFORE, 9e9, late)
    facts.add("Revenues", ("2024-07-01", "2024-09-30"), 1e6, late)
    assert build_snapshot(facts.data, AS_OF) == before
    assert build_snapshot(facts.data, date(2024, 8, 11)) != before


def test_restated_year_earlier_value_and_amendment() -> None:
    facts = quarter()
    facts.add("Revenues", Q_BEFORE, 2e9, NOW)  # restated in this year's report
    snap = build_snapshot(facts.data, AS_OF)
    assert metric(snap, "revenue")["previous"] == 2e9
    assert metric(snap, "revenue")["previous_filed"] == "2024-08-01"
    amended = {"filed": "2024-08-09", "accn": "0000000001-24-000005", "form": "10-Q/A"}
    facts.add("Revenues", Q_NOW, 5e8, amended)
    snap = build_snapshot(facts.data, AS_OF)
    assert metric(snap, "revenue")["current"] == 5e8
    assert (snap["form"], snap["accession_number"]) == ("10-Q/A", amended["accn"])


def test_tag_switch() -> None:
    new = "RevenueFromContractWithCustomerExcludingAssessedTax"
    facts = quarter().drop("Revenues")
    facts.add(new, Q_NOW, 8e8).add("SalesRevenueNet", Q_BEFORE, 1e9, BEFORE)
    snap = build_snapshot(facts.data, AS_OF)
    assert "不同的科目" in reason(snap, "revenue")
    assert "不同的科目" in reason(snap, "operating_margin")
    # The new report usually repeats last year under the new tag; then it is comparable.
    facts.add(new, Q_BEFORE, 1e9, NOW)
    assert metric(build_snapshot(facts.data, AS_OF), "revenue")["change"] == (
        pytest.approx(-0.2)
    )


def test_revenue_total_is_preferred_to_a_part_of_it() -> None:
    part = "RevenueFromContractWithCustomerExcludingAssessedTax"
    facts = quarter().add(part, Q_NOW, 1e8).add(part, Q_BEFORE, 9e8, BEFORE)
    assert metric(build_snapshot(facts.data, AS_OF), "revenue")["current"] == 1e9


def test_53_week_year_compares_daily_average() -> None:
    long = ("2023-03-27", "2023-07-02")  # 14 weeks against 13
    short = ("2024-04-01", "2024-06-30")
    facts = Facts().add("Revenues", short, 91e6).add("Revenues", long, 105e6, BEFORE)
    facts.add("AssetsCurrent", (None, short[1]), 1e6)
    snap = build_snapshot(facts.data, AS_OF)
    # 13.3% lower in total, 6.7% per day.
    assert metric(snap, "revenue")["change"] == pytest.approx(-0.133, abs=0.001)
    assert snap["findings"] == []


def test_yearly_ifrs_filer_uses_its_own_currency() -> None:
    now = {"filed": "2025-04-10", "accn": "0000000001-25-000001", "form": "20-F"}
    facts = Facts("ifrs-full", "TWD")
    for tag, this, last in (
        ("Revenue", 800, 1000),
        ("ProfitLossFromOperatingActivities", 300, 400),
        ("ProfitLossAttributableToOwnersOfParent", 250, 350),
        ("CashFlowsFromUsedInOperatingActivities", 400, 500),
    ):
        facts.add(tag, FY_NOW, this * 1e8, now).add(tag, FY_BEFORE, last * 1e8, now)
        facts.add(tag, FY_NOW, this * 3e6, now, unit="USD")  # convenience translation
    facts.add("CurrentAssets", (None, FY_NOW[1]), 1e9, now)
    snap = build_snapshot(facts.data, date(2025, 5, 1))
    assert (snap["currency"], snap["form"]) == ("TWD", "20-F")
    assert metric(snap, "revenue")["change"] == pytest.approx(-0.2)
    assert "新台币" in snap["findings"][0]["text"]


def test_currency_change_is_not_compared() -> None:
    facts = Facts()
    facts.add("Revenues", Q_NOW, 1e9).add("Revenues", Q_BEFORE, 5e9, BEFORE, "EUR")
    facts.add("AssetsCurrent", (None, Q_NOW[1]), 1e6)
    snap = build_snapshot(facts.data, AS_OF)
    assert "另一种货币" in reason(snap, "revenue")
    # A missing comparison does not make it a bank.
    assert "去年同期" in reason(snap, "current_ratio")


def test_missing_tag_is_reported_and_liabilities_come_from_equity() -> None:
    facts = quarter().drop("OperatingIncomeLoss").drop("Liabilities")
    facts.add("StockholdersEquity", (None, Q_NOW[1]), 1e9)
    facts.add("StockholdersEquity", (None, Q_BEFORE[1]), 3e9, BEFORE)
    snap = build_snapshot(facts.data, AS_OF)
    assert "没有这个科目" in reason(snap, "operating_margin")
    assert metric(snap, "liabilities_to_assets")["current"] == pytest.approx(0.8)
    assert "liabilities_to_assets" in flagged(snap)


def test_bank_thresholds_are_not_applied() -> None:
    facts = quarter(cash=-900, Liabilities=4800)
    facts.drop("AssetsCurrent").drop("LiabilitiesCurrent")
    snap = build_snapshot(facts.data, AS_OF)
    assert snap["findings"] == []
    assert [m["metric"] for m in snap["metrics"]] == ["net_income"]
    assert "银行" in reason(snap, "liabilities_to_assets")
    assert "1 项" in snap["rule_reason"]


def test_old_data_is_marked_stale() -> None:
    assert build_snapshot(quarter().data, AS_OF)["stale"] is False
    old = build_snapshot(quarter().data, date(2025, 6, 30))
    assert old["stale"] is True
    assert "可能已经过时" in old["rule_reason"]


def bad_quarter() -> dict[str, Any]:
    return quarter(Revenues=700, NetIncomeLoss=-300, cash=-500, profit_ytd=-600).data


@pytest.fixture
def ciks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        financials,
        "load_cik_map",
        lambda: {s: f"{n:010d}" for n, s in enumerate(["AAA", "BBB", "CCC", "ETF"], 1)},
    )


async def test_events_snapshots_and_failures(ciks: None, tmp_path: Path) -> None:
    async def fetch(cik: str) -> dict[str, Any]:
        if cik == "0000000001":
            return bad_quarter()
        if cik == "0000000002":
            return quarter().data
        if cik == "0000000003":
            raise httpx.ReadTimeout("slow")
        response = httpx.Response(404, request=httpx.Request("GET", "https://x.test"))
        raise httpx.HTTPStatusError(
            "missing", request=response.request, response=response
        )

    failed: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []
    events = await fetch_financial_events(
        symbols=["aaa", "BBB", "CCC", "ETF", "NEW", "0700.HK", "600519", "^GSPC"],
        target_day=AS_OF,
        detected_at="2024-08-10T09:00:00+08:00",
        failed_sources=failed,
        fetcher=fetch,
        snapshots=snapshots,
    )
    assert failed == [
        {"source_id": "sec_financials:CCC", "status": "failed", "error": "timeout"}
    ]
    assert [(s["symbol"], s["status"]) for s in snapshots] == [
        ("AAA", "ok"),
        ("BBB", "ok"),
        ("CCC", "failed"),
        ("ETF", "not_covered"),
        ("NEW", "not_covered"),
        ("0700.HK", "not_covered"),
        ("600519", "not_covered"),
        ("^GSPC", "not_covered"),
    ]
    (event,) = events
    raw = event.raw_data
    assert event.event_id == "evt_20240801_AAA_fin_000000000124000002"
    assert (event.event_type, event.occurred_at) == ("filing_event", "2024-08-01")
    assert (raw["time_precision"], raw["latency_eligible"]) == ("day", False)
    assert raw["source_id"] == "sec_financials"
    assert raw["risk_level"] == "HIGH"
    assert {f["metric"] for f in raw["findings"]} == {
        "revenue",
        "net_income",
        "operating_cash_flow",
    }
    assert raw["human_confirm_items"][0]["reason_type"] == "high_risk"

    # The keyword screen of the patrol must keep this grade.
    analyze = _screened_analyzer(
        SentinelStore(tmp_path / "s.db"), default_rule_analyzer, [], None, []
    )
    alert = await analyze(event, [], [])
    assert alert is not None
    assert alert.risk_level == "HIGH"
    assert raw["rule_reason"] in alert.impact_analysis


async def test_old_filing_gives_snapshot_only(ciks: None) -> None:
    async def fetch(_cik: str) -> dict[str, Any]:
        return bad_quarter()

    snapshots: list[dict[str, Any]] = []
    events = await fetch_financial_events(
        symbols=["AAA"],
        target_day=date(2024, 9, 1),  # 31 days after the filing
        failed_sources=[],
        fetcher=fetch,
        snapshots=snapshots,
    )
    assert events == []
    assert snapshots[0]["risk_level"] == "HIGH"


async def test_facts_are_cached_but_failures_are_not(
    ciks: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    async def fetch(cik: str) -> dict[str, Any]:
        calls.append(cik)
        if len(calls) == 1:
            raise httpx.ConnectError("down")
        return bad_quarter()

    monkeypatch.setattr(financials, "fetch_facts_by_cik", fetch)
    monkeypatch.setattr(financials, "_cache", {})
    failed: list[dict[str, Any]] = []
    sizes = [
        len(
            await fetch_financial_events(
                symbols=["AAA"], target_day=AS_OF, failed_sources=failed
            )
        )
        for _ in range(3)
    ]
    assert sizes == [0, 1, 1]
    assert (len(calls), len(failed)) == (2, 1)


async def test_share_classes_give_one_event(monkeypatch: pytest.MonkeyPatch) -> None:
    same = "0000000001"
    monkeypatch.setattr(financials, "load_cik_map", lambda: {"AA": same, "AB": same})

    async def fetch(_cik: str) -> dict[str, Any]:
        return bad_quarter()

    snapshots: list[dict[str, Any]] = []
    (event,) = await fetch_financial_events(
        symbols=["AA", "AB"],
        target_day=AS_OF,
        failed_sources=[],
        fetcher=fetch,
        snapshots=snapshots,
    )
    assert (event.symbol, event.related_symbols) == ("AA", ["AA", "AB"])
    assert [s["symbol"] for s in snapshots] == ["AA", "AB"]


def test_credit_watch_is_marked_as_demo(tmp_path: Path) -> None:
    watch = load_credit_watch()
    assert watch["demo"] is True
    assert "不是任何机构的借款人" in watch["notice"]
    assert 2 <= len(watch["companies"]) <= 3
    assert load_credit_watch(tmp_path / "none.yaml")["companies"] == []
