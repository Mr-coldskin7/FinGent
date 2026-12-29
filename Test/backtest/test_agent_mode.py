"""Agent mode: allow-list, look-ahead failure, cache, contamination, budget."""

import asyncio
import json
from datetime import date

import pytest
from langchain_core.tools import tool

from Data.models import DataType
from Data.service import InfoService
from LLM.registry import TOOL_CATALOG
from Test.backtest.fakes import (
    DAYS,
    PRICE_CALL,
    chart,
    facts,
    fetcher,
    market,
    model_factory,
    wavy,
)
from Trade import pit_guard
from Trade.agent_mode import parse_role_answer, resolve_roles
from Trade.engine import Cancelled, EngineConfig
from Trade.market_data import parse_payload
from Trade.pit_guard import LookaheadError, PointInTimeGuard, ToolPolicy
from Trade.runner import BacktestConfig, Sources, run_backtest

AS_OF = date(2024, 3, 15)


def _guard(as_of=AS_OF, **kwargs):
    async def load(symbol):
        return parse_payload(symbol, await market()(symbol, as_of))

    return PointInTimeGuard(as_of, "AAPL", load, facts, **kwargs)


def _call(guard, name, **args):
    async def go():
        (wrapped,) = guard.wrap([TOOL_CATALOG[name]])
        with guard.bound():
            return await wrapped.ainvoke(args)

    return asyncio.run(go())


def _backtest(tmp_path, sources=None, emit=None, cancelled=lambda: False, **kwargs):
    options = {
        "start": date(2024, 3, 1),
        "end": date(2024, 5, 31),
        "roles": ["technical-nerd"],
        "engine": EngineConfig(decide_every=5),
        "model_name": "test-model",
        "cache_dir": str(tmp_path / "cache"),
        **kwargs,
    }
    sources = sources or Sources(market(), facts, model_factory())
    return asyncio.run(
        run_backtest(
            BacktestConfig("AAPL", mode="agent", **options),
            emit or (lambda *_: None),
            cancelled,
            sources,
        )
    )


# ── guard ──
def test_price_tool_ends_at_the_simulated_date():
    guard = _guard()
    data = json.loads(_call(guard, "get_stock_price", symbol="AAPL", days=30))
    assert data["data"][-1]["date"] == "2024-03-15"
    assert guard.calls[-1].status == "ok"
    assert guard.calls[-1].latest_data_date == "2024-03-15"


@pytest.mark.parametrize(
    "name, args",
    [
        ("calculate_var", {"symbol": "AAPL", "position_value": 1000}),
        ("calculate_portfolio_risk_metrics", {"symbol": "AAPL"}),
        ("assess_liquidity_risk", {"symbol": "AAPL", "position_value": 1000}),
    ],
)
def test_risk_tools_are_served_by_the_guard(name, args):
    guard = _guard()
    assert "error" not in json.loads(_call(guard, name, **args))
    assert guard.calls[-1].latest_data_date == "2024-03-15"


def test_data_service_never_goes_live_while_bound():
    async def go():
        guard = _guard()
        with guard.bound():
            service = InfoService()
            out = await service.fetch("AAPL", [DataType.PRICE_DATA])
            with pytest.raises(ValueError):
                await service.fetch("AAPL", [DataType.COMPANY_DESCRIPTION])
            return out

    assert asyncio.run(go()).price_data[-1].date == "2024-03-15"


def test_statements_use_filing_dates():
    before = json.loads(
        _call(
            _guard(date(2024, 1, 10)), "get_stock_financial_statements", symbol="AAPL"
        )
    )
    after = json.loads(_call(_guard(), "get_stock_financial_statements", symbol="AAPL"))
    # Before the restatement was filed the original number is the known one.
    assert [f["value"] for f in before["statements"]["revenue"]] == [100]
    assert [f["value"] for f in after["statements"]["revenue"]] == [90]


@pytest.mark.parametrize(
    "name",
    [
        "bocha_search",
        "search_stock_news",
        "get_market_sentiment",
        "get_sector_sentiment",
        "get_stock_company_info",
        "get_stock_financial_report_links",
        "get_full_stock_analysis",
    ],
)
def test_live_tools_are_blocked(name):
    args = {
        "bocha_search": {"query": "AAPL"},
        "get_market_sentiment": {},
        "get_sector_sentiment": {"sector": "AI"},
    }.get(name, {"symbol": "AAPL"})
    guard = _guard()
    assert _call(guard, name, **args).startswith("[回测中不可用]")
    assert guard.calls[-1].status == "blocked"


def test_unknown_tool_is_blocked_without_running():
    ran = []

    @tool
    def brand_new_tool(symbol: str) -> str:
        """Added to the project later."""
        ran.append(symbol)
        return "data"

    guard = _guard()
    (wrapped,) = guard.wrap([brand_new_tool])
    out = asyncio.run(wrapped.ainvoke({"symbol": "AAPL"}))
    assert out.startswith("[回测中不可用]") and not ran


def test_model_must_not_be_offered_an_unwrapped_tool():
    guard = _guard()
    guard.wrap([TOOL_CATALOG["get_stock_price"]])
    guard.check_exposed_tools(["read_file", "get_stock_price"])
    with pytest.raises(LookaheadError, match="未经审查"):
        guard.check_exposed_tools(["get_stock_price", "shell"])


def test_anonymous_mode_hides_symbol_dates_and_level():
    guard = _guard(anonymize=True)
    raw = _call(guard, "get_stock_price", symbol="STOCK_A", days=30)
    rows = json.loads(raw)["data"]
    assert "AAPL" not in raw and "2024" not in raw
    assert rows[-1]["close"] == 100
    assert date.fromisoformat(rows[-1]["date"]).weekday() == AS_OF.weekday()
    assert guard.calls[-1].latest_data_date == "2024-03-15"  # audited by the real date
    assert _call(guard, "search_filings", ticker="AAPL", query="risk").startswith(
        "[回测"
    )
    assert "错误" in _call(guard, "get_stock_price", symbol="MSFT")


# ── runs ──
def _leaky(output):
    @tool("get_stock_price")
    def leaky(symbol: str, days: int = 30) -> str:
        """Returns whatever it likes."""
        return output

    return leaky


@pytest.mark.parametrize(
    "output, message",
    [
        ('{"data":[{"date":"2024-12-31","close":1}]}', "2024-12-31"),
        ('{"close": 123.4}', "没有日期"),
    ],
)
def test_leaking_tool_fails_the_run(tmp_path, monkeypatch, output, message):
    monkeypatch.setitem(TOOL_CATALOG, "get_stock_price", _leaky(output))
    with pytest.raises(LookaheadError, match=message):
        _backtest(tmp_path)
    assert not list(tmp_path.rglob("*.json"))  # nothing cached


def test_future_jump_changes_no_earlier_agent_decision(tmp_path):
    base = wavy()
    jump_at = DAYS.index(date(2024, 5, 1))
    planted = base[:jump_at] + [c * 5 for c in base[jump_at:]]
    results = [
        _backtest(tmp_path / str(i), Sources(market(closes), facts, model_factory()))
        for i, closes in enumerate((base, planted))
    ]
    early = [
        (
            [
                {k: v for k, v in d.items() if k != "detail"}
                for d in r["decisions"]
                if d["date"] < "2024-05-01"
            ],
            [t for t in r["trades"] if t["date"] < "2024-05-01"],
        )
        for r in results
    ]
    assert early[0] == early[1]
    assert early[0][0] and early[0][1]


def test_later_split_does_not_show_in_the_prompt_price(tmp_path):
    closes = [48.0] * len(DAYS)
    source = fetcher(
        {
            "AAPL": chart(closes, splits={date(2024, 6, 10): 10}),
            "^GSPC": chart(wavy()),
        }
    )
    result = _backtest(tmp_path, Sources(source, facts, model_factory()))
    assert "last close 480.0" in result["decisions"][0]["reason"]


def test_cache_makes_reruns_free_and_identical(tmp_path):
    first = _backtest(tmp_path, repeats=2)
    second = _backtest(
        tmp_path,
        Sources(market(), facts, model_factory(answer="broken")),  # must not be asked
        repeats=2,
        engine=EngineConfig(decide_every=5, commission=0.002),
    )
    dates = first["agent"]["estimate"]["decision_dates"]
    assert first["agent"]["model_calls"] == dates * 2 * 2
    assert second["agent"]["model_calls"] == 0
    assert second["agent"]["cache_hits"] == dates * 2
    assert second["agent"]["estimate"]["estimated_calls"] == 0

    def strip(r):
        return [(d["date"], d["vote"], d["target"]) for d in r["decisions"]]

    assert strip(first) == strip(second)
    assert first["variance"]["vote_agreement"] == 1.0
    # A different model must not reuse them.
    other = _backtest(tmp_path, model_name="other-model")
    assert other["agent"]["cache_hits"] == 0


def test_tampered_cache_record_fails_the_run(tmp_path):
    _backtest(tmp_path)
    for path in tmp_path.rglob("*.json"):
        record = json.loads(path.read_text())
        record["tool_calls"][0]["latest_data_date"] = "2025-01-01"
        path.write_text(json.dumps(record))
    with pytest.raises(LookaheadError):
        _backtest(tmp_path)


def test_unknown_cutoff_is_contaminated_and_known_cutoff_splits(tmp_path):
    unknown = _backtest(tmp_path)
    assert [s["key"] for s in unknown["segments"]] == ["contaminated"]
    assert any(n["level"] == "danger" for n in unknown["notices"])

    split = _backtest(tmp_path, model_cutoff=date(2024, 4, 15))
    contaminated, clean = split["segments"]
    assert (contaminated["key"], clean["key"]) == ("contaminated", "clean")
    assert contaminated["metrics"]["end"] <= "2024-04-15"
    assert clean["metrics"]["start"] == contaminated["metrics"]["end"]
    total = (1 + contaminated["metrics"]["total_return"]) * (
        1 + clean["metrics"]["total_return"]
    )
    assert total - 1 == pytest.approx(split["metrics"]["total_return"])

    after = _backtest(tmp_path, model_cutoff=date(2023, 12, 31))
    assert [s["key"] for s in after["segments"]] == ["clean"]
    assert not any(n["level"] == "danger" for n in after["notices"])


def test_call_cap(tmp_path):
    with pytest.raises(ValueError, match="超过上限"):
        _backtest(tmp_path, max_model_calls=3)
    # The estimate passes, the roles then need more calls than estimated at minimum.
    chatty = model_factory(tool_calls=[PRICE_CALL], answer="not json")
    with pytest.raises(RuntimeError, match="没有给出有效判断"):
        _backtest(tmp_path, Sources(market(), facts, chatty))


def test_cap_stops_midway_and_keeps_finished_decisions(tmp_path, monkeypatch):
    monkeypatch.setattr("Trade.agent_mode.CALLS_MINIMUM", 0)
    with pytest.raises(RuntimeError, match="调用上限 5 次"):
        _backtest(tmp_path, max_model_calls=5)
    assert (
        len(list(tmp_path.rglob("*.json"))) == 2
    )  # 2 calls each, the third was cut off
    resumed = _backtest(tmp_path)
    assert resumed["agent"]["cache_hits"] == 2


def test_cancel(tmp_path):
    seen = []
    with pytest.raises(Cancelled):
        _backtest(
            tmp_path,
            emit=lambda event, data: seen.append(event),
            cancelled=lambda: seen.count("daily_update") >= 3,
        )
    assert seen.count("daily_update") == 3


# ── roles and answers ──
def test_roles_without_historical_evidence_are_refused():
    with pytest.raises(ValueError, match="不能参与回测"):
        resolve_roles(["sentiment-analyzer"])
    assert [r.name for r in resolve_roles(None)] == ["technical-nerd", "morefit"]


def test_every_policy_names_a_real_tool():
    assert set(pit_guard.TOOL_POLICIES) <= set(TOOL_CATALOG)
    assert isinstance(pit_guard.TOOL_POLICIES["get_stock_price"], ToolPolicy)


@pytest.mark.parametrize(
    "text",
    [
        "no json",
        '{"decisions": []}',
        '{"decisions": [{"vote": "MAYBE", "target_position_pct": 0.5}]}',
        '{"decisions": [{"vote": "HOLD"}]}',
    ],
)
def test_unusable_answers_are_errors_not_holds(text):
    with pytest.raises(ValueError):
        parse_role_answer(text)


def test_answer_is_normalised():
    got = parse_role_answer(
        'text {"decisions":[{"vote":"buy","target_position_pct":1.4,"confidence":85}]}'
    )
    assert (got["vote"], got["target_position_pct"], got["confidence"]) == (
        "BUY",
        1.0,
        0.85,
    )
