"""Engine: fill timing, costs, metrics, split handling, look-ahead."""

import asyncio
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from Trade.engine import (
    Context,
    EngineConfig,
    deflated_sharpe,
    probabilistic_sharpe,
    run_engine,
    summarize,
)
from Trade.market_data import MARKETS, parse_payload, resolve_symbol
from Trade.strategies import (
    STRATEGIES,
    create_strategy,
    parameter_grid,
)
from Test.backtest.fakes import DAYS, START, chart, wavy

FREE = EngineConfig(commission=0, slippage=0, rebalance_threshold=0)


def _history(closes, **kwargs):
    return parse_payload("AAPL", chart(closes, **kwargs))


def _run(history, decide, config=FREE, market=MARKETS["US"], start=None, end=None):
    index = history.bars.index
    return asyncio.run(
        run_engine(
            history,
            history,
            decide,
            start or index[0],
            end or index[-1],
            config,
            market,
        )
    )


def _script(targets):
    """Targets by day number."""
    return lambda ctx: targets.get(DAYS.index(ctx.day))


def test_fill_is_next_open_with_hand_computed_costs():
    history = _history([10, 11, 12, 13], opens=[10, 10.5, 12, 12.5])
    config = EngineConfig(initial_cash=1000, commission=0.01, slippage=0.02)
    r = _run(history, _script({0: 1.0, 2: 0.0}), config)

    buy, sell = r.fills
    # Buy: 10.5 * 1.02 = 10.71; floor(1000 / (10.71 * 1.01)) = 92 shares; fee 92 * 10.71 * 1%.
    assert (buy.signal_date, buy.date) == (DAYS[0].isoformat(), DAYS[1].isoformat())
    assert buy.shares == 92
    assert buy.price == pytest.approx(10.71)
    assert buy.cost == pytest.approx(9.8532)
    # Sell: 12.5 * 0.98 = 12.25; fee 92 * 12.25 * 1% = 11.27.
    assert (sell.signal_date, sell.date) == (DAYS[2].isoformat(), DAYS[3].isoformat())
    assert sell.price == pytest.approx(12.25)
    assert sell.realized_pnl == pytest.approx(120.5568)
    assert r.equity.tolist() == pytest.approx([1000, 1016.8268, 1108.8268, 1120.5568])


def test_market_taxes_and_lots():
    history = _history([10.0] * 4)
    config = EngineConfig(initial_cash=10_000, commission=0, slippage=0)
    r = _run(history, _script({0: 0.333, 2: 0.0}), config, MARKETS["CN"])
    buy, sell = r.fills
    assert buy.shares == 300  # 333 shares rounded down to whole lots of 100
    assert buy.cost == 0
    assert sell.cost == pytest.approx(300 * 10 * 0.0005)
    hk = _run(history, _script({0: 0.5, 2: 0.0}), config, MARKETS["HK"])
    assert [f.cost / (f.shares * f.price) for f in hk.fills] == pytest.approx(
        [1e-3] * 2
    )


def test_decision_on_last_day_is_not_asked_and_position_is_capped():
    asked = []

    def decide(ctx):
        asked.append(ctx.day)
        return 5.0

    r = _run(_history([10.0] * 4), decide, EngineConfig(position_cap=0.4))
    assert asked == DAYS[:3]
    assert max(r.position) <= 0.4


def test_suspended_day_delays_the_fill():
    r = _run(_history([10, 10, 10, 10], volumes=[1, 0, 1, 1]), _script({0: 1.0}))
    assert r.fills[0].date == DAYS[2].isoformat()


def test_future_jump_changes_no_earlier_decision_or_fill():
    base = wavy()
    jump_at = DAYS.index(date(2024, 9, 2))
    planted = base[:jump_at] + [c * 5 for c in base[jump_at:]]
    jump_day = DAYS[jump_at].isoformat()
    for name in STRATEGIES:
        runs = [
            _run(_history(closes), create_strategy(name).decide, start=START)
            for closes in (base, planted)
        ]
        before = [
            (
                [d for d in r.decisions if d["date"] < jump_day],
                [f for f in r.fills if f.date < jump_day],
                [d for d in r.days if d["date"] < jump_day],
            )
            for r in runs
        ]
        assert before[0] == before[1], name
        assert before[0][0], name


def test_context_holds_no_future_rows_and_is_a_copy():
    history = _history(wavy())

    def vandal(ctx: Context):
        assert ctx.history.index[-1] == ctx.day
        assert ctx.benchmark.index[-1] <= ctx.day
        base = ctx.history.to_numpy().base
        assert base is None or base.shape[0] * base.shape[1] <= ctx.history.size
        ctx.history.loc[:, "close"] = 0.0
        return None

    before = history.bars.copy()
    _run(history, vandal, start=START)
    pd.testing.assert_frame_equal(history.bars, before)


def test_view_undoes_only_splits_that_have_not_happened_yet():
    # Yahoo reports 48 for a day the stock really closed at 480, before a 10:1 split.
    split_day = DAYS[3]
    history = _history([48, 48, 48, 48, 48], splits={split_day: 10})
    assert history.view(DAYS[2])["close"].tolist() == [480] * 3
    assert history.view(DAYS[2])["volume"].iloc[0] == pytest.approx(1e5)
    assert history.view(split_day)["close"].tolist() == [48] * 4


def test_metrics_match_hand_computed_values():
    history = _history([100, 110, 99, 108.9], opens=[100, 100, 110, 99])
    config = EngineConfig(initial_cash=1000, commission=0, slippage=0, whole_lots=False)
    r = _run(history, _script({0: 1.0}), config)
    assert r.equity.tolist() == pytest.approx([1000, 1100, 990, 1089])
    m = summarize(r, r.equity)
    returns = [0.1, -0.1, 0.1]
    mean = sum(returns) / 3
    sd = math.sqrt(sum((x - mean) ** 2 for x in returns) / 2)
    assert m["total_return"] == pytest.approx(0.089)
    assert m["ann_return"] == pytest.approx(1.089 ** (252 / 3) - 1)
    assert m["ann_vol"] == pytest.approx(sd * math.sqrt(252))
    assert m["sharpe"] == pytest.approx(mean / sd * math.sqrt(252))
    assert m["max_drawdown"] == pytest.approx(-0.1)
    assert m["exposure"] == pytest.approx(1.0)
    assert m["annual_turnover"] == pytest.approx(1000 / (4179 / 4) / (3 / 252))
    assert m["trade_count"] == 1 and m["hit_rate"] is None
    # A segment starts from the close before it.
    part = summarize(r, r.equity, since=DAYS[2])
    assert part["total_return"] == pytest.approx(1089 / 1100 - 1)
    assert part["trade_count"] == 0


def test_hit_rate_counts_sales_after_costs():
    history = _history([10, 10, 11, 11, 11, 10], opens=[10, 10, 11, 11, 11, 10])
    r = _run(history, _script({0: 1.0, 1: 0.0, 2: 1.0, 4: 0.0}))
    m = summarize(r, r.equity)
    assert (m["closed_trades"], m["winning_trades"]) == (2, 1)
    assert m["hit_rate"] == 0.5


def test_sharpe_probabilities():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, 500)
    flat = noise - noise.mean()
    assert probabilistic_sharpe(flat) == pytest.approx(0.5)
    good = flat + 0.001
    single = probabilistic_sharpe(good)
    deflated = deflated_sharpe(good, list(rng.normal(0, 0.05, 20)))
    assert single is not None and deflated is not None
    assert single > 0.95 and deflated < single


def test_strategy_parameters_are_validated():
    with pytest.raises(ValueError, match="未知策略"):
        create_strategy("__import__('os')")
    with pytest.raises(ValueError, match="没有参数"):
        create_strategy("ma_cross", {"nope": 1})
    with pytest.raises(ValueError, match="小于长期"):
        create_strategy("ma_cross", {"fast": 60, "slow": 20})
    with pytest.raises(ValueError, match="之间"):
        create_strategy("momentum", {"lookback": 9999})
    with pytest.raises(ValueError, match="整数"):
        create_strategy("momentum", {"lookback": 20.5})
    assert len(parameter_grid("ma_cross")) == 9


@pytest.mark.parametrize(
    "text, symbol, market",
    [
        ("aapl", "AAPL", "US"),
        ("BRK.B", "BRK-B", "US"),
        ("700", "0700.HK", "HK"),
        ("00700", "0700.HK", "HK"),
        ("0700.HK", "0700.HK", "HK"),
        ("^HSI", "^HSI", "HK"),
        ("600519", "600519.SS", "CN"),
        ("sz000001", "000001.SZ", "CN"),
        ("000300", "510300.SS", "CN"),
        ("贵州茅台", "600519.SS", "CN"),
    ],
)
def test_resolve_symbol(text, symbol, market):
    info = resolve_symbol(text)
    assert (info.symbol, info.market.code) == (symbol, market)
