import numpy as np
import pandas as pd

from Quant.params import QuantParams
from Quant.simulator import metrics, simulate
from Test.live.conftest import make_frame

ZERO = QuantParams(fee=0.0, slippage=0.0)


def _three():
    return make_frame([10.5, 11.5, 12.5], opens=[10, 11, 12])


def test_fills_next_open_not_same_close():
    df = _three()
    d1, d2, _ = df.index
    r = simulate(df, {d1: 1.0}, ZERO)
    assert len(r.trades) == 1
    t = r.trades[0]
    assert t["date"] == d2 and t["price"] == 11 and t["side"] == "buy"
    assert r.equity.iloc[0] == 10_000


def test_costs_are_charged():
    df = _three()
    d1 = df.index[0]
    with_cost = simulate(df, {d1: 1.0}, QuantParams())
    no_cost = simulate(df, {d1: 1.0}, ZERO)
    assert abs(with_cost.trades[0]["price"] - 11 * 1.0005) < 1e-9
    assert with_cost.trades[0]["cost"] > 0
    assert with_cost.equity.iloc[1] < no_cost.equity.iloc[1]


def test_buy_and_hold_equity_tracks_price():
    df = _three()
    r = simulate(df, {df.index[0]: 1.0}, ZERO)
    assert abs(r.equity.iloc[2] - 10_000 / 11 * 12.5) < 1e-6
    assert abs(r.position.iloc[2] - 1.0) < 1e-12


def test_partial_target_and_sell():
    df = make_frame([10, 10, 10, 10], opens=[10, 10, 10, 10])
    d = df.index
    r = simulate(df, {d[0]: 1.0, d[1]: 0.25}, ZERO)
    assert [t["side"] for t in r.trades] == ["buy", "sell"]
    assert abs(r.position.iloc[2] - 0.25) < 1e-12


def test_no_targets_is_all_cash():
    df = _three()
    r = simulate(df, {}, QuantParams())
    assert (r.equity == 10_000).all() and r.trades == []


def test_metrics_information_ratio_none_vs_itself():
    s = pd.Series([100, 101, 99, 103, 104.0])
    assert metrics(s, s)["information_ratio"] is None


def test_metrics_max_drawdown():
    s = pd.Series([100, 120, 90, 130.0])
    m = metrics(s, pd.Series([100, 101, 102, 103.0]))
    assert abs(m["max_drawdown"] - (-0.25)) < 1e-12 and m["n_days"] == 4


def test_metrics_short_sample_is_none():
    m = metrics(pd.Series([100.0]), pd.Series([100.0]))
    assert m["sharpe"] is None and m["information_ratio"] is None and m["n_days"] == 1


def test_metrics_beta_of_levered_series():
    rng = np.random.default_rng(1)
    b = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 100)))
    s = pd.Series(100 * np.cumprod(1 + 2 * b.pct_change().fillna(0)))
    m = metrics(s, b)
    assert abs(m["beta"] - 2) < 1e-9 and m["information_ratio"] is not None
