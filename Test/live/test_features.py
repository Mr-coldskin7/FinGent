import math

import numpy as np
import pandas as pd

from Quant.features import compute_features
from Test.live.conftest import make_frame


def test_rsi_matches_wilder_reference():
    closes = [
        44.34,
        44.09,
        44.15,
        43.61,
        44.33,
        44.83,
        45.10,
        45.42,
        45.84,
        46.08,
        45.89,
        46.03,
        45.61,
        46.28,
        46.28,
    ]
    f = compute_features(make_frame(closes))
    assert f["rsi14"].iloc[:14].isna().all()
    assert abs(f["rsi14"].iloc[14] - 70.5) < 1.0


def test_rsi_all_gains_is_100():
    f = compute_features(make_frame(np.arange(1, 31, dtype=float)))
    assert f["rsi14"].iloc[-1] == 100


def test_features_never_look_ahead():
    rng = np.random.default_rng(0)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 300)))
    df = make_frame(closes, volume=rng.uniform(1e5, 2e5, 300))
    part = compute_features(df.iloc[:200]).iloc[-1]
    full = compute_features(df).iloc[199]
    pd.testing.assert_series_equal(part, full, check_names=False)


def test_vol20_annualized():
    closes = [100.0]
    for i in range(59):
        closes.append(closes[-1] * (1.01 if i % 2 == 0 else 0.99))
    f = compute_features(make_frame(closes))
    expected = 0.01 * math.sqrt(252)
    assert abs(f["vol20"].iloc[-1] / expected - 1) < 0.05


def test_feature_columns():
    f = compute_features(make_frame(np.linspace(10, 20, 30)))
    assert list(f.columns) == [
        "close",
        "rsi14",
        "ma20",
        "ma50",
        "ma200",
        "vol20",
        "mom126",
        "mom252",
        "dd252",
        "vol_ratio",
    ]
    assert f["ma200"].isna().all()
