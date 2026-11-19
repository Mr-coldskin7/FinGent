import math

import pandas as pd

from Quant.params import QuantParams, strategy_version
from Quant.signal import base_signal

NAN = math.nan


def _row(close=110.0, ma50=105.0, ma200=100.0, mom126=0.1, mom252=0.2):
    return pd.Series(
        {
            "close": close,
            "ma50": ma50,
            "ma200": ma200,
            "mom126": mom126,
            "mom252": mom252,
        }
    )


def test_all_conditions_met_full_position():
    s = base_signal(_row(), _row(), QuantParams())
    assert s.position == 1.0 and s.score == 1.0 and s.spy_discount_applied is False


def test_spy_below_ma200_halves():
    s = base_signal(_row(), _row(close=90.0), QuantParams())
    assert s.position == 0.5 and s.spy_discount_applied is True


def test_short_history_uses_available_conditions():
    s = base_signal(_row(ma200=NAN, mom252=NAN, mom126=0.05), None, QuantParams())
    assert s.score == 1.0 and s.position == 1.0
    assert s.unavailable == ["close_above_ma200", "ma50_above_ma200", "mom252_positive"]
    assert s.met == ["mom126_positive"] and s.spy_discount_applied is None


def test_no_conditions_available_is_flat():
    s = base_signal(_row(NAN, NAN, NAN, NAN, NAN), None, QuantParams())
    assert s.position == 0.0 and s.score == 0.0


def test_partial_score():
    s = base_signal(_row(mom126=-0.1, mom252=-0.1), None, QuantParams())
    assert s.score == 0.5 and s.position == 0.5


def test_strategy_version_changes_with_params():
    a, b = (
        strategy_version(QuantParams()),
        strategy_version(QuantParams(target_vol=0.3)),
    )
    assert a != b and a.startswith("quant-v1-") and len(a) == 17
    assert a == strategy_version(QuantParams())
