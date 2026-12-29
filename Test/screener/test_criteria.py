import pytest
from pydantic import ValidationError

from Screener.criteria import PRESETS, ScreenCriteria
from Screener.universe import load_universe, select_stocks


def test_universe_is_well_formed():
    stocks = load_universe().stocks
    assert len({s.symbol for s in stocks}) == len(stocks)
    assert 40 <= len(select_stocks("US")) <= 60
    assert all(s.symbol.endswith(".HK") for s in select_stocks("HK"))
    known = set(load_universe().sectors)
    assert all(known >= set(v) for v in load_universe().sector_aliases.values())


def test_preset_weights_sum_to_one():
    for name, p in PRESETS.items():
        assert sum(f.weight for f in p.factors) == pytest.approx(1), name


@pytest.mark.parametrize(
    "bad",
    [
        {"limit": 0},
        {"limit": 11},
        {"preset": "yolo"},
        {"market": "CN"},
        {"sectors": ["不存在"]},
        {"filters": {"pe": {"max": 15}}},
        {"filters": {"vol20": {"max": 30}}},  # percent written as a whole number
        {"filters": {"rsi14": {}}},
        {"filters": {"rsi14": {"min": 60, "max": 40}}},
        {"symbols": ["NVDA"]},  # the model cannot smuggle tickers in
    ],
)
def test_invalid_criteria_rejected(bad):
    with pytest.raises(ValidationError):
        ScreenCriteria.model_validate(bad)


def test_aliases_and_names_are_normalised():
    c = ScreenCriteria(sectors=["芯片", "ai"], exclude=["英伟达", " amd "])
    assert c.sectors == ["半导体", "软件与互联网"]
    assert c.exclude == ["AMD", "NVDA"]
