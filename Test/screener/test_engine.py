from datetime import date

import pytest

from RAG.point_in_time import bind_as_of, reset_as_of
from Screener.criteria import PRESETS, Preset, Range, ScreenCriteria
from Screener.engine import SURVIVORSHIP_NOTE, screen
from Test.screener.conftest import LAST_DAY, NOW, FakeFetch


@pytest.mark.parametrize("preset", list(PRESETS))
async def test_required_rules_hold_for_every_candidate(preset: Preset):
    r = await screen(ScreenCriteria(preset=preset, limit=10), FakeFetch(), NOW)
    assert r.universe_size == r.evaluated
    for c in r.candidates:
        assert c.reasons and 0 <= c.score <= 100 and c.as_of == LAST_DAY
        for rule in PRESETS[preset].rules:
            if rule.required:
                assert rule.met(c.metrics[rule.feature])
    assert [c.score for c in r.candidates] == sorted(
        (c.score for c in r.candidates), reverse=True
    )


async def test_risk_watch_and_low_volatility_rank_opposite_ends():
    risky = await screen(
        ScreenCriteria(preset="high_risk_watch", limit=10), FakeFetch(), NOW
    )
    calm = await screen(
        ScreenCriteria(preset="low_volatility", limit=10), FakeFetch(), NOW
    )
    assert not set(risky.symbols) & set(calm.symbols)
    assert (risky.candidates[0].metrics["vol20"] or 0) > (
        calm.candidates[0].metrics["vol20"] or 0
    )


async def test_filters_sort_sector_exclude():
    r = await screen(
        ScreenCriteria(
            preset="low_volatility",
            sectors=["半导体"],
            exclude=["NVDA"],
            filters={"mom126": Range(min=0.1)},
            sort_by="mom252",
            limit=10,
        ),
        FakeFetch(),
        NOW,
    )
    assert r.candidates and "NVDA" not in r.symbols
    assert {c.sector for c in r.candidates} == {"半导体"}
    assert all((c.metrics["mom126"] or 0) >= 0.1 for c in r.candidates)
    order = [c.metrics["mom252"] or 0 for c in r.candidates]
    assert order == sorted(order, reverse=True)


async def test_no_look_ahead_even_if_provider_leaks_future_bars():
    criteria = ScreenCriteria(as_of=date(2026, 9, 1), limit=10)
    honest = await screen(criteria, FakeFetch(), NOW)
    leaky = await screen(criteria, FakeFetch(leak=True), NOW)
    assert honest.candidates == leaky.candidates
    assert honest.as_of == date(2026, 9, 1)
    assert SURVIVORSHIP_NOTE in honest.notes


async def test_bound_backtest_date_overrides_request():
    token = bind_as_of("2026-06-01")
    try:
        r = await screen(ScreenCriteria(as_of=date(2026, 9, 1)), FakeFetch(), NOW)
    finally:
        reset_as_of(token)
    assert r.as_of == date(2026, 6, 1)


async def test_future_as_of_means_latest():
    r = await screen(ScreenCriteria(as_of=date(2027, 1, 1)), FakeFetch(leak=True), NOW)
    assert r.as_of == LAST_DAY and r.notes == []


async def test_symbols_without_usable_data_are_reported():
    fetch = FakeFetch(fail=("NVDA",), short=("AMD",), stale=("MU",))
    r = await screen(ScreenCriteria(limit=10), fetch, NOW)
    assert (r.missing, r.short_history, r.stale) == (["NVDA"], ["AMD"], ["MU"])
    assert r.evaluated == r.universe_size - 3
    assert not {"NVDA", "AMD", "MU"} & set(r.symbols)


async def test_deterministic_and_cached_but_failures_are_retried():
    fetch = FakeFetch(fail=("NVDA",))
    a = await screen(ScreenCriteria(), fetch, NOW)
    first = len(fetch.calls)
    b = await screen(ScreenCriteria(), fetch, NOW)
    assert a == b
    assert set(fetch.calls[first:]) == {"NVDA"}
