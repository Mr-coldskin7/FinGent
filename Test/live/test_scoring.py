import math

from Data.outcome import compute_outcome
from Journal.store import JournalStore
from Live.daily import run_daily
from Live.scoring import score_matured, vol_normalized
from Test.live.fakes import DAYS, LAST_DAY, SERIES, et_evening, make_cfg, make_fetch


async def _decide_at(cfg, day):
    store = JournalStore(cfg.journal_db)
    await run_daily(cfg, et_evening(day), fetch=make_fetch(until=day), store=store)
    return store


async def test_scores_only_matured_horizons(tmp_path):
    cfg = make_cfg(tmp_path, universe=("AAA",))
    store = await _decide_at(cfg, DAYS[-11])
    calls = []
    n = await score_matured(store, cfg, make_fetch(calls=calls), LAST_DAY)
    assert n == 1
    outs = store.outcomes("live")
    assert [(o["horizon"], o["strategy"]) for o in outs] == [(5, "quant")]
    expected = compute_outcome(SERIES["AAA"], SERIES["^GSPC"], DAYS[-11], 5)
    assert expected is not None
    assert math.isclose(outs[0]["excess_return"], expected["excess_return"])
    assert outs[0]["vol_norm_excess"] is not None
    assert sorted(calls) == ["AAA", "^GSPC"]
    # 再跑一次：5 日已打分，20 日仍未到期
    assert await score_matured(store, cfg, make_fetch(), LAST_DAY) == 0


def test_vol_normalized_excess():
    v = vol_normalized(0.02, 0.4, 5)
    assert v is not None
    assert math.isclose(v, 0.02 / (0.4 * math.sqrt(5 / 252)))
    assert vol_normalized(0.02, None, 5) is None
    assert vol_normalized(0.02, 0.0, 5) is None


async def test_buy_hold_is_not_scored(tmp_path):
    cfg = make_cfg(tmp_path, universe=("AAA",))
    store = await _decide_at(cfg, DAYS[-25])
    assert await score_matured(store, cfg, make_fetch(), LAST_DAY) == 2
    assert {o["strategy"] for o in store.outcomes("live")} == {"quant"}


async def test_fetch_failure_leaves_unscored(tmp_path):
    cfg = make_cfg(tmp_path, universe=("AAA",))
    store = await _decide_at(cfg, DAYS[-25])
    assert await score_matured(store, cfg, make_fetch(fail={"^GSPC"}), LAST_DAY) == 0
    assert len(store.unscored("live", 5)) == 1
