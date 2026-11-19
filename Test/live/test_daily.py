from datetime import date, datetime, timedelta, timezone

from Journal.snapshots import read_snapshot
from Journal.store import JournalStore
from Live.daily import run_daily
from Test.live.fakes import DAYS, LAST_DAY, et_evening, make_cfg, make_fetch


async def _run(cfg, now, **kw):
    store = JournalStore(cfg.journal_db)
    report, frames = await run_daily(cfg, now, fetch=make_fetch(**kw), store=store)
    return report, frames, store


async def test_first_run_decides_latest_day_for_both_strategies(tmp_path):
    cfg = make_cfg(tmp_path)
    report, frames, store = await _run(cfg, et_evening(LAST_DAY))
    assert report.status == "ok" and report.trading_day == LAST_DAY.isoformat()
    assert (
        report.decided == ["AAA", "BBB"]
        and report.backfilled == []
        and report.missing == []
    )
    ds = store.decisions("live")
    assert {(d.symbol, d.strategy) for d in ds} == {
        ("AAA", "quant"),
        ("AAA", "buy_hold"),
        ("BBB", "quant"),
        ("BBB", "buy_hold"),
    }
    assert all(
        d.trading_day == LAST_DAY.isoformat() and not d.late and not d.backfilled
        for d in ds
    )
    q = store.decisions("live", symbol="AAA", strategy="quant")[0]
    assert "signal" in q.payload and "risk" in q.payload
    bh = store.decisions("live", symbol="AAA", strategy="buy_hold")[0]
    assert bh.target_position == 1.0 and bh.snapshot_id == q.snapshot_id
    assert store.runs()[-1]["status"] == "ok"
    assert "SPY" in frames and "AAA" in frames


async def test_rerun_is_idempotent(tmp_path):
    cfg = make_cfg(tmp_path)
    await _run(cfg, et_evening(LAST_DAY))
    report, _, store = await _run(cfg, et_evening(LAST_DAY) + timedelta(hours=1))
    assert report.status == "noop" and len(store.decisions("live")) == 4


async def test_no_new_trading_day_is_noop(tmp_path):
    cfg = make_cfg(tmp_path)
    await _run(cfg, et_evening(LAST_DAY))
    sunday = datetime(2026, 11, 15, 22, 30, tzinfo=timezone.utc)
    report, _, store = await _run(cfg, sunday)
    assert report.status == "noop" and len(store.decisions("live")) == 4
    assert [r["status"] for r in store.runs()] == ["ok", "noop"]


async def test_backfill_uses_only_past_bars(tmp_path):
    cfg = make_cfg(tmp_path)
    early = DAYS[-4]
    await _run(cfg, et_evening(early), until=early)
    report, _, store = await _run(cfg, et_evening(LAST_DAY))
    new_days = [d.isoformat() for d in DAYS[-3:]]
    quant = store.decisions("live", symbol="AAA", strategy="quant")
    assert [d.trading_day for d in quant] == [early.isoformat(), *new_days]
    assert report.backfilled == new_days[:2]
    for d in quant[1:]:
        assert d.backfilled is (d.trading_day != LAST_DAY.isoformat())
        snap = read_snapshot(d.snapshot_id, cfg.snapshot_dir)
        assert max(b["date"] for b in snap["bars"]) == d.trading_day
        assert snap["spy"]["date"] == d.trading_day


async def test_backfill_is_capped(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg.backfill_max_days = 2
    early = DAYS[-6]
    await _run(cfg, et_evening(early), until=early)
    await _run(cfg, et_evening(LAST_DAY))
    days = [
        d.trading_day
        for d in JournalStore(cfg.journal_db).decisions(
            "live", symbol="AAA", strategy="quant"
        )
    ]
    assert days == [early.isoformat(), DAYS[-2].isoformat(), DAYS[-1].isoformat()]


async def test_one_symbol_failing_does_not_block_others(tmp_path):
    cfg = make_cfg(tmp_path)
    report, _, store = await _run(cfg, et_evening(LAST_DAY), fail={"BBB"})
    assert (
        report.status == "ok"
        and report.missing == ["BBB"]
        and report.decided == ["AAA"]
    )
    assert {d.symbol for d in store.decisions("live")} == {"AAA"}


async def test_spy_missing_aborts_run(tmp_path):
    cfg = make_cfg(tmp_path)
    report, _, store = await _run(cfg, et_evening(LAST_DAY), fail={"SPY"})
    assert report.status == "aborted" and store.decisions("live") == []
    run = store.runs()[-1]
    assert (
        run["status"] == "aborted" and run["detail"]["reason"] == "market_ref missing"
    )
    report2, _, _ = await _run(cfg, et_evening(LAST_DAY))
    assert report2.status == "ok"


async def test_late_flag(tmp_path):
    # 周五收盘 → 北京周六 06:30 = 周五 22:30 UTC；+3h = 周六 01:30 UTC
    cfg = make_cfg(tmp_path)
    _, _, store = await _run(cfg, datetime(2026, 11, 14, 2, 0, tzinfo=timezone.utc))
    assert all(d.late for d in store.decisions("live"))
    cfg2 = make_cfg(tmp_path / "b")
    _, _, store2 = await _run(cfg2, datetime(2026, 11, 14, 1, 0, tzinfo=timezone.utc))
    assert not any(d.late for d in store2.decisions("live"))


async def test_unfinished_bar_not_decided(tmp_path):
    cfg = make_cfg(tmp_path)
    midday = datetime(2026, 11, 13, 18, 0, tzinfo=timezone.utc)  # 美东 13:00
    report, _, _ = await _run(cfg, midday)
    assert report.trading_day == DAYS[-2].isoformat()


async def test_quant_sleeve_state_carries_over(tmp_path):
    cfg = make_cfg(tmp_path)
    early = DAYS[-4]
    await _run(cfg, et_evening(early), until=early)
    await _run(cfg, et_evening(LAST_DAY))
    quant = JournalStore(cfg.journal_db).decisions(
        "live", symbol="AAA", strategy="quant"
    )
    first, later = quant[0], quant[1:]
    assert first.payload["sleeve"]["current_position"] == 0.0
    if first.payload["risk"]["rebalance"] and first.target_position > 0:
        assert later[1].payload["sleeve"]["current_position"] > 0
    assert date.fromisoformat(later[-1].trading_day) == LAST_DAY


async def test_lookback_extends_to_cover_live_history(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg.lookback_days = 30
    early = DAYS[-200]
    await _run(cfg, et_evening(early), until=early)
    starts = []
    base = make_fetch()

    async def fetch(sym, start, end):
        starts.append(start)
        return await base(sym, start, end)

    store = JournalStore(cfg.journal_db)
    await run_daily(cfg, et_evening(LAST_DAY), fetch=fetch, store=store)
    assert min(starts) <= early - timedelta(days=30)
