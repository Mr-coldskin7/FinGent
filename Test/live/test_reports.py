from Journal.store import Decision, JournalStore
from Live.config import Holding
from Live.daily import RunReport, run_daily
from Live.reports import daily_brief, sleeve_table, weekly_brief, write_report
from Quant.params import strategy_version
from Test.live.conftest import make_frame
from Test.live.fakes import LAST_DAY, et_evening, make_cfg, make_fetch


async def _run(cfg):
    store = JournalStore(cfg.journal_db)
    report, frames = await run_daily(
        cfg, et_evening(LAST_DAY), fetch=make_fetch(), store=store
    )
    return store, report, frames


async def test_daily_brief_lists_holdings_first(tmp_path):
    cfg = make_cfg(
        tmp_path, universe=("AAA", "BBB"), holdings=[Holding("BBB", 10, 150.0)]
    )
    store, report, frames = await _run(cfg)
    assert report.trading_day is not None
    text = daily_brief(store, cfg, frames, report.trading_day, report)
    assert text.index("BBB") < text.index("AAA")
    assert "我的持仓" in text and "150" in text
    path = write_report(text, cfg, "daily", report.trading_day)
    assert (
        path == cfg.reports_dir / "daily" / f"{report.trading_day}.md"
        and path.read_text() == text
    )


async def test_daily_brief_explains_abort(tmp_path):
    cfg = make_cfg(tmp_path)
    text = daily_brief(
        JournalStore(cfg.journal_db),
        cfg,
        {},
        None,
        RunReport(1, "aborted", None, missing=["AAA"], reason="market_ref missing"),
    )
    assert "aborted" in text and "market_ref missing" in text


async def test_weekly_brief_flags_small_sample(tmp_path):
    cfg = make_cfg(tmp_path)
    store, report, frames = await _run(cfg)
    assert report.trading_day is not None
    text = weekly_brief(store, cfg, frames, report.trading_day)
    assert text.startswith("【样本不足，仅供观察】")
    assert "AAA" in text and "BBB" in text


def test_sleeve_table_marks_breach(tmp_path):
    cfg = make_cfg(tmp_path, universe=("AAA",))
    closes = [100 + 2 * i for i in range(20)] + [
        138 * (1 - 0.02 * i) for i in range(1, 21)
    ]
    df = make_frame(closes)
    store = JournalStore(cfg.journal_db)
    version = strategy_version(cfg.params)
    for strategy in ("quant", "buy_hold"):
        store.record_decision(
            Decision(
                mode="live",
                symbol="AAA",
                trading_day=df.index[0].isoformat(),
                strategy=strategy,
                version=version,
                base_position=1.0,
                target_position=1.0,
                snapshot_id="x",
                decided_at="t",
                payload={"risk": {"rebalance": True, "caps": []}}
                if strategy == "quant"
                else {},
            )
        )
    rows = sleeve_table(store, cfg, {"AAA": df, "SPY": df})
    assert len(rows) == 1 and rows[0]["symbol"] == "AAA"
    assert rows[0]["dd_breach"] is True and rows[0]["quant_max_drawdown"] < -0.20
    assert rows[0]["n_days"] == len(df)


async def test_cli_pipeline_writes_daily_and_weekly(tmp_path):
    from datetime import datetime, timezone

    from Live.daily import main_async

    live = tmp_path / "live.yaml"
    live.write_text(
        f"universe: [AAA]\npaths: {{journal_db: {tmp_path}/j.db, snapshot_dir: {tmp_path}/s, "
        f"reports_dir: {tmp_path}/R}}\n",
        encoding="utf-8",
    )
    sat_morning = datetime(2026, 11, 13, 22, 40, tzinfo=timezone.utc)  # 北京周六 06:40
    report, written = await main_async(
        live, tmp_path / "none.yaml", sat_morning, fetch=make_fetch()
    )
    assert report.status == "ok"
    assert [p.parent.name for p in written] == ["daily", "weekly"] and all(
        p.exists() for p in written
    )


async def test_noop_rerun_keeps_existing_daily_brief(tmp_path):
    from datetime import datetime, timezone

    from Live.daily import main_async

    live = tmp_path / "live.yaml"
    live.write_text(
        f"universe: [AAA]\npaths: {{journal_db: {tmp_path}/j.db, snapshot_dir: {tmp_path}/s, "
        f"reports_dir: {tmp_path}/R}}\n",
        encoding="utf-8",
    )
    now = datetime(2026, 11, 13, 23, 0, tzinfo=timezone.utc)
    _, written = await main_async(live, tmp_path / "none.yaml", now, fetch=make_fetch())
    first = written[0].read_text()
    report, _ = await main_async(live, tmp_path / "none.yaml", now, fetch=make_fetch())
    assert report.status == "noop"
    assert written[0].read_text() == first and "**ok**" in first
