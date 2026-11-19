from Journal.snapshots import read_snapshot, write_snapshot
from Journal.store import Decision, JournalStore


def _d(symbol="AAA", day="2026-11-16", mode="live", strategy="quant", **kw):
    return Decision(
        mode=mode,
        symbol=symbol,
        trading_day=day,
        strategy=strategy,
        version="quant-v1-abcd1234",
        base_position=1.0,
        target_position=0.8,
        snapshot_id="x",
        decided_at="2026-11-17T00:00:00Z",
        **kw,
    )


def test_snapshot_is_content_addressed(tmp_path):
    obj = {"b": 1, "a": [1, 2], "当日": "2026-11-16"}
    a = write_snapshot(obj, tmp_path)
    b = write_snapshot(dict(reversed(list(obj.items()))), tmp_path)
    assert a == b and len(list(tmp_path.rglob("*.json.gz"))) == 1
    assert (tmp_path / a[:2] / f"{a}.json.gz").exists()
    assert read_snapshot(a, tmp_path) == obj


def test_duplicate_decision_is_rejected(tmp_path):
    s = JournalStore(tmp_path / "j.db")
    assert s.record_decision(_d()) is True
    assert s.record_decision(_d()) is False
    assert len(s.decisions("live")) == 1


def test_live_and_backtest_are_isolated(tmp_path):
    s = JournalStore(tmp_path / "j.db")
    s.record_decision(_d())
    s.record_decision(_d(mode="backtest:r1"))
    assert [d.mode for d in s.decisions("live")] == ["live"]
    assert len(s.decisions("backtest:r1")) == 1


def test_unscored_excludes_scored(tmp_path):
    s = JournalStore(tmp_path / "j.db")
    s.record_decision(_d(day="2026-11-13"))
    s.record_decision(_d(day="2026-11-16"))
    s.record_decision(_d(day="2026-11-16", strategy="buy_hold"))
    first = s.decisions("live", strategy="quant")[0]
    assert first.id is not None
    s.record_outcome(
        first.id,
        5,
        {
            "entry_date": "2026-11-16",
            "exit_date": "2026-11-20",
            "stock_return": 0.1,
            "bench_return": 0.05,
            "excess_return": 0.05,
            "vol_norm_excess": 1.0,
        },
    )
    assert len(s.unscored("live", 5)) == 1
    assert len(s.unscored("live", 20)) == 2
    outs = s.outcomes("live")
    assert (
        outs[0]["symbol"] == "AAA"
        and outs[0]["trading_day"] == "2026-11-13"
        and outs[0]["horizon"] == 5
    )


def test_flags_and_payload_roundtrip(tmp_path):
    s = JournalStore(tmp_path / "j.db")
    s.record_decision(
        _d(
            flags=["unavailable:mom252_positive"],
            payload={"risk": {"caps": ["vol_target"]}},
            late=True,
            backfilled=True,
        )
    )
    d = s.decisions("live", symbol="AAA")[0]
    assert d.flags == ["unavailable:mom252_positive"] and d.payload == {
        "risk": {"caps": ["vol_target"]}
    }
    assert d.late is True and d.backfilled is True and d.id is not None


def test_last_trading_day_and_runs(tmp_path):
    s = JournalStore(tmp_path / "j.db")
    assert s.last_trading_day("live", "quant", "quant-v1-abcd1234") is None
    s.record_decision(_d(day="2026-11-13"))
    s.record_decision(_d(day="2026-11-16", symbol="BBB"))
    assert s.last_trading_day("live", "quant", "quant-v1-abcd1234") == "2026-11-16"
    rid = s.start_run("2026-11-17T00:00:00Z")
    s.finish_run(rid, "ok", "2026-11-16", {"decided": ["AAA"]})
    runs = s.runs()
    assert runs[0]["status"] == "ok" and runs[0]["detail"] == {"decided": ["AAA"]}
    assert s.runs(since="2026-11-18") == []
