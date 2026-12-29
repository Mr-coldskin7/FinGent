from datetime import date, datetime, timedelta, timezone

from Live.collect import bars_to_frame, collect, drop_unfinished


def _bars(days):
    return [
        {"date": d, "open": 1.0, "close": 1.0, "high": 1.0, "low": 1.0, "volume": 10.0}
        for d in days
    ]


def test_drops_unfinished_session_bar():
    df = bars_to_frame(_bars([date(2026, 11, 13), date(2026, 11, 16)]))
    during = drop_unfinished(df, datetime(2026, 11, 16, 18, 0, tzinfo=timezone.utc))
    after = drop_unfinished(df, datetime(2026, 11, 16, 21, 30, tzinfo=timezone.utc))
    assert list(during.index) == [date(2026, 11, 13)]
    assert list(after.index) == [date(2026, 11, 13), date(2026, 11, 16)]


def test_bars_to_frame_sorted_and_tolerates_missing_volume():
    df = bars_to_frame(
        [
            {"date": date(2026, 1, 3), "open": 2, "close": 2},
            {"date": date(2026, 1, 2), "open": 1, "close": 1, "volume": None},
        ]
    )
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert list(df.index) == [date(2026, 1, 2), date(2026, 1, 3)]


async def test_failed_symbol_reported():
    async def fetch(sym, start, end):
        if sym == "BAD":
            return []
        if sym == "BOOM":
            raise RuntimeError("net")
        return _bars([date(2026, 11, 13)])

    frames, failed = await collect(
        ["AAA", "BAD", "BOOM", "CCC"],
        datetime(2026, 11, 16, 22, tzinfo=timezone.utc),
        30,
        fetch,
    )
    assert failed == ["BAD", "BOOM"] and list(frames) == ["AAA", "CCC"]


async def test_one_dropped_request_is_retried(monkeypatch):
    import Live.collect as mod

    monkeypatch.setattr(mod, "_RETRY_WAIT_S", 0)
    seen: list[str] = []

    async def flaky(symbol, _start, end, _timeout=15.0):
        seen.append(symbol)
        if symbol == "GONE" or seen.count(symbol) == 1:
            return []
        day = end - timedelta(days=5)
        return [dict(date=day, open=1, high=1, low=1, close=1, volume=1)]

    now = datetime(2026, 12, 30, 12, tzinfo=timezone.utc)
    frames, failed = await collect(["AAA", "GONE"], now, 30, flaky)
    assert list(frames) == ["AAA"] and failed == ["GONE"]
    assert seen.count("GONE") == 2
