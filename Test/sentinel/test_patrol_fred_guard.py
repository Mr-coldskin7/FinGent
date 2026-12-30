"""The patrol passes the release day on, so last month's FRED value is not reported."""

from datetime import date, datetime, timezone
from pathlib import Path

import yaml

from Sentinel import runner
from Sentinel.store import SentinelStore


async def test_patrol_asks_fred_for_the_release_day(monkeypatch, tmp_path: Path):
    calendar = tmp_path / "calendar.yaml"
    calendar.write_text(
        yaml.safe_dump(
            {
                "events": [
                    {
                        "macro_id": "US_CPI_20261210",
                        "category": "CPI",
                        "title": "CPI",
                        "release_date": "2026-12-10",
                        "release_time_bj": "2026-12-10T21:30:00+08:00",
                        "actual": None,
                        "fred_series": "CPIAUCSL",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    asked: list[tuple[str, date]] = []

    async def not_out_yet(series: str, day: date) -> float | None:
        asked.append((series, day))
        return None

    async def no_bars(*_args, **_kwargs):
        return []

    monkeypatch.setattr(runner, "default_fred_for_release", not_out_yet)
    store = SentinelStore(tmp_path / "sentinel.db")
    await runner.run_sentinel_cycle(
        store=store,
        now_utc=datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc),
        fetch=no_bars,
        enable_macro=True,
        macro_calendar_path=calendar,
        dry_run_push=True,
    )

    assert asked == [("CPIAUCSL", date(2026, 12, 10))]
    events = [e for e in store.list_events() if e.event_type == "macro_event"]
    assert [e.raw_data["phase"] for e in events] == ["pending_actual"]
