"""Publication precision, first observations and per-channel delivery times."""

import json
from datetime import date, datetime
from unittest.mock import AsyncMock, Mock

from scripts import export_live_monitor as monitor
from Sentinel import detector, notifier
from Sentinel.export_replay import build_timeline
from Sentinel.schemas import Event, RiskAlert
from Sentinel.sec_8k import fetch_8k_events
from Sentinel.store import SentinelStore

NOW = "2026-04-15T15:00:00+08:00"


def alert() -> RiskAlert:
    return RiskAlert(
        alert_id="demo", event_id="event", risk_level="HIGH", created_at=NOW
    )


async def test_sec_timestamp_and_missing_precision():
    recent = {
        "form": ["8-K", "8-K"],
        "filingDate": ["2026-04-15"] * 2,
        "accessionNumber": ["a", "b"],
        "acceptanceDateTime": ["2026-04-15T06:15:00Z", ""],
    }
    events, failed = await fetch_8k_events(
        ["NVDA"],
        target_day=date(2026, 4, 15),
        detected_at=NOW,
        fetcher=AsyncMock(return_value={"filings": {"recent": recent}}),
    )
    assert not failed
    precise, day_only = events
    assert precise.occurred_at == "2026-04-15T14:15:00+08:00"
    assert day_only.occurred_at == "2026-04-15"
    assert day_only.raw_data["latency_eligible"] is False
    # These two observations sort differently by wall time and actual time.
    day_only.detected_at = "2026-04-15T07:00:00Z"
    timeline = build_timeline(events=events, alerts=[], push_logs=[])
    assert [row.timestamp for row in timeline] == [
        precise.occurred_at,
        day_only.detected_at,
    ]


async def test_monitor_day_only_has_no_latency_even_after_cached_delivery(tmp_path):
    event = Event(
        event_id="event",
        event_type="filing_event",
        occurred_at="2026-04-15",
        detected_at=NOW,
        raw_data={"time_precision": "day", "latency_eligible": False},
    )
    row = monitor.public_alert(event, alert(), None)
    data = {
        "schema_version": "1.0",
        "is_fallback_replay": False,
        "disclaimer": monitor.DISCLAIMER,
        "last_checked_at": NOW,
        "alerts": [row],
        "sources": monitor.offline_sources(),
        "summary": {
            "total_alerts": 1,
            "counts_by_level": monitor.counts([row]),
            "sources_total": len(monitor.SOURCES),
            "sources_ok": 0,
        },
    }
    state = tmp_path / "sent.json"
    state.write_text(
        json.dumps({"demo": {"detected_at": NOW, "pushed_at": NOW}}), encoding="utf-8"
    )
    monitor.audit_monitor(data)
    await monitor.push_new_high(data, [alert()], state)
    assert row["timestamps"]["occurred_at"] == "2026-04-15"
    assert row["timestamps"]["discovery_delay_sec"] is None
    assert row["timestamps"]["pushed_at"] == NOW


async def test_daily_observation_after_collection(monkeypatch):
    clock = Mock()
    start = datetime.fromisoformat("2026-04-15T14:59:53+08:00")
    clock.now.return_value = start

    async def collect(*args):
        clock.now.return_value = datetime.fromisoformat(NOW)
        return {}, []

    detect = Mock(return_value=[])
    monkeypatch.setattr(detector, "collect", collect)
    monkeypatch.setattr(detector, "datetime", clock)
    monkeypatch.setattr(detector, "detect_anomalies_batch", detect)
    await detector.fetch_and_detect(["NVDA"])
    assert detect.call_args.kwargs["detected_at"] == NOW
    await detector.fetch_and_detect(["NVDA"], now_utc=start)
    assert detect.call_args.kwargs["detected_at"] == start.isoformat()


async def test_dry_run_never_counts_as_delivery(tmp_path):
    db = SentinelStore(tmp_path / "push.db")
    sender = AsyncMock(return_value=(True, None))
    for dry in (True, True, False, False):
        await notifier.notify_alert(
            alert(),
            db,
            feishu_url="mock",
            wecom_url="",
            ilink_bridge_path="",
            dry_run=dry,
            sender=sender,
            now_iso=NOW,
        )
    assert sender.await_count == 1
    logs = db.list_push_logs()
    assert [(p.channel, p.status) for p in logs] == [
        ("dry_run", "dry_run"),
        ("feishu", "sent"),
    ]
    assert all(p.sent_at == NOW for p in logs)


async def test_preview_all_and_ilink_use_separate_keys(tmp_path, monkeypatch):
    db = SentinelStore(tmp_path / "push.db")
    clock = Mock()
    clock.now.return_value = datetime.fromisoformat(NOW)
    times = iter(["15:01", "15:02", "15:03"])

    async def send(*args):
        clock.now.return_value = datetime.fromisoformat(
            f"2026-04-15T{next(times)}:00+08:00"
        )
        return True, None

    monkeypatch.setattr(notifier, "datetime", clock)
    monkeypatch.setattr(notifier, "push_ilink", send)

    async def run(dry):
        return await notifier.notify_alert(
            alert(),
            db,
            feishu_url="mock",
            wecom_url="mock",
            ilink_bridge_path=tmp_path / "mock",
            dry_run=dry,
            preview_all=True,
            sender=send,
        )

    previews = await run(True)
    assert await run(True) == []
    actual = await run(False)
    assert await run(False) == []
    assert [p.channel for p in previews] == ["feishu", "wecom", "wecom"]
    assert previews[-1].push_id.endswith("_ilink")
    assert all(p.status == "dry_run" and p.sent_at == NOW for p in previews)
    assert [p.sent_at[11:16] for p in actual] == ["15:01", "15:02", "15:03"]
    assert all(p.status == "sent" for p in actual)
    assert len({p.push_id for p in db.list_push_logs()}) == 6


async def test_resolved_alert_is_not_resent():
    reviewed = alert()
    reviewed.status = "confirmed"
    assert await notifier.notify_alert(reviewed, dry_run=True) == []
