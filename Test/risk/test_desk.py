"""Live desk: steps arrive while the run is going, and the result lands in the alert store."""

import asyncio
import json
from datetime import date, timedelta

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from Risk import desk
from Risk.transcript import Recorder, bind_recorder, record
from Sentinel.detector import detect_anomalies_batch
from Sentinel.store import SentinelStore

EVENT = {
    "event_id": "evt_20261228_NVDA_anomaly",
    "event_type": "price_volume_anomaly",
    "symbol": "NVDA",
    "raw_data": {"trading_day": "2026-12-28"},
}
ALERT = {
    "alert_id": "alt_20261228_NVDA_001",
    "event_id": EVENT["event_id"],
    "symbol": "NVDA",
    "title": "英伟达大跌",
    "risk_level": "HIGH",
    "created_at": "2026-12-29T10:00:00+08:00",
    "human_confirm_items": [{"id": "hc_1", "text": "核对仓位"}],
    "evidence": [
        {"id": "E1", "title": "行情", "source_type": "x", "published_at": None}
    ],
    "risk_score": 5,
}


async def fake_run(*_args, event, portfolios, **_kwargs):
    assert portfolios, "the sentinel portfolios must reach the consultation"
    rec = Recorder()
    with bind_recorder(rec):
        record("stage", stage="agent_start", agent="risk-manager")
        record("tool_start", agent="risk-manager", tool="get_stock_price", input="x")
        record("tool_start", agent="risk-manager", tool="read_file", input="/Users/me")
        record(
            "tool_end",
            agent="risk-manager",
            tool="get_stock_price",
            output="读取 /Users/me/secret.txt 收盘 141",
        )
    return {
        "risk_alert": json.loads(json.dumps(ALERT)),
        "event": event.model_dump(mode="json"),
        "transcript": rec.steps,
    }


@pytest.fixture(autouse=True)
def database(tmp_path, monkeypatch):
    monkeypatch.setenv("FINGENT_SENTINEL_DB", str(tmp_path / "s.db"))


def messages(run=fake_run, event=EVENT):
    app = FastAPI()
    app.include_router(desk.build_router(run))
    r = TestClient(app).post("/api/v1/risk/stream", json={"event": event})
    return [json.loads(x[5:]) for x in r.text.splitlines() if x.startswith("data:")]


def test_stream_shows_real_steps_and_saves():
    got = messages()
    assert [m["type"] for m in got] == ["stage", "tool", "steps", "result"]
    assert got[1]["title"] == "检索行情"
    assert "/Users/" not in json.dumps(got) and "141" in got[2]["steps"][0]["detail"]
    detail = SentinelStore().get_alert_detail(got[-1]["alert_id"])
    assert detail and detail["event"].event_id == EVENT["event_id"]
    assert detail["alert"].model_dump()["risk_score"] == 5


def test_rerun_replaces_a_pending_alert_but_never_a_reviewed_one():
    first, second = messages()[-1]["alert_id"], messages()[-1]["alert_id"]
    store = SentinelStore()
    assert first == second and len(store.list_alerts()) == 1
    store.confirm_alert(first, checked_item_ids=["hc_1"])
    third = messages()[-1]["alert_id"]
    assert third == f"{first}_2"
    kept = store.get_alert(first)
    assert kept and kept.status == "confirmed"


def test_plain_text_events_get_their_own_alerts():
    ids = {messages(event=t)[-1]["alert_id"] for t in ("台积电下调开支", "苹果被罚")}
    assert len(ids) == 2


async def test_steps_arrive_before_the_run_ends():
    release = asyncio.Event()

    async def slow(*a, **kw):
        out = await fake_run(*a, **kw)
        await release.wait()
        return out

    req = desk.LiveRequest.model_validate({"event": EVENT}).risk_request()
    it = desk.stream(req, slow)
    first = await asyncio.wait_for(anext(it), 2)
    assert first["type"] == "stage" and not release.is_set()
    release.set()
    assert [m["type"] async for m in it][-1] == "result"


def test_failure_is_reported():
    async def broken(*a, **kw):
        raise RuntimeError("模型不可用")

    got = messages(broken)
    assert got[-1]["type"] == "error" and "模型不可用" in got[-1]["error"]


async def test_scan_lists_alarms_first_and_quiet_holdings_too(monkeypatch):
    days = [date(2026, 11, 1) + timedelta(days=i) for i in range(40)]

    def frame(last):
        close = [100 + i % 2 for i in range(39)] + [last]
        cols = {k: close for k in ("open", "high", "low", "close")}
        return pd.DataFrame({**cols, "volume": 1000.0}, index=days)

    frames = {"MSFT": frame(101.0), "NVDA": frame(80.0)}

    async def fetched(_symbols):
        return detect_anomalies_batch(frames), ["AMD"], frames

    monkeypatch.setattr(desk, "fetch_and_detect", fetched)
    out = await desk.scan()
    nvda, msft = out["holdings"]
    assert nvda["symbol"] == "NVDA" and "volatility_2sigma" in nvda["triggers"]
    assert msft["triggers"] == [] and "未触发" in msft["event"]["summary"]
    assert out["failed"] == ["AMD"]
