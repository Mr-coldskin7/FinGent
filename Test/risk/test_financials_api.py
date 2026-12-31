"""Financial statements reach the common list with their own checklist, and the page."""

from datetime import date

from fastapi import FastAPI
from fastapi.testclient import TestClient

from routers import financials as api
from Sentinel import runner
from Sentinel.financials import build_snapshot, snapshot_to_event
from Sentinel.flow import flow_steps
from Sentinel.schemas import Event
from Sentinel.store import SentinelStore

AS_OF = date(2026, 12, 31)


def facts() -> dict:
    """A loss after a profit; nothing else can be computed."""

    def row(year: int, value: float) -> dict:
        return {
            "start": f"{year}-09-01",
            "end": f"{year}-11-30",
            "val": value,
            "accn": "0000320187-26-000001",
            "form": "10-Q",
            "filed": "2026-12-30",
        }

    def tag(now: float, before: float) -> dict:
        return {"units": {"USD": [row(2025, before), row(2026, now)]}}

    return {
        "cik": 320187,
        "entityName": "Example",
        "facts": {"us-gaap": {"NetIncomeLoss": tag(-50.0, 40.0)}},
    }


def event() -> Event:
    return snapshot_to_event(
        build_snapshot(facts(), AS_OF, "NKE"), "2026-12-31T09:00:00+08:00"
    )


async def test_the_alert_keeps_the_checklist_and_advice_of_the_statement():
    ev = event()
    alert = await runner.default_rule_analyzer(ev, [], [])
    ids = [i.id for i in alert.human_confirm_items]
    assert ids[0] == "fin_source" and "hc_1" not in ids
    assert alert.action_recommendations == ev.raw_data["action_recommendations"]
    assert "贷后观察名单" in flow_steps(alert, ev, [], private=False)[1]["text"]


def test_the_page_links_a_company_to_its_alert(monkeypatch, tmp_path):
    monkeypatch.setenv("FINGENT_SENTINEL_DB", str(tmp_path / "s.db"))
    ev = event()

    async def fetch(*, symbols, snapshots, **_):
        assert "BA" in symbols
        snapshots.append(build_snapshot(facts(), AS_OF, "NKE"))
        return [ev]

    monkeypatch.setattr(api, "fetch_financial_events", fetch)
    app = FastAPI()
    app.include_router(api.router)
    client = TestClient(app)
    body = client.get("/api/v1/risk/financials").json()
    assert (
        body["watch"]["demo"] is True
        and "不是任何机构的借款人" in body["watch"]["notice"]
    )
    (row,) = body["companies"]
    assert row["alert_id"] is None and row["event"]["event_id"] == ev.event_id

    store = SentinelStore()
    store.save_event(ev)
    alert = runner.aml_rule_alert(ev)
    store.save_alert(alert)
    (row,) = client.get("/api/v1/risk/financials").json()["companies"]
    assert row["alert_id"] == alert.alert_id
    assert store.list_alert_rows()[0]["category"] == "operations"


async def test_the_patrol_reads_statements_only_when_asked(monkeypatch, tmp_path):
    seen = []

    async def fetch(*, symbols, **_):
        seen.append(symbols)
        return [event()]

    async def no_bars(*_, **__):
        return [], [], {}

    monkeypatch.setattr(runner, "fetch_financial_events", fetch)
    monkeypatch.setattr(runner, "fetch_and_detect", no_bars)
    for wanted in (False, True):
        store = SentinelStore(tmp_path / f"{wanted}.db")
        await runner.run_sentinel_cycle(
            store=store,
            target_day=AS_OF,
            enable_financials=wanted,
            dry_run_push=True,
        )
        categories = [r["category"] for r in store.list_alert_rows()]
        assert categories == (["operations"] if wanted else [])
    assert len(seen) == 1 and "WMT" in seen[0]
