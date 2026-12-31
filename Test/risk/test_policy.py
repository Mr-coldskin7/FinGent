"""Risk rules an account can set: grading, payment checks, bank checks."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from Risk.assess import grade
from Risk.policy import RULE_VERSION, ActiveRules, Grading, use_rules
from Risk.schemas import AffectedHolding, MarketEvent
from routers.alerts import router as alerts_router
from routers.aml import router as aml_router
from routers.policy import router
from Sentinel.policy import PolicyStore
from Sentinel.schemas import Event, RiskAlert
from Sentinel.store import SentinelStore

URL = "/api/v1/risk/policy"


@pytest.fixture(autouse=True)
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("FINGENT_SENTINEL_DB", str(tmp_path / "s.db"))
    monkeypatch.setenv("FINGENT_AML_DB", str(tmp_path / "a.db"))
    app = FastAPI()
    for r in (router, alerts_router, aml_router):
        app.include_router(r)
    return TestClient(app)


def event(**raw) -> MarketEvent:
    return MarketEvent.model_validate(
        {"event_id": "e", "event_type": "news_event", "symbol": "NVDA", "raw_data": raw}
    )


def holding(weight: float) -> AffectedHolding:
    return AffectedHolding.model_validate(
        {
            "portfolio_id": "p",
            "symbol": "NVDA",
            "relation": "direct",
            "weight": weight,
            "transmission_path": [],
            "impact_note": "",
        }
    )


def test_points_and_lines_decide_the_level():
    votes = {"a": {"vote": "HOLD"}}
    args = (event(sigma_multiple=2.5), votes, "HOLD", [holding(0.10)])
    assert grade(*args)[:2] == ("LOW", 2)
    strict = Grading.model_validate(
        {"direct_weight": [{"at": 0.02, "points": 2}, {"at": 0.08, "points": 4}]}
    )
    assert grade(*args, strict)[:2] == ("HIGH", 5)


def test_role_weights_change_the_share_and_are_named():
    votes = {
        "risk-manager": {"vote": "SELL"},
        "a": {"vote": "BUY"},
        "b": {"vote": "BUY"},
    }
    assert grade(event(), votes, "HOLD", [])[1] == 1
    heavy = Grading(role_weights={"risk-manager": 3, "a": 1})
    assert heavy.role_weights == {"risk-manager": 3}
    _, score, why = grade(event(), votes, "HOLD", [], heavy)
    assert score == 2 and "按角色权重占 60%" in why[0]


def test_no_setting_can_turn_a_failed_analysis_into_low_risk():
    lax = Grading(medium_score=49, high_score=50, strong_sell_is_high=False)
    failed = {"a": {"vote": "HOLD", "error": True}}
    assert grade(event(), failed, "HOLD", [], lax)[0] == "MEDIUM"


@pytest.mark.parametrize(
    "bad",
    [
        {"medium_score": 5, "high_score": 5},
        {"direct_weight": [{"at": 0.2, "points": 1}, {"at": 0.1, "points": 2}]},
        {"direct_weight": [{"at": 0.1, "points": 2}, {"at": 0.2, "points": 1}]},
        {"role_weights": {"a": 0}},
        {"unknown": 1},
    ],
)
def test_contradictory_rules_are_refused(client, bad):
    assert client.put(URL, json={"grading": bad}).status_code == 422
    assert client.get(URL).json()["version"] == 0


def test_every_save_is_a_version_and_belongs_to_one_account(client):
    first = client.put(URL, json={"grading": {"high_score": 6}}).json()
    assert first["version"] == 1 and first["policy"]["grading"]["high_score"] == 6
    # The other parts stay; saving the same again is no new version.
    second = client.put(URL, json={"payments": {"outlier_multiple": 3}}).json()
    assert second["version"] == 2 and second["policy"]["grading"]["high_score"] == 6
    assert client.put(URL, json={"grading": {"high_score": 6}}).json()["version"] == 2
    assert PolicyStore("").active().version == f"{RULE_VERSION} 自定义第 2 版"
    assert PolicyStore("someone").active() == ActiveRules()
    client.put(URL, json={"grading": {}})
    assert PolicyStore("").active().version == RULE_VERSION


def test_payment_rules_preview_then_apply(client):
    def shown():
        rows = client.get("/api/v1/alerts?category=payment&limit=500").json()["alerts"]
        return {a["title"] for a in rows}

    before = shown()
    assert any("首次收款且金额大" in t for t in before)
    change = {"payments": {"new_payee_amount_hkd": 1_000_000}}
    seen = client.post(URL + "/preview", json=change).json()
    assert [(c["before"], c["after"]) for c in seen["changes"]] == [("MEDIUM", None)]
    assert shown() == before  # a preview changes nothing
    client.put(URL, json=change)
    assert len(shown()) == len(before) - 1
    page = client.get("/api/v1/aml/payments").json()
    assert "HK$1,000,000" in str(page["rules"])
    client.put(URL, json={"payments": {}})
    assert shown() == before


def test_a_decision_survives_rules_that_no_longer_flag_the_case(client):
    client.get("/api/v1/alerts")
    alert = next(
        a
        for a in client.get("/api/v1/alerts?category=payment").json()["alerts"]
        if "首次收款且金额大" in a["title"]
    )
    done = client.post(
        f"/api/v1/alerts/{alert['alert_id']}/ignore", json={"reason": "已核实"}
    )
    assert done.status_code == 200, done.text
    client.put(URL, json={"payments": {"new_payee_amount_hkd": 1_000_000}})
    kept = SentinelStore(owner="").get_alert(alert["alert_id"])
    assert kept is not None and kept.status == "ignored"


def test_a_consultation_is_not_thrown_away_by_other_rules(client):
    rows = client.get("/api/v1/alerts?category=payment").json()["alerts"]
    found = next(a for a in rows if "首次收款且金额大" in a["title"])
    store = SentinelStore(owner="")
    alert = store.get_alert(found["alert_id"])
    assert alert is not None
    store.replace_pending_alert(
        alert.model_copy(update={"consulted_at": "2026-12-31T10:00:00+08:00"})
    )
    client.put(URL, json={"payments": {"new_payee_amount_hkd": 1_000_000}})
    rows = client.get("/api/v1/alerts?category=payment").json()["alerts"]
    assert found["alert_id"] in {a["alert_id"] for a in rows}
    # A person can still decide about it.
    done = client.post(f"/api/v1/alerts/{found['alert_id']}/confirm", json={})
    assert done.status_code == 200, done.text


def test_preview_grades_stored_consultations_again(client):
    store = SentinelStore(owner="")
    base = {"symbol": "NVDA", "title": "英伟达"}
    store.save_event(
        Event.model_validate(
            {
                **base,
                "event_id": "e1",
                "event_type": "news_event",
                "occurred_at": "2026-12-01T10:00:00+08:00",
                "detected_at": "2026-12-01T10:00:00+08:00",
                "raw_data": {"sigma_multiple": 3.2},
            }
        )
    )
    store.save_alert(
        RiskAlert.model_validate(
            {
                **base,
                "alert_id": "a1",
                "event_id": "e1",
                "risk_level": "LOW",
                "created_at": "2026-12-01T10:00:00+08:00",
                "risk_score": 2,
                "agent_votes": [{"agent": "a", "vote": "HOLD"}],
            }
        )
    )
    seen = client.post(
        URL + "/preview", json={"grading": {"medium_score": 1, "high_score": 2}}
    ).json()
    assert seen["checked"] == 1
    assert seen["changes"] == [{"title": "英伟达", "before": "LOW", "after": "HIGH"}]


async def test_rules_reach_the_grade_through_the_running_task():
    use_rules(ActiveRules(Grading(medium_score=1, high_score=2), "x"))
    assert grade(event(sigma_multiple=3.1), {"a": {"vote": "HOLD"}}, "HOLD", [])[0] == (
        "HIGH"
    )
