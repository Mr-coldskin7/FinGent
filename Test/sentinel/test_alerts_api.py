"""测试全天候哨兵 4 个预警 HTTP API（列表 / 详情 / 确认 / 忽略）。"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from routers.alerts import router as sentinel_alerts_router
from Sentinel.schemas import (
    AffectedHolding,
    Event,
    HumanConfirmItem,
    PushLog,
    RiskAlert,
)
from Sentinel.store import SentinelStore


def _build_test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(sentinel_alerts_router)
    return app


def _seed_store(db_path: Path) -> SentinelStore:
    store = SentinelStore(db_path)
    ev = Event(
        event_id="evt_20240410_NVDA_anomaly",
        event_type="price_volume_anomaly",
        symbol="NVDA",
        title="NVDA 放量破位",
        summary="单日 -4.8%，2.3σ",
        occurred_at="2024-04-10T20:35:00+08:00",
        detected_at="2024-04-10T20:36:00+08:00",
        raw_data={"trading_day": "2024-04-10", "triggers": ["volatility_2sigma"]},
    )
    al = RiskAlert(
        alert_id="alt_20240410_NVDA_001",
        event_id=ev.event_id,
        symbol="NVDA",
        title="NVDA 高风险提示",
        risk_level="HIGH",
        confidence=0.86,
        created_at="2024-04-10T20:37:00+08:00",
        affected_holdings=[
            AffectedHolding(
                portfolio_id="pf_tech_growth",
                portfolio_name="北美科技成长组合",
                symbol="NVDA",
                relation="direct",
                weight=0.14,
            )
        ],
        impact_analysis="宏观利率与量价破位共振",
        action_recommendations=["复核组合半导体敞口"],
        human_confirm_items=[
            HumanConfirmItem(id="hc_1", reason_type="high_risk", text="核实 8-K 公告"),
            HumanConfirmItem(
                id="hc_2", reason_type="agent_disagreement", text="确认仓位上限"
            ),
        ],
    )
    pl = PushLog(
        push_id="push_alt_20240410_NVDA_001_feishu",
        alert_id=al.alert_id,
        channel="feishu",
        risk_level="HIGH",
        sent_at="2024-04-10T20:37:52+08:00",
        status="sent",
        title="【HIGH 风险预警】NVDA",
    )
    store.save_event(ev)
    store.save_alert(al)
    store.record_push_log(pl)
    return store


def test_alerts_api_list_detail_confirm_and_ignore(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "api_sentinel.db"
    _seed_store(db_path)
    monkeypatch.setenv("FINGENT_SENTINEL_DB", str(db_path))

    client = TestClient(_build_test_app(), client=("127.0.0.1", 50000))

    # 1. 列表与筛选
    # The simulated bank cases are in the same list, so ask for this stock only.
    res = client.get("/api/v1/alerts", params={"risk_level": "HIGH", "symbol": "NVDA"})
    assert res.status_code == 200
    body = res.json()
    assert body["success"] is True
    assert body["total"] == 1
    assert body["counts"]["HIGH"] == 1
    assert body["alerts"][0]["alert_id"] == "alt_20240410_NVDA_001"

    # 2. 详情（含 event 与 push_logs）
    res_detail = client.get("/api/v1/alerts/alt_20240410_NVDA_001")
    assert res_detail.status_code == 200
    detail = res_detail.json()
    assert detail["alert"]["symbol"] == "NVDA"
    assert detail["event"]["event_id"] == "evt_20240410_NVDA_anomaly"
    assert len(detail["push_logs"]) == 1

    # 不存在返回 404
    assert client.get("/api/v1/alerts/not_exist").status_code == 404

    # 3. 人工确认
    res_confirm = client.post(
        "/api/v1/alerts/alt_20240410_NVDA_001/confirm",
        json={
            "checked_item_ids": ["hc_1", "hc_2"],
            "operator": "李风控",
            "note": "已安排压力测试",
        },
    )
    assert res_confirm.status_code == 200
    confirmed = res_confirm.json()["alert"]
    assert confirmed["status"] == "confirmed"
    assert all(item["checked"] for item in confirmed["human_confirm_items"])
    assert confirmed["resolution"]["operator"] == "李风控"

    # 4. 忽略接口
    res_ignore = client.post(
        "/api/v1/alerts/alt_20240410_NVDA_001/ignore",
        json={"reason": "重复测试样本", "operator": "李风控"},
    )
    assert res_ignore.status_code == 200
    ignored = res_ignore.json()["alert"]
    assert ignored["status"] == "ignored"
    assert ignored["resolution"]["reason"] == "重复测试样本"

    assert (
        client.post("/api/v1/alerts/not_exist/ignore", json={"reason": "x"}).status_code
        == 404
    )

    handled = client.get("/api/v1/alerts", params={"status": "handled"}).json()
    assert {a["status"] for a in handled["alerts"]} <= {"confirmed", "ignored"}
    assert "alt_20240410_NVDA_001" in [a["alert_id"] for a in handled["alerts"]]
    left = client.get("/api/v1/alerts", params={"status": "pending"}).json()["alerts"]
    every = client.get("/api/v1/alerts").json()["alerts"]
    assert len(left) + len(handled["alerts"]) == len(every)

    # 5. 哨兵状态概览接口
    res_status = client.get("/api/v1/sentinel/status")
    assert res_status.status_code == 200
    st = res_status.json()
    assert st["success"] is True
    assert st["portfolio_count"] == 2
    assert "NVDA" in st["monitored_symbols"]
    assert st["alert_counts"]["ignored"] == 1
