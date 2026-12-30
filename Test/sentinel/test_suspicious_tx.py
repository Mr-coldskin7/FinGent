"""测试银行反洗钱（AML）可疑交易监测模块与独立 HTTP API（全量模拟数据）。"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from routers.aml import router as aml_router
from Sentinel.suspicious_tx import (
    AML_SOURCE_NAME,
    AmlReviewStore,
    BankTransaction,
    TxChannel,
    TxDirection,
    case_to_event_dict,
    detect_suspicious_cases,
    detect_suspicious_events,
    get_simulated_transactions,
)


def _tx(
    tx_id: str,
    *,
    account_id: str = "SIM-HK-9001",
    account_name: str = "模拟测试账户",
    counterparty: str = "SIM-CP-EXT-01",
    direction: TxDirection = "out",
    amount_usd: float = 8000.0,
    timestamp: str = "2026-04-15T10:00:00+08:00",
    channel: TxChannel = "FPS",
    memo: str = "模拟测试",
) -> BankTransaction:
    return BankTransaction(
        tx_id=tx_id,
        account_id=account_id,
        account_name=account_name,
        counterparty=counterparty,
        direction=direction,
        amount_usd=amount_usd,
        timestamp=timestamp,
        channel=channel,
        memo=memo,
        is_simulated=True,
    )


def _build_test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(aml_router)
    return app


# ───────────────────────── 1. 规则 1：拆分转账（structuring） ─────────────────────────


def test_structuring_positive_and_negative():
    # 正例：24 小时内 3 笔 [5000, 10000) 转出，累计 >= 10000
    positive_txs = [
        _tx("S1", amount_usd=6000.0, timestamp="2026-04-15T09:00:00+08:00"),
        _tx("S2", amount_usd=7500.0, timestamp="2026-04-15T13:30:00+08:00"),
        _tx("S3", amount_usd=8000.0, timestamp="2026-04-15T18:15:00+08:00"),
    ]
    cases = detect_suspicious_cases(positive_txs)
    assert len(cases) == 1
    case = cases[0]
    assert case.rule_code == "structuring"
    assert case.case_id == "aml_20260415_SIM-HK-9001_structuring"
    assert case.matched_tx_ids == ["S1", "S2", "S3"]
    assert case.total_amount_usd == 21500.0
    assert case.requires_human_review is True
    assert case.is_simulated is True

    # 负例 1：仅 2 笔不构成拆分（0 误报）
    assert detect_suspicious_cases(positive_txs[:2]) == []

    # 负例 2：3 笔时间间隔超出 24 小时滚动窗口（0 误报）
    spaced_txs = [
        _tx("W1", amount_usd=7000.0, timestamp="2026-04-13T09:00:00+08:00"),
        _tx("W2", amount_usd=7000.0, timestamp="2026-04-14T10:00:00+08:00"),
        _tx("W3", amount_usd=7000.0, timestamp="2026-04-15T11:00:00+08:00"),
    ]
    assert detect_suspicious_cases(spaced_txs) == []

    # 负例 3：低于下限（<5000）或已达门槛（>=10000）或为转入方向（0 误报）
    below_band = [
        _tx("B1", amount_usd=4500.0, timestamp="2026-04-15T09:00:00+08:00"),
        _tx("B2", amount_usd=4800.0, timestamp="2026-04-15T10:00:00+08:00"),
        _tx("B3", amount_usd=4900.0, timestamp="2026-04-15T11:00:00+08:00"),
    ]
    above_band = [
        _tx("A1", amount_usd=10000.0, timestamp="2026-04-15T09:00:00+08:00"),
        _tx("A2", amount_usd=12000.0, timestamp="2026-04-15T10:00:00+08:00"),
        _tx("A3", amount_usd=11000.0, timestamp="2026-04-15T11:00:00+08:00"),
    ]
    inflows_only = [
        _tx(
            "I1",
            direction="in",
            amount_usd=8000.0,
            timestamp="2026-04-15T09:00:00+08:00",
        ),
        _tx(
            "I2",
            direction="in",
            amount_usd=8500.0,
            timestamp="2026-04-15T10:00:00+08:00",
        ),
        _tx(
            "I3",
            direction="in",
            amount_usd=9000.0,
            timestamp="2026-04-15T11:00:00+08:00",
        ),
    ]
    assert detect_suspicious_cases(below_band) == []
    assert detect_suspicious_cases(above_band) == []
    assert detect_suspicious_cases(inflows_only) == []


# ───────────────────────── 2. 规则 2：快进快出（rapid_pass_through） ─────────────────────────


def test_rapid_pass_through_positive_and_negative():
    # 正例：转入 $50,000 后 60 分钟内向外部转出 $45,000（90% >= 85%）
    positive_txs = [
        _tx(
            "P_IN",
            direction="in",
            amount_usd=50000.0,
            timestamp="2026-04-15T10:00:00+08:00",
            channel="SWIFT",
            counterparty="SIM-CP-UPSTREAM",
        ),
        _tx(
            "P_OUT1",
            direction="out",
            amount_usd=25000.0,
            timestamp="2026-04-15T10:30:00+08:00",
            channel="CHATS",
            counterparty="SIM-CP-EXT-A",
        ),
        _tx(
            "P_OUT2",
            direction="out",
            amount_usd=20000.0,
            timestamp="2026-04-15T11:00:00+08:00",
            channel="WIRE",
            counterparty="SIM-CP-EXT-B",
        ),
    ]
    cases = detect_suspicious_cases(positive_txs)
    assert len(cases) == 1
    case = cases[0]
    assert case.rule_code == "rapid_pass_through"
    assert case.matched_tx_ids == ["P_IN", "P_OUT1", "P_OUT2"]
    assert case.total_amount_usd == 45000.0
    assert case.risk_level == "HIGH"

    # 负例 1：转入金额 < $20,000
    small_inflow = [
        _tx(
            "SM_IN",
            direction="in",
            amount_usd=15000.0,
            timestamp="2026-04-15T10:00:00+08:00",
        ),
        _tx(
            "SM_OUT",
            direction="out",
            amount_usd=14500.0,
            timestamp="2026-04-15T10:20:00+08:00",
        ),
    ]
    assert detect_suspicious_cases(small_inflow) == []

    # 负例 2：超过 120 分钟（慢速转出，0 误报）
    slow_outflow = [
        _tx(
            "SL_IN",
            direction="in",
            amount_usd=50000.0,
            timestamp="2026-04-15T10:00:00+08:00",
        ),
        _tx(
            "SL_OUT",
            direction="out",
            amount_usd=48000.0,
            timestamp="2026-04-15T13:30:00+08:00",
        ),
    ]
    assert detect_suspicious_cases(slow_outflow) == []

    # 负例 3：120 分钟内转出比例 < 85%（0 误报）
    low_ratio = [
        _tx(
            "LR_IN",
            direction="in",
            amount_usd=50000.0,
            timestamp="2026-04-15T10:00:00+08:00",
        ),
        _tx(
            "LR_OUT",
            direction="out",
            amount_usd=35000.0,
            timestamp="2026-04-15T10:45:00+08:00",
        ),
    ]
    assert detect_suspicious_cases(low_ratio) == []


# ───────────────────────── 3. 规则 3：深夜大额（late_night_large） ─────────────────────────


def test_late_night_large_positive_and_negative():
    # 正例 1：有日间基线（均值 $15,000），深夜 02:30 转出 $60,000（4x >= 3x 且 >= 50k）
    with_history = [
        _tx("D1", amount_usd=15000.0, timestamp="2026-04-13T11:00:00+08:00"),
        _tx("D2", amount_usd=15000.0, timestamp="2026-04-14T14:00:00+08:00"),
        _tx(
            "N1",
            amount_usd=60000.0,
            timestamp="2026-04-15T02:30:00+08:00",
            channel="SWIFT",
        ),
    ]
    cases = detect_suspicious_cases(with_history)
    assert len(cases) == 1
    assert cases[0].rule_code == "late_night_large"
    assert cases[0].matched_tx_ids == ["N1"]
    assert cases[0].total_amount_usd == 60000.0

    # 正例 2：无日间历史基线，深夜 01:15 转出 $52,000（>= 50k 即触发）
    no_history = [_tx("NH1", amount_usd=52000.0, timestamp="2026-04-15T01:15:00+08:00")]
    cases_nh = detect_suspicious_cases(no_history)
    assert len(cases_nh) == 1
    assert cases_nh[0].rule_code == "late_night_large"

    # 负例 1：日间大额转出（14:00 +08:00，非深夜，0 误报）
    daytime_large = [
        _tx("DL1", amount_usd=120000.0, timestamp="2026-04-15T14:00:00+08:00")
    ]
    assert detect_suspicious_cases(daytime_large) == []

    # 负例 2：深夜转出但低于 $50,000 门槛（0 误报）
    below_threshold = [
        _tx("NL1", amount_usd=45000.0, timestamp="2026-04-15T03:10:00+08:00")
    ]
    assert detect_suspicious_cases(below_threshold) == []

    # 负例 3：深夜转出 >= $50,000 但未达日间均值 3 倍（60k < 3 * 30k，0 误报）
    high_baseline = [
        _tx("HB1", amount_usd=30000.0, timestamp="2026-04-14T11:00:00+08:00"),
        _tx("HB2", amount_usd=60000.0, timestamp="2026-04-15T02:00:00+08:00"),
    ]
    assert detect_suspicious_cases(high_baseline) == []

    # 负例 4：深夜大额为转入方向（0 误报）
    night_inflow = [
        _tx(
            "NI1",
            direction="in",
            amount_usd=95000.0,
            timestamp="2026-04-15T02:00:00+08:00",
        )
    ]
    assert detect_suspicious_cases(night_inflow) == []


# ───────────────────────── 4. 模拟香港银行账本与 Event 契约 ─────────────────────────


def test_simulated_ledger_triggers_all_three_rules_and_event_contract():
    txs = get_simulated_transactions()
    assert len(txs) >= 15
    assert all(t.is_simulated is True for t in txs)
    account_ids = {t.account_id for t in txs}
    assert {"SIM-HK-8801", "SIM-HK-8802", "SIM-HK-8803", "SIM-HK-8804"} <= account_ids

    cases_first = detect_suspicious_cases(txs, detected_at="2026-04-15T18:00:00+08:00")
    cases_second = detect_suspicious_cases(txs, detected_at="2026-04-15T18:00:00+08:00")
    assert [c.model_dump() for c in cases_first] == [
        c.model_dump() for c in cases_second
    ]

    rule_codes = {c.rule_code for c in cases_first}
    assert rule_codes == {"structuring", "rapid_pass_through", "late_night_large"}
    assert len(cases_first) == 3
    # 对照组账户 SIM-HK-8804 必须 0 误报
    assert all(c.account_id != "SIM-HK-8804" for c in cases_first)

    events = detect_suspicious_events()
    assert len(events) == 3
    for case in cases_first:
        ev = case_to_event_dict(case)
        day_compact = case.occurred_at[:10].replace("-", "")
        assert ev["event_id"] == f"evt_{day_compact}_{case.account_id}_{case.rule_code}"
        assert ev["event_type"] == "suspicious_transaction"
        assert ev["symbol"] is None
        assert ev["related_symbols"] == []
        assert ev["source_name"] == AML_SOURCE_NAME
        assert ev["source_url"] == ""
        raw = ev["raw_data"]
        assert raw["is_simulated"] is True
        assert raw["region"] == "HK"
        assert raw["rule_code"] == case.rule_code
        assert raw["rule_label"] == case.rule_label
        assert raw["account_id"] == case.account_id
        assert raw["total_amount_usd"] == case.total_amount_usd
        assert raw["matched_tx_ids"] == case.matched_tx_ids
        assert raw["requires_human_review"] is True
        assert len(raw["human_confirm_items"]) >= 1
        assert raw["triggers"] == [f"aml_{case.rule_code}"]


# ───────────────────────── 5. FastAPI 路由与 SQLite 持久化 ─────────────────────────


def test_aml_router_demo_scan_review_and_404(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "aml_test.db"
    monkeypatch.setenv("FINGENT_AML_DB", str(db_path))

    client = TestClient(_build_test_app(), client=("127.0.0.1", 50000))

    # 1. GET /api/v1/aml/demo
    res_demo = client.get("/api/v1/aml/demo")
    assert res_demo.status_code == 200
    demo = res_demo.json()
    assert demo["success"] is True
    assert demo["is_simulated"] is True
    assert "模拟" in demo["disclaimer"]
    assert len(demo["rules"]) == 3
    assert len(demo["cases"]) == 3
    assert len(demo["events"]) == 3
    assert demo["summary"]["pending_review_cases"] == 3

    # 按 rule_code 过滤
    res_filtered = client.get("/api/v1/aml/demo", params={"rule_code": "structuring"})
    assert res_filtered.status_code == 200
    filtered_body = res_filtered.json()
    assert len(filtered_body["cases"]) == 1
    assert filtered_body["cases"][0]["rule_code"] == "structuring"

    # 2. POST /api/v1/aml/scan（自定义模拟流水）
    custom_payload = {
        "transactions": [
            {
                "tx_id": "CUST-1",
                "account_id": "SIM-HK-9999",
                "account_name": "模拟自定义测试户",
                "counterparty": "SIM-CP-X",
                "direction": "out",
                "amount_usd": 70000.0,
                "timestamp": "2026-04-16T01:30:00+08:00",
                "channel": "SWIFT",
                "memo": "模拟深夜转账",
            }
        ]
    }
    res_scan = client.post("/api/v1/aml/scan", json=custom_payload)
    assert res_scan.status_code == 200
    scan_body = res_scan.json()
    assert scan_body["success"] is True
    assert scan_body["is_simulated"] is True
    assert scan_body["total_cases"] == 1
    assert scan_body["cases"][0]["rule_code"] == "late_night_large"
    assert scan_body["events"][0]["event_type"] == "suspicious_transaction"

    # 3. POST /api/v1/aml/cases/{case_id}/review（持久化留痕）
    target_case = demo["cases"][0]
    target_id = target_case["case_id"]
    first_check_id = target_case["human_confirm_items"][0]["id"]

    res_review = client.post(
        f"/api/v1/aml/cases/{target_id}/review",
        json={
            "action": "confirmed_suspicious",
            "checked_item_ids": [first_check_id],
            "operator": "张合规",
            "note": "已核验对手方并进入 STR 复审队列",
        },
    )
    assert res_review.status_code == 200
    reviewed_case = res_review.json()["case"]
    assert reviewed_case["review_status"] == "confirmed_suspicious"
    assert reviewed_case["review_record"]["operator"] == "张合规"
    assert reviewed_case["review_record"]["note"] == "已核验对手方并进入 STR 复审队列"
    assert reviewed_case["human_confirm_items"][0]["checked"] is True

    # 确认状态已持久化到临时 SQLite，重新 GET /demo 会合并显示
    store = AmlReviewStore(db_path)
    saved = store.get_review(target_id)
    assert saved is not None
    assert saved["action"] == "confirmed_suspicious"

    res_demo_after = client.get("/api/v1/aml/demo")
    after_body = res_demo_after.json()
    assert after_body["summary"]["pending_review_cases"] == 2
    assert after_body["summary"]["by_status"]["confirmed_suspicious"] == 1
    merged = next(c for c in after_body["cases"] if c["case_id"] == target_id)
    assert merged["review_status"] == "confirmed_suspicious"
    assert merged["review_record"]["operator"] == "张合规"

    # 升级上报与误报也可正常写入
    second_id = demo["cases"][1]["case_id"]
    res_esc = client.post(
        f"/api/v1/aml/cases/{second_id}/review",
        json={"action": "escalated", "operator": "李主管", "note": "升级合规委员会"},
    )
    assert res_esc.status_code == 200
    assert res_esc.json()["case"]["review_status"] == "escalated"

    # 4. 未知 case_id 返回 404
    res_404 = client.post(
        "/api/v1/aml/cases/aml_nonexistent_case/review",
        json={"action": "dismissed", "operator": "张合规", "note": "无效编号"},
    )
    assert res_404.status_code == 404
