"""测试银行反洗钱（AML）可疑交易监测模块与独立 HTTP API（全量模拟数据）。"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from Data.accounts import current_user
from routers.aml import router as aml_router
from Sentinel.suspicious_tx import (
    AML_SOURCE_NAME,
    AmlReviewStore,
    AmlRuleConfig,
    BankTransaction,
    SupportedCurrency,
    TxChannel,
    TxDirection,
    case_to_event_dict,
    detect_suspicious_cases,
    detect_suspicious_events,
    get_simulated_transactions,
    list_rule_definitions,
)


def _tx(
    tx_id: str,
    *,
    account_id: str = "SIM-HK-9001",
    account_name: str = "模拟测试账户",
    counterparty: str = "SIM-CP-EXT-01",
    direction: TxDirection = "out",
    amount_usd: float | None = 8000.0,
    amount: float | None = None,
    currency: SupportedCurrency = "USD",
    timestamp: str = "2026-04-15T10:00:00+08:00",
    channel: TxChannel = "CHATS",
    memo: str = "模拟测试",
) -> BankTransaction:
    payload: dict[str, object] = {
        "tx_id": tx_id,
        "account_id": account_id,
        "account_name": account_name,
        "counterparty": counterparty,
        "direction": direction,
        "currency": currency,
        "timestamp": timestamp,
        "channel": channel,
        "memo": memo,
        "is_simulated": True,
    }
    if amount is not None:
        payload["amount"] = amount
    if amount_usd is not None:
        payload["amount_usd"] = amount_usd
    return BankTransaction(**payload)  # type: ignore[arg-type]


def _build_test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(aml_router)
    return app


# ───────────────────────── 1. 规则 1：拆分转账（structuring） ─────────────────────────


def test_structuring_positive_negative_and_self_transfer_exclusion():
    # 正例：24 小时内 3 笔 [5000, 10000) 向外部对手方转出，累计 >= 10000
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
    assert "行内交易监测规则阈值" in case.summary
    assert "JFIU" in case.summary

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

    # 负例 4：同名/同账号内部互转不计入外部拆分（仅 2 笔外部 + 2 笔内部自转 -> 0 误报）
    with_self_transfers = [
        _tx("EXT1", amount_usd=8000.0, timestamp="2026-04-15T09:00:00+08:00"),
        _tx(
            "SELF_ID",
            counterparty="SIM-HK-9001",
            amount_usd=8200.0,
            timestamp="2026-04-15T10:00:00+08:00",
        ),
        _tx(
            "SELF_NAME",
            counterparty="模拟测试账户",
            amount_usd=8500.0,
            timestamp="2026-04-15T11:00:00+08:00",
        ),
        _tx("EXT2", amount_usd=8100.0, timestamp="2026-04-15T12:00:00+08:00"),
    ]
    assert detect_suspicious_cases(with_self_transfers) == []


# ───────────────────────── 2. 规则 2：快进快出（FIFO 与占比封顶） ─────────────────────────


def test_rapid_pass_through_positive_negative_fifo_and_bounded_ratio():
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

    # 负例 4：入账本身为同名自转时排除，不构成外部过桥
    self_inflow = [
        _tx(
            "SF_IN",
            direction="in",
            counterparty="SIM-HK-9001",
            amount_usd=40000.0,
            timestamp="2026-04-15T10:00:00+08:00",
        ),
        _tx(
            "SF_OUT",
            direction="out",
            counterparty="SIM-CP-EXT-A",
            amount_usd=38000.0,
            timestamp="2026-04-15T10:30:00+08:00",
        ),
    ]
    assert detect_suspicious_cases(self_inflow) == []

    # FIFO 防重复计入：跨午夜两笔独立入账共享同一笔 $28,000 出账窗口时，
    # F_OUT1 被 F_IN1 全额占用后，F_IN2 仅剩 01:25（超出 F_IN1 窗口、仍在 F_IN2 窗口内）的 $5,000，绝不重复计入 F_OUT1
    fifo_no_double_count = [
        _tx(
            "F_IN1",
            direction="in",
            amount_usd=30000.0,
            timestamp="2026-04-14T23:20:00+08:00",
        ),
        _tx(
            "F_OUT1",
            direction="out",
            amount_usd=28000.0,
            timestamp="2026-04-14T23:45:00+08:00",
        ),
        _tx(
            "F_IN2",
            direction="in",
            amount_usd=30000.0,
            timestamp="2026-04-14T23:30:00+08:00",
        ),
        _tx(
            "F_OUT2_TINY",
            direction="out",
            amount_usd=5000.0,
            timestamp="2026-04-15T01:25:00+08:00",
        ),
    ]
    fifo_cases = [
        c
        for c in detect_suspicious_cases(fifo_no_double_count)
        if c.rule_code == "rapid_pass_through"
    ]
    assert len(fifo_cases) == 1
    assert fifo_cases[0].matched_tx_ids == ["F_IN1", "F_OUT1"]
    assert fifo_cases[0].total_amount_usd == 28000.0

    # 既有存量余额大额出账封顶 100%：入账 $25,000 后转出 $250,000（日间避免深夜规则），过桥占比封顶 100.0%，绝不打印 1000.0%
    preexisting_balance_txs = [
        _tx(
            "PB_IN",
            direction="in",
            amount_usd=25000.0,
            timestamp="2026-04-15T10:00:00+08:00",
        ),
        _tx(
            "PB_OUT",
            direction="out",
            amount_usd=250000.0,
            timestamp="2026-04-15T10:30:00+08:00",
        ),
    ]
    pb_cases = detect_suspicious_cases(preexisting_balance_txs)
    assert len(pb_cases) == 1
    assert pb_cases[0].rule_code == "rapid_pass_through"
    assert pb_cases[0].total_amount_usd == 25000.0
    assert "100.0%" in pb_cases[0].title
    assert "1000.0%" not in pb_cases[0].title
    assert "封顶 100%" in pb_cases[0].summary


# ───────────────────────── 3. 规则 3：深夜大额（防前视偏差 Anti-Lookahead） ─────────────────────────


def test_late_night_large_positive_negative_and_anti_lookahead():
    # 正例 1：有历史日间基线（均值 $15,000），深夜 02:30 转出 $60,000（4x >= 3x 且 >= 50k）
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
    assert (
        "单笔金额为该笔发生前历史日间转出均值 $15,000.00 的 4.0 倍" in cases[0].summary
    )

    # Anti-Lookahead 关键验证：深夜交易发生后（同日午后或未来日期）的大额日间转出绝不能被前视计入基线掩盖预警
    with_future_daytime_spike = [
        *with_history,
        _tx("FUTURE_D1", amount_usd=500000.0, timestamp="2026-04-15T14:00:00+08:00"),
        _tx("FUTURE_D2", amount_usd=600000.0, timestamp="2026-04-16T11:00:00+08:00"),
    ]
    causal_cases = detect_suspicious_cases(with_future_daytime_spike)
    assert len(causal_cases) == 1
    assert causal_cases[0].matched_tx_ids == ["N1"]
    assert "$15,000.00 的 4.0 倍" in causal_cases[0].summary

    # 多笔深夜命中时，summary 明确区分合计金额与单笔最高倍数，数学与中文表述完全一致
    multi_night = [
        _tx("MD1", amount_usd=15000.0, timestamp="2026-04-14T11:00:00+08:00"),
        _tx("MN1", amount_usd=55000.0, timestamp="2026-04-15T01:10:00+08:00"),
        _tx("MN2", amount_usd=65000.0, timestamp="2026-04-15T02:40:00+08:00"),
    ]
    multi_cases = detect_suspicious_cases(multi_night)
    assert len(multi_cases) == 1
    assert multi_cases[0].total_amount_usd == 120000.0
    assert "合计 $120,000.00" in multi_cases[0].summary
    assert (
        "其中单笔最高 $65,000.00 为该笔发生前历史日间转出均值 $15,000.00 的 4.3 倍"
        in (multi_cases[0].summary)
    )

    # 正例 2：此前无日间历史基线（即便同日下午有日间大额），深夜 01:15 转出 $52,000 仍应触发
    no_prior_history = [
        _tx("NH1", amount_usd=52000.0, timestamp="2026-04-15T01:15:00+08:00"),
        _tx("LATER_DAY", amount_usd=400000.0, timestamp="2026-04-15T15:00:00+08:00"),
    ]
    cases_nh = detect_suspicious_cases(no_prior_history)
    assert len(cases_nh) == 1
    assert cases_nh[0].rule_code == "late_night_large"
    assert "此前无日间历史基线" in cases_nh[0].summary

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

    # 负例 3：深夜转出 >= $50,000 但未达此前日间均值 3 倍（60k < 3 * 30k，0 误报）
    high_baseline = [
        _tx("HB1", amount_usd=30000.0, timestamp="2026-04-14T11:00:00+08:00"),
        _tx("HB2", amount_usd=60000.0, timestamp="2026-04-15T02:00:00+08:00"),
    ]
    assert detect_suspicious_cases(high_baseline) == []

    # 负例 4：深夜大额为转入方向或同名自转（0 误报）
    night_inflow_or_self = [
        _tx(
            "NI1",
            direction="in",
            amount_usd=95000.0,
            timestamp="2026-04-15T02:00:00+08:00",
        ),
        _tx(
            "NS1",
            direction="out",
            counterparty="模拟测试账户",
            amount_usd=95000.0,
            timestamp="2026-04-15T03:00:00+08:00",
        ),
    ]
    assert detect_suspicious_cases(night_inflow_or_self) == []


# ───────────────────────── 4. 香港清算通道、第 615 章术语与多币种折算 ─────────────────────────


def test_hk_channels_amlo_cap615_currency_conversion_and_config_validation():
    txs = get_simulated_transactions()
    fps_txs = [t for t in txs if t.channel == "FPS"]
    usd_txs = [t for t in txs if t.currency == "USD"]
    assert len(fps_txs) >= 2
    # 香港转数快（FPS）仅支持 HKD 与 CNH，模拟账本中绝不出现 USD + FPS
    assert all(t.currency in ("HKD", "CNH") for t in fps_txs)
    assert all(t.channel != "FPS" for t in usd_txs)

    # 规则说明明确区分行内监测阈值与香港《打击洗钱条例》（第 615 章）/ JFIU STR 可疑性质原则
    rules = list_rule_definitions()
    structuring_desc = next(
        r["description"] for r in rules if r["rule_code"] == "structuring"
    )
    assert "行内交易监测规则阈值" in structuring_desc
    assert "615" in structuring_desc
    assert "120,000" in structuring_desc
    assert "JFIU" in structuring_desc

    # 多币种归一化：HKD (1/7.80) 与 CNH / CNY (1/7.25)
    hkd_tx = _tx("HKD1", amount=78000.0, amount_usd=None, currency="HKD", channel="FPS")
    assert hkd_tx.amount == 78000.0
    assert hkd_tx.amount_usd == 10000.0
    assert hkd_tx.effective_usd_amount() == 10000.0
    assert BankTransaction(**hkd_tx.model_dump()) == hkd_tx

    cnh_tx = _tx("CNH1", amount=72500.0, amount_usd=None, currency="CNH", channel="FPS")
    cny_tx = _tx(
        "CNY1", amount=36250.0, amount_usd=None, currency="CNY", channel="WIRE"
    )
    assert cnh_tx.amount_usd == 10000.0
    assert cny_tx.amount_usd == 5000.0

    # 非法币种、空深夜窗口与冲突折算金额必须拒绝
    with pytest.raises(ValidationError):
        BankTransaction(
            tx_id="BAD_CCY",
            account_id="SIM-HK-1",
            account_name="测试户",
            counterparty="CP-1",
            direction="out",
            amount=1000.0,
            currency="EUR",  # type: ignore[arg-type]
            timestamp="2026-04-15T10:00:00+08:00",
            channel="SWIFT",
        )

    with pytest.raises(ValidationError):
        BankTransaction(
            tx_id="BAD_FX",
            account_id="SIM-HK-1",
            account_name="测试户",
            counterparty="CP-1",
            direction="out",
            amount=78000.0,
            amount_usd=50000.0,
            currency="HKD",
            timestamp="2026-04-15T10:00:00+08:00",
            channel="FPS",
        )

    with pytest.raises(ValidationError):
        AmlRuleConfig(late_night_start_hour=3, late_night_end_hour=3)


# ───────────────────────── 5. 模拟香港银行账本与 Event 契约（含确定性时间戳） ─────────────────────────


def test_simulated_ledger_triggers_all_three_rules_and_event_contract():
    txs = get_simulated_transactions()
    assert len(txs) >= 15
    assert all(t.is_simulated is True for t in txs)
    account_ids = {t.account_id for t in txs}
    assert {"SIM-HK-8801", "SIM-HK-8802", "SIM-HK-8803", "SIM-HK-8804"} <= account_ids

    # 不显式传 detected_at 时同样完全确定性（取最新交易时间 + 1 分钟 = 2026-04-15T16:31:00+08:00）
    cases_auto_1 = detect_suspicious_cases(txs)
    cases_auto_2 = detect_suspicious_cases(txs)
    assert [c.model_dump() for c in cases_auto_1] == [
        c.model_dump() for c in cases_auto_2
    ]
    assert all(c.detected_at == "2026-04-15T16:31:00+08:00" for c in cases_auto_1)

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


# ───────────────────────── 6. FastAPI 路由、多币种扫描与 SQLite 持久化 ─────────────────────────


def test_aml_router_demo_scan_review_and_404(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "aml_test.db"
    monkeypatch.setenv("FINGENT_AML_DB", str(db_path))

    client = TestClient(_build_test_app(), client=("127.0.0.1", 50000))

    # 1. GET /api/v1/aml/demo（连续两次调用 detected_at 确定性一致）
    res_demo = client.get("/api/v1/aml/demo")
    res_demo_repeat = client.get("/api/v1/aml/demo")
    assert res_demo.status_code == 200
    demo = res_demo.json()
    assert demo == res_demo_repeat.json()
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

    # 2. POST /api/v1/aml/scan（支持 HKD + FPS 拆分流水自动折算为 USD 检测）
    hkd_structuring_payload = {
        "transactions": [
            {
                "tx_id": f"HKD-SPLIT-{idx}",
                "account_id": "SIM-HK-9999",
                "account_name": "模拟港币转数快测试户",
                "counterparty": f"SIM-CP-HKD-{idx}",
                "direction": "out",
                "amount": 70200.0,  # HK$70,200 == US$9,000 in [5000, 10000)
                "currency": "HKD",
                "timestamp": f"2026-04-16T1{idx}:00:00+08:00",
                "channel": "FPS",
                "memo": "模拟港币拆分转账",
            }
            for idx in range(3)
        ]
    }
    res_scan = client.post("/api/v1/aml/scan", json=hkd_structuring_payload)
    assert res_scan.status_code == 200
    scan_body = res_scan.json()
    assert scan_body["success"] is True
    assert scan_body["is_simulated"] is True
    assert scan_body["total_cases"] == 1
    assert scan_body["cases"][0]["rule_code"] == "structuring"
    assert scan_body["cases"][0]["total_amount_usd"] == 27000.0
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


# ───────────────────────── 7. 多租户 owner 隔离、旧表迁移与入参边界校验 ─────────────────────────


def test_owner_isolation_legacy_migration_wal_and_input_validation(
    tmp_path: Path, monkeypatch
):
    # 1. 验证旧版单列主键 aml_reviews(case_id PRIMARY KEY) 自动无损迁移到 (owner, case_id) 复合主键并开启 WAL
    legacy_db = tmp_path / "legacy_aml.db"
    with closing(sqlite3.connect(legacy_db)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE aml_reviews (
                case_id TEXT PRIMARY KEY,
                action TEXT NOT NULL,
                checked_item_ids TEXT NOT NULL,
                operator TEXT NOT NULL,
                note TEXT NOT NULL,
                reviewed_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO aml_reviews VALUES (?, ?, ?, ?, ?, ?)",
            (
                "aml_20260415_SIM-HK-8801_structuring",
                "escalated",
                "[]",
                "旧版复核员",
                "旧版记录",
                "2026-04-15T17:00:00+08:00",
            ),
        )

    store_anon = AmlReviewStore(legacy_db, owner="")
    store_alice = AmlReviewStore(legacy_db, owner="acct_alice")
    assert (
        store_anon.get_review("aml_20260415_SIM-HK-8801_structuring")["note"]  # type: ignore[index]
        == "旧版记录"
    )
    assert store_alice.get_review("aml_20260415_SIM-HK-8801_structuring") is None

    with closing(sqlite3.connect(legacy_db)) as conn:
        journal_mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        pk_cols = {
            str(r[1])
            for r in conn.execute("PRAGMA table_info(aml_reviews)").fetchall()
            if int(r[5]) > 0
        }
    assert journal_mode == "wal"
    assert pk_cols == {"owner", "case_id"}

    # 2. 验证 HTTP 路由按 Data.accounts.current_user 严格隔离不同登录用户的复核备注
    monkeypatch.setenv("FINGENT_AML_DB", str(legacy_db))
    app = _build_test_app()

    @app.middleware("http")
    async def _fake_session_user(request, call_next):
        token = current_user.set(request.headers.get("X-Test-Owner", ""))
        try:
            return await call_next(request)
        finally:
            current_user.reset(token)

    client = TestClient(app, client=("127.0.0.1", 50000))
    case_id = "aml_20260415_SIM-HK-8801_structuring"
    valid_check_id = f"{case_id}_hc_1"

    # Alice 提交可疑复核备注
    res_alice = client.post(
        f"/api/v1/aml/cases/{case_id}/review",
        headers={"X-Test-Owner": "acct_alice"},
        json={
            "action": "confirmed_suspicious",
            "checked_item_ids": [valid_check_id],
            "operator": "Alice MLRO",
            "note": "Alice 机密 STR 研判意见",
        },
    )
    assert res_alice.status_code == 200

    # Bob 查询 /demo 绝不能看到 Alice 的复核结论或机密备注
    res_bob_demo = client.get(
        "/api/v1/aml/demo", headers={"X-Test-Owner": "acct_bob"}
    ).json()
    bob_case = next(c for c in res_bob_demo["cases"] if c["case_id"] == case_id)
    assert bob_case["review_status"] == "pending"
    assert bob_case["review_record"] is None

    # Bob 自行标记误报，绝不覆盖 Alice 的记录
    res_bob_review = client.post(
        f"/api/v1/aml/cases/{case_id}/review",
        headers={"X-Test-Owner": "acct_bob"},
        json={
            "action": "dismissed",
            "operator": "Bob Reviewer",
            "note": "Bob 独立判断",
        },
    )
    assert res_bob_review.status_code == 200

    res_alice_demo = client.get(
        "/api/v1/aml/demo", headers={"X-Test-Owner": "acct_alice"}
    ).json()
    alice_case = next(c for c in res_alice_demo["cases"] if c["case_id"] == case_id)
    assert alice_case["review_status"] == "confirmed_suspicious"
    assert alice_case["review_record"]["note"] == "Alice 机密 STR 研判意见"

    # 3. 验证入参边界与核对项归属校验（422）
    # 非法或跨案例 checked_item_ids -> 422
    res_bad_check = client.post(
        f"/api/v1/aml/cases/{case_id}/review",
        json={
            "action": "confirmed_suspicious",
            "checked_item_ids": ["forged_item_id"],
            "operator": "张合规",
        },
    )
    assert res_bad_check.status_code == 422

    # operator > 64 字符 -> 422
    assert (
        client.post(
            f"/api/v1/aml/cases/{case_id}/review",
            json={"action": "dismissed", "operator": "甲" * 65},
        ).status_code
        == 422
    )

    # note > 500 字符 -> 422
    assert (
        client.post(
            f"/api/v1/aml/cases/{case_id}/review",
            json={"action": "dismissed", "note": "备" * 501},
        ).status_code
        == 422
    )

    # checked_item_ids > 20 项 -> 422
    assert (
        client.post(
            f"/api/v1/aml/cases/{case_id}/review",
            json={
                "action": "dismissed",
                "checked_item_ids": [f"item_{i}" for i in range(21)],
            },
        ).status_code
        == 422
    )

    # scan transactions > 500 笔 -> 422
    sample_tx = get_simulated_transactions()[0].model_dump(mode="json")
    assert (
        client.post(
            "/api/v1/aml/scan",
            json={"transactions": [sample_tx for _ in range(501)]},
        ).status_code
        == 422
    )
