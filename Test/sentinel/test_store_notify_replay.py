"""测试哨兵 SQLite 存储、飞书/企微推送、回放导出脱敏审计与端到端幂等运行。"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from Sentinel.export_replay import audit_replay_payload, export_replay_file
from Sentinel.notifier import (
    build_feishu_card,
    build_wecom_markdown,
    notify_alert,
)
from Sentinel.runner import generate_cpi_night_sample_replay, run_sentinel_cycle
from Sentinel.schemas import (
    AffectedHolding,
    Event,
    HumanConfirmItem,
    ReplayBundle,
    RiskAlert,
    RiskLevel,
)
from Sentinel.store import SentinelStore


def _sample_event(event_id: str = "evt_20240410_NVDA_anomaly") -> Event:
    return Event(
        event_id=event_id,
        event_type="price_volume_anomaly",
        symbol="NVDA",
        title="NVDA 放量破位",
        summary="NVDA 下跌 -4.8%，超 20 日波动 2.3 倍",
        occurred_at="2024-04-10T20:35:00+08:00",
        detected_at="2024-04-10T20:36:00+08:00",
        source_url="https://finance.yahoo.com/quote/NVDA",
        raw_data={"trading_day": "2024-04-10", "triggers": ["volatility_2sigma"]},
    )


def _sample_alert(
    alert_id: str = "alt_20240410_NVDA_001",
    risk_level: RiskLevel = "HIGH",
) -> RiskAlert:
    return RiskAlert(
        alert_id=alert_id,
        event_id="evt_20240410_NVDA_anomaly",
        symbol="NVDA",
        title="NVDA 高风险提示",
        risk_level=risk_level,
        confidence=0.85,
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
        impact_analysis="估值与量价共振回撤",
        action_recommendations=["复核组合半导体敞口"],
        human_confirm_items=[
            HumanConfirmItem(id="hc_1", reason_type="high_risk", text="核实 8-K 公告"),
            HumanConfirmItem(
                id="hc_2", reason_type="agent_disagreement", text="确认仓位上限"
            ),
        ],
    )


def test_store_idempotency_and_human_resolution(tmp_path: Path):
    store = SentinelStore(tmp_path / "sentinel.db")
    ev = _sample_event()
    al = _sample_alert()

    assert store.save_event(ev) is True
    assert store.save_event(ev) is False
    assert store.save_alert(al) is True
    assert store.save_alert(al) is False

    confirmed = store.confirm_alert(
        al.alert_id, checked_item_ids=["hc_1"], operator="张经理", note="已核验"
    )
    assert confirmed is not None
    assert confirmed.status == "confirmed"
    assert confirmed.human_confirm_items[0].checked is True
    assert confirmed.human_confirm_items[1].checked is False
    assert confirmed.resolution is not None
    assert confirmed.resolution.operator == "张经理"

    # 重复写入旧 alert 不得覆盖已确认状态
    assert store.save_alert(al) is False
    persisted = store.get_alert(al.alert_id)
    assert persisted is not None and persisted.status == "confirmed"

    counts = store.alert_counts()
    assert counts["HIGH"] == 1
    assert counts["confirmed"] == 1
    assert counts["pending"] == 0

    filtered = store.list_alerts(portfolio_id="pf_tech_growth", status="confirmed")
    assert len(filtered) == 1


@pytest.mark.asyncio
async def test_notifier_levels_dedup_and_redaction(tmp_path: Path):
    store = SentinelStore(tmp_path / "sentinel.db")
    sent_calls: list[tuple[str, dict[str, Any]]] = []

    async def fake_sender(url: str, payload: dict[str, Any]) -> tuple[bool, str | None]:
        sent_calls.append((url, payload))
        return True, None

    # LOW 不推送
    low_logs = await notify_alert(
        _sample_alert("alt_low", "LOW"),
        store,
        feishu_url="https://open.feishu.cn/open-apis/bot/v2/hook/test-token",
        sender=fake_sender,
    )
    assert low_logs == []
    assert len(sent_calls) == 0

    # HIGH 推送到飞书 + 企业微信
    high_alert = _sample_alert("alt_high", "HIGH")
    logs = await notify_alert(
        high_alert,
        store,
        feishu_url="https://open.feishu.cn/open-apis/bot/v2/hook/secret-token-123",
        wecom_url="https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=secret-key-456",
        feishu_secret="my-sign-secret",
        sender=fake_sender,
    )
    assert len(logs) == 2
    assert {lg.channel for lg in logs} == {"feishu", "wecom"}
    assert all(lg.status == "sent" for lg in logs)
    assert (
        "风险预警"
        in build_feishu_card(high_alert)["card"]["header"]["title"]["content"]
    )
    assert "风险预警" in build_wecom_markdown(high_alert)["markdown"]["content"]

    # 同一预警再次推送必须去重跳过
    again = await notify_alert(
        high_alert,
        store,
        feishu_url="https://open.feishu.cn/open-apis/bot/v2/hook/secret-token-123",
        wecom_url="https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=secret-key-456",
        sender=fake_sender,
    )
    assert again == []
    assert len(sent_calls) == 2

    # 失败时错误文本中的 webhook URL 必须脱敏
    async def failing_sender(url: str, _p: dict[str, Any]) -> tuple[bool, str | None]:
        return False, f"ConnectError for {url}"

    med_logs = await notify_alert(
        _sample_alert("alt_med", "MEDIUM"),
        store,
        feishu_url="https://open.feishu.cn/open-apis/bot/v2/hook/secret-xyz",
        sender=failing_sender,
    )
    assert len(med_logs) == 1
    assert med_logs[0].status == "failed"
    assert "secret-xyz" not in (med_logs[0].error or "")


def test_audit_replay_payload_blocks_secrets(tmp_path: Path):
    assert audit_replay_payload('{"ok": true, "title": "CPI 之夜"}') == []
    bad = (
        '{"key": "sk-1234567890abcdef123456", '
        '"hook": "https://open.feishu.cn/open-apis/bot/v2/hook/abc123456", '
        '"path": "C:/Users/alice/secret.txt"}'
    )
    violations = audit_replay_payload(bad)
    assert len(violations) == 3

    # 样例回放文件必须通过校验与审计
    out = generate_cpi_night_sample_replay(tmp_path / "replay_sample.json")
    loaded = ReplayBundle.model_validate_json(out.read_text(encoding="utf-8"))
    assert loaded.meta.is_historical_replay is True
    assert len(loaded.acts) == 7
    assert len(loaded.timeline) >= 5
    acts_seq = [t.act for t in loaded.timeline]
    assert acts_seq == sorted(acts_seq)
    assert audit_replay_payload(out.read_text(encoding="utf-8")) == []


@pytest.mark.asyncio
async def test_run_sentinel_cycle_offline_idempotent_and_exports_replay(tmp_path: Path):
    # 构造离线历史数据包：NVDA 前 25 天平稳，第 26 天大跌 -5% 且放量 2.5 倍
    days: list[date] = []
    cur = date(2024, 3, 1)
    while len(days) < 26:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)

    closes = [100.0 + (i % 2) * 0.4 for i in range(25)]
    closes.append(95.0)
    vols = [1_000_000.0] * 25 + [2_600_000.0]

    data_dir = tmp_path / "pack"
    data_dir.mkdir()
    pd.DataFrame(
        {
            "date": [d.isoformat() for d in days],
            "open": closes,
            "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes],
            "close": closes,
            "volume": vols,
        }
    ).to_csv(data_dir / "NVDA.csv", index=False)

    store = SentinelStore(tmp_path / "sentinel.db")
    replay_path = tmp_path / "replay.json"

    r1 = await run_sentinel_cycle(
        data_dir=data_dir,
        target_day=days[-1],
        store=store,
        dry_run_push=True,
        export_replay_path=replay_path,
    )
    assert r1.detected_events == 1
    assert r1.new_events == 1
    assert r1.new_alerts == 1
    assert r1.pushed_count == 1
    assert replay_path.is_file()

    # 第二次重复运行：完全幂等，不再新增事件/预警/推送
    r2 = await run_sentinel_cycle(
        data_dir=data_dir,
        target_day=days[-1],
        store=store,
        dry_run_push=True,
    )
    assert r2.detected_events == 1
    assert r2.new_events == 0
    assert r2.new_alerts == 0
    assert r2.pushed_count == 0

    exported = json.loads(replay_path.read_text(encoding="utf-8"))
    assert exported["meta"]["is_historical_replay"] is True
    assert len(exported["alerts"]) == 1
    assert exported["evaluation"] is None
    # 校验与 3 号 parseReplay 一致的时间单调性：occurred_at <= detected_at <= created_at <= sent_at
    ev0 = exported["events"][0]
    al0 = exported["alerts"][0]
    pl0 = exported["push_logs"][0]
    assert (
        ev0["occurred_at"] <= ev0["detected_at"] <= al0["created_at"] <= pl0["sent_at"]
    )

    # 校验 1 号 Risk/ 扩展字段经 SentinelStore 往返不丢失
    from Risk.schemas import RiskAlert as BrainRiskAlert

    brain_alert = BrainRiskAlert(
        alert_id="alt_20240410_NVDA_brain",
        event_id=ev0["event_id"],
        symbol="NVDA",
        title="1号大脑输出",
        risk_level="HIGH",
        confidence=0.88,
        created_at=al0["created_at"],
        risk_score=6,
        risk_drivers=["sigma>=2"],
        rule_version="risk-v2",
    )
    sentinel_alert = RiskAlert.model_validate(brain_alert.model_dump(mode="json"))
    assert store.save_alert(sentinel_alert) is True
    reloaded = store.get_alert("alt_20240410_NVDA_brain")
    assert reloaded is not None
    reloaded_dict = reloaded.model_dump(mode="json")
    assert reloaded_dict["risk_score"] == 6
    assert reloaded_dict["rule_version"] == "risk-v2"

    # 强制测试：若写入含密钥的 alert，export_replay_file 必须拒绝导出
    bad_store = SentinelStore(tmp_path / "bad.db")
    bad_alert = _sample_alert("alt_bad", "HIGH")
    bad_alert.impact_analysis = "泄露测试 sk-1234567890abcdefghijklmnop"
    bad_store.save_event(_sample_event())
    bad_store.save_alert(bad_alert)
    with pytest.raises(ValueError, match="安全审计未通过"):
        export_replay_file(tmp_path / "bad_replay.json", store=bad_store)


def test_wecom_uses_its_own_message_type_key() -> None:
    from Sentinel.notifier import build_wecom_markdown
    from Sentinel.schemas import RiskAlert

    alert = RiskAlert(alert_id="a", event_id="e", risk_level="HIGH", created_at="x")
    body = build_wecom_markdown(alert)
    assert body["msgtype"] == "markdown" and "msg_type" not in body
