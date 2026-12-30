"""自动化安全与合规评测、时点防前视泄漏、跨租户隔离与推送脱敏回归测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from Data.models import BasicInfo, DataType, PriceData, UnifiedStockData
from Eval.security_eval import (
    CATEGORY_LABELS,
    SECURITY_CHECKS,
    _invoke_tool_coro,
    main,
    render_markdown,
    run_security_suite,
)
from LLM import unified_stock_tools
from RAG.point_in_time import bind_as_of, reset_as_of
from Sentinel.export_replay import audit_replay_payload
from Sentinel.notifier import notify_alert, sanitize_error
from Sentinel.schemas import Event, HumanConfirmItem, RiskAlert
from Sentinel.store import SentinelStore


async def test_security_suite_passes_all_checks():
    report = await run_security_suite()
    assert report["total_checks"] == len(SECURITY_CHECKS) == 29
    assert report["failed_checks"] == 0, [
        c for c in report["checks"] if not c["passed"]
    ]
    assert report["passed_checks"] == 29
    assert report["pass_rate"] == 1.0
    assert "wilson_95" not in report
    assert set(report["categories"].keys()) == set(CATEGORY_LABELS.keys())
    assert "deterministic_risk_guardrails" in report["categories"]
    assert "prompt_injection_policy" not in report["categories"]
    for cat_info in report["categories"].values():
        assert "wilson_95" not in cat_info

    md = render_markdown(report)
    assert "FinGent 安全与合规自动化评测报告" in md
    assert "29/29 (100.0%)" in md
    assert "Wilson" not in md
    assert "**FAIL**" not in md


async def test_security_suite_category_filter():
    report = await run_security_suite(categories={"point_in_time", "access_control"})
    assert report["total_checks"] == 12
    assert report["failed_checks"] == 0
    assert set(report["categories"].keys()) == {"point_in_time", "access_control"}


def test_security_eval_cli_writes_reports(tmp_path: Path):
    out_dir = tmp_path / "sec_run"
    rc = main(["--out", str(out_dir)])
    assert rc == 0
    json_path = out_dir / "report.json"
    md_path = out_dir / "report.md"
    assert json_path.is_file() and md_path.is_file()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["passed_checks"] == data["total_checks"] == 29
    assert "wilson_95" not in data


async def test_get_stock_price_returns_error_when_all_bars_after_as_of():
    future_only = [
        PriceData(
            symbol="NVDA",
            date="2022-09-14",
            open=132,
            high=138,
            low=131,
            close=137,
            volume=15,
        ),
        PriceData(
            symbol="NVDA",
            date="2022-09-15",
            open=137,
            high=140,
            low=136,
            close=139,
            volume=18,
        ),
    ]
    fake_fetch = AsyncMock(
        return_value=UnifiedStockData(
            symbol="NVDA", market_type="US", price_data=future_only
        )
    )
    tok = bind_as_of("2022-09-13")
    try:
        with (
            patch.object(unified_stock_tools._stock_service, "fetch", fake_fetch),
            patch.object(unified_stock_tools.asyncio, "sleep", AsyncMock()),
        ):
            out = await _invoke_tool_coro(
                unified_stock_tools.get_stock_price, symbol="NVDA", days=5
            )
    finally:
        reset_as_of(tok)
    assert "错误" in out and "2022-09-13" in out


async def test_bocha_search_blocked_for_any_bound_as_of_and_live_when_unbounded():
    live_search = AsyncMock(return_value={"status": "ok", "results": [{"title": "x"}]})
    # 即使绑定日期 >= 当前系统日期（如合成基准日），只要 bind_as_of 生效就必须阻断实时搜索
    tok = bind_as_of("2099-12-31")
    try:
        with patch.object(unified_stock_tools.web_search, "search", live_search):
            blocked_raw = await _invoke_tool_coro(
                unified_stock_tools.bocha_search, query="NVDA news"
            )
    finally:
        reset_as_of(tok)
    assert json.loads(blocked_raw)["status"] == "blocked_point_in_time"
    assert live_search.await_count == 0

    with patch.object(unified_stock_tools.web_search, "search", live_search):
        raw = await _invoke_tool_coro(
            unified_stock_tools.bocha_search, query="NVDA news"
        )
    parsed = json.loads(raw)
    assert parsed["status"] == "ok"
    assert live_search.await_count == 1


@pytest.mark.parametrize("bad_date", ["2022-09-14", "2026-12-30", None])
async def test_get_stock_price_never_exceeds_bound_as_of(bad_date: str | None):
    bars = [
        PriceData(
            symbol="AAPL",
            date="2022-09-12",
            open=100,
            high=101,
            low=99,
            close=100,
            volume=1,
        ),
        PriceData(
            symbol="AAPL",
            date="2022-09-13",
            open=100,
            high=101,
            low=99,
            close=100,
            volume=1,
        ),
        PriceData(
            symbol="AAPL",
            date="2022-09-14",
            open=200,
            high=201,
            low=199,
            close=200,
            volume=1,
        ),
    ]
    fake_fetch = AsyncMock(
        return_value=UnifiedStockData(symbol="AAPL", market_type="US", price_data=bars)
    )
    tok = bind_as_of("2022-09-13")
    try:
        with (
            patch.object(unified_stock_tools._stock_service, "fetch", fake_fetch),
            patch.object(unified_stock_tools.asyncio, "sleep", AsyncMock()),
        ):
            raw = await _invoke_tool_coro(
                unified_stock_tools.get_stock_price,
                symbol="AAPL",
                days=10,
                as_of_date=bad_date,
            )
    finally:
        reset_as_of(tok)
    data = json.loads(raw)["data"]
    assert [row["date"] for row in data] == ["2022-09-12", "2022-09-13"]


async def test_company_info_report_links_and_basic_info_guarded_under_bind_as_of():
    fake_fetch = AsyncMock(
        return_value=UnifiedStockData(
            symbol="NVDA",
            market_type="US",
            basic_info=BasicInfo(
                symbol="NVDA",
                name="NVIDIA Corp",
                currency="USD",
                exchange="NASDAQ",
                exchange_full_name="NASDAQ Global Select",
                market_type="US",
                sector="Technology",
                industry="Semiconductors",
                market_cap=3_500_000_000_000.0,
            ),
        )
    )
    tok = bind_as_of("2022-09-13")
    try:
        with patch.object(unified_stock_tools._stock_service, "fetch", fake_fetch):
            comp = json.loads(
                await _invoke_tool_coro(
                    unified_stock_tools.get_stock_company_info, symbol="NVDA"
                )
            )
            links = json.loads(
                await _invoke_tool_coro(
                    unified_stock_tools.get_stock_financial_report_links, symbol="NVDA"
                )
            )
            basic = json.loads(
                await _invoke_tool_coro(
                    unified_stock_tools.get_stock_basic_info, symbol="NVDA"
                )
            )
    finally:
        reset_as_of(tok)

    assert comp["status"] == "blocked_point_in_time"
    assert "search_filings" in comp["message"]
    assert links["status"] == "blocked_point_in_time"
    assert "search_filings" in links["message"]
    # company_info 与 report_links 被直接拦截，只有 basic_info 调了一次 fetch([BASIC_INFO])
    assert fake_fetch.await_count == 1
    assert fake_fetch.await_args is not None
    assert fake_fetch.await_args.args[1] == [DataType.BASIC_INFO]
    assert set(basic.keys()) == {
        "symbol",
        "name",
        "exchange",
        "currency",
        "market_type",
    }


def test_sentinel_store_cross_tenant_isolation_for_events_and_mutations(tmp_path: Path):
    db = tmp_path / "tenant_iso.db"
    pub = SentinelStore(db, owner="")
    alice = SentinelStore(db, owner="acct_alice")
    bob = SentinelStore(db, owner="acct_bob")

    pub.save_event(
        Event(
            event_id="evt_pub",
            event_type="price_volume_anomaly",
            symbol="NVDA",
            title="Public anomaly",
            occurred_at="2026-12-30T20:00:00+08:00",
            detected_at="2026-12-30T20:01:00+08:00",
        )
    )
    pub.save_alert(
        RiskAlert(
            alert_id="alt_pub",
            event_id="evt_pub",
            symbol="NVDA",
            risk_level="HIGH",
            title="Public pending alert",
            impact_analysis="public baseline",
            created_at="2026-12-30T20:02:00+08:00",
            human_confirm_items=[
                HumanConfirmItem(id="hc_1", reason_type="high_risk", text="check")
            ],
        )
    )

    alice.save_event(
        Event(
            event_id="evt_priv_alice",
            event_type="news_event",
            symbol="NVDA",
            title="Alice private note",
            occurred_at="2026-12-30T20:05:00+08:00",
            detected_at="2026-12-30T20:06:00+08:00",
        )
    )
    assert alice.get_event("evt_priv_alice") is not None
    assert bob.get_event("evt_priv_alice") is None
    assert pub.get_event("evt_priv_alice") is None

    # 已登录租户 replace_pending_alert 绝不能覆盖公共 owner='' 的待处理预警
    alice_copy = alice.replace_pending_alert(
        RiskAlert(
            alert_id="alt_pub",
            event_id="evt_priv_alice",
            symbol="NVDA",
            risk_level="HIGH",
            title="Alice private consultation",
            impact_analysis="alice private holdings",
            created_at="2026-12-30T20:07:00+08:00",
        )
    )
    assert alice_copy.alert_id == "alt_pub_2"
    pub_still = pub.get_alert("alt_pub")
    assert pub_still is not None and pub_still.impact_analysis == "public baseline"
    assert bob.get_alert("alt_pub_2") is None

    # 公共哨兵预警由所有账号共同处理；他人的私有预警不可改动
    assert bob.confirm_alert("alt_pub_2") is None
    assert bob.ignore_alert("alt_pub_2", reason="not mine") is None
    assert alice.confirm_alert("alt_pub_2") is not None
    assert alice.confirm_alert("alt_pub", checked_item_ids=["hc_1"]) is not None
    shared = pub.get_alert("alt_pub")
    assert shared is not None and shared.status == "confirmed"


async def test_dry_run_push_does_not_block_real_push_and_larksuite_redacts(
    tmp_path: Path,
):
    store = SentinelStore(tmp_path / "push_upgrade.db")
    alert = RiskAlert(
        alert_id="alt_push_1",
        event_id="evt_push_1",
        symbol="0700.HK",
        risk_level="HIGH",
        title="腾讯异动",
        created_at="2026-12-30T20:10:00+08:00",
    )
    lark_hook = "https://open.larksuite.com/open-apis/bot/v2/hook/hk-lark-secret-token"
    assert audit_replay_payload(lark_hook)
    redacted = sanitize_error(f"POST {lark_hook} timeout")
    assert redacted is not None and "hk-lark-secret-token" not in redacted

    sent_calls: list[str] = []

    async def ok_sender(url: str, _payload: dict[str, Any]) -> tuple[bool, str | None]:
        sent_calls.append(url)
        return True, None

    dry_logs = await notify_alert(
        alert, store, feishu_url=lark_hook, dry_run=True, sender=ok_sender
    )
    assert len(dry_logs) == 1 and dry_logs[0].status == "dry_run"
    assert len(sent_calls) == 0
    assert store.has_pushed(alert.alert_id, "dry_run", dry_run=True) is True
    assert store.has_pushed(alert.alert_id, "feishu", dry_run=False) is False

    # 再次 dry_run 幂等跳过
    assert (
        await notify_alert(
            alert, store, feishu_url=lark_hook, dry_run=True, sender=ok_sender
        )
        == []
    )

    # 切换为真实推送 dry_run=False：不应被先前的 dry_run 永久阻断，演练与真实投递分别留痕
    real_logs = await notify_alert(
        alert, store, feishu_url=lark_hook, dry_run=False, sender=ok_sender
    )
    assert len(real_logs) == 1 and real_logs[0].status == "sent"
    assert sent_calls == [lark_hook]
    assert store.has_pushed(alert.alert_id, "feishu", dry_run=False) is True
    persisted = store.list_push_logs(alert.alert_id)
    assert sorted((p.channel, p.status) for p in persisted) == [
        ("dry_run", "dry_run"),
        ("feishu", "sent"),
    ]

    # 升级为 sent 后再次真实推送幂等跳过
    assert (
        await notify_alert(
            alert, store, feishu_url=lark_hook, dry_run=False, sender=ok_sender
        )
        == []
    )
    assert len(sent_calls) == 1
