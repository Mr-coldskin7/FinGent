"""中断后自动恢复（Checkpoint 断点续跑 + 推送失败自动补推）单元测试。"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from Sentinel.notifier import notify_alert
from Sentinel.portfolios import load_portfolios
from Sentinel.recovery import recover_interrupted_runs
from Sentinel.runner import default_rule_analyzer, run_sentinel_cycle
from Sentinel.schemas import Event, Portfolio, RelationEdge, RiskAlert
from Sentinel.store import SentinelStore


def _make_pack(data_dir: Path) -> date:
    days: list[date] = []
    cur = date(2024, 3, 1)
    while len(days) < 26:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)

    closes = [100.0 + (i % 2) * 0.4 for i in range(25)] + [94.5]
    vols = [1_000_000.0] * 25 + [2_600_000.0]
    data_dir.mkdir(parents=True, exist_ok=True)
    for sym in ("NVDA", "AMD"):
        pd.DataFrame(
            {
                "date": [d.isoformat() for d in days],
                "open": closes,
                "high": [c * 1.01 for c in closes],
                "low": [c * 0.99 for c in closes],
                "close": closes,
                "volume": vols,
            }
        ).to_csv(data_dir / f"{sym}.csv", index=False)
    return days[-1]


@pytest.mark.asyncio
async def test_crash_mid_cycle_resumes_only_unfinished_events(tmp_path: Path):
    data_dir = tmp_path / "pack"
    target_day = _make_pack(data_dir)
    store = SentinelStore(tmp_path / "recover.db")

    calls: list[str] = []

    async def crashing_brain(
        ev: Event, pfs: list[Portfolio], rels: list[RelationEdge]
    ) -> RiskAlert:
        calls.append(ev.event_id)
        if len(calls) == 2:
            raise RuntimeError("simulated mid-run crash")
        return await default_rule_analyzer(ev, pfs, rels)

    # 第 1 次运行：处理完第 1 条事件后在第 2 条崩溃
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        await run_sentinel_cycle(
            data_dir=data_dir,
            target_day=target_day,
            store=store,
            brain_fn=crashing_brain,
            dry_run_push=True,
        )

    incomplete = store.get_incomplete_runs()
    assert len(incomplete) == 1
    assert incomplete[0]["status"] == "failed"
    assert len(incomplete[0]["pending_event_ids"]) == 2
    assert len(incomplete[0]["processed_event_ids"]) == 1
    assert len(store.list_alerts()) == 1

    # 第 2 次启动：自动断点恢复，仅补跑未完成的第 2 条事件，不重跑已完成的第 1 条
    resumed_calls: list[str] = []

    async def healthy_brain(
        ev: Event, pfs: list[Portfolio], rels: list[RelationEdge]
    ) -> RiskAlert:
        resumed_calls.append(ev.event_id)
        return await default_rule_analyzer(ev, pfs, rels)

    portfolios = load_portfolios()
    rec = await recover_interrupted_runs(
        store,
        portfolios,
        [],
        analyzer=healthy_brain,
        dry_run_push=True,
    )
    assert rec.recovered_runs == 1
    assert rec.resumed_events == 1
    assert rec.new_alerts == 1
    assert len(resumed_calls) == 1
    assert resumed_calls[0] != incomplete[0]["processed_event_ids"][0]
    assert store.get_incomplete_runs() == []
    assert len(store.list_alerts()) == 2


@pytest.mark.asyncio
async def test_recovery_retries_previously_failed_webhook_push(tmp_path: Path):
    store = SentinelStore(tmp_path / "push_retry.db")
    portfolios = load_portfolios()
    ev = Event(
        event_id="evt_20240410_NVDA_anomaly",
        event_type="price_volume_anomaly",
        symbol="NVDA",
        title="NVDA 异动",
        summary="下跌 -5%",
        occurred_at="2024-04-10T20:35:00+08:00",
        detected_at="2024-04-10T20:36:00+08:00",
        raw_data={
            "trading_day": "2024-04-10",
            "return_1d": -0.05,
            "sigma_multiple": 2.8,
            "triggers": ["volatility_2sigma", "volume_spike"],
        },
    )
    store.save_event(ev)
    alert = await default_rule_analyzer(ev, portfolios, [])
    store.save_alert(alert)

    # 首次推送网络闪断失败
    async def fail_sender(
        _url: str, _payload: dict[str, Any]
    ) -> tuple[bool, str | None]:
        return False, "TimeoutError"

    first_logs = await notify_alert(
        alert,
        store,
        feishu_url="https://open.feishu.cn/open-apis/bot/v2/hook/test-key",
        sender=fail_sender,
    )
    assert first_logs[0].status == "failed"
    assert len(store.list_unpushed_alerts()) == 1

    # 中断恢复自动补推成功，并把 push_logs 状态升级为 sent
    async def ok_sender(_url: str, _payload: dict[str, Any]) -> tuple[bool, str | None]:
        return True, None

    rec = await recover_interrupted_runs(
        store,
        portfolios,
        [],
        analyzer=default_rule_analyzer,
        dry_run_push=False,
        sender=ok_sender,
    )
    # 未配置环境变量时走 dry_run 补推，也会完成补推且清空未推送列表
    assert rec.retried_pushes == 1
    assert store.list_unpushed_alerts() == []
