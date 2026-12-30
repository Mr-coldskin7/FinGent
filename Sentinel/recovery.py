"""中断后自动恢复模块（冲刺项：Checkpoint 断点续跑 + 未推送高危预警自动补推）。

工作原理：
1. 每次巡检先落库全部待处理 Event，并在 sentinel_runs 记下 pending_event_ids；
2. 每处理完一条 Event（会诊 → 存预警 → 推送）就立即刷写 processed_event_ids；
3. 若进程在中途崩溃、断网或超时，下次启动自动扫描所有 running/failed 的运行：
   - 仅续跑尚未在 processed_event_ids 中的事件（幂等不重跑已完成事件）；
   - 同时补推所有之前推送失败或未推完的 HIGH / MEDIUM 预警；
   - 全部补齐后把中断记录标为 status="recovered"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Awaitable, Callable

from Sentinel.notifier import WebhookSender, notify_alert
from Sentinel.schemas import Event, Portfolio, RelationEdge, RiskAlert
from Sentinel.store import SentinelStore

AnalyzerFn = Callable[
    [Event, list[Portfolio], list[RelationEdge]],
    Awaitable[RiskAlert | None],
]


@dataclass
class RecoveryReport:
    recovered_runs: int = 0
    resumed_events: int = 0
    new_alerts: int = 0
    retried_pushes: int = 0
    errors: list[str] = field(default_factory=list)


async def recover_interrupted_runs(
    store: SentinelStore,
    portfolios: list[Portfolio],
    relations: list[RelationEdge],
    *,
    analyzer: AnalyzerFn,
    dry_run_push: bool = False,
    sender: WebhookSender | None = None,
) -> RecoveryReport:
    """扫描并恢复所有未完成的巡检任务，并补推未成功发出的高/中风险预警。"""
    report = RecoveryReport()

    incomplete = store.get_incomplete_runs()
    for run in incomplete:
        run_id = str(run["run_id"])
        pending_ids: list[str] = list(run.get("pending_event_ids") or [])
        processed_ids: list[str] = list(run.get("processed_event_ids") or [])
        processed_set = set(processed_ids)
        run_had_error = False

        for ev_id in pending_ids:
            if ev_id in processed_set:
                continue
            ev = store.get_event(ev_id)
            if ev is None:
                processed_ids.append(ev_id)
                processed_set.add(ev_id)
                continue
            try:
                alert = store.alert_for_event(ev_id) or await analyzer(
                    ev, portfolios, relations
                )
                if alert is None:
                    processed_ids.append(ev_id)
                    processed_set.add(ev_id)
                    store.update_run_checkpoint(
                        run_id, stage="recovering", processed_event_ids=processed_ids
                    )
                    continue
                if store.save_alert(alert):
                    report.new_alerts += 1
                persisted = store.get_alert(alert.alert_id) or alert
                logs = await notify_alert(
                    persisted,
                    store,
                    dry_run=dry_run_push or ev.raw_data.get("is_simulated") is True,
                    sender=sender,
                )
                report.retried_pushes += sum(
                    1 for lg in logs if lg.status in ("sent", "dry_run")
                )
                processed_ids.append(ev_id)
                processed_set.add(ev_id)
                report.resumed_events += 1
                store.update_run_checkpoint(
                    run_id,
                    stage="recovering",
                    processed_event_ids=processed_ids,
                )
            except Exception as exc:
                run_had_error = True
                err_msg = f"recover {run_id}/{ev_id}: {type(exc).__name__}: {exc}"
                report.errors.append(err_msg)
                store.update_run_checkpoint(
                    run_id,
                    stage="recover_failed",
                    processed_event_ids=processed_ids,
                    error=err_msg,
                )

        if not run_had_error:
            store.finish_run(run_id, "recovered", stage="recovered", error=None)
            report.recovered_runs += 1

    # 补充扫描：任何已入库但尚未成功推送（如之前网络闪断导致 failed）的 HIGH / MEDIUM 预警
    for alert in store.list_unpushed_alerts():
        source_event = store.get_event(alert.event_id)
        simulated = (
            source_event is not None
            and source_event.raw_data.get("is_simulated") is True
        )
        logs = await notify_alert(
            alert,
            store,
            dry_run=dry_run_push or simulated,
            sender=sender,
        )
        report.retried_pushes += sum(
            1 for lg in logs if lg.status in ("sent", "dry_run")
        )

    return report
