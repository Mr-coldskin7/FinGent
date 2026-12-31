"""将一次完整哨兵运行导出为静态演示站回放文件（replay.json），并执行发布前隐私脱敏审计。"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from Sentinel.schemas import (
    ActMeta,
    EvaluationReport,
    Event,
    Portfolio,
    PushLog,
    RelationEdge,
    ReplayBundle,
    ReplayMeta,
    RiskAlert,
    TimelineEntry,
)
from Sentinel.store import SentinelStore

SHANGHAI = ZoneInfo("Asia/Shanghai")

# 发布前敏感信息扫描规则（与契约第 6 节一致）
# News links name the SK companies ("sk" + "-hynix-stock-..."); those are not keys.
KEY_PREFIX = r"sk-(?!(?:hynix|telecom|innovation|square|group|on)-)"
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("疑似 API Key (sk-...)", re.compile(rf"\b{KEY_PREFIX}[A-Za-z0-9_-]{{16,}}\b")),
    ("疑似 Bearer Token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}\b")),
    (
        "疑似飞书/Lark Webhook 地址",
        re.compile(
            r"open\.(?:feishu\.cn|larksuite\.com)/open-apis/bot/v2/hook/[A-Za-z0-9_-]+"
        ),
    ),
    (
        "疑似企业微信 Webhook 地址",
        re.compile(r"qyapi\.weixin\.qq\.com/cgi-bin/webhook/send\?key=[A-Za-z0-9_-]+"),
    ),
    (
        "疑似本机 Windows 用户路径",
        re.compile(r"[A-Za-z]:[/\\]Users[/\\][^/\\\"\s]+"),
    ),
    (
        "疑似本机 macOS/Linux 用户路径",
        re.compile(r"(?<![A-Za-z]:)/(?:Users|home)/[^/\"\s]+"),
    ),
)


def audit_replay_payload(payload_text: str) -> list[str]:
    """扫描回放文件内容，检出密钥、Webhook 地址或本机路径等敏感泄漏。"""
    violations: list[str] = []
    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(payload_text):
            violations.append(label)
    return violations


def _display_clock(iso_ts: str) -> str:
    """从 ISO 时间戳提取 HH:MM:SS 供静态站时钟展示。"""
    if "T" in iso_ts:
        time_part = iso_ts.split("T", 1)[1]
        return time_part[:8]
    return "仅日期"


def _step_act(step_type: str) -> int:
    if step_type in ("debate", "stress_test", "vote_summary"):
        return 4
    return 3


def build_timeline(
    *,
    events: list[Event],
    alerts: list[RiskAlert],
    push_logs: list[PushLog],
    evaluation: EvaluationReport | None = None,
) -> list[TimelineEntry]:
    """按时间顺序构建 7 幕回放时间轴，供 3 号静态站做播放/暂停/加速/跳幕。"""
    raw_entries: list[tuple[str, int, dict[str, Any]]] = []

    for ev in events:
        # Day-only releases enter the timeline on discovery, without inventing a publication time.
        stamp = (
            ev.detected_at
            if ev.raw_data.get("time_precision") == "day"
            else ev.occurred_at
        )
        raw_entries.append(
            (
                stamp,
                10,
                {
                    "act": 1,
                    "timestamp": stamp,
                    "kind": "event",
                    "ref_id": ev.event_id,
                    "alert_id": None,
                    "headline": ev.title or ev.summary or ev.event_id,
                },
            )
        )

    push_ts_by_alert: dict[str, str] = {}
    for pl in push_logs:
        prev = push_ts_by_alert.get(pl.alert_id)
        if prev is None or pl.sent_at > prev:
            push_ts_by_alert[pl.alert_id] = pl.sent_at

    for alert in alerts:
        direct_n = sum(1 for h in alert.affected_holdings if h.relation == "direct")
        indirect_n = sum(1 for h in alert.affected_holdings if h.relation == "indirect")
        if alert.affected_holdings:
            corr_ts = (
                alert.consultation_steps[0].timestamp
                if alert.consultation_steps
                else alert.created_at
            )
            raw_entries.append(
                (
                    corr_ts,
                    20,
                    {
                        "act": 2,
                        "timestamp": corr_ts,
                        "kind": "correlation",
                        "ref_id": alert.alert_id,
                        "alert_id": alert.alert_id,
                        "headline": (
                            f"组合关联扫描：{alert.symbol or '事件'} 影响 "
                            f"{direct_n} 处直接持仓、{indirect_n} 处间接传导敞口"
                        ),
                    },
                )
            )

        for step in alert.consultation_steps:
            raw_entries.append(
                (
                    step.timestamp,
                    30,
                    {
                        "act": _step_act(step.step_type),
                        "timestamp": step.timestamp,
                        "kind": "consultation_step",
                        "ref_id": step.step_id,
                        "alert_id": alert.alert_id,
                        "headline": f"[{step.agent_label or step.agent}] {step.title}",
                    },
                )
            )

        raw_entries.append(
            (
                alert.created_at,
                40,
                {
                    "act": 4,
                    "timestamp": alert.created_at,
                    "kind": "alert",
                    "ref_id": alert.alert_id,
                    "alert_id": alert.alert_id,
                    "headline": f"生成 {alert.risk_level} 风险提示：{alert.title or alert.symbol}",
                },
            )
        )

        if alert.human_confirm_items:
            latest_push_ts = push_ts_by_alert.get(alert.alert_id, alert.created_at)
            confirm_ts = (
                alert.resolution.resolved_at
                if alert.resolution is not None
                else max(alert.created_at, latest_push_ts)
            )
            raw_entries.append(
                (
                    confirm_ts,
                    60,
                    {
                        "act": 6,
                        "timestamp": confirm_ts,
                        "kind": "human_confirm_prompt",
                        "ref_id": alert.alert_id,
                        "alert_id": alert.alert_id,
                        "headline": (
                            f"待人工确认 {len(alert.human_confirm_items)} 项核对事项"
                            f"（{alert.symbol or alert.alert_id}）"
                        ),
                    },
                )
            )

    for pl in push_logs:
        raw_entries.append(
            (
                pl.sent_at,
                50,
                {
                    "act": 5,
                    "timestamp": pl.sent_at,
                    "kind": "push",
                    "ref_id": pl.push_id,
                    "alert_id": pl.alert_id,
                    "headline": f"已通过 {pl.channel} 推送 {pl.risk_level} 预警：{pl.title}",
                },
            )
        )

    if evaluation and evaluation.sample_size > 0:
        eval_ts = max((x[0] for x in raw_entries), default="2024-04-10T21:00:00+08:00")
        fpr = evaluation.metrics.false_positive_rate
        fnr = evaluation.metrics.false_negative_rate
        fpr_txt = f"{fpr * 100:.1f}%" if fpr is not None else "-"
        fnr_txt = f"{fnr * 100:.1f}%" if fnr is not None else "-"
        raw_entries.append(
            (
                eval_ts,
                70,
                {
                    "act": 7,
                    "timestamp": eval_ts,
                    "kind": "evaluation",
                    "ref_id": "eval_summary",
                    "alert_id": None,
                    "headline": (
                        f"到期打分成绩单（n={evaluation.sample_size}）："
                        f"误报率 {fpr_txt} / 漏报率 {fnr_txt}"
                    ),
                },
            )
        )

    # 先按时间戳排，再按业务阶段优先级排，保证确定性顺序
    def sort_key(item: tuple[str, int, dict[str, Any]]) -> tuple[float, int, str]:
        dt = datetime.fromisoformat(item[0])
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=SHANGHAI)
        return dt.timestamp(), item[1], item[2]["ref_id"]

    raw_entries.sort(key=sort_key)

    timeline: list[TimelineEntry] = []
    for idx, (_ts, _pri, data) in enumerate(raw_entries, start=1):
        timeline.append(
            TimelineEntry(
                seq=idx,
                act=data["act"],
                timestamp=data["timestamp"],
                display_clock=_display_clock(data["timestamp"]),
                kind=data["kind"],
                ref_id=data["ref_id"],
                alert_id=data["alert_id"],
                headline=data["headline"],
            )
        )
    return timeline


def build_acts(timeline: list[TimelineEntry], fallback_start: str) -> list[ActMeta]:
    """根据时间轴生成 7 幕元信息，便于前端跳幕导航。"""
    defs = [
        (1, "discover", "发现异动"),
        (2, "correlate", "组合与供应链关联"),
        (3, "investigate", "多 Agent 调查取证"),
        (4, "consult", "会诊与投票"),
        (5, "push", "高危预警推送"),
        (6, "confirm", "人工确认与留痕"),
        (7, "evolve", "到期打分与进化"),
    ]
    first_ts_by_act: dict[int, str] = {}
    for entry in timeline:
        first_ts_by_act.setdefault(entry.act, entry.timestamp)

    acts: list[ActMeta] = []
    last_ts = fallback_start
    for act_no, act_id, title in defs:
        ts = first_ts_by_act.get(act_no, last_ts)
        last_ts = ts
        acts.append(ActMeta(act=act_no, id=act_id, title=title, start_time=ts))
    return acts


def build_replay_bundle(
    *,
    events: list[Event],
    alerts: list[RiskAlert],
    push_logs: list[PushLog],
    portfolios: list[Portfolio],
    relations: list[RelationEdge] | None = None,
    evaluation: EvaluationReport | None = None,
    story_title: str = "CPI 之夜",
    event_date: str | None = None,
    exported_at: str | None = None,
) -> ReplayBundle:
    """将一次完整运行的内存对象拼装为标准 ReplayBundle。"""
    sorted_events = sorted(events, key=lambda e: (e.detected_at, e.event_id))
    sorted_alerts = sorted(alerts, key=lambda a: (a.created_at, a.alert_id))
    sorted_pushes = sorted(push_logs, key=lambda p: (p.sent_at, p.push_id))

    start_time = (
        sorted_events[0].occurred_at
        if sorted_events
        else (
            sorted_alerts[0].created_at
            if sorted_alerts
            else datetime.now(SHANGHAI).isoformat(timespec="seconds")
        )
    )
    resolved_date = event_date or start_time[:10]
    eval_report = (
        evaluation if (evaluation is not None and evaluation.sample_size > 0) else None
    )
    timeline = build_timeline(
        events=sorted_events,
        alerts=sorted_alerts,
        push_logs=sorted_pushes,
        evaluation=eval_report,
    )
    acts = build_acts(timeline, fallback_start=start_time)

    meta = ReplayMeta(
        story_title=story_title,
        event_date=resolved_date,
        start_time=start_time,
        is_historical_replay=True,
        exported_at=exported_at or datetime.now(SHANGHAI).isoformat(timespec="seconds"),
    )
    return ReplayBundle(
        meta=meta,
        acts=acts,
        portfolios=portfolios,
        relations=relations or [],
        events=sorted_events,
        alerts=sorted_alerts,
        push_logs=sorted_pushes,
        timeline=timeline,
        evaluation=eval_report,
    )


def _without_materials(alert: RiskAlert) -> RiskAlert:
    """What a consultation was given may quote tables that a person imported."""
    if "materials" in (alert.model_extra or {}):
        return alert.model_copy(update={"materials": []})
    return alert


def export_replay_file(
    output_path: Path,
    *,
    store: SentinelStore | None = None,
    bundle: ReplayBundle | None = None,
    portfolios: list[Portfolio] | None = None,
    relations: list[RelationEdge] | None = None,
    evaluation: EvaluationReport | None = None,
    story_title: str = "CPI 之夜",
    event_date: str | None = None,
) -> ReplayBundle:
    """导出 replay.json 并在落盘前强制通过敏感信息审计。"""
    if bundle is None:
        if store is None:
            raise ValueError("必须提供 store 或 bundle 之一")
        # The replay is labelled as a record of real events, so simulated cases stay out.
        rows = [
            _without_materials(r["alert"])
            for r in store.list_alert_rows(limit=500)
            if not r["is_simulated"] and r["category"] not in ("aml", "payment")
        ]
        shown = {a.alert_id for a in rows}
        bundle = build_replay_bundle(
            events=[
                e
                for e in store.list_events()
                if e.event_type != "suspicious_transaction"
            ],
            alerts=rows,
            push_logs=[p for p in store.list_push_logs() if p.alert_id in shown],
            portfolios=portfolios or [],
            relations=relations,
            evaluation=evaluation,
            story_title=story_title,
            event_date=event_date,
        )

    serialized = json.dumps(
        bundle.model_dump(mode="json"),
        ensure_ascii=False,
        indent=2,
    )
    violations = audit_replay_payload(serialized)
    if violations:
        raise ValueError(
            "回放文件安全审计未通过，拒绝导出！检出敏感项：" + "、".join(violations)
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(serialized + "\n", encoding="utf-8")
    return bundle
