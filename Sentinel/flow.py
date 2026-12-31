"""The six steps of one alert, read from what is stored. A step that did not happen says so."""

from __future__ import annotations

from typing import Any, Literal

from Sentinel.financials import SOURCE_ID, load_credit_watch
from Sentinel.schemas import Event, PushLog, RiskAlert

StepState = Literal["done", "waiting", "none", "failed", "dry_run"]

LEVELS = {"HIGH": "高风险", "MEDIUM": "中风险", "LOW": "低风险"}
CHANNELS = {"feishu": "飞书", "wecom": "企业微信", "dry_run": "演练"}
DECISIONS = {
    "confirmed_suspicious": "已确认可疑",
    "escalated": "已升级合规上报",
    "dismissed": "已标记误报",
}
PAYMENT_DECISIONS = {
    "confirmed_suspicious": "已拒绝付款",
    "escalated": "已升级处理",
    "dismissed": "核实无误，已放行",
}


def consulted_roles(alert: RiskAlert) -> tuple[int, int]:
    """(finished, asked) roles of a real consultation; the rule baseline is not one."""
    extra = alert.model_extra or {}
    if panel := extra.get("aml_panel"):
        opinions = panel.get("opinions") or []
        return sum(bool(o.get("recommendation")) for o in opinions), len(opinions)
    votes = [v for v in alert.agent_votes if v.agent != "sentinel-rule"]
    failed = sum(bool((v.model_extra or {}).get("degraded")) for v in votes)
    return len(votes) - failed, len(votes)


def _found(event: Event | None) -> tuple[StepState, str, str | None]:
    if event is None:
        return "none", "没有找到原始事件", None
    return "done", event.source_name or "未注明来源", event.detected_at


def _linked(alert: RiskAlert, event: Event | None) -> tuple[StepState, str]:
    if event is not None and event.event_type == "suspicious_transaction":
        account = event.raw_data.get("account_id")
        count = len(event.raw_data.get("matched_tx_ids") or [])
        if not count:
            return "none", "没有关联交易"
        return (
            "done",
            f"账户 {account}，{count} 笔交易" if account else f"{count} 笔交易",
        )
    held = alert.affected_holdings
    if not held and event and event.raw_data.get("source_id") == SOURCE_ID:
        if event.symbol in {c["symbol"] for c in load_credit_watch()["companies"]}:
            return "done", "在贷后观察名单里（演示），不在持仓里"
    if not held:
        return "none", "没有关联到持仓"
    direct = sum(h.relation == "direct" for h in held)
    return "done", f"直接持仓 {direct} 处，间接 {len(held) - direct} 处"


def _consulted(alert: RiskAlert) -> tuple[StepState, str]:
    done, asked = consulted_roles(alert)
    if not asked:
        return "none", "未会诊"
    if not done:
        return "failed", "会诊没有完成"
    text = f"{done} 个角色完成"
    if panel := (alert.model_extra or {}).get("aml_panel"):
        text = f"{panel['recommendation']}，{text}"
    return "done", text + (f"，{asked - done} 个未完成" if done < asked else "")


def _reviewed(
    alert: RiskAlert, event: Event | None
) -> tuple[StepState, str, str | None]:
    r = alert.resolution
    if alert.status == "pending":
        return "waiting", f"待确认，{len(alert.human_confirm_items)} 项要核对", None
    payment = event and event.raw_data.get("kind") == "payment_instruction"
    text = (PAYMENT_DECISIONS if payment else DECISIONS).get(
        (r and r.decision) or ""
    ) or ("已确认" if alert.status == "confirmed" else "已忽略")
    return "done", text, r.resolved_at if r else None


def _pushed(
    alert: RiskAlert, logs: list[PushLog], *, simulated: bool, private: bool
) -> tuple[StepState, str, str | None]:
    for status in ("sent", "failed", "dry_run"):
        hits = [p for p in logs if p.status == status]
        if not hits:
            continue
        names = "、".join(dict.fromkeys(CHANNELS[p.channel] for p in hits))
        if status == "sent":
            return "done", f"已推送到{names}", hits[0].sent_at
        if status == "failed":
            return "failed", f"推送到{names}失败", hits[-1].sent_at
        return "dry_run", "演练，没有真的发出", hits[0].sent_at
    if simulated:
        return "none", "模拟数据，不推送", None
    if private:
        return "none", "未推送，只有你能看到", None
    if alert.risk_level == "LOW":
        return "none", "未推送，低风险不自动推送", None
    return "none", "未推送", None


def flow_steps(
    alert: RiskAlert, event: Event | None, logs: list[PushLog], *, private: bool
) -> list[dict[str, Any]]:
    simulated = event is not None and event.raw_data.get("is_simulated") is True
    rows: list[tuple[str, tuple[StepState, str, str | None]]] = [
        ("预警", _found(event)),
        ("关联对象", (*_linked(alert, event), None)),
        ("分级", ("done", LEVELS[alert.risk_level], None)),
        (
            "会诊",
            (*_consulted(alert), (alert.model_extra or {}).get("consulted_at")),
        ),
        ("人工确认", _reviewed(alert, event)),
        ("推送", _pushed(alert, logs, simulated=simulated, private=private)),
    ]
    return [
        {"step": name, "state": state, "text": text, "at": at}
        for name, (state, text, at) in rows
    ]
