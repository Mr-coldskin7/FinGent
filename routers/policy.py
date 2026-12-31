"""Read, try out and save the risk rules of an account."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from Data.accounts import owner
from Risk.assess import grade
from Risk.policy import Grading
from Risk.schemas import AffectedHolding, MarketEvent
from Sentinel.aml_alerts import bank_cases, sync_aml_alerts
from Sentinel.mine import MineStore
from Sentinel.payments import PaymentRules
from Sentinel.policy import Policy, PolicyStore, Saved
from Sentinel.runner import aml_rule_alert
from Sentinel.schemas import Event, RiskAlert
from Sentinel.store import SentinelStore
from Sentinel.suspicious_tx import AmlRuleConfig

router = APIRouter(prefix="/api/v1/risk/policy", tags=["risk-policy"])


class PolicyChange(BaseModel):
    """The parts that change; the others stay as they are saved."""

    grading: Grading | None = None
    payments: PaymentRules | None = None
    aml: AmlRuleConfig | None = None

    def on(self, policy: Policy) -> Policy:
        return policy.model_copy(update={k: v for k, v in self if v is not None})


def _shown(saved: Saved) -> dict[str, Any]:
    return {
        "success": True,
        "policy": saved.policy.model_dump(mode="json"),
        "defaults": Policy().model_dump(mode="json"),
        "version": saved.version,
        "saved_at": saved.saved_at,
    }


def regrade(alert: RiskAlert, event: Event, rules: Grading) -> str:
    """The level the stored opinions and holdings would get under other rules."""
    extra = alert.model_extra or {}
    drivers = " ".join(extra.get("risk_drivers") or [])
    # Alerts from before the vote was stored name it only in the reasons.
    vote = extra.get("final_vote") or (
        "STRONG_SELL" if "STRONG_SELL" in drivers else ""
    )
    return grade(
        MarketEvent.model_validate(event.model_dump(mode="json")),
        {
            v.agent: {"vote": v.vote, "error": getattr(v, "degraded", False)}
            for v in alert.agent_votes
        },
        vote,
        [
            AffectedHolding.model_validate(h.model_dump(mode="json"))
            for h in alert.affected_holdings
        ],
        rules,
    )[0]


def _bank(user: str, policy: Policy) -> dict[str, tuple[str, str]]:
    """Payment or case -> (title, level)"""
    out = {}
    demo = MineStore(user).preferences().demo_data
    for case_id, event in bank_cases(user, policy).items():
        if event.raw_data.get("is_simulated") and not demo:
            continue
        payment = event.raw_data.get("payment") or {}
        alert = aml_rule_alert(event)
        out[payment.get("payment_id") or case_id] = (alert.title, alert.risk_level)
    return out


def compare(user: str, change: PolicyChange) -> dict[str, Any]:
    """Nothing is saved. `None` as a level means no alert."""
    old = PolicyStore(user).current().policy
    new = change.on(old)
    checked = 0
    changes: list[dict[str, Any]] = []

    def note(title: str, before: str | None, after: str | None) -> None:
        nonlocal checked
        checked += 1
        if before != after:
            changes.append({"title": title, "before": before, "after": after})

    if change.grading:
        store = SentinelStore(owner=user)
        for alert in store.list_alerts(limit=500):
            # Only a consultation is graded with these rules.
            if (alert.model_extra or {}).get("risk_score") is None:
                continue
            if event := store.get_event(alert.event_id):
                if event.event_type == "suspicious_transaction":
                    continue
                note(
                    alert.title,
                    regrade(alert, event, old.grading),
                    regrade(alert, event, new.grading),
                )
    if change.payments or change.aml:
        before, after = _bank(user, old), _bank(user, new)
        for key in {**before, **after}:
            title = (after.get(key) or before[key])[0]
            note(
                title,
                before[key][1] if key in before else None,
                after[key][1] if key in after else None,
            )
    return {"success": True, "checked": checked, "changes": changes}


@router.get("")
def get_policy():
    return _shown(PolicyStore(owner()).current())


@router.post("/preview")
async def preview_policy(change: PolicyChange):
    return await asyncio.to_thread(compare, owner(), change)


@router.put("")
def save_policy(change: PolicyChange):
    store = PolicyStore(owner())
    old = store.current()
    new = change.on(old.policy)
    if new == old.policy:
        return _shown(old)
    saved = store.save(new)
    if change.payments or change.aml:
        # Alerts that only the old rules raised go, unless somebody has worked on them.
        ids = [
            {e.event_id for e in bank_cases(store.owner, p).values()}
            for p in (old.policy, new)
        ]
        gone = set()
        for event_id in ids[0] - ids[1]:
            alert = store.db.alert_for_event(event_id)
            if alert and not (alert.model_extra or {}).get("consulted_at"):
                gone.add(event_id)
        store.db.forget_open(gone)
        sync_aml_alerts(store.owner)
    return _shown(saved)
