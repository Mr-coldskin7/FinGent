"""Suspicious-transaction cases as alerts of one account.

Reviews are private to an account, so each account gets its own copy of the alerts. The
review store holds the decision; the alert only mirrors it, and every read brings the two
back in step. That also covers a crash between the two databases.
"""

from __future__ import annotations

from Sentinel.imports import ImportStore
from Sentinel.payments import Payment, check_waiting, simulated_events, to_event
from Sentinel.policy import Policy, PolicyStore
from Sentinel.runner import aml_rule_alert
from Sentinel.schemas import Event, ResolutionRecord, RiskAlert
from Sentinel.store import SentinelStore, owner_suffix
from Sentinel.suspicious_tx import (
    AmlReviewAction,
    AmlReviewStore,
    BankTransaction,
    case_to_event_dict,
    detect_suspicious_cases,
    get_simulated_transactions,
)


def _imported_rows(owner: str, policy: Policy) -> list[dict]:
    """The same rules over the records this account imported."""
    store = ImportStore(owner)
    transactions = [
        BankTransaction.model_validate(r) for r in store.rows("transactions")
    ]
    cases = detect_suspicious_cases(transactions, config=policy.aml)
    executed, waiting = split_payments(store.rows("payments"))
    return [
        *(
            case_to_event_dict(c.model_copy(update={"is_simulated": False}))
            for c in cases
        ),
        *(
            to_event(c, imported=True)
            for c in check_waiting(executed, waiting, policy.payments)
            if c.held
        ),
    ]


def split_payments(rows: list[dict]) -> tuple[list[Payment], list[Payment]]:
    """(executed, waiting)"""
    executed: list[Payment] = []
    waiting: list[Payment] = []
    for r in rows:
        (executed if r["executed"] else waiting).append(Payment.model_validate(r))
    return executed, waiting


def bank_cases(owner: str, policy: Policy | None = None) -> dict[str, Event]:
    """Case id -> event of this account, by its own rules unless others are given. Every bank
    record joins the common list here."""
    policy = policy or PolicyStore(owner).current().policy
    found = detect_suspicious_cases(get_simulated_transactions(), config=policy.aml)
    out: dict[str, Event] = {}
    for row in [
        *map(case_to_event_dict, found),
        *simulated_events(policy.payments),
        *_imported_rows(owner, policy),
    ]:
        event = Event.model_validate(row)
        case_id = str(event.raw_data.get("case_id") or event.event_id)
        event.event_id += owner_suffix(owner)
        out[case_id] = event
    return out


def _resolution(review: dict) -> ResolutionRecord:
    dismissed = review["action"] == "dismissed"
    return ResolutionRecord(
        action="ignored" if dismissed else "confirmed",
        decision=review["action"],
        operator=review["operator"],
        checked_item_ids=review["checked_item_ids"],
        note="" if dismissed else review["note"],
        reason=review["note"] if dismissed else "",
        resolved_at=review["reviewed_at"],
    )


def _refresh(store: SentinelStore, event: Event, alert: RiskAlert) -> RiskAlert:
    """Bring a case stored by an older version up to date, e.g. with its transactions."""
    old = store.get_event(event.event_id)
    if old is None or old == event:
        return alert
    store.update_event(event)
    if alert.status == "pending" and (old.title, old.summary) != (
        event.title,
        event.summary,
    ):  # other facts: an earlier consultation no longer applies
        return store.replace_pending_alert(aml_rule_alert(event))
    fresh = aml_rule_alert(event).risk_level
    if alert.status == "pending" and alert.risk_level != fresh:  # other rules
        return store.replace_pending_alert(
            alert.model_copy(update={"risk_level": fresh})
        )
    return alert


def sync_aml_alerts(owner: str) -> dict[str, RiskAlert]:
    """Case id -> alert of this account, created on first sight and in step with its review."""
    store, reviews = SentinelStore(owner=owner), AmlReviewStore(owner=owner)
    decided = reviews.list_reviews()
    out: dict[str, RiskAlert] = {}
    cases = bank_cases(owner)
    store.forget_imported({e.event_id for e in cases.values()})
    for case_id, event in cases.items():
        alert = store.alert_for_event(event.event_id)
        if alert is None:
            store.save_event(event)
            alert = aml_rule_alert(event)
            store.save_alert(alert)
        else:
            alert = _refresh(store, event, alert)
        review = decided.get(case_id)
        if review is None and alert.resolution is not None:
            # Handled before the two were connected: carry the decision over once.
            old = alert.resolution
            action: AmlReviewAction = old.decision or (
                "dismissed" if old.action == "ignored" else "confirmed_suspicious"
            )
            items = {i.id for i in alert.human_confirm_items}
            review = reviews.save_review(
                case_id,
                action=action,
                checked_item_ids=[i for i in old.checked_item_ids if i in items],
                operator=old.operator,
                note=old.note or old.reason,
                reviewed_at=old.resolved_at,
            )
        if review is not None and alert.resolution != (new := _resolution(review)):
            alert = store.resolve(alert.alert_id, new) or alert
        out[case_id] = alert
    return out


def decide_case(
    owner: str,
    case_id: str,
    action: AmlReviewAction,
    checked_item_ids: list[str],
    operator: str,
    note: str,
) -> RiskAlert:
    AmlReviewStore(owner=owner).save_review(
        case_id,
        action=action,
        checked_item_ids=checked_item_ids,
        operator=operator,
        note=note,
    )
    return sync_aml_alerts(owner)[case_id]
