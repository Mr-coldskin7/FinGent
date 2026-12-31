"""银行反洗钱（AML）可疑交易监测演示 HTTP API（独立模块，由 A 接入主服务）。

接口列表：
- GET  /api/v1/aml/demo                     获取模拟香港银行流水、3 条规则、命中案例（合并当前账号人工复核状态）与 Event 契约
- POST /api/v1/aml/scan                     提交自定义模拟流水执行 3 条规则扫描
- POST /api/v1/aml/cases/{case_id}/review   提交当前账号合规人工复核决策并持久化留痕
"""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Path, Query
from pydantic import BaseModel, Field

from Data.accounts import owner
from Sentinel.aml_alerts import decide_case, sync_aml_alerts
from Sentinel.payments import DISCLAIMER as PAYMENT_DISCLAIMER
from Sentinel.payments import (
    RULE_NAMES,
    check_waiting,
    describe_rules,
    simulated_payments,
    to_event,
)
from Sentinel.policy import PolicyStore
from Sentinel.schemas import RiskAlert
from Sentinel.suspicious_tx import (
    AML_DISCLAIMER,
    AmlReviewAction,
    AmlReviewStore,
    AmlRuleCode,
    AmlRuleConfig,
    BankTransaction,
    SuspiciousCase,
    case_to_event_dict,
    detect_suspicious_cases,
    get_simulated_transactions,
    list_rule_definitions,
)

router = APIRouter(prefix="/api/v1/aml", tags=["aml-demo"])

ReviewItemId = Annotated[str, Field(min_length=1, max_length=128)]


def get_aml_review_store(current_owner: str | None = None) -> AmlReviewStore:
    """按环境变量与当前登录账号获取隔离的 AmlReviewStore。"""
    resolved_owner = owner() if current_owner is None else current_owner
    return AmlReviewStore(owner=resolved_owner)


class AmlScanRequest(BaseModel):
    transactions: list[BankTransaction] = Field(default_factory=list, max_length=500)
    config: AmlRuleConfig | None = None


class AmlReviewRequest(BaseModel):
    action: AmlReviewAction
    checked_item_ids: list[ReviewItemId] = Field(default_factory=list, max_length=20)
    operator: str = Field(default="合规复核员", max_length=64)
    note: str = Field(default="", max_length=500)


def _build_summary(
    transactions: list[BankTransaction], cases: list[SuspiciousCase]
) -> dict[str, Any]:
    return {
        "total_transactions": len(transactions),
        "total_accounts": len({tx.account_id for tx in transactions}),
        "total_cases": len(cases),
        "high_risk_cases": sum(1 for c in cases if c.risk_level == "HIGH"),
        "medium_risk_cases": sum(1 for c in cases if c.risk_level == "MEDIUM"),
        "pending_review_cases": sum(1 for c in cases if c.review_status == "pending"),
        "reviewed_cases": sum(1 for c in cases if c.review_status != "pending"),
        "by_rule": {
            "structuring": sum(1 for c in cases if c.rule_code == "structuring"),
            "rapid_pass_through": sum(
                1 for c in cases if c.rule_code == "rapid_pass_through"
            ),
            "late_night_large": sum(
                1 for c in cases if c.rule_code == "late_night_large"
            ),
        },
        "by_status": {
            "pending": sum(1 for c in cases if c.review_status == "pending"),
            "confirmed_suspicious": sum(
                1 for c in cases if c.review_status == "confirmed_suspicious"
            ),
            "escalated": sum(1 for c in cases if c.review_status == "escalated"),
            "dismissed": sum(1 for c in cases if c.review_status == "dismissed"),
        },
    }


def _with_alert(case: SuspiciousCase, alert: RiskAlert) -> dict[str, Any]:
    """The case, its alert in the common list and what the consultation concluded."""
    return {
        **case.model_dump(mode="json"),
        "alert_id": alert.alert_id,
        "aml_panel": (alert.model_extra or {}).get("aml_panel"),
    }


def _load_demo_payload(
    current_owner: str, rule_code: AmlRuleCode | None
) -> dict[str, Any]:
    transactions = get_simulated_transactions()
    rules = PolicyStore(current_owner).current().policy.aml
    alerts = sync_aml_alerts(current_owner)
    store = get_aml_review_store(current_owner)
    all_cases = store.apply_reviews(detect_suspicious_cases(transactions, config=rules))
    shown_cases = (
        [c for c in all_cases if c.rule_code == rule_code]
        if rule_code is not None
        else all_cases
    )
    return {
        "success": True,
        "is_simulated": True,
        "disclaimer": AML_DISCLAIMER,
        "rules": list_rule_definitions(rules),
        "summary": _build_summary(transactions, all_cases),
        "transactions": [tx.model_dump(mode="json") for tx in transactions],
        "cases": [_with_alert(c, alerts[c.case_id]) for c in shown_cases],
        "events": [case_to_event_dict(c) for c in shown_cases],
    }


def _save_case_review(
    current_owner: str, case_id: str, req: AmlReviewRequest
) -> tuple[SuspiciousCase, RiskAlert]:
    transactions = get_simulated_transactions()
    rules = PolicyStore(current_owner).current().policy.aml
    demo_cases = detect_suspicious_cases(transactions, config=rules)
    target = next((c for c in demo_cases if c.case_id == case_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail=f"可疑交易案例不存在: {case_id}")

    valid_item_ids = {str(item["id"]) for item in target.human_confirm_items}
    invalid_ids = [
        item_id for item_id in req.checked_item_ids if item_id not in valid_item_ids
    ]
    if invalid_ids:
        raise HTTPException(
            status_code=422,
            detail=f"存在不属于该案例的合规核对项 ID: {', '.join(invalid_ids)}",
        )

    alert = decide_case(
        current_owner,
        case_id,
        req.action,
        req.checked_item_ids,
        req.operator,
        req.note,
    )
    return get_aml_review_store(current_owner).apply_reviews([target])[0], alert


@router.get("/payments")
def list_payment_checks() -> dict[str, Any]:
    """待执行付款指令的检查结果（模拟数据）；被暂缓的可以在风险指挥中心里会诊和处理。"""
    rules = PolicyStore(owner()).current().policy.payments
    alerts = sync_aml_alerts(owner())
    rows = []
    for check in check_waiting(*simulated_payments(), rules):
        alert = alerts[to_event(check)["event_id"]] if check.held else None
        rows.append(
            {
                **check.model_dump(mode="json"),
                "held": check.held,
                "alert_id": alert.alert_id if alert else None,
                "decision": alert.resolution.decision
                if alert and alert.resolution
                else None,
            }
        )
    return {
        "success": True,
        "is_simulated": True,
        "disclaimer": PAYMENT_DISCLAIMER,
        "rules": [
            {"rule_code": code, "label": RULE_NAMES[code], "description": text}
            for code, text in describe_rules(rules).items()
        ],
        "payments": rows,
    }


@router.get("/demo")
async def get_aml_demo(
    rule_code: Annotated[AmlRuleCode | None, Query()] = None,
) -> dict[str, Any]:
    """返回模拟香港银行交易流水、规则配置、可疑交易案例（合并当前账号人工复核状态）与事件列表。"""
    current_owner = owner()
    return await asyncio.to_thread(_load_demo_payload, current_owner, rule_code)


@router.post("/scan")
async def scan_aml_transactions(req: AmlScanRequest) -> dict[str, Any]:
    """对提交的模拟交易流水执行 3 条 AML 规则扫描并返回命中案例与事件契约。"""
    cases = await asyncio.to_thread(
        detect_suspicious_cases, req.transactions, req.config
    )
    return {
        "success": True,
        "is_simulated": True,
        "disclaimer": AML_DISCLAIMER,
        "total_transactions": len(req.transactions),
        "total_cases": len(cases),
        "cases": [c.model_dump(mode="json") for c in cases],
        "events": [case_to_event_dict(c) for c in cases],
    }


@router.post("/cases/{case_id}/review")
async def review_aml_case(
    case_id: Annotated[str, Path(min_length=1, max_length=128)],
    req: AmlReviewRequest,
) -> dict[str, Any]:
    """记录并持久化当前账号的人工合规复核结果；未知案例返回 404，非法核对项返回 422。"""
    current_owner = owner()
    updated_case, alert = await asyncio.to_thread(
        _save_case_review, current_owner, case_id, req
    )
    return {
        "success": True,
        "is_simulated": True,
        "message": "已完成合规人工复核并写入留痕记录",
        "case": _with_alert(updated_case, alert),
        "event": case_to_event_dict(updated_case),
    }
