"""银行反洗钱（AML）可疑交易监测演示 HTTP API（独立模块，由 A 接入主服务）。

接口列表：
- GET  /api/v1/aml/demo                     获取模拟香港银行流水、3 条规则、命中案例（合并人工复核状态）与 Event 契约
- POST /api/v1/aml/scan                     提交自定义模拟流水执行 3 条规则扫描
- POST /api/v1/aml/cases/{case_id}/review   提交合规人工复核决策并持久化留痕
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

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


def get_aml_review_store() -> AmlReviewStore:
    """按环境变量动态获取 AmlReviewStore（便于单测通过 FINGENT_AML_DB 隔离临时库）。"""
    return AmlReviewStore()


class AmlScanRequest(BaseModel):
    transactions: list[BankTransaction] = Field(default_factory=list)
    config: AmlRuleConfig | None = None


class AmlReviewRequest(BaseModel):
    action: AmlReviewAction
    checked_item_ids: list[str] = Field(default_factory=list)
    operator: str = "合规复核员"
    note: str = ""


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


@router.get("/demo")
async def get_aml_demo(
    rule_code: Annotated[AmlRuleCode | None, Query()] = None,
) -> dict[str, Any]:
    """返回模拟香港银行交易流水、规则配置、可疑交易案例（合并人工复核状态）与事件列表。"""
    transactions = get_simulated_transactions()
    store = get_aml_review_store()
    all_cases = store.apply_reviews(detect_suspicious_cases(transactions))
    shown_cases = (
        [c for c in all_cases if c.rule_code == rule_code]
        if rule_code is not None
        else all_cases
    )
    return {
        "success": True,
        "is_simulated": True,
        "disclaimer": AML_DISCLAIMER,
        "rules": list_rule_definitions(),
        "summary": _build_summary(transactions, all_cases),
        "transactions": [tx.model_dump(mode="json") for tx in transactions],
        "cases": [c.model_dump(mode="json") for c in shown_cases],
        "events": [case_to_event_dict(c) for c in shown_cases],
    }


@router.post("/scan")
async def scan_aml_transactions(req: AmlScanRequest) -> dict[str, Any]:
    """对提交的模拟交易流水执行 3 条 AML 规则扫描并返回命中案例与事件契约。"""
    cases = detect_suspicious_cases(req.transactions, config=req.config)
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
async def review_aml_case(case_id: str, req: AmlReviewRequest) -> dict[str, Any]:
    """记录并持久化人工合规复核结果；未知案例返回 404。"""
    transactions = get_simulated_transactions()
    demo_cases = detect_suspicious_cases(transactions)
    target = next((c for c in demo_cases if c.case_id == case_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail=f"可疑交易案例不存在: {case_id}")

    store = get_aml_review_store()
    store.save_review(
        case_id,
        action=req.action,
        checked_item_ids=req.checked_item_ids,
        operator=req.operator,
        note=req.note,
    )
    updated_case = store.apply_reviews([target])[0]
    return {
        "success": True,
        "is_simulated": True,
        "message": "已完成合规人工复核并写入留痕记录",
        "case": updated_case.model_dump(mode="json"),
        "event": case_to_event_dict(updated_case),
    }
