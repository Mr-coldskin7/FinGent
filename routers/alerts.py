"""全天候哨兵预警 API（Role 2 产出，供 Role 3 风险指挥中心调用）。

接口列表（遵循统一数据格式契约 v1.0）：
- GET  /api/v1/alerts                   预警列表（按来源类别/风险等级/状态/标的/组合过滤，sort=urgent 时最紧急的在前）
- GET  /api/v1/alerts/{alert_id}        预警详情（含事件、会诊过程、证据、推送记录和六个环节的实际状态）
- POST /api/v1/alerts/{alert_id}/confirm 人工确认预警（勾选核对项并留痕）
- POST /api/v1/alerts/{alert_id}/ignore  忽略预警（记录忽略原因）
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from Data.accounts import owner
from Sentinel.mine import MineStore
from Sentinel.aml_alerts import decide_case, sync_aml_alerts
from Sentinel.flow import consulted_roles, flow_steps
from Sentinel.portfolios import load_portfolios, universe_symbols
from Sentinel.schemas import AlertStatus, RiskLevel
from Sentinel.store import CATEGORY_LABELS, SentinelStore
from Sentinel.suspicious_tx import AmlReviewAction

router = APIRouter(prefix="/api/v1", tags=["sentinel-alerts"])


def get_sentinel_store() -> SentinelStore:
    """按环境变量动态获取 SentinelStore（便于单测隔离临时数据库）。"""
    return SentinelStore(owner=owner())


class ConfirmAlertRequest(BaseModel):
    checked_item_ids: list[str] = Field(default_factory=list)
    operator: str = "风控经理"
    note: str = ""
    # Only for bank cases, where confirming has two outcomes.
    decision: Literal["confirmed_suspicious", "escalated"] = "confirmed_suspicious"


class IgnoreAlertRequest(BaseModel):
    reason: str = ""
    operator: str = "风控经理"


def _public(row: dict[str, Any]) -> dict[str, Any]:
    """The alert plus what the page needs to place it: source, simulated, consulted."""
    return {
        **row["alert"].model_dump(mode="json"),
        "category": row["category"],
        "category_label": CATEGORY_LABELS[row["category"]],
        "is_simulated": row["is_simulated"],
        "private": row["private"],
        "consulted": consulted_roles(row["alert"])[0] > 0,
    }


@router.get("/alerts")
def list_alerts(
    risk_level: Annotated[Optional[RiskLevel], Query()] = None,
    status: Annotated[Optional[AlertStatus | Literal["handled"]], Query()] = None,
    category: Annotated[Optional[str], Query()] = None,
    symbol: Annotated[Optional[str], Query()] = None,
    portfolio_id: Annotated[Optional[str], Query()] = None,
    sort: Annotated[Literal["recent", "urgent"], Query()] = "recent",
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
):
    if category and category not in CATEGORY_LABELS:
        raise HTTPException(422, f"没有这个来源类别: {category}")
    sync_aml_alerts(owner())
    store = get_sentinel_store()
    demo = MineStore(owner()).preferences().demo_data
    rows = store.list_alert_rows(
        simulated=demo,
        risk_level=risk_level,
        status=status,
        category=category,
        symbol=symbol,
        portfolio_id=portfolio_id,
        urgent_first=sort == "urgent",
        limit=limit,
    )
    found = store.category_counts(demo)
    return {
        "success": True,
        "total": len(rows),
        "counts": store.alert_counts(),
        "categories": [
            {"id": k, "label": v, "count": found[k]}
            for k, v in CATEGORY_LABELS.items()
            if k in found
        ],
        "alerts": [_public(r) for r in rows],
    }


@router.get("/alerts/{alert_id}")
def get_alert_detail(alert_id: str):
    sync_aml_alerts(owner())
    detail = get_sentinel_store().get_alert_detail(alert_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"预警不存在: {alert_id}")
    alert, event, logs = detail["alert"], detail["event"], detail["push_logs"]
    return {
        "success": True,
        "alert": _public(detail),
        "event": event.model_dump(mode="json") if event else None,
        "push_logs": [p.model_dump(mode="json") for p in logs],
        "flow": flow_steps(alert, event, logs, private=detail["private"]),
    }


def _decide_aml(
    alert_id: str,
    action: AmlReviewAction,
    checked_item_ids: list[str],
    operator: str,
    note: str,
) -> bool:
    """A bank case is decided in its review store; False when this is another alert."""
    for case_id, alert in sync_aml_alerts(owner()).items():
        if alert.alert_id == alert_id:
            if set(checked_item_ids) - {i.id for i in alert.human_confirm_items}:
                raise HTTPException(422, "存在不属于该案例的核对项")
            decide_case(owner(), case_id, action, checked_item_ids, operator, note)
            return True
    return False


def _decided(alert_id: str, updated: bool, message: str) -> dict[str, Any]:
    rows = get_sentinel_store().list_alert_rows(alert_id=alert_id) if updated else []
    if not rows:
        raise HTTPException(status_code=404, detail=f"预警不存在: {alert_id}")
    return {"success": True, "message": message, "alert": _public(rows[0])}


@router.post("/alerts/{alert_id}/confirm")
def confirm_alert(alert_id: str, req: ConfirmAlertRequest):
    updated = _decide_aml(
        alert_id, req.decision, req.checked_item_ids, req.operator, req.note
    ) or get_sentinel_store().confirm_alert(
        alert_id,
        checked_item_ids=req.checked_item_ids,
        operator=req.operator,
        note=req.note,
    )
    return _decided(alert_id, bool(updated), "已完成人工确认并写入留痕记录")


@router.post("/alerts/{alert_id}/ignore")
def ignore_alert(alert_id: str, req: IgnoreAlertRequest):
    updated = _decide_aml(
        alert_id, "dismissed", [], req.operator, req.reason
    ) or get_sentinel_store().ignore_alert(
        alert_id, reason=req.reason, operator=req.operator
    )
    return _decided(alert_id, bool(updated), "已忽略该条预警并记录原因")


@router.get("/sentinel/status")
def get_sentinel_status():
    """哨兵运行概览：组合数、监控标的数、预警计数、最近运行与待恢复任务数。"""
    store = get_sentinel_store()
    portfolios = load_portfolios()  # what the patrol watches, not personal holdings
    incomplete = store.get_incomplete_runs()
    return {
        "success": True,
        "portfolio_count": len(portfolios),
        "monitored_symbols": universe_symbols(portfolios),
        "alert_counts": store.alert_counts(),
        "incomplete_runs": len(incomplete),
        "recent_runs": store.list_runs(limit=10),
    }
