"""全天候哨兵预警 API（Role 2 产出，供 Role 3 风险指挥中心调用）。

接口列表（遵循统一数据格式契约 v1.0）：
- GET  /api/v1/alerts                   预警列表（支持按风险等级/状态/标的/组合过滤）
- GET  /api/v1/alerts/{alert_id}        预警详情（含事件、会诊过程、证据、推送记录）
- POST /api/v1/alerts/{alert_id}/confirm 人工确认预警（勾选核对项并留痕）
- POST /api/v1/alerts/{alert_id}/ignore  忽略预警（记录忽略原因）
"""

from __future__ import annotations

from typing import Annotated, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from Data.accounts import owner
from Sentinel.portfolios import load_portfolios, universe_symbols
from Sentinel.schemas import AlertStatus, RiskLevel
from Sentinel.store import SentinelStore

router = APIRouter(prefix="/api/v1", tags=["sentinel-alerts"])


def get_sentinel_store() -> SentinelStore:
    """按环境变量动态获取 SentinelStore（便于单测隔离临时数据库）。"""
    return SentinelStore(owner=owner())


class ConfirmAlertRequest(BaseModel):
    checked_item_ids: list[str] = Field(default_factory=list)
    operator: str = "风控经理"
    note: str = ""


class IgnoreAlertRequest(BaseModel):
    reason: str = ""
    operator: str = "风控经理"


@router.get("/alerts")
async def list_alerts(
    risk_level: Annotated[Optional[RiskLevel], Query()] = None,
    status: Annotated[Optional[AlertStatus], Query()] = None,
    symbol: Annotated[Optional[str], Query()] = None,
    portfolio_id: Annotated[Optional[str], Query()] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
):
    store = get_sentinel_store()
    alerts = store.list_alerts(
        risk_level=risk_level,
        status=status,
        symbol=symbol,
        portfolio_id=portfolio_id,
        limit=limit,
    )
    return {
        "success": True,
        "total": len(alerts),
        "counts": store.alert_counts(),
        "alerts": [a.model_dump(mode="json") for a in alerts],
    }


@router.get("/alerts/{alert_id}")
async def get_alert_detail(alert_id: str):
    store = get_sentinel_store()
    detail = store.get_alert_detail(alert_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"预警不存在: {alert_id}")
    return {
        "success": True,
        "alert": detail["alert"].model_dump(mode="json"),
        "event": (detail["event"].model_dump(mode="json") if detail["event"] else None),
        "push_logs": [p.model_dump(mode="json") for p in detail["push_logs"]],
    }


@router.post("/alerts/{alert_id}/confirm")
async def confirm_alert(alert_id: str, req: ConfirmAlertRequest):
    store = get_sentinel_store()
    updated = store.confirm_alert(
        alert_id,
        checked_item_ids=req.checked_item_ids,
        operator=req.operator,
        note=req.note,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"预警不存在: {alert_id}")
    return {
        "success": True,
        "message": "已完成人工确认并写入留痕记录",
        "alert": updated.model_dump(mode="json"),
    }


@router.post("/alerts/{alert_id}/ignore")
async def ignore_alert(alert_id: str, req: IgnoreAlertRequest):
    store = get_sentinel_store()
    updated = store.ignore_alert(
        alert_id,
        reason=req.reason,
        operator=req.operator,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"预警不存在: {alert_id}")
    return {
        "success": True,
        "message": "已忽略该条预警并记录原因",
        "alert": updated.model_dump(mode="json"),
    }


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
