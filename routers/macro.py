"""宏观监测仪表盘 API（US / HK / CN 核心宏观指标、收益率利差、发布倒计时与 FOMC 周期轴）。

接口列表：
- GET /api/v1/macro/overview              宏观监测完整概览（支持 ?refresh=true 强制刷新）
- GET /api/v1/macro/series/{indicator_id} 单个指标历史走势与受影响组合持仓
- GET /api/v1/macro/calendar              未来宏观事件倒计时与近期已公布日程
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query

from Data.providers.macro_dashboard import (
    build_macro_calendar,
    get_macro_overview,
    get_macro_series,
)

router = APIRouter(prefix="/api/v1/macro", tags=["macro"])


@router.get("/overview")
async def macro_overview(
    refresh: Annotated[bool, Query()] = False,
) -> dict[str, Any]:
    overview = await get_macro_overview(force_refresh=refresh)
    return {"success": True, **overview}


@router.get("/series/{indicator_id}")
async def macro_series(
    indicator_id: str,
    refresh: Annotated[bool, Query()] = False,
) -> dict[str, Any]:
    indicator = await get_macro_series(indicator_id, force_refresh=refresh)
    if indicator is None:
        raise HTTPException(status_code=404, detail=f"未知宏观指标: {indicator_id}")
    return {"success": True, "indicator": indicator}


@router.get("/calendar")
async def macro_calendar() -> dict[str, Any]:
    calendar = build_macro_calendar()
    return {"success": True, **calendar}
