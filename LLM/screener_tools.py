"""选股工具：在固定股票池里按规则筛选（计算全部在 Screener/ 中完成）。"""

from __future__ import annotations

import json
from typing import Any, Optional

from langchain.tools import tool
from pydantic import BaseModel, Field, ValidationError

from Screener.criteria import FEATURES, PRESETS, ScreenCriteria
from Screener.engine import DISCLAIMER, screen
from Screener.universe import load_universe, select_stocks

_PRESET_HELP = "；".join(f"{k}={p.description}" for k, p in PRESETS.items())


class ScreenStocksArgs(BaseModel):
    preset: str = Field(default="balanced", description=f"筛选策略：{_PRESET_HELP}")
    market: str = Field(default="US", description="市场：US、HK 或 ALL")
    sectors: Optional[list[str]] = Field(
        default=None, description="行业名，见 list_stock_universe；不填为不限"
    )
    filters: Optional[dict[str, Any]] = Field(
        default=None,
        description='附加数值条件，如 {"vol20": {"max": 0.3}}，百分比用小数。可用指标：'
        + "、".join(f"{k}({s.label})" for k, s in FEATURES.items()),
    )
    limit: int = Field(default=5, description="返回数量，1 到 10")
    exclude: Optional[list[str]] = Field(default=None, description="要排除的股票代码")
    as_of_date: Optional[str] = Field(
        default=None, description="YYYY-MM-DD，只用该日及之前的数据；不填为最新"
    )


class ListUniverseArgs(BaseModel):
    market: str = Field(default="ALL", description="市场：US、HK 或 ALL")
    sector: Optional[str] = Field(default=None, description="行业名，不填为全部")


def _dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _error(e: Exception) -> str:
    if isinstance(e, ValidationError):
        msg = "；".join(
            f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:5]
        )
    else:
        msg = f"{type(e).__name__}: {e}"
    return _dumps({"error": msg})


@tool(args_schema=ScreenStocksArgs)
async def screen_stocks(
    preset: str = "balanced",
    market: str = "US",
    sectors: Optional[list[str]] = None,
    filters: Optional[dict[str, Any]] = None,
    limit: int = 5,
    exclude: Optional[list[str]] = None,
    as_of_date: Optional[str] = None,
) -> str:
    """
    从固定的美股/港股股票池中按规则筛选并排序候选股票。

    适用于用户没有指定股票、需要系统挑选候选或找出高风险标的的情况。
    返回JSON：候选股票的代码、名称、行业、得分、指标和入选依据，以及未取到数据的代码。
    候选为空表示没有股票满足条件，不要自行补充股票。
    """
    try:
        criteria = ScreenCriteria.model_validate(
            {
                "preset": preset.strip().lower(),
                "market": market.strip().upper(),
                "sectors": sectors or [],
                "filters": filters or {},
                "limit": limit,
                "exclude": exclude or [],
                "as_of": as_of_date or None,
            }
        )
        result = await screen(criteria)
        return _dumps(
            {
                "preset": criteria.preset,
                "market": criteria.market,
                "as_of": str(result.as_of) if result.as_of else None,
                "universe_size": result.universe_size,
                "evaluated": result.evaluated,
                "matched": result.matched,
                "candidates": [
                    {
                        **c.model_dump(mode="json", exclude={"metrics"}),
                        "metrics": {
                            k: None if v is None else round(v, 4)
                            for k, v in c.metrics.items()
                        },
                    }
                    for c in result.candidates
                ],
                "missing": result.missing,
                "short_history": result.short_history,
                "stale": result.stale,
                "notes": [*result.notes, DISCLAIMER],
            }
        )
    except Exception as e:
        return _error(e)


@tool(args_schema=ListUniverseArgs)
async def list_stock_universe(market: str = "ALL", sector: Optional[str] = None) -> str:
    """
    列出选股工具覆盖的固定股票池（代码、中文名、行业）。

    用于确认某只股票或某个行业是否在筛选范围内。
    """
    try:
        c = ScreenCriteria.model_validate(
            {"market": market.strip().upper(), "sectors": [sector] if sector else []}
        )
        stocks = select_stocks(c.market, c.sectors)
        return _dumps(
            {
                "market": c.market,
                "count": len(stocks),
                "sectors": load_universe().sectors,
                "stocks": [[s.symbol, s.name, s.sector] for s in stocks],
            }
        )
    except Exception as e:
        return _error(e)


SCREENER_TOOLS = [screen_stocks, list_stock_universe]
for _t in SCREENER_TOOLS:
    # Badly typed arguments come back to the model as text instead of raising.
    _t.handle_validation_error = True
