"""宏观快照：指数、波动率、利率、美元、商品的最新水平和近期变化。"""

from __future__ import annotations

import json
from datetime import datetime, time, timezone
from typing import Optional
from zoneinfo import ZoneInfo

from langchain.tools import tool

from Data.providers.yahoo_us import fetch_daily_bars
from Live.collect import collect
from RAG.point_in_time import effective_as_of

# symbol -> (label, whether moves are quoted in points instead of percent)
MACRO_SERIES: dict[str, tuple[str, bool]] = {
    "^GSPC": ("标普500", False),
    "^IXIC": ("纳斯达克综合指数", False),
    "^HSI": ("恒生指数", False),
    "^VIX": ("VIX 波动率指数", True),
    "^IRX": ("美国 13 周国债收益率(%)", True),
    "^TNX": ("美国 10 年期国债收益率(%)", True),
    "DX-Y.NYB": ("美元指数", False),
    "GC=F": ("黄金期货", False),
    "CL=F": ("WTI 原油期货", False),
}


@tool
async def get_macro_snapshot(as_of_date: Optional[str] = None) -> str:
    """
    获取宏观市场快照：美股与恒生指数、VIX、美债收益率、美元、黄金、原油的最新值，
    以及近 1、5、20 个交易日变化。用于判断宏观事件（CPI、利率决议等）的市场反应。

    不包含 CPI、非农等统计数据本身，这些要从事件原文或网络搜索取得。
    as_of_date: YYYY-MM-DD，只用该日及之前的数据；不填为最新。
    """
    try:
        as_of = effective_as_of(as_of_date)
        now = datetime.now(timezone.utc)
        if as_of:
            day = datetime.fromisoformat(as_of).date()
            now = min(
                now,
                datetime.combine(day, time(23, 59), ZoneInfo("America/New_York")),
            )
        frames, missing = await collect(list(MACRO_SERIES), now, 60, fetch_daily_bars)
        rows = []
        for sym, df in frames.items():
            label, points = MACRO_SERIES[sym]
            close = df["close"].dropna()
            if close.empty:
                missing.append(sym)
                continue
            last = float(close.iloc[-1])
            row: dict = {
                "symbol": sym,
                "name": label,
                "date": str(close.index[-1])[:10],
                "close": round(last, 3),
            }
            for n in (1, 5, 20):
                if len(close) > n:
                    prev = float(close.iloc[-1 - n])
                    row[f"chg_{n}d"] = (
                        f"{last - prev:+.2f} 点"
                        if points
                        else f"{last / prev - 1:+.2%}"
                    )
            rows.append(row)
        return json.dumps(
            {"as_of": as_of, "series": rows, "missing": missing}, ensure_ascii=False
        )
    except Exception as e:
        return json.dumps(
            {"error": f"{type(e).__name__}: {str(e)[:160]}"}, ensure_ascii=False
        )


MACRO_TOOLS = [get_macro_snapshot]
