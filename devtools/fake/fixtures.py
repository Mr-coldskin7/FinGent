"""fake 模式的固定数据：工具返回、行情、回测序列。全部是常量或由确定性公式生成。"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any, Dict, Iterator, List

from pydantic_ai import Tool

# search_filings 的返回格式与真实实现一致（行首 [E#] 会被引用校验识别为已检索证据）
FILINGS_RESULT = (
    "检索到 2 段相关内容\n\n"
    "[E1] NVDA FY2025 10-K Item 7 · MD&A\nData Center revenue grew 142% year over year.\n\n"
    "[E2] NVDA FY2025 10-K Item 1A · Risk Factors\nExport controls may limit sales to certain regions."
)


def fake_tool_result(name: str, q: str) -> str:
    if name == "search_filings":
        return FILINGS_RESULT
    if name == "get_stock_price":
        rows = [
            f"{d.isoformat()} close={p:.2f} volume={v}"
            for d, p, v in price_series(q or "NVDA", days=10)
        ]
        return "\n".join(rows)
    return f"[fake] {name}({q}) 的固定返回"


def fake_tool_catalog(names: List[str]) -> Dict[str, Tool]:
    """与真实工具同名、但不联网的工具目录。"""

    def make(name: str) -> Tool:
        def fn(q: str = "") -> str:
            return fake_tool_result(name, q)

        fn.__name__ = name
        fn.__doc__ = f"[fake] {name}\n\nArgs:\n    q: 股票代码或查询"
        return Tool(fn, takes_ctx=False, name=name)

    return {n: make(n) for n in names}


# ───────────────────────── 行情 ─────────────────────────
_ZH = [
    ("600519", "贵州茅台", 1520.0),
    ("300750", "宁德时代", 212.5),
    ("002594", "比亚迪", 268.3),
    ("601318", "中国平安", 48.6),
    ("600036", "招商银行", 39.2),
    ("000858", "五粮液", 132.8),
]
_US = [
    ("NVDA", "NVIDIA Corporation", 156.14),
    ("AAPL", "Apple Inc.", 228.4),
    ("MSFT", "Microsoft Corporation", 431.2),
    ("TSLA", "Tesla, Inc.", 251.7),
    ("AMD", "Advanced Micro Devices", 137.9),
    ("META", "Meta Platforms", 588.0),
]
_HK = [
    ("^HSI", "恒生指数", 22500.0),
    ("0700.HK", "腾讯控股", 350.0),
    ("9988.HK", "阿里巴巴-W", 81.0),
    ("3690.HK", "美团-W", 95.0),
    ("0005.HK", "汇丰控股", 110.0),
    ("1810.HK", "小米集团-W", 40.0),
]


def _row(i: int, symbol: str, name: str, price: float) -> Dict[str, Any]:
    pct = round(((i * 37) % 11 - 5) * 0.9, 2)  # 固定的涨跌幅分布，正负都有
    prev = round(price / (1 + pct / 100), 2)
    return {
        "symbol": symbol,
        "name": name,
        "price": price,
        "change": round(price - prev, 2),
        "changePercent": pct,
        "volume": 1_000_000 * (i + 3),
        "turnover": round(price * 1_000_000 * (i + 3), 2),
        "high": round(price * 1.02, 2),
        "low": round(price * 0.98, 2),
        "open": prev,
        "prevClose": prev,
    }


def market_payload(market: str, limit: int) -> Dict[str, Any]:
    src = {"zh": _ZH, "hk": _HK}.get(market, _US)
    stocks = [_row(i, *r) for i, r in enumerate(src)][:limit]
    # Indices stay on top, as in the real hk endpoint
    stocks.sort(
        key=lambda s: (s["symbol"].startswith("^"), abs(s["changePercent"])),
        reverse=True,
    )
    out: Dict[str, Any] = {
        "success": True,
        "market": market,
        "count": len(stocks),
        "stocks": stocks,
    }
    if market in ("us", "hk"):
        out["source"] = "fake"
    return out


# ───────────────────────── 回测 ─────────────────────────
def price_series(
    symbol: str, days: int = 30, start: date = date(2025, 1, 2)
) -> Iterator[tuple]:
    """确定性的价格序列：按代码取种子，正弦 + 线性趋势；只取工作日。"""
    seed = sum(map(ord, symbol)) % 50 + 50
    d, n = start, 0
    while n < days:
        if d.weekday() < 5:
            p = seed * (1 + 0.002 * n) + 4 * math.sin(n / 3)
            yield d, round(p, 2), 1_000_000 + 10_000 * (n % 7)
            n += 1
        d += timedelta(days=1)


def backtest_days(
    symbol: str, initial_cash: float, days: int = 30
) -> List[Dict[str, Any]]:
    """逐日结果（字段与 /backtest-stream 的 daily_update 一致）：每 5 天一次信号，按目标仓位调仓。"""
    cash, shares, out = initial_cash, 0, []
    votes = ("BUY", "HOLD", "REDUCE", "BUY", "SELL", "HOLD")
    for i, (d, close, vol) in enumerate(price_series(symbol, days)):
        row: Dict[str, Any] = {
            "date": d.isoformat(),
            "open_price": round(close * 0.995, 2),
            "high_price": round(close * 1.01, 2),
            "low_price": round(close * 0.99, 2),
            "close_price": close,
            "volume": float(vol),
            "day_number": i + 1,
        }
        if i % 5 == 0:
            vote = votes[(i // 5) % len(votes)]
            target = {"BUY": 0.6, "HOLD": 0.4, "REDUCE": 0.2, "SELL": 0.0}[vote]
            equity = cash + shares * close
            want = int(target * equity / close)
            cash -= (want - shares) * close
            shares = want
            row["signal"] = {
                "vote": vote,
                "confidence": 0.7,
                "target_position_pct": target,
                "reason": f"fake 信号 #{i // 5 + 1}",
            }
        row.update(
            cash=round(cash, 2),
            portfolio_value=round(cash + shares * close, 2),
            position_size=shares,
            avg_cost=close if shares else 0.0,
        )
        out.append(row)
    return out
