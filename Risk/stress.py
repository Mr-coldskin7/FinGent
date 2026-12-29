"""Stress test: what a set of fixed shocks would cost each portfolio.

Linear and deterministic: impact = weight x beta x shock, betas estimated from daily returns.
It answers "how much would we lose if", not "how likely is it". Holdings without enough price
history, or that trade in a different market from the shocked symbol, are listed as not
counted instead of being treated as zero risk.
"""

from __future__ import annotations

from datetime import datetime, time, timezone
from typing import Literal, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from Data.outcome import benchmark_for, yahoo_symbol
from Data.providers.yahoo_us import fetch_daily_bars
from Live.collect import Fetcher, collect
from RAG.point_in_time import effective_as_of
from Risk.schemas import Portfolio, StressImpact, StressResult

LOOKBACK_DAYS = 400
WINDOW = 252
MIN_OBS = 60
STOCK_SHOCKS = (-0.10, -0.20)
MARKET_SHOCKS = (-0.05, -0.10)


def beta(asset: pd.Series, factor: pd.Series) -> Optional[float]:
    """OLS slope of daily returns on the dates both traded; None when history is too short."""
    joined = pd.concat([asset, factor], axis=1, join="inner").dropna().tail(WINDOW)
    if len(joined) < MIN_OBS:
        return None
    x, y = joined.iloc[:, 1].to_numpy(), joined.iloc[:, 0].to_numpy()
    var = float(np.var(x))
    return float(np.cov(x, y, bias=True)[0, 1] / var) if var > 0 else None


def main_market(portfolios: Sequence[Portfolio]) -> str:
    """Benchmark carrying the most portfolio weight; S&P 500 when there are no holdings."""
    totals: dict[str, float] = {}
    for p in portfolios:
        for h in p.holdings:
            b = benchmark_for(h.symbol)
            totals[b] = totals.get(b, 0.0) + h.weight
    return max(sorted(totals), key=lambda k: totals[k]) if totals else "^GSPC"


def _scenario(
    p: Portfolio,
    kind: Literal["stock", "market"],
    name: str,
    shock: float,
    betas: dict[str, Optional[float]],
) -> StressResult:
    impacts, skipped = [], []
    for h in p.holdings:
        b = betas.get(h.symbol)
        if b is None:
            skipped.append(h.symbol)
            continue
        impacts.append(
            StressImpact(
                symbol=h.symbol,
                weight=h.weight,
                beta=round(b, 2),
                impact_pct=round(h.weight * b * shock, 5),
            )
        )
    impacts.sort(key=lambda i: i.impact_pct)
    return StressResult(
        portfolio_id=p.portfolio_id,
        portfolio_name=p.name,
        kind=kind,
        scenario=name,
        shock_pct=shock,
        portfolio_impact_pct=round(sum(i.impact_pct for i in impacts), 5),
        impacts=impacts,
        not_counted=skipped,
    )


async def run_stress(
    portfolios: Sequence[Portfolio],
    event_symbol: Optional[str],
    fetch: Fetcher = fetch_daily_bars,
    now: Optional[datetime] = None,
) -> list[StressResult]:
    """Stock shocks apply to portfolios holding the event symbol, market shocks to all."""
    now = now or datetime.now(timezone.utc)
    as_of = effective_as_of(None)
    if as_of:  # never estimate a beta from bars after the event
        close = datetime.combine(
            datetime.fromisoformat(as_of).date(),
            time(23, 59),
            ZoneInfo("America/New_York"),
        )
        now = min(now, close)

    held = {h.symbol for p in portfolios for h in p.holdings}
    if not held:
        return []
    benches = {s: benchmark_for(s) for s in held}
    quote = {s: yahoo_symbol(s) for s in held | set(benches.values())}
    frames, _ = await collect(sorted(set(quote.values())), now, LOOKBACK_DAYS, fetch)
    returns = {
        s: frames[q]["close"].pct_change().dropna()
        for s, q in quote.items()
        if q in frames
    }

    def betas_to(factor: str, market: str) -> dict[str, Optional[float]]:
        out: dict[str, Optional[float]] = {}
        for s in held:
            if s == factor:
                out[s] = 1.0
            elif benches[s] == market and s in returns and factor in returns:
                out[s] = beta(returns[s], returns[factor])
            else:
                out[s] = None
        return out

    results: list[StressResult] = []
    if event_symbol in held:
        sym = str(event_symbol)
        b = betas_to(sym, benches[sym])
        for p in portfolios:
            if any(h.symbol == sym for h in p.holdings):
                results += [
                    _scenario(
                        p,
                        "stock",
                        f"{sym} 再跌 {-s:.0%}，同市场持仓按历史相关性联动",
                        s,
                        b,
                    )
                    for s in STOCK_SHOCKS
                ]
    for bench in sorted(set(benches.values())):
        b = betas_to(bench, bench)
        for p in portfolios:
            if any(benches[h.symbol] == bench for h in p.holdings):
                results += [
                    _scenario(p, "market", f"市场基准 {bench} 下跌 {-s:.0%}", s, b)
                    for s in MARKET_SHOCKS
                ]
    return results


def market_betas(results: Sequence[StressResult]) -> dict[str, float]:
    """symbol -> beta to its own market, read back from the market scenarios."""
    return {i.symbol: i.beta for r in results if r.kind == "market" for i in r.impacts}
