"""Deterministic daily backtest engine shared by the agent and code-strategy modes.

Per trading day t: fill yesterday's order at the open of t, mark to the close of t, then ask for a
decision that sees data up to t. That decision can fill at the open of t+1 at the earliest.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import asdict, dataclass, field
from datetime import date
from statistics import NormalDist
from typing import Any, Awaitable, Callable, Optional, Sequence, Union

import numpy as np
import pandas as pd

from Quant.simulator import fill_to_target
from Quant.simulator import metrics as performance_metrics
from Trade.market_data import MARKETS, Market, PriceHistory

EULER_GAMMA = 0.5772156649015329
MIN_RELIABLE_DAYS = 126


@dataclass(frozen=True)
class EngineConfig:
    initial_cash: float = 10_000.0
    commission: float = 0.001
    slippage: float = 0.0005
    position_cap: float = 1.0
    rebalance_threshold: float = 0.02
    decide_every: int = 1  # trading days between decisions
    whole_lots: bool = True

    def __post_init__(self) -> None:
        if not self.initial_cash > 0:
            raise ValueError("初始资金必须大于 0")
        for name, value, upper in (
            ("手续费率", self.commission, 0.1),
            ("滑点", self.slippage, 0.1),
            ("再平衡阈值", self.rebalance_threshold, 1.0),
        ):
            if not 0 <= value < upper:
                raise ValueError(f"{name}必须在 [0, {upper}) 之间")
        if not 0 < self.position_cap <= 1:
            raise ValueError("仓位上限必须在 (0, 1] 之间")
        if self.decide_every < 1:
            raise ValueError("决策间隔至少为 1 个交易日")


@dataclass(frozen=True)
class Context:
    """All a decision maker gets. `history` and `benchmark` are copies that end at `day`."""

    day: date
    history: pd.DataFrame
    benchmark: pd.DataFrame
    position: float  # current weight, 0..1
    equity: float
    drawdown: float  # from the running equity peak, <= 0
    gain: float = 0.0  # of the open position against its cost, fees included


@dataclass
class Decision:
    target: Optional[float]  # None = keep the current position
    vote: str = ""
    confidence: Optional[float] = None
    reason: str = ""
    detail: dict[str, Any] = field(default_factory=dict)


DecideResult = Union[Decision, float, None]
Decider = Callable[[Context], Union[DecideResult, Awaitable[DecideResult]]]


@dataclass
class Fill:
    date: str
    signal_date: str
    side: str
    shares: float
    price: float
    cost: float
    realized_pnl: Optional[float] = None
    reason: str = ""


@dataclass
class RunResult:
    equity: pd.Series
    position: pd.Series
    fills: list[Fill]
    days: list[dict[str, Any]]
    decisions: list[dict[str, Any]]


class Cancelled(Exception):
    """The caller asked to stop."""


def _as_decision(raw: DecideResult) -> Decision:
    if isinstance(raw, Decision):
        return raw
    return Decision(None if raw is None else float(raw))


async def run_engine(
    history: PriceHistory,
    benchmark: PriceHistory,
    decide: Decider,
    start: date,
    end: date,
    config: EngineConfig,
    market: Market = MARKETS["US"],
    on_day: Optional[Callable[[dict[str, Any]], None]] = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> RunResult:
    window = history.bars[(history.bars.index >= start) & (history.bars.index <= end)]
    if len(window) < 2:
        raise ValueError(f"{history.symbol} 在 {start} ~ {end} 内不足 2 个交易日")
    is_index = history.symbol.startswith("^")
    lot = market.lot if config.whole_lots else None

    cash, shares, avg_cost = config.initial_cash, 0.0, 0.0
    peak = config.initial_cash
    pending: Optional[tuple[float, date, str]] = None
    fills: list[Fill] = []
    days: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []

    last = len(window) - 1
    for i, (day, bar) in enumerate(window.iterrows()):
        assert isinstance(day, date)
        if cancelled():
            raise Cancelled
        open_, close, volume = float(bar["open"]), float(bar["close"]), bar["volume"]

        # 1. Yesterday's order fills at today's open. A suspended day keeps it waiting.
        if pending is not None and (volume > 0 or is_index):
            target, signal_day, reason = pending
            buying = target * (cash + shares * open_) > shares * open_
            fee = config.commission + (market.buy_tax if buying else market.sell_tax)
            fill = fill_to_target(
                cash, shares, open_, target, fee, config.slippage, lot
            )
            if fill is not None:
                qty, price, cost = fill
                pnl = None
                if qty > 0:
                    avg_cost = (avg_cost * shares + qty * price + cost) / (shares + qty)
                else:
                    pnl = -qty * (price - avg_cost) - cost
                cash -= qty * price + cost
                shares += qty
                if abs(shares) < 1e-9:
                    shares, avg_cost = 0.0, 0.0
                fills.append(
                    Fill(
                        day.isoformat(),
                        signal_day.isoformat(),
                        "buy" if qty > 0 else "sell",
                        abs(qty),
                        price,
                        cost,
                        pnl,
                        reason,
                    )
                )
            pending = None

        # 2. Mark to the close.
        equity = cash + shares * close
        position = shares * close / equity if equity > 0 else 0.0
        peak = max(peak, equity)
        record: dict[str, Any] = {
            "date": day.isoformat(),
            "open_price": open_,
            "high_price": float(bar["high"]),
            "low_price": float(bar["low"]),
            "close_price": close,
            "volume": float(volume),
            "cash": cash,
            "portfolio_value": equity,
            "position_size": shares,
            "position_pct": position,
            "avg_cost": avg_cost,
            "day_number": i + 1,
        }

        # 3. Decide on data up to today. Nothing can fill after the last day, so do not ask.
        if i < last and i % config.decide_every == 0:
            outcome = decide(
                Context(
                    day,
                    history.view(day),
                    benchmark.view(day),
                    position,
                    equity,
                    equity / peak - 1,
                    close / avg_cost - 1 if shares and avg_cost > 0 else 0.0,
                )
            )
            if inspect.isawaitable(outcome):
                outcome = await outcome
            decision = _as_decision(outcome)
            if decision.target is not None:
                if not math.isfinite(decision.target):
                    raise ValueError(f"{day} 的目标仓位不是有效数字")
                target = min(config.position_cap, max(0.0, decision.target))
                decision.target = target
                gap = abs(target - position)
                if gap > 0 and (gap >= config.rebalance_threshold or target == 0):
                    pending = (target, day, decision.reason)
                else:
                    pending = None  # the newest decision replaces an unfilled one
            entry = {"date": day.isoformat(), **asdict(decision)}
            decisions.append(entry)
            if decision.vote:
                record["signal"] = {
                    "vote": decision.vote,
                    "confidence": decision.confidence or 0.0,
                    "target_position_pct": position
                    if decision.target is None
                    else decision.target,
                    "reason": decision.reason,
                }
        days.append(record)
        if on_day is not None:
            on_day(record)

    index = window.index
    return RunResult(
        pd.Series([d["portfolio_value"] for d in days], index=index, dtype=float),
        pd.Series([d["position_pct"] for d in days], index=index, dtype=float),
        fills,
        days,
        decisions,
    )


def _always_full(ctx: Context) -> Optional[float]:
    return 1.0 if ctx.position < 0.01 else None


async def buy_and_hold(
    history: PriceHistory,
    start: date,
    end: date,
    config: EngineConfig,
    market: Market,
    free: bool = False,
) -> RunResult:
    """Fully invested from the second day on. `free`: fractional and without costs (an index)."""
    cfg = EngineConfig(
        initial_cash=config.initial_cash,
        commission=0.0 if free else config.commission,
        slippage=0.0 if free else config.slippage,
        whole_lots=False if free else config.whole_lots,
    )
    tax_free = Market(
        market.code, market.currency, market.benchmark, market.benchmark_label, 1
    )
    return await run_engine(
        history, history, _always_full, start, end, cfg, tax_free if free else market
    )


# ───────────────────────── metrics ─────────────────────────
def sharpe_per_period(returns: np.ndarray) -> Optional[float]:
    if len(returns) < 3:
        return None
    sd = float(np.std(returns, ddof=1))
    return float(np.mean(returns)) / sd if sd > 1e-12 else None


def probabilistic_sharpe(
    returns: np.ndarray, benchmark_sharpe: float = 0.0
) -> Optional[float]:
    """P(true Sharpe > benchmark), Bailey & López de Prado. Sharpe values are per period."""
    sr = sharpe_per_period(returns)
    if sr is None:
        return None
    z = (returns - np.mean(returns)) / np.std(returns)
    skew, kurtosis = float(np.mean(z**3)), float(np.mean(z**4))
    variance = 1 - skew * sr + (kurtosis - 1) / 4 * sr**2
    if variance <= 0:
        return None
    stat = (sr - benchmark_sharpe) * math.sqrt(len(returns) - 1) / math.sqrt(variance)
    return NormalDist().cdf(stat)


def deflated_sharpe(
    returns: np.ndarray, trial_sharpes: Sequence[float]
) -> Optional[float]:
    """Probabilistic Sharpe against the best Sharpe expected from that many skill-less trials."""
    n = len(trial_sharpes)
    if n < 2:
        return probabilistic_sharpe(returns)
    inv = NormalDist().inv_cdf
    expected_max = math.sqrt(float(np.var(trial_sharpes, ddof=1))) * (
        (1 - EULER_GAMMA) * inv(1 - 1 / n) + EULER_GAMMA * inv(1 - 1 / (n * math.e))
    )
    return probabilistic_sharpe(returns, expected_max)


def daily_returns(equity: pd.Series) -> np.ndarray:
    values = equity.to_numpy(dtype=float)
    return values[1:] / values[:-1] - 1


def summarize(
    result: RunResult,
    reference: pd.Series,
    since: Optional[date] = None,
    until: Optional[date] = None,
) -> dict[str, Any]:
    """Metrics of a run, or of the part whose returns fall on days in [since, until].

    `reference` is the equity of buy-and-hold on the same symbol (for alpha, beta ...).
    """
    index = result.equity.index
    first = 0
    if since is not None:
        # The close before `since` is the base of the first return.
        first = max(int(np.searchsorted(index, since)) - 1, 0)  # type: ignore[arg-type]
    stop = len(index)
    if until is not None:
        stop = int(np.searchsorted(index, until, side="right"))  # type: ignore[arg-type]
    equity = result.equity.iloc[first:stop]
    base = reference.reindex(index).ffill().bfill().iloc[first:stop]
    out: dict[str, Any] = performance_metrics(equity, base)
    n = len(equity)
    if n < 2:
        out.update(start=None, end=None, trade_count=0)
        return out

    lo, hi = equity.index[1], equity.index[-1]
    fills = [f for f in result.fills if lo.isoformat() <= f.date <= hi.isoformat()]
    notional = sum(f.shares * f.price for f in fills)
    closed = [f.realized_pnl for f in fills if f.realized_pnl is not None]
    wins = sum(1 for p in closed if p > 0)
    out.update(
        start=equity.index[0].isoformat(),
        end=hi.isoformat(),
        n_returns=n - 1,
        annual_turnover=notional / float(equity.mean()) / ((n - 1) / 252),
        exposure=float(result.position.iloc[first + 1 : stop].mean()),
        trade_count=len(fills),
        closed_trades=len(closed),
        winning_trades=wins,
        hit_rate=wins / len(closed) if closed else None,
        costs_paid=sum(f.cost for f in fills),
        prob_sharpe_positive=probabilistic_sharpe(daily_returns(equity)),
        short_sample=n - 1 < MIN_RELIABLE_DAYS,
    )
    return out
