"""模拟器：目标仓位 → 净值与成交；以及绩效指标。

成交口径：d 日收盘后给出的目标，于 d 之后第一个交易日开盘按 开盘 × (1 ± slippage) 成交，
成本 = 成交额 × fee；按收盘价记账。份额可为浮点。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from Quant.params import QuantParams

_EPS = 1e-12


@dataclass
class SimResult:
    equity: pd.Series
    position: pd.Series
    trades: list[dict] = field(default_factory=list)


def simulate(
    bars: pd.DataFrame, targets: dict[date, float], params: QuantParams
) -> SimResult:
    days = list(bars.index)
    opens = bars["open"].astype(float).to_numpy()
    closes = bars["close"].astype(float).to_numpy()
    cash, shares = float(params.initial_cash), 0.0
    pending: float | None = None
    eq, pos, trades = [], [], []
    sorted_targets = sorted(targets.items())
    ti = 0
    for i, d in enumerate(days):
        # 先处理更早（含非交易日）给出的目标：只保留最新的一个，在今日开盘成交
        if pending is not None and opens[i] > 0:
            o = opens[i]
            equity_open = cash + shares * o
            delta_value = pending * equity_open - shares * o
            if delta_value > _EPS:
                price = o * (1 + params.slippage)
                qty = delta_value / (price * (1 + params.fee))
            elif delta_value < -_EPS:
                price = o * (1 - params.slippage)
                qty = max(delta_value / price, -shares)
            else:
                price, qty = o, 0.0
            if abs(qty) > _EPS:
                notional = abs(qty) * price
                cost = notional * params.fee
                cash -= qty * price + cost
                shares += qty
                trades.append(
                    {
                        "date": d,
                        "side": "buy" if qty > 0 else "sell",
                        "shares": abs(qty),
                        "price": price,
                        "cost": cost,
                    }
                )
            pending = None
        while ti < len(sorted_targets) and sorted_targets[ti][0] <= d:
            pending = float(sorted_targets[ti][1])
            ti += 1
        e = cash + shares * closes[i]
        eq.append(e)
        pos.append(shares * closes[i] / e if e > 0 else 0.0)
    index = bars.index
    return SimResult(
        pd.Series(eq, index=index, dtype=float),
        pd.Series(pos, index=index, dtype=float),
        trades,
    )


def _f(x) -> float | None:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def metrics(equity: pd.Series, benchmark: pd.Series) -> dict:
    keys = [
        "total_return",
        "ann_return",
        "ann_vol",
        "max_drawdown",
        "sharpe",
        "sortino",
        "calmar",
        "information_ratio",
        "tracking_error",
        "alpha",
        "beta",
    ]
    n = int(len(equity))
    out: dict = {k: None for k in keys}
    out["n_days"] = n
    if n < 2:
        return out
    eq = equity.astype(float).to_numpy()
    bm = benchmark.astype(float).to_numpy()
    r = eq[1:] / eq[:-1] - 1
    b = bm[1:] / bm[:-1] - 1 if len(bm) == n else None
    total = eq[-1] / eq[0] - 1
    out["total_return"] = _f(total)
    out["ann_return"] = _f((1 + total) ** (252 / len(r)) - 1) if total > -1 else -1.0
    sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    out["ann_vol"] = _f(sd * math.sqrt(252))
    out["max_drawdown"] = _f(np.min(eq / np.maximum.accumulate(eq) - 1))
    mean = float(np.mean(r))
    out["sharpe"] = _f(mean / sd * math.sqrt(252)) if sd > _EPS else None
    downside = r[r < 0]
    dsd = float(np.sqrt(np.mean(downside**2))) if len(downside) else 0.0
    out["sortino"] = _f(mean / dsd * math.sqrt(252)) if dsd > _EPS else None
    mdd = out["max_drawdown"] or 0.0
    out["calmar"] = (
        _f(out["ann_return"] / abs(mdd))
        if mdd < -_EPS and out["ann_return"] is not None
        else None
    )
    if b is not None and len(r) > 1:
        active = r - b
        asd = float(np.std(active, ddof=1))
        out["tracking_error"] = _f(asd * math.sqrt(252))
        out["information_ratio"] = (
            _f(float(np.mean(active)) / asd * math.sqrt(252)) if asd > _EPS else None
        )
        bvar = float(np.var(b, ddof=1))
        if bvar > _EPS:
            beta = float(np.cov(r, b, ddof=1)[0, 1]) / bvar
            out["beta"] = _f(beta)
            out["alpha"] = _f((mean - beta * float(np.mean(b))) * 252)
    return out
