"""Built-in code strategies.

A strategy is a class with `params` specs and `decide(ctx) -> target weight | None`. It only ever
receives `Context`, whose price tables are copies ending at the decision day, so there is no future
row to look at. The API picks strategies by name; it never runs submitted code. Strategies that
users add are data, see `Trade/rules.py`.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

import numpy as np

from Quant.features import compute_features
from Quant.params import QuantParams
from Quant.risk import apply_risk
from Quant.signal import base_signal
from Trade.engine import Context, DecideResult

TRADING_DAYS = 252


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    default: float
    low: float
    high: float
    grid: tuple[float, ...]  # candidates for walk-forward selection
    integer: bool = False


class Strategy:
    name = ""
    label = ""
    description = ""
    params: tuple[Param, ...] = ()

    def __init__(self, **values: float) -> None:
        known = {p.name: p for p in self.params}
        if unknown := set(values) - set(known):
            raise ValueError(f"策略 {self.name} 没有参数: {sorted(unknown)}")
        self.values: dict[str, float] = {}
        for name, spec in known.items():
            raw = values.get(name, spec.default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"参数 {name} 必须是数字")
            if not math.isfinite(raw) or not spec.low <= raw <= spec.high:
                raise ValueError(f"参数 {name} 必须在 {spec.low} ~ {spec.high} 之间")
            if spec.integer and raw != int(raw):
                raise ValueError(f"参数 {name} 必须是整数")
            self.values[name] = int(raw) if spec.integer else float(raw)
        self.check()

    def check(self) -> None:
        """Constraints between parameters."""

    def decide(self, ctx: Context) -> DecideResult:
        raise NotImplementedError


class BuyAndHold(Strategy):
    name = "buy_and_hold"
    label = "买入持有"
    description = "首日收盘后决定满仓，次日开盘买入，之后不再交易。"

    def decide(self, ctx: Context) -> Optional[float]:
        return 1.0 if ctx.position < 0.01 else None


class MovingAverageCross(Strategy):
    name = "ma_cross"
    label = "均线交叉"
    description = "短期均线高于长期均线时满仓，否则空仓。"
    params = (
        Param("fast", "短期均线(日)", 20, 2, 120, (10, 20, 50), True),
        Param("slow", "长期均线(日)", 60, 5, 250, (60, 120, 200), True),
    )

    def check(self) -> None:
        if self.values["fast"] >= self.values["slow"]:
            raise ValueError("短期均线必须小于长期均线")

    def decide(self, ctx: Context) -> Optional[float]:
        close = ctx.history["close"].to_numpy()
        fast, slow = int(self.values["fast"]), int(self.values["slow"])
        if len(close) < slow:
            return None
        return 1.0 if close[-fast:].mean() > close[-slow:].mean() else 0.0


class Momentum(Strategy):
    name = "momentum"
    label = "动量"
    description = "过去 N 日涨幅超过阈值时满仓，否则空仓。"
    params = (
        Param("lookback", "回看天数", 126, 5, 252, (21, 63, 126, 252), True),
        Param("threshold", "涨幅阈值", 0.0, -0.5, 0.5, (0.0, 0.05)),
    )

    def decide(self, ctx: Context) -> Optional[float]:
        close = ctx.history["close"].to_numpy()
        n = int(self.values["lookback"])
        if len(close) <= n:
            return None
        return 1.0 if close[-1] / close[-1 - n] - 1 > self.values["threshold"] else 0.0


class VolatilityTarget(Strategy):
    name = "vol_target"
    label = "波动率目标"
    description = "始终持有，仓位 = 目标波动率 / 近期年化波动率，上限 100%。"
    params = (
        Param("target_vol", "目标年化波动率", 0.20, 0.02, 1.0, (0.1, 0.2, 0.3)),
        Param("lookback", "波动率窗口(日)", 20, 5, 120, (20, 60), True),
    )

    def decide(self, ctx: Context) -> Optional[float]:
        close = ctx.history["close"].to_numpy()
        n = int(self.values["lookback"])
        if len(close) <= n:
            return None
        vol = float(np.std(np.diff(np.log(close[-n - 1 :])), ddof=1))
        vol *= math.sqrt(TRADING_DAYS)
        return min(1.0, self.values["target_vol"] / vol) if vol > 1e-9 else None


class QuantV1(Strategy):
    name = "quant_v1"
    label = "趋势分 + 风控（实时日志同款）"
    description = "与实时决策日志相同的规则：均线与动量趋势分、大盘折扣、波动率上限、回撤分级减仓。"
    params = (
        Param("target_vol", "目标年化波动率", 0.25, 0.02, 1.0, (0.15, 0.25, 0.35)),
    )

    def decide(self, ctx: Context) -> Optional[float]:
        quant = QuantParams(target_vol=self.values["target_vol"])
        # 260 rows cover the longest window (252-day momentum).
        row = compute_features(ctx.history.tail(260)).iloc[-1]
        market = compute_features(ctx.benchmark.tail(260))
        signal = base_signal(row, market.iloc[-1] if len(market) else None, quant)
        risk = apply_risk(
            signal.position, float(row["vol20"]), ctx.drawdown, ctx.position, quant
        )
        return risk.position if risk.rebalance else None


STRATEGIES: dict[str, type[Strategy]] = {
    s.name: s
    for s in (BuyAndHold, MovingAverageCross, Momentum, VolatilityTarget, QuantV1)
}


def find_strategy(which: str | type[Strategy]) -> type[Strategy]:
    """A built-in strategy by name; a class (a user's own strategy) is returned as it is."""
    if not isinstance(which, str):
        return which
    if which not in STRATEGIES:
        raise ValueError(f"未知策略: {which}（可选: {', '.join(STRATEGIES)}）")
    return STRATEGIES[which]


def create_strategy(
    which: str | type[Strategy], params: Optional[Mapping[str, float]] = None
) -> Strategy:
    return find_strategy(which)(**dict(params or {}))


def parameter_grid(which: str | type[Strategy]) -> list[Strategy]:
    """Every valid combination of the declared grid values."""
    cls = find_strategy(which)
    out: list[Strategy] = []
    axes: Iterable[tuple[float, ...]] = [p.grid for p in cls.params]
    for combo in itertools.product(*axes):
        try:
            out.append(cls(**dict(zip((p.name for p in cls.params), combo))))
        except ValueError:
            continue
    return out


def describe_strategy(s: type[Strategy]) -> dict[str, Any]:
    return {
        "name": s.name,
        "label": s.label,
        "description": s.description,
        "params": [
            {
                "name": p.name,
                "label": p.label,
                "default": p.default,
                "min": p.low,
                "max": p.high,
                "integer": p.integer,
            }
            for p in s.params
        ],
    }


def describe_strategies() -> list[dict[str, Any]]:
    return [describe_strategy(s) for s in STRATEGIES.values()]
