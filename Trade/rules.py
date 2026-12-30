"""Strategies people describe in words, kept as data.

An assistant (or a person) fills in a `RuleSpec`: when to buy, when to sell, how much. Nothing in
it is code, so a saved strategy can only do what the indicators below can express, and like the
built-in ones it only ever sees data up to the decision day.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Literal, Optional, get_args

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from Trade.engine import Context, Decision
from Trade.strategies import Param, Strategy

MAX_DAYS = 250
TRADING_DAYS = 252
HOLDING = 0.001  # a weight below this counts as holding nothing

Indicator = Literal[
    "price",
    "sma",
    "ema",
    "highest",
    "lowest",
    "rsi",
    "change",
    "volatility",
    "drawdown",
    "volume_ratio",
    "macd",
]
Op = Literal["above", "below", "crosses_above", "crosses_below"]


def _ema(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def _rsi(x: np.ndarray, n: int) -> float:
    """Wilder's RSI over the last 10n changes; older ones no longer matter."""
    d = np.diff(x[-(10 * n + 1) :])
    up, down = float(np.maximum(d[:n], 0).mean()), float(np.maximum(-d[:n], 0).mean())
    for v in d[n:]:
        up = (up * (n - 1) + max(v, 0.0)) / n
        down = (down * (n - 1) + max(-v, 0.0)) / n
    if down == 0:
        return 50.0 if up == 0 else 100.0
    return 100 - 100 / (1 + up / down)


def _macd(x: np.ndarray) -> float:
    x = x[-300:]
    dif = _ema(x, 12) - _ema(x, 26)
    return float(dif[-1] - _ema(dif, 9)[-1])


class _Spec:
    def __init__(
        self,
        unit: str,
        zh: str,
        en: str,
        rows: Callable[[int], int],
        value: Callable[[np.ndarray, np.ndarray, int], float],
        days: bool = True,
        low: float = 0.0,
        high: float = 1e9,
    ) -> None:
        self.unit, self.zh, self.en = unit, zh, en
        self.rows, self.value, self.days = rows, value, days
        self.low, self.high = low, high  # for a fixed number on the right


# `rows` = how much history the value needs. c = closes, v = volumes, both ending at the day.
INDICATORS: dict[str, _Spec] = {
    "price": _Spec(
        "price", "收盘价", "close", lambda n: 1, lambda c, v, n: float(c[-1]), False
    ),
    "sma": _Spec(
        "price",
        "{n} 日均线",
        "{n}-day average",
        lambda n: n,
        lambda c, v, n: float(c[-n:].mean()),
    ),
    "ema": _Spec(
        "price",
        "{n} 日指数均线",
        "{n}-day EMA",
        lambda n: n,
        lambda c, v, n: float(_ema(c[-10 * n :], n)[-1]),
    ),
    "highest": _Spec(
        "price",
        "前 {n} 日最高收盘价",
        "highest close of the previous {n} days",
        lambda n: n + 1,
        lambda c, v, n: float(c[-n - 1 : -1].max()),
    ),
    "lowest": _Spec(
        "price",
        "前 {n} 日最低收盘价",
        "lowest close of the previous {n} days",
        lambda n: n + 1,
        lambda c, v, n: float(c[-n - 1 : -1].min()),
    ),
    "rsi": _Spec(
        "rsi",
        "RSI({n})",
        "RSI({n})",
        lambda n: n + 1,
        lambda c, v, n: _rsi(c, n),
        high=100,
    ),
    "change": _Spec(
        "percent",
        "近 {n} 日涨跌幅",
        "{n}-day change",
        lambda n: n + 1,
        lambda c, v, n: float(c[-1] / c[-n - 1] - 1),
        low=-1,
        high=10,
    ),
    "volatility": _Spec(
        "percent",
        "{n} 日年化波动率",
        "{n}-day annualised volatility",
        lambda n: n + 1,
        lambda c, v, n: float(
            np.std(np.diff(np.log(c[-n - 1 :])), ddof=1) * math.sqrt(TRADING_DAYS)
        ),
        high=10,
    ),
    "drawdown": _Spec(
        "percent",
        "较 {n} 日最高收盘价的跌幅",
        "fall from the {n}-day highest close",
        lambda n: n,
        lambda c, v, n: float(1 - c[-1] / c[-n:].max()),
        high=1,
    ),
    "volume_ratio": _Spec(
        "ratio",
        "成交量相对 {n} 日均量的倍数",
        "volume relative to its {n}-day average",
        lambda n: n,
        lambda c, v, n: float(v[-1] / v[-n:].mean()) if v[-n:].mean() > 0 else math.nan,
        high=1000,
    ),
    "macd": _Spec(
        "macd",
        "MACD 柱（DIF 减 DEA）",
        "MACD histogram",
        lambda n: 35,
        lambda c, v, n: _macd(c),
        False,
        low=-1e9,
    ),
}
assert set(INDICATORS) == set(get_args(Indicator))


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Operand(_Model):
    indicator: Indicator
    days: Optional[int] = Field(default=None, ge=2, le=MAX_DAYS)
    of: Literal["stock", "index"] = "stock"
    times: float = Field(default=1.0, gt=0, le=10)

    @model_validator(mode="after")
    def _days(self) -> Operand:
        if INDICATORS[self.indicator].days and self.days is None:
            raise ValueError(f"{self.indicator} 要写天数 days")
        if not INDICATORS[self.indicator].days:
            self.days = None
        return self

    def value(self, ctx: Context, ago: int = 0) -> float:
        spec, n = INDICATORS[self.indicator], self.days or 0
        frame = ctx.history if self.of == "stock" else ctx.benchmark
        end = len(frame) - ago
        if end < spec.rows(n):
            return math.nan
        # 2500 rows cover the longest smoothing window.
        part = frame.iloc[max(0, end - 2500) : end]
        got = spec.value(part["close"].to_numpy(), part["volume"].to_numpy(), n)
        return got * self.times

    def text(self, lang: str) -> str:
        spec = INDICATORS[self.indicator]
        out = (spec.en if lang == "en" else spec.zh).format(n=self.days)
        if self.of == "index":
            out = f"market index {out}" if lang == "en" else f"大盘的{out}"
        return f"{out} × {self.times:g}" if self.times != 1 else out


class Condition(_Model):
    left: Operand
    op: Op
    right: Operand | float

    @model_validator(mode="after")
    def _comparable(self) -> Condition:
        spec = INDICATORS[self.left.indicator]
        if isinstance(self.right, Operand):
            if INDICATORS[self.right.indicator].unit != spec.unit:
                raise ValueError(
                    f"{self.left.text('zh')}和{self.right.text('zh')}单位不同，不能比较"
                )
            if self.right == self.left:
                raise ValueError(f"{self.left.text('zh')}不能和自己比较")
        elif not spec.low <= self.right <= spec.high:
            raise ValueError(
                f"{self.left.text('zh')}的数值要在 {spec.low:g} 到 {spec.high:g} 之间"
                + ("，百分比写成小数" if spec.unit == "percent" else "")
            )
        return self

    def met(self, ctx: Context) -> bool:
        def gap(ago: int) -> float:
            right = self.right
            other = right.value(ctx, ago) if isinstance(right, Operand) else right
            return self.left.value(ctx, ago) - other

        now = gap(0)  # NaN (not enough history) makes every comparison false
        if self.op == "above":
            return now > 0
        if self.op == "below":
            return now < 0
        before = gap(1)
        if self.op == "crosses_above":
            return before <= 0 < now
        return before >= 0 > now

    def text(self, lang: str) -> str:
        unit = INDICATORS[self.left.indicator].unit
        if isinstance(self.right, Operand):
            right = self.right.text(lang)
        elif unit == "percent":
            right = f"{self.right * 100:g}%"
        else:
            right = f"{self.right:g}"
        verb = {
            "above": ("高于", "is above"),
            "below": ("低于", "is below"),
            "crosses_above": ("上穿", "crosses above"),
            "crosses_below": ("下穿", "crosses below"),
        }[self.op][lang == "en"]
        return f"{self.left.text(lang)} {verb} {right}"


class Group(_Model):
    match: Literal["all", "any"] = "all"
    conditions: list[Condition] = Field(min_length=1, max_length=6)

    def met(self, ctx: Context) -> bool:
        return (all if self.match == "all" else any)(
            c.met(ctx) for c in self.conditions
        )

    def text(self, lang: str) -> str:
        both = self.match == "all"
        joint = (
            (" and " if both else " or ")
            if lang == "en"
            else ("，并且" if both else "，或者")
        )
        return joint.join(c.text(lang) for c in self.conditions)


class RuleSpec(_Model):
    name: str = Field(min_length=1, max_length=30)
    buy: Group
    sell: Optional[Group] = None
    position: float = Field(default=1.0, ge=0.05, le=1, description="买入后的仓位")
    stop_loss: Optional[float] = Field(default=None, ge=0.005, le=0.9)
    take_profit: Optional[float] = Field(default=None, ge=0.005, le=10)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not (v := " ".join(v.split())):
            raise ValueError("请填写策略名称")
        return v

    def lines(self, lang: str = "zh") -> list[str]:
        """What will really run, written from the data and not by the model."""
        en = lang == "en"
        size = f"{self.position * 100:g}%"
        out = [
            f"Buy to {size} when {self.buy.text(lang)}"
            if en
            else f"买入到 {size} 仓位：{self.buy.text(lang)}"
        ]
        if self.sell:
            out.append(
                f"Sell all when {self.sell.text(lang)}"
                if en
                else f"全部卖出：{self.sell.text(lang)}"
            )
        if self.stop_loss:
            pct = f"{self.stop_loss * 100:g}%"
            out.append(
                f"Stop loss: sell all when the close is {pct} below cost"
                if en
                else f"止损：收盘价比成本低 {pct} 时全部卖出"
            )
        if self.take_profit:
            pct = f"{self.take_profit * 100:g}%"
            out.append(
                f"Take profit: sell all when the close is {pct} above cost"
                if en
                else f"止盈：收盘价比成本高 {pct} 时全部卖出"
            )
        if len(out) == 1:
            out.append("Never sells after buying" if en else "买入后不会卖出")
        return out


def _slots(spec: RuleSpec) -> list[tuple[Param, Callable[[RuleSpec, float], None]]]:
    """Every number worth adjusting, with a setter that writes it into a copy of the spec."""
    out: list[tuple[Param, Callable[[RuleSpec, float], None]]] = []

    def add(
        name: str,
        label: str,
        value: float,
        low: float,
        high: float,
        setter: Callable[[RuleSpec, float], None],
        integer: bool = False,
    ) -> None:
        # Walk-forward tries the first two at 0.75, 1 and 1.25 times the written value.
        grid = {value}
        if value and len([p for p, _ in out if len(p.grid) > 1]) < 2:
            for k in (0.75, 1.25):
                v = round(value * k) if integer else round(value * k, 6)
                if low <= v <= high:
                    grid.add(v)
        param = Param(name, label, value, low, high, tuple(sorted(grid)), integer)
        out.append((param, setter))

    for side, zh in (("buy", "买入"), ("sell", "卖出")):
        group: Optional[Group] = getattr(spec, side)
        for i, c in enumerate(group.conditions if group else []):

            def condition(s: RuleSpec, side: str = side, i: int = i) -> Condition:
                return getattr(s, side).conditions[i]

            for part, word in (("left", "天数"), ("right", "对比的天数")):
                operand = getattr(c, part)
                if isinstance(operand, Operand) and operand.days:

                    def set_days(
                        s: RuleSpec, v: float, part: str = part, at: Any = condition
                    ) -> None:
                        getattr(at(s), part).days = int(v)

                    name = f"{side}_{i + 1}_{part}_days"
                    label = f"{zh}条件 {i + 1} {word}"
                    add(name, label, operand.days, 2, MAX_DAYS, set_days, True)
            if not isinstance(c.right, Operand):

                def set_value(s: RuleSpec, v: float, at: Any = condition) -> None:
                    at(s).right = v

                limits = INDICATORS[c.left.indicator]
                add(
                    f"{side}_{i + 1}_value",
                    f"{zh}条件 {i + 1} 数值",
                    c.right,
                    limits.low,
                    limits.high,
                    set_value,
                )
    for name, zh, high in (("stop_loss", "止损", 0.9), ("take_profit", "止盈", 10)):
        if (value := getattr(spec, name)) is not None:
            add(
                name,
                f"{zh}比例，0.1 即 10%",
                value,
                0.005,
                high,
                lambda s, v, name=name: setattr(s, name, v),
            )
    return out


def strategy_class(spec: RuleSpec, key: str) -> type[Strategy]:
    """Turn the data into a strategy the engine can run, next to the built-in ones."""
    slots = _slots(spec)

    class RuleStrategy(Strategy):
        name = key
        label = spec.name
        description = "；".join(spec.lines())
        params = tuple(p for p, _ in slots)

        def check(self) -> None:
            live = spec.model_copy(deep=True)
            for param, write in slots:
                write(live, self.values[param.name])
            self.live = RuleSpec.model_validate(live.model_dump())

        def decide(self, ctx: Context) -> Optional[Decision]:
            live = self.live
            if ctx.position <= HOLDING:
                # A day that says both buy and sell stays out.
                if live.buy.met(ctx) and not (live.sell and live.sell.met(ctx)):
                    return Decision(live.position, reason="买入条件成立")
                return Decision(0.0)  # also withdraws a buy order that has not filled
            if live.stop_loss and ctx.gain <= -live.stop_loss:
                return Decision(0.0, reason="止损")
            if live.take_profit and ctx.gain >= live.take_profit:
                return Decision(0.0, reason="止盈")
            if live.sell and live.sell.met(ctx):
                return Decision(0.0, reason="卖出条件成立")
            return None

    return RuleStrategy
