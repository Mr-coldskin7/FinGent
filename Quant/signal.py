"""基础信号：趋势分 = 满足条件数 / 可用条件数；大盘在 MA200 下方时打折。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from Quant.params import QuantParams

CONDITIONS = [
    "close_above_ma200",
    "ma50_above_ma200",
    "mom126_positive",
    "mom252_positive",
]


def _num(row: pd.Series | None, key: str) -> float:
    if row is None:
        return math.nan
    v = row.get(key)
    try:
        return math.nan if v is None else float(v)
    except (TypeError, ValueError):
        return math.nan


@dataclass
class BaseSignal:
    position: float
    score: float
    met: list[str] = field(default_factory=list)
    unavailable: list[str] = field(default_factory=list)
    spy_discount_applied: bool | None = None


def _evaluate(row: pd.Series) -> dict[str, bool | None]:
    close, ma50, ma200 = _num(row, "close"), _num(row, "ma50"), _num(row, "ma200")
    m126, m252 = _num(row, "mom126"), _num(row, "mom252")

    def cmp(ok: bool, *vals: float) -> bool | None:
        return None if any(math.isnan(v) for v in vals) else ok

    return {
        "close_above_ma200": cmp(close > ma200, close, ma200),
        "ma50_above_ma200": cmp(ma50 > ma200, ma50, ma200),
        "mom126_positive": cmp(m126 > 0, m126),
        "mom252_positive": cmp(m252 > 0, m252),
    }


def base_signal(
    row: pd.Series, spy_row: pd.Series | None, params: QuantParams
) -> BaseSignal:
    results = _evaluate(row)
    unavailable = [c for c in CONDITIONS if results[c] is None]
    met = [c for c in CONDITIONS if results[c] is True]
    available = len(CONDITIONS) - len(unavailable)
    if available == 0:
        return BaseSignal(0.0, 0.0, met, unavailable, None)
    score = len(met) / available
    spy_close, spy_ma200 = _num(spy_row, "close"), _num(spy_row, "ma200")
    if math.isnan(spy_close) or math.isnan(spy_ma200):
        discount = None
    else:
        discount = spy_close < spy_ma200
    position = score * (params.spy_discount if discount else 1.0)
    return BaseSignal(float(position), float(score), met, unavailable, discount)
