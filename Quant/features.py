"""由日线计算特征。每一行只依赖该行及之前的数据（无前视）。"""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "close",
    "rsi14",
    "ma20",
    "ma50",
    "ma200",
    "vol20",
    "mom126",
    "mom252",
    "dd252",
    "vol_ratio",
]


def _wilder(x: np.ndarray, n: int) -> np.ndarray:
    """Wilder 平滑：第 n 个变化处以前 n 个变化的简单均值为种子，此后 avg = (avg*(n-1) + x) / n。"""
    out = np.full(len(x), np.nan)
    if len(x) <= n:
        return out
    avg = float(np.mean(x[1 : n + 1]))
    out[n] = avg
    for i in range(n + 1, len(x)):
        avg = (avg * (n - 1) + x[i]) / n
        out[i] = avg
    return out


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff().to_numpy()
    avg_gain = _wilder(np.where(delta > 0, delta, 0.0), n)
    avg_loss = _wilder(np.where(delta < 0, -delta, 0.0), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = 100 - 100 / (1 + avg_gain / avg_loss)
    rsi = np.where(avg_loss == 0, np.where(avg_gain == 0, 50.0, 100.0), rsi)
    rsi = np.where(np.isnan(avg_gain), np.nan, rsi)
    return pd.Series(rsi, index=close.index)


def compute_features(bars: pd.DataFrame) -> pd.DataFrame:
    """bars：按日期升序，列 open high low close volume，索引 date。历史不足为 NaN。"""
    close = bars["close"].astype(float)
    volume = pd.to_numeric(bars["volume"], errors="coerce").astype(float)
    logret = cast(pd.Series, np.log(close)).diff()
    out = pd.DataFrame(index=bars.index)
    out["close"] = close
    out["rsi14"] = _rsi(close)
    out["ma20"] = close.rolling(20).mean()
    out["ma50"] = close.rolling(50).mean()
    out["ma200"] = close.rolling(200).mean()
    out["vol20"] = logret.rolling(20).std() * np.sqrt(252)
    out["mom126"] = close / close.shift(126) - 1
    out["mom252"] = close / close.shift(252) - 1
    out["dd252"] = close / close.rolling(252, min_periods=1).max() - 1
    out["vol_ratio"] = volume / volume.rolling(20).mean()
    return out[FEATURE_COLUMNS]
