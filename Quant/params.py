"""量化策略参数与版本号。参数一改，版本号就变。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class QuantParams:
    target_vol: float = 0.25
    dd_soft: float = 0.10
    dd_soft_mult: float = 0.5
    dd_hard: float = 0.15
    dd_hard_cap: float = 0.1
    rebalance_band: float = 0.05
    spy_discount: float = 0.5
    fee: float = 0.001
    slippage: float = 0.0005
    initial_cash: float = 10_000.0
    horizons: tuple[int, ...] = (5, 20)


def strategy_version(params: QuantParams) -> str:
    blob = json.dumps(asdict(params), sort_keys=True)
    return "quant-v1-" + hashlib.sha256(blob.encode()).hexdigest()[:8]
