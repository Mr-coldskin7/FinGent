"""风控层：截断 → 波动率目标上限 → 回撤分级 → 调仓带。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from Quant.params import QuantParams


@dataclass
class RiskResult:
    position: float
    caps: list[str] = field(default_factory=list)
    rebalance: bool = True


def apply_risk(
    target: float,
    vol20: float | None,
    drawdown: float,
    current: float,
    params: QuantParams,
) -> RiskResult:
    caps: list[str] = []
    pos = min(1.0, max(0.0, float(target)))

    if vol20 is None or not math.isfinite(vol20) or vol20 <= 0:
        caps.append("vol_unknown")
    else:
        cap = min(1.0, params.target_vol / vol20)
        if pos > cap:
            pos = cap
            caps.append("vol_target")

    if drawdown <= -params.dd_hard:
        if pos > params.dd_hard_cap:
            pos = params.dd_hard_cap
        caps.append("dd_hard")
    elif drawdown <= -params.dd_soft:
        pos *= params.dd_soft_mult
        caps.append("dd_soft")

    if abs(pos - current) < params.rebalance_band:
        return RiskResult(float(current), caps, False)
    return RiskResult(float(pos), caps, True)
