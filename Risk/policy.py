"""The numbers behind a risk level. Every account can set its own.

The defaults are a starting point. They were never calibrated on labelled events, so an
institution should replace them with its own risk appetite. Two rules are not settings: a
consultation without a valid opinion is never graded low, and a person confirms high risk.
"""

from __future__ import annotations

import contextvars
from dataclasses import dataclass, field
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RULE_VERSION = "risk-v2"  # v2: high volatility counts as well

RoleWeight = Annotated[float, Field(ge=0.1, le=5, allow_inf_nan=False)]


class Step(BaseModel):
    """Reaching `at` gives `points`. Only the highest step that was reached counts."""

    model_config = ConfigDict(extra="forbid")

    at: float = Field(ge=0, le=1000, allow_inf_nan=False)
    points: int = Field(ge=0, le=10)


def _steps(*pairs: tuple[float, int]) -> list[Step]:
    return [Step(at=at, points=points) for at, points in pairs]


def points_for(value: float, steps: list[Step]) -> int:
    return next((s.points for s in reversed(steps) if value >= s.at), 0)


Steps = Annotated[list[Step], Field(min_length=1, max_length=5)]


class Grading(BaseModel):
    model_config = ConfigDict(extra="forbid")

    price_move: Steps = _steps((2, 1), (3, 2), (4, 3))  # times the usual daily move
    volume: Steps = _steps((2, 1))  # times the 20-day average
    annual_volatility: Steps = _steps((0.40, 1))
    bearish_share: Steps = _steps((0, 1), (0.5, 2))  # 0: a single role is enough
    direct_weight: Steps = _steps((0.05, 1), (0.20, 2))
    indirect_weight: Steps = _steps((0.05, 1))  # only without points for direct_weight
    medium_score: int = Field(default=3, ge=1, le=50)
    high_score: int = Field(default=5, ge=2, le=50)
    strong_sell_is_high: bool = True
    role_weights: dict[str, RoleWeight] = Field(default_factory=dict, max_length=100)
    low_confidence: float = Field(default=0.5, ge=0, le=1)
    severe_stress_loss: float = Field(default=0.05, gt=0, le=1)

    @field_validator(
        "price_move",
        "volume",
        "annual_volatility",
        "bearish_share",
        "direct_weight",
        "indirect_weight",
    )
    @classmethod
    def _rising(cls, steps: list[Step]) -> list[Step]:
        for low, high in zip(steps, steps[1:]):
            if high.at <= low.at or high.points < low.points:
                raise ValueError("后一档的界线要比前一档高，分数不能比前一档低")
        return steps

    @field_validator("role_weights")
    @classmethod
    def _only_changed(cls, weights: dict[str, float]) -> dict[str, float]:
        return {k: v for k, v in sorted(weights.items()) if v != 1}

    @model_validator(mode="after")
    def _order(self) -> Grading:
        if self.high_score <= self.medium_score:
            raise ValueError("高风险的分数要比中风险高")
        return self

    def weight_of(self, role: str) -> float:
        return self.role_weights.get(role, 1.0)


@dataclass(frozen=True)
class ActiveRules:
    grading: Grading = field(default_factory=Grading)
    version: str = RULE_VERSION


_active: contextvars.ContextVar[ActiveRules | None] = contextvars.ContextVar(
    "fingent_risk_rules", default=None
)


def use_rules(rules: ActiveRules) -> None:
    """For the current task and everything it starts."""
    _active.set(rules)


def active_rules() -> ActiveRules:
    return _active.get() or ActiveRules()
