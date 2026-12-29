"""Validated screening criteria and the strategy presets."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from Screener.universe import load_universe

Market = Literal["US", "HK", "ALL"]
Preset = Literal[
    "balanced",
    "momentum",
    "low_volatility",
    "pullback_in_uptrend",
    "oversold",
    "high_risk_watch",
]
Feature = Literal[
    "close",
    "rsi14",
    "vol20",
    "mom126",
    "mom252",
    "dd252",
    "vol_ratio",
    "vs_ma20",
    "vs_ma50",
    "vs_ma200",
]


@dataclass(frozen=True)
class FeatureSpec:
    label: str
    kind: Literal["pct", "num"]  # pct features are decimals: 0.3 means 30%


FEATURES: dict[Feature, FeatureSpec] = {
    "close": FeatureSpec("收盘价", "num"),
    "rsi14": FeatureSpec("RSI14", "num"),
    "vol20": FeatureSpec("20日年化波动率", "pct"),
    "mom126": FeatureSpec("近126个交易日涨跌幅", "pct"),
    "mom252": FeatureSpec("近252个交易日涨跌幅", "pct"),
    "dd252": FeatureSpec("较252日收盘高点回撤", "pct"),
    "vol_ratio": FeatureSpec("量比(当日/20日均量)", "num"),
    "vs_ma20": FeatureSpec("相对20日均线", "pct"),
    "vs_ma50": FeatureSpec("相对50日均线", "pct"),
    "vs_ma200": FeatureSpec("相对200日均线", "pct"),
}


def format_value(feature: Feature, value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.1%}" if FEATURES[feature].kind == "pct" else f"{value:.2f}"


@dataclass(frozen=True)
class Rule:
    """A threshold. Required rules filter; optional ones are only reported when met."""

    feature: Feature
    op: Literal[">", "<"]
    value: float
    text: str
    required: bool = True

    def met(self, value: float | None) -> bool:
        if value is None:
            return False
        return value > self.value if self.op == ">" else value < self.value


@dataclass(frozen=True)
class Factor:
    feature: Feature
    weight: float  # weights of a preset sum to 1
    high_is_better: (
        bool  # "better" = ranked earlier; for high_risk_watch it means riskier
    )


@dataclass(frozen=True)
class PresetSpec:
    label: str
    description: str
    factors: tuple[Factor, ...]
    rules: tuple[Rule, ...] = ()


_ABOVE_MA200 = Rule("vs_ma200", ">", 0.0, "收盘价高于200日均线")

PRESETS: dict[Preset, PresetSpec] = {
    "balanced": PresetSpec(
        "均衡",
        "长期均线之上，兼顾中期动量与较低波动",
        (Factor("mom126", 0.5, True), Factor("vol20", 0.5, False)),
        (_ABOVE_MA200,),
    ),
    "momentum": PresetSpec(
        "动量",
        "长期均线之上且中期上涨，按涨幅强度排序",
        (
            Factor("mom126", 0.5, True),
            Factor("mom252", 0.3, True),
            Factor("vs_ma50", 0.2, True),
        ),
        (_ABOVE_MA200, Rule("mom126", ">", 0.0, "近126个交易日上涨")),
    ),
    "low_volatility": PresetSpec(
        "低波动",
        "波动率低、回撤小者优先",
        (Factor("vol20", 0.7, False), Factor("dd252", 0.3, True)),
    ),
    "pullback_in_uptrend": PresetSpec(
        "上升趋势中的回调",
        "长期趋势向上，但短期跌破20日均线",
        (Factor("mom252", 0.5, True), Factor("rsi14", 0.5, False)),
        (
            _ABOVE_MA200,
            Rule("mom252", ">", 0.0, "近252个交易日上涨"),
            Rule("vs_ma20", "<", 0.0, "收盘价低于20日均线"),
        ),
    ),
    "oversold": PresetSpec(
        "超卖",
        "RSI14 低于 35，越低越靠前",
        (Factor("rsi14", 0.6, False), Factor("vs_ma20", 0.4, False)),
        (Rule("rsi14", "<", 35.0, "RSI14 低于 35"),),
    ),
    "high_risk_watch": PresetSpec(
        "高风险观察",
        "风险最高者排在最前（回撤深、波动高、放量），用于风险监控而非买入",
        (
            Factor("dd252", 0.4, False),
            Factor("vol20", 0.4, True),
            Factor("vol_ratio", 0.2, True),
        ),
        (
            Rule("dd252", "<", -0.2, "较252日高点回撤超过20%", required=False),
            Rule("vol20", ">", 0.4, "20日年化波动率高于40%", required=False),
            Rule("vol_ratio", ">", 1.5, "成交量超过20日均量1.5倍", required=False),
        ),
    ),
}


class Range(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min: float | None = None
    max: float | None = None

    @model_validator(mode="after")
    def _check(self) -> Range:
        bounds = [b for b in (self.min, self.max) if b is not None]
        if not bounds:
            raise ValueError("min 与 max 至少填一个")
        if not all(math.isfinite(b) for b in bounds):
            raise ValueError("min/max 必须是有限数值")
        if len(bounds) == 2 and bounds[0] > bounds[1]:
            raise ValueError("min 不能大于 max")
        return self


class ScreenCriteria(BaseModel):
    model_config = ConfigDict(extra="forbid")

    market: Market = "US"
    sectors: list[str] = Field(default_factory=list, description="空 = 不限行业")
    preset: Preset = "balanced"
    filters: dict[Feature, Range] = Field(default_factory=dict)
    sort_by: Literal["score"] | Feature = "score"
    descending: bool = True
    limit: int = Field(default=5, ge=1, le=10)
    exclude: list[str] = Field(default_factory=list)
    as_of: date | None = None

    @field_validator("sectors")
    @classmethod
    def _sectors(cls, value: list[str]) -> list[str]:
        cfg = load_universe()
        aliases = {k.upper(): v for k, v in cfg.sector_aliases.items()}
        out: list[str] = []
        for raw in value:
            s = raw.strip()
            if s in cfg.sectors:
                out.append(s)
            elif s.upper() in aliases:
                out += aliases[s.upper()]
            else:
                raise ValueError(f"未知行业 {s!r}，可选：{'、'.join(cfg.sectors)}")
        return list(dict.fromkeys(out))

    @field_validator("exclude")
    @classmethod
    def _exclude(cls, value: list[str]) -> list[str]:
        by_name = {s.name.upper(): s.symbol for s in load_universe().stocks}
        cleaned = [v.strip().upper() for v in value if v.strip()]
        return sorted({by_name.get(v, v) for v in cleaned})

    @field_validator("filters")
    @classmethod
    def _filters(cls, value: dict[Feature, Range]) -> dict[Feature, Range]:
        for feature, r in value.items():
            if FEATURES[feature].kind == "pct" and any(
                b is not None and abs(b) > 10 for b in (r.min, r.max)
            ):
                raise ValueError(f"{feature} 用小数表示，30% 应写 0.3")
        return value
