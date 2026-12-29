"""Deterministic screening over a fixed universe. No LLM involved."""

from __future__ import annotations

import math
import time as _time
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone

import pandas as pd
from pydantic import BaseModel, Field

from Data.providers.yahoo_us import fetch_daily_bars
from Live.collect import ET, Fetcher, collect
from Quant.features import compute_features
from RAG.point_in_time import effective_as_of
from Screener.criteria import (
    FEATURES,
    PRESETS,
    Factor,
    Feature,
    ScreenCriteria,
    format_value,
)
from Screener.universe import Stock, select_stocks

LOOKBACK_DAYS = 420  # calendar days; covers the 253 bars mom252 needs
MIN_BARS = 253
STALE_DAYS = 10  # last bar older than this (halted/delisted) is not a current reading
CACHE_TTL = 900.0

DISCLAIMER = (
    "本结果是对固定股票池按既定规则的筛选，不是对未来走势的预测，也不构成投资建议。"
)
SURVIVORSHIP_NOTE = "股票池为当前名单，历史日期的筛选存在幸存者偏差。"


class Candidate(BaseModel):
    rank: int
    symbol: str
    name: str
    sector: str
    market: str
    as_of: date
    score: float  # 0-100, weighted percentile within the evaluated pool
    metrics: dict[Feature, float | None]
    reasons: list[str]


class ScreenResult(BaseModel):
    criteria: ScreenCriteria
    as_of: date | None  # latest bar date among evaluated symbols
    universe_size: int
    evaluated: int
    matched: int  # passed every filter, before applying limit
    candidates: list[Candidate] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    short_history: list[str] = Field(default_factory=list)
    stale: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @property
    def symbols(self) -> list[str]:
        return [c.symbol for c in self.candidates]


# Completed bars only: frames are stored after collect() drops the unfinished bar, so
# a cached intraday bar can never be mistaken for a close later on.
_cache: dict[tuple[Fetcher, str, date], tuple[float, pd.DataFrame]] = {}


def clear_cache() -> None:
    _cache.clear()


async def _load_bars(
    symbols: list[str], now: datetime, fetch: Fetcher
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    tick = _time.monotonic()
    for key in [k for k, (at, _) in _cache.items() if tick - at > CACHE_TTL]:
        del _cache[key]
    end = now.astimezone(ET).date()
    frames = {
        s: _cache[(fetch, s, end)][1] for s in symbols if (fetch, s, end) in _cache
    }
    fresh, missing = await collect(
        [s for s in symbols if s not in frames], now, LOOKBACK_DAYS, fetch
    )
    for s, df in fresh.items():
        _cache[(fetch, s, end)] = (tick, df)
    return {**frames, **fresh}, missing


def _resolve_as_of(criteria: ScreenCriteria) -> date | None:
    """A bound backtest date caps whatever the caller asked for."""
    requested = criteria.as_of.isoformat() if criteria.as_of else None
    effective = effective_as_of(requested)
    return date.fromisoformat(effective) if effective else None


def _metrics(bars: pd.DataFrame) -> dict[Feature, float | None]:
    row = compute_features(bars).iloc[-1]
    values = {str(k): float(v) for k, v in row.items()}
    for n in (20, 50, 200):
        values[f"vs_ma{n}"] = values["close"] / values[f"ma{n}"] - 1
    return {f: values[f] if math.isfinite(values[f]) else None for f in FEATURES}


def _percentiles(
    pool: dict[str, dict[Feature, float | None]], factor: Factor
) -> dict[str, tuple[float, int]]:
    """symbol -> (percentile 0..1, position from 1). Ties share a value; missing is last."""
    sign = 1 if factor.high_is_better else -1
    vals = {
        s: sign * v for s, m in pool.items() if (v := m[factor.feature]) is not None
    }
    n = len(vals)
    out: dict[str, tuple[float, int]] = {}
    for s in pool:
        if s not in vals:
            out[s] = (0.0, n)
            continue
        below = sum(v < vals[s] for v in vals.values())
        ties = sum(v == vals[s] for v in vals.values()) - 1
        pct = (below + ties / 2) / (n - 1) if n > 1 else 0.5
        out[s] = (pct, n - below - ties)
    return out


def _filter_reasons(
    criteria: ScreenCriteria, metrics: dict[Feature, float | None]
) -> list[str] | None:
    """Reasons for the satisfied rules, or None when a required one fails."""
    reasons: list[str] = []
    for rule in PRESETS[criteria.preset].rules:
        value = metrics[rule.feature]
        if rule.met(value):
            label = FEATURES[rule.feature].label
            reasons.append(
                f"{rule.text}（{label} {format_value(rule.feature, value)}）"
            )
        elif rule.required:
            return None
    for feature, r in criteria.filters.items():
        value = metrics[feature]
        if (
            value is None
            or (r.min is not None and value < r.min)
            or (r.max is not None and value > r.max)
        ):
            return None
        bounds = [
            f"{op} {format_value(feature, b)}"
            for op, b in (("≥", r.min), ("≤", r.max))
            if b is not None
        ]
        reasons.append(
            f"{FEATURES[feature].label} {format_value(feature, value)}，"
            f"满足 {' 且 '.join(bounds)}"
        )
    return reasons


@dataclass
class Pool:
    """Every evaluable stock of one market scope, with bars cut at the as-of date."""

    as_of: date | None  # None means latest
    stocks: dict[str, Stock]
    bars: dict[str, pd.DataFrame] = field(default_factory=dict)
    metrics: dict[str, dict[Feature, float | None]] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    short: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


async def load_pool(
    criteria: ScreenCriteria,
    fetch: Fetcher = fetch_daily_bars,
    now: datetime | None = None,
) -> Pool:
    """Load bars completed by the as-of date and compute the metrics of each stock."""
    now = now or datetime.now(timezone.utc)
    as_of = _resolve_as_of(criteria)
    if as_of and as_of >= now.astimezone(ET).date():
        as_of = None  # today or later is simply "latest"
    if as_of:
        now = datetime.combine(as_of, time(23, 59), tzinfo=ET)
    end = now.astimezone(ET).date()

    stocks = select_stocks(criteria.market, criteria.sectors, criteria.exclude)
    pool = Pool(as_of, {s.symbol: s for s in stocks})
    if as_of:
        pool.notes.append(SURVIVORSHIP_NOTE)
    frames, missing = await _load_bars(list(pool.stocks), now, fetch)
    pool.missing += missing
    for sym in pool.stocks:
        if sym not in frames:
            continue
        # Do not trust the fetcher to honour the end date.
        bars = frames[sym].loc[[d <= end for d in frames[sym].index]]
        if bars.empty:
            pool.missing.append(sym)
        elif bars.index[-1] < end - timedelta(days=STALE_DAYS):
            pool.stale.append(sym)
        elif len(bars) < MIN_BARS:
            pool.short.append(sym)
        else:
            pool.bars[sym] = bars
            pool.metrics[sym] = _metrics(bars)
    return pool


async def screen(
    criteria: ScreenCriteria,
    fetch: Fetcher = fetch_daily_bars,
    now: datetime | None = None,
) -> ScreenResult:
    """Filter and rank the universe using only bars completed by the as-of date."""
    return rank(criteria, await load_pool(criteria, fetch, now))


def rank(criteria: ScreenCriteria, loaded: Pool) -> ScreenResult:
    """Apply one preset to an already loaded pool."""
    pool = loaded.metrics
    by_symbol = loaded.stocks
    dates = {s: b.index[-1] for s, b in loaded.bars.items()}

    factors = PRESETS[criteria.preset].factors
    ranks = [(f, _percentiles(pool, f)) for f in factors]
    rows: list[Candidate] = []
    for sym, metrics in pool.items():
        reasons = _filter_reasons(criteria, metrics)
        if reasons is None:
            continue
        for f, table in ranks:
            if metrics[f.feature] is None:
                continue
            order = "从高到低" if f.high_is_better else "从低到高"
            reasons.append(
                f"{FEATURES[f.feature].label} {format_value(f.feature, metrics[f.feature])}，"
                f"{order}第 {table[sym][1]}/{len(pool)}"
            )
        stock = by_symbol[sym]
        rows.append(
            Candidate(
                rank=0,
                symbol=sym,
                name=stock.name,
                sector=stock.sector,
                market=stock.market,
                as_of=dates[sym],
                score=round(100 * sum(f.weight * t[sym][0] for f, t in ranks), 1),
                metrics=metrics,
                reasons=reasons,
            )
        )

    def sort_key(c: Candidate) -> tuple[bool, float, float, str]:
        value = c.score if criteria.sort_by == "score" else c.metrics[criteria.sort_by]
        if value is None:
            return (True, 0.0, -c.score, c.symbol)
        return (False, -value if criteria.descending else value, -c.score, c.symbol)

    rows.sort(key=sort_key)
    top = [
        c.model_copy(update={"rank": i})
        for i, c in enumerate(rows[: criteria.limit], start=1)
    ]
    return ScreenResult(
        criteria=criteria.model_copy(update={"as_of": loaded.as_of}),
        as_of=max(dates.values()) if dates else None,
        universe_size=len(by_symbol),
        evaluated=len(pool),
        matched=len(rows),
        candidates=top,
        missing=sorted(loaded.missing),
        short_history=sorted(loaded.short),
        stale=sorted(loaded.stale),
        notes=list(loaded.notes),
    )
