"""Deterministic fake bars and a scripted fake model; no network."""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from Screener import engine
from Screener.universe import load_universe

LAST_DAY = date(2026, 11, 13)  # Friday
NOW = datetime(2026, 11, 13, 23, 0, tzinfo=timezone.utc)  # 18:00 ET, bar is final
DAYS = list(pd.bdate_range(end=LAST_DAY + timedelta(days=30), periods=700).date)


def bars_for(symbol: str) -> list[dict]:
    """Each symbol gets its own drift and wobble from its position in the universe."""
    i = [s.symbol for s in load_universe().stocks].index(symbol)
    drift = 0.002 - 0.00008 * i
    amp = 0.01 + 0.0015 * (i % 17)
    return [
        {
            "date": d,
            "open": 100.0,
            "high": 100.0,
            "low": 100.0,
            "close": 100 * math.exp(drift * n) * (1 + amp * math.sin(n / 4 + i)),
            "volume": 1e6 + 1e4 * ((n * (i + 3)) % 11),
        }
        for n, d in enumerate(DAYS)
    ]


class FakeFetch:
    """`leak=True` ignores the requested end date, like a misbehaving provider."""

    def __init__(self, fail=(), short=(), stale=(), leak=False):
        self.fail, self.short, self.stale, self.leak = fail, short, stale, leak
        self.calls: list[str] = []

    async def __call__(self, symbol, start, end):
        self.calls.append(symbol)
        if symbol in self.fail:
            return []
        bars = [
            b
            for b in bars_for(symbol)
            if b["date"] >= start and (self.leak or b["date"] <= end)
        ]
        if symbol in self.short:
            return bars[-50:]
        if symbol in self.stale:
            return bars[:-30]
        return bars


class FakeModel:
    """Replies in order; an Exception entry is raised."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts: list[list] = []

    async def ainvoke(self, messages):
        self.prompts.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(content=reply)


@pytest.fixture(autouse=True)
def _clean_cache():
    engine.clear_cache()
    yield
    engine.clear_cache()
