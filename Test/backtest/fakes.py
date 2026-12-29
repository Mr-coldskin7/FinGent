"""Offline price data, SEC facts and chat model for the backtest tests."""

from __future__ import annotations

import json
import re
from datetime import date, datetime, time, timezone
from typing import Any, Callable, Optional

import pandas as pd
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

START = date(2024, 1, 1)
# Weekdays from well before START (indicator warm-up) to the end of 2024.
DAYS: list[date] = [d.date() for d in pd.bdate_range("2022-11-01", "2024-12-31")]


def _ts(day: date) -> int:
    return int(datetime.combine(day, time(14, 30), tzinfo=timezone.utc).timestamp())


def chart(
    closes: list[float],
    opens: Optional[list[float]] = None,
    days: Optional[list[date]] = None,
    volumes: Optional[list[float]] = None,
    splits: Optional[dict[date, float]] = None,
) -> dict[str, Any]:
    """A Yahoo v8 chart payload."""
    days = days or DAYS[: len(closes)]
    opens = opens or closes
    result: dict[str, Any] = {
        "meta": {"gmtoffset": 0},
        "timestamp": [_ts(d) for d in days],
        "indicators": {
            "quote": [
                {
                    "open": opens,
                    "close": closes,
                    "high": [max(a, b) for a, b in zip(opens, closes)],
                    "low": [min(a, b) for a, b in zip(opens, closes)],
                    "volume": volumes or [1e6] * len(closes),
                }
            ]
        },
    }
    if splits:
        result["events"] = {
            "splits": {
                str(_ts(d)): {"date": _ts(d), "numerator": r, "denominator": 1.0}
                for d, r in splits.items()
            }
        }
    return {"chart": {"result": [result], "error": None}}


def wavy(base: float = 100.0) -> list[float]:
    """Deterministic trend with swings, so that every strategy trades."""
    import math

    return [
        base * (1 + 0.0004 * i) * (1 + 0.12 * math.sin(i / 25))
        for i in range(len(DAYS))
    ]


def fetcher(charts: dict[str, dict[str, Any]]) -> Callable[..., Any]:
    async def fetch(symbol: str, start: date) -> dict[str, Any]:
        if symbol not in charts:
            raise ValueError(f"Yahoo 没有 {symbol} 的行情")
        return charts[symbol]

    return fetch


def market(closes: Optional[list[float]] = None, **kwargs: Any) -> Callable[..., Any]:
    """AAPL (or `closes`) plus the benchmark symbols."""
    return fetcher(
        {
            "AAPL": chart(closes or wavy(), **kwargs),
            "^GSPC": chart(wavy(4000.0)),
            "SPY": chart(wavy(400.0)),
        }
    )


FACTS: dict[str, Any] = {
    "facts": {
        "us-gaap": {
            "Revenues": {
                "units": {
                    "USD": [
                        {
                            "start": "2023-07-01",
                            "end": "2023-09-30",
                            "val": 100,
                            "form": "10-Q",
                            "filed": "2023-11-01",
                        },
                        # The same quarter restated later.
                        {
                            "start": "2023-07-01",
                            "end": "2023-09-30",
                            "val": 90,
                            "form": "10-K",
                            "filed": "2024-02-15",
                        },
                        {
                            "start": "2024-01-01",
                            "end": "2024-03-31",
                            "val": 150,
                            "form": "10-Q",
                            "filed": "2024-05-01",
                        },
                    ]
                }
            }
        }
    }
}


async def facts(symbol: str) -> dict[str, Any]:
    return FACTS


class ScriptedModel(BaseChatModel):
    """Calls `tool_calls` first, then votes on what the price tool returned.

    The vote depends only on data the model was shown: BUY when the last close is above the mean of
    the returned closes, SELL otherwise. `answer` overrides the final text.
    """

    tool_calls: list[dict[str, Any]] = []
    answer: Optional[str] = None
    offered: list[Any] = []
    seen: list[Any] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:  # pyright: ignore[reportIncompatibleMethodOverride]  # test double
        names = [getattr(t, "name", None) or t["function"]["name"] for t in tools]
        return self.bind(tools=[{"function": {"name": n}} for n in names])

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {}

    def _generate(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        self.seen.append(messages)
        results = [m for m in messages if isinstance(m, ToolMessage)]
        if not results and self.tool_calls:
            calls = [
                {"name": c["name"], "args": c["args"], "id": f"call_{i}"}
                for i, c in enumerate(self.tool_calls)
            ]
            message = AIMessage(content="", tool_calls=calls)
        else:
            message = AIMessage(content=self.answer or self._vote(results))
        return ChatResult(generations=[ChatGeneration(message=message)])

    @staticmethod
    def _vote(results: list[ToolMessage]) -> str:
        closes = [
            float(c)
            for m in results
            for c in re.findall(r'"close":([\d.]+)', str(m.content))
        ]
        up = bool(closes) and closes[-1] >= sum(closes) / len(closes)
        return json.dumps(
            {
                "decisions": [
                    {
                        "symbol": "X",
                        "vote": "BUY" if up else "SELL",
                        "target_position_pct": 0.8 if up else 0.0,
                        "confidence": 0.7,
                        "reason": f"last close {closes[-1] if closes else None}",
                    }
                ]
            }
        )


PRICE_CALL = {"name": "get_stock_price", "args": {"symbol": "AAPL", "days": 30}}


def model_factory(**kwargs: Any) -> Callable[[Any], ScriptedModel]:
    kwargs.setdefault("tool_calls", [PRICE_CALL])

    def make(meter: Any) -> ScriptedModel:
        return ScriptedModel(callbacks=[meter], seen=[], **kwargs)

    return make
