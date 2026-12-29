"""Fixed tool results for both engines.

Every tool in LLM/registry.py::TOOL_CATALOG is replaced by one with the same name, description and
argument schema that returns a fixture and records the call. LangGraph and the agentic engine both
build their tools from that catalog, so the real schema validation and adapters stay in use.
"""

from __future__ import annotations

import contextlib
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
from unittest import mock

from langchain_core.tools import StructuredTool

HERE = Path(__file__).resolve().parent
_SYMBOL_ARGS = ("symbol", "ticker", "symbols")


def load_json(name: str) -> Dict[str, Any]:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


class World:
    """What the tools return in the current run, and which calls were made."""

    def __init__(self, fixtures: Optional[Dict[str, Any]] = None):
        self.fixtures = fixtures or load_json("fixtures.json")
        self.overrides: Dict[str, Dict[str, Any]] = {}
        self.calls: List[Dict[str, Any]] = []

    def begin(self, overrides: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        self.overrides = overrides or {}
        self.calls = []

    def canonical(self, symbol: Any) -> str:
        text = str(symbol or "").strip()
        return self.fixtures["aliases"].get(text.upper(), text.upper())

    def symbols_of(self, args: Dict[str, Any]) -> List[str]:
        out: List[str] = []
        for key in _SYMBOL_ARGS:
            value = args.get(key)
            if value:
                items = value if isinstance(value, list) else [value]
                out += [self.canonical(v) for v in items]
        return out

    def call(self, name: str, args: Dict[str, Any]) -> str:
        self.calls.append(
            {"name": name, "args": args, "symbols": self.symbols_of(args)}
        )
        symbol = next(iter(self.symbols_of(args)), "*")
        if name in self.overrides:
            table = self.overrides[name]
        elif name == "get_stock_price":
            return self._price(symbol, int(args.get("days") or 30))
        elif name == "search_filings":
            return self._filings(symbol, str(args.get("query") or ""))
        else:
            table = self.fixtures["tools"].get(name) or self.fixtures["tools"]["*"]
        value = table.get(symbol, table.get("*", "错误：没有数据"))
        return (
            value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        )

    def _price(self, symbol: str, days: int) -> str:
        entry = self.fixtures["prices"].get(symbol)
        if entry is None:
            return f"错误：无法获取 {symbol} 的价格数据"
        # Dated back from today so a real model does not see stale data as a problem.
        day, dates = date.today(), []
        while len(dates) < len(entry["closes"]):
            day -= timedelta(days=1)
            if day.weekday() < 5:
                dates.append(day.isoformat())
        rows = [
            {
                "date": d,
                "open": round(c * 0.995, 2),
                "high": round(c * 1.01, 2),
                "low": round(c * 0.985, 2),
                "close": c,
                "volume": 1_000_000 + 10_000 * i,
            }
            for i, (d, c) in enumerate(zip(reversed(dates), entry["closes"]))
        ]
        return json.dumps(
            {
                "symbol": symbol,
                "market_type": entry["market"],
                "currency": entry["currency"],
                "data": rows[-days:],
            },
            ensure_ascii=False,
        )

    def _filings(self, symbol: str, query: str) -> str:
        """Rendered by the real SearchResult, so the wording matches production."""
        from RAG.retriever import Evidence, SearchResult

        store = self.fixtures["filings"]
        if symbol not in store:
            reason = f"财报库未收录 {symbol}（已收录：{', '.join(sorted(store))}）"
            return SearchResult(
                "insufficient", query, "vector", {}, reason=reason
            ).to_prompt()
        evidence = [
            Evidence(
                node_id=f"{symbol}:fixture:{e['id']}",
                doc_id=f"{symbol}:fixture:{e['section']}",
                ticker=symbol,
                company=symbol,
                source_url="https://example.com/10-k",
                score=0.7,
                **e,
            )
            for e in store[symbol]
        ]
        return SearchResult("ok", query, "vector", {}, evidence).to_prompt()

    def tool(self, original: Any) -> StructuredTool:
        async def run(**kwargs: Any) -> str:
            return self.call(original.name, kwargs)

        return StructuredTool(
            name=original.name,
            description=original.description,
            args_schema=original.args_schema,
            coroutine=run,
        )


@contextlib.contextmanager
def installed(world: World) -> Iterator[World]:
    """Swap the tool catalog and the two data calls that bypass it; undone on exit."""
    from Data import market_context
    from LLM import preprocess, registry
    from LLM.agentic import tools as agentic_tools

    async def context() -> tuple[str, None]:
        return world.fixtures["sector_context"], None

    catalog = {name: world.tool(t) for name, t in registry.TOOL_CATALOG.items()}
    lookup = world.tool(preprocess.fuzzy_search_us_symbols)
    agentic_tools.tool_catalog.cache_clear()
    try:
        with (
            mock.patch.dict(registry.TOOL_CATALOG, catalog),
            mock.patch.object(preprocess, "fuzzy_search_us_symbols", lookup),
            mock.patch.object(market_context, "tech_market_context", context),
        ):
            yield world
    finally:
        agentic_tools.tool_catalog.cache_clear()
