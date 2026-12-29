"""Point-in-time guard for agent backtests.

Allow-list, not block-list: a tool runs only if TOOL_POLICIES names it. Everything else, including
tools added to the project later, is replaced by a stub that says it is unavailable.

Two independent checks stop later data:
1. the data layer: while the guard is bound, InfoService.fetch is served by `service_fetch`, which
   only has bars up to the simulated date;
2. the output: dates found in what an allowed tool returns must not be later than that date.
A violation is stored on the guard as well as raised, because tools and agent frameworks turn
exceptions into text; the caller runs `raise_if_violated()` afterwards and the backtest fails.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

import pandas as pd
from langchain_core.tools import BaseTool, StructuredTool

from Data.models import BasicInfo, DataType, PriceData, UnifiedStockData
from Data.providers.sec_facts import fetch_company_facts, statements_as_of
from RAG.point_in_time import bind_as_of, bind_guard, reset_as_of, reset_guard
from Trade.market_data import PriceHistory, SymbolInfo, resolve_symbol

# Part of the decision cache key: bump when a rule below changes what agents can see.
POLICY_VERSION = "pit-1"
PSEUDONYM = "STOCK_A"
_FAKE_WEEK = date(2001, 1, 1)  # a Monday
_ISO_DATE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")
_FILED_ON = re.compile(r"披露于 (\d{4}-\d{2}-\d{2})")

HistoryLoader = Callable[[str], Awaitable[PriceHistory]]
FactsLoader = Callable[[str], Awaitable[Mapping[str, Any]]]


# Latest real dates the data layer handed out during the current tool call. A context variable,
# because one guard serves several tools and roles at the same time.
_served_var: contextvars.ContextVar[Optional[list[date]]] = contextvars.ContextVar(
    "fingent_backtest_served", default=None
)


class LookaheadError(RuntimeError):
    """A tool returned, or may have returned, data from after the simulated date."""


class Unavailable(ValueError):
    """The data exists but has no point-in-time version."""


@dataclass(frozen=True)
class ToolPolicy:
    # Regex for the dates in the output; None = the tool returns no market data of its own.
    dates: Optional[re.Pattern[str]] = _ISO_DATE
    reveals_identity: bool = False  # blocked when the ticker is anonymised


TOOL_POLICIES: dict[str, ToolPolicy] = {
    # Prices and everything computed from them: rows after the date do not exist.
    "get_stock_price": ToolPolicy(),
    "calculate_var": ToolPolicy(),
    "calculate_position_size": ToolPolicy(),
    "calculate_portfolio_risk_metrics": ToolPolicy(),
    "calculate_correlation_matrix": ToolPolicy(),
    "assess_liquidity_risk": ToolPolicy(),
    # Replaced below: market and currency only, statements by filing date.
    "get_stock_basic_info": ToolPolicy(dates=None),
    "get_stock_financial_statements": ToolPolicy(reveals_identity=True),
    # 10-K text may mention future maturities, so only the filing date counts.
    "search_filings": ToolPolicy(dates=_FILED_ON, reveals_identity=True),
    # Scores the text it is given.
    "analyze_news_sentiment": ToolPolicy(dates=None),
}
# A role needs at least one of these to have something to judge.
EVIDENCE_TOOLS = frozenset(n for n, p in TOOL_POLICIES.items() if p.dates is not None)
_NO_RESULT = ("错误", "[资料不足]", "[检索不可用]", "[参数错误]", "无法")


@dataclass
class ToolCall:
    tool: str
    status: str  # ok / empty / blocked / violation
    simulated_date: str
    latest_data_date: Optional[str] = None
    args: Optional[dict[str, Any]] = None
    note: str = ""


class PointInTimeGuard:
    """Data access of one agent decision. Bind it with `with guard.bound(): ...`."""

    def __init__(
        self,
        as_of: date,
        symbol: str,
        load_history: HistoryLoader,
        load_facts: FactsLoader = fetch_company_facts,
        anonymize: bool = False,
    ) -> None:
        self.as_of = as_of
        self.info: SymbolInfo = resolve_symbol(symbol)
        self.anonymize = anonymize
        self.calls: list[ToolCall] = []
        self.violation: Optional[str] = None
        self._load_history = load_history
        self._load_facts = load_facts
        # Whole weeks, so weekdays stay real.
        weeks = (as_of - _FAKE_WEEK).days // 7
        self._shift = timedelta(days=7 * weeks) if anonymize else timedelta(0)
        self._offered: frozenset[str] = frozenset()

    @property
    def visible_symbol(self) -> str:
        return PSEUDONYM if self.anonymize else self.info.symbol

    @property
    def visible_date(self) -> date:
        return self.as_of - self._shift

    def bound(self) -> "_Bound":
        return _Bound(self)

    # ── data layer ──
    async def service_fetch(
        self, identifier: str, data_types: list[Any]
    ) -> UnifiedStockData:
        """Point-in-time stand-in for InfoService.fetch."""
        info = self._identify(identifier)
        shown = self.visible_symbol if info == self.info else identifier
        out = UnifiedStockData(symbol=shown, market_type=info.market.code)
        for kind in data_types:
            if kind == DataType.PRICE_DATA:
                out.price_data = await self._prices(info, shown)
            elif kind == DataType.BASIC_INFO:
                out.basic_info = BasicInfo(
                    shown, "", info.market.currency, "", "", info.market.code
                )
            else:
                raise Unavailable(f"回测中没有按时点保存的数据: {kind}")
        return out

    def _identify(self, identifier: str) -> SymbolInfo:
        if not self.anonymize:
            return resolve_symbol(identifier)
        if identifier.strip().upper() == PSEUDONYM:
            return self.info
        info = resolve_symbol(identifier)
        if identifier in ("SPY", "000300", info.market.benchmark):
            return info  # used internally for beta
        raise Unavailable("匿名回测只能查询当前标的")

    async def _prices(self, info: SymbolInfo, shown: str) -> list[PriceData]:
        history = await self._load_history(info.symbol)
        bars = history.view(self.as_of)
        if bars.empty:
            return []
        served = _served_var.get()
        if served is not None:
            served.append(bars.index[-1])
        if self.anonymize:
            # Same shape, no recognisable level: last close = 100, mean volume = 1,000,000.
            factor = 100 / float(bars["close"].iloc[-1])
            for column in ("open", "high", "low", "close"):
                bars[column] *= factor
            mean_volume = float(bars["volume"].tail(250).mean())
            if mean_volume > 0:
                bars["volume"] *= 1_000_000 / mean_volume
        days = bars.index[-400:]
        rows = bars.tail(400).to_numpy(dtype=float).tolist()
        return [
            PriceData(
                symbol=shown,
                date=(day - self._shift).isoformat(),
                open=round(open_, 4),
                high=round(high, 4),
                low=round(low, 4),
                close=round(close, 4),
                volume=int(volume),
                market_type=info.market.code,
            )
            for day, (open_, high, low, close, volume) in zip(days, rows)
        ]

    # ── replacements for tools that have no usable point-in-time version ──
    async def _statements(self, symbol: str) -> str:
        info = resolve_symbol(symbol)
        if info.market.code != "US":
            return "错误：该市场的财务数据没有披露日期，回测中不可用"
        facts = await self._load_facts(info.symbol)
        lines = statements_as_of(facts, self.as_of)
        if not lines:
            return f"错误：{self.as_of} 之前没有 {symbol} 的财务数据"
        return json.dumps(
            {
                "symbol": info.symbol,
                "source": "SEC XBRL（只含当日及之前已提交的文件）",
                "statements": lines,
            },
            ensure_ascii=False,
        )

    async def _basic_info(self, symbol: str) -> str:
        info = self._identify(symbol)
        shown = self.visible_symbol if info == self.info else symbol
        return json.dumps(
            {
                "symbol": shown,
                "market_type": info.market.code,
                "currency": info.market.currency,
            }
        )

    # ── tool wrapping ──
    def blocks(self, name: str) -> bool:
        policy = TOOL_POLICIES.get(name)
        return policy is None or (self.anonymize and policy.reveals_identity)

    def wrap(self, tools: Sequence[BaseTool]) -> list[BaseTool]:
        self._offered |= {t.name for t in tools}
        return [self._wrap_one(t) for t in tools]

    def _wrap_one(self, tool: BaseTool) -> BaseTool:
        name = tool.name
        blocked = self.blocks(name)

        async def call(**kwargs: Any) -> str:
            if blocked:
                self._record(name, "blocked", kwargs)
                return (
                    f"[回测中不可用] {name} 无法保证只返回 {self.visible_date} 之前的信息，"
                    "已被禁用。请只依据其它工具返回的数据判断，不要用记忆补充。"
                )
            return await self._run(tool, kwargs)

        return StructuredTool.from_function(
            coroutine=call,
            name=name,
            description=("（回测中不可用）" if blocked else "") + tool.description,
            args_schema=tool.args_schema,
        )

    async def _run(self, tool: BaseTool, kwargs: dict[str, Any]) -> str:
        policy = TOOL_POLICIES[tool.name]
        served: list[date] = []
        token = _served_var.set(served)
        replacement = {
            "get_stock_financial_statements": self._statements,
            "get_stock_basic_info": self._basic_info,
        }.get(tool.name)
        try:
            if replacement is not None:
                raw = await replacement(kwargs.get("symbol", ""))
            else:
                raw = await tool.ainvoke(kwargs)
        except LookaheadError:
            raise
        except Exception as e:  # the model may retry with other arguments
            self._record(tool.name, "empty", kwargs, note=str(e)[:200])
            return f"错误：{str(e)[:200]}"
        finally:
            _served_var.reset(token)
        text = raw if isinstance(raw, str) else json.dumps(raw, default=str)
        self._check(tool.name, policy, kwargs, text, served)
        return text

    def _check(
        self,
        name: str,
        policy: ToolPolicy,
        kwargs: dict[str, Any],
        text: str,
        served: Sequence[date],
    ) -> None:
        found = [d.isoformat() for d in served]
        if policy.dates is not None:
            # Dates in the text are the shifted ones when anonymised.
            for shown in policy.dates.findall(text):
                try:
                    found.append((date.fromisoformat(shown) + self._shift).isoformat())
                except ValueError:
                    continue
        latest = max(found, default=None)
        if latest is not None and latest > self.as_of.isoformat():
            self._violate(name, kwargs, latest, f"返回了 {latest} 的数据")
        if latest is None and policy.dates is not None:
            if text.startswith(_NO_RESULT) or '"error"' in text:
                self._record(name, "empty", kwargs, note=text[:200])
                return
            self._violate(
                name, kwargs, None, "返回的数据没有日期，无法证明不含未来信息"
            )
        self._record(name, "ok", kwargs, latest)

    def _record(
        self,
        name: str,
        status: str,
        args: dict[str, Any],
        latest: Optional[str] = None,
        note: str = "",
    ) -> None:
        self.calls.append(
            ToolCall(name, status, self.as_of.isoformat(), latest, dict(args), note)
        )

    def _violate(
        self, name: str, args: dict[str, Any], latest: Optional[str], why: str
    ) -> None:
        self._record(name, "violation", args, latest, why)
        self.violation = f"数据泄漏：模拟日期 {self.as_of}，工具 {name} {why}"
        raise LookaheadError(self.violation)

    def check_exposed_tools(self, names: Sequence[str]) -> None:
        """The tools the model is actually offered. `read_file` reads in-memory skill files."""
        unknown = sorted(set(names) - self._offered - {"read_file"})
        if unknown and self.violation is None:
            self.violation = f"数据泄漏风险：模型拿到了未经审查的工具 {unknown}"
        self.raise_if_violated()

    def raise_if_violated(self) -> None:
        if self.violation:
            raise LookaheadError(self.violation)

    def log(self) -> list[dict[str, Any]]:
        return [asdict(c) for c in self.calls]


class _Bound:
    def __init__(self, guard: PointInTimeGuard) -> None:
        self._guard = guard

    def __enter__(self) -> PointInTimeGuard:
        self._tokens = (
            bind_guard(self._guard),
            bind_as_of(self._guard.as_of.isoformat()),
        )
        return self._guard

    def __exit__(self, *_: object) -> None:
        reset_as_of(self._tokens[1])
        reset_guard(self._tokens[0])


def bars_fingerprint(bars: pd.DataFrame) -> str:
    """Identifies the price data behind a decision (used to invalidate cached ones)."""
    blob = bars.tail(260).round(2).to_csv()
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
