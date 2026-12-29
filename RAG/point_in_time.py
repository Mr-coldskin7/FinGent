"""
回测时点约束：回测里 agent 只能看到分析日当天已披露的年报。

日期不能靠 LLM 记得传 as_of：漏传就会读到未来的财报（前视偏差），而且没有任何报错。
所以由 FinGraph.run 从回测输入里解析日期并绑定到 contextvar，search_filings 强制执行。
contextvar 按请求隔离，并发的实时请求和回测互不影响。
"""

from __future__ import annotations

import contextvars
import re
from typing import Any, Protocol

_as_of_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "fingent_filings_as_of", default=None
)

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_INPUT_FIELD = re.compile(r"(?m)^\s*(symbol|date|close_price)\s*=\s*(.*?)\s*$")


def as_of_from_input(user_input: str) -> str | None:
    """回测输入（判定条件同 Preprocessor._parse_backtest_format）返回分析日期，其它输入返回 None。"""
    fields = dict(_INPUT_FIELD.findall(user_input or ""))
    if not {"symbol", "date", "close_price"} <= fields.keys():
        return None
    m = _ISO_DATE.match(fields["date"])
    return m.group(0) if m else None


def bind_as_of(as_of: str | None) -> contextvars.Token:
    return _as_of_var.set(as_of)


def reset_as_of(token: contextvars.Token) -> None:
    _as_of_var.reset(token)


def effective_as_of(requested: str | None) -> str | None:
    """回测中取 min(模型传入日期, 分析日期)，模型只能往前查；实时分析原样使用模型传入的值。"""
    bound = _as_of_var.get()
    if bound is None:
        return requested or None
    if requested and _ISO_DATE.fullmatch(requested) and requested < bound:
        return requested
    return bound


class PointInTimeData(Protocol):
    """What the data layer needs from a backtest guard (see Trade/pit_guard.py)."""

    async def service_fetch(self, identifier: str, data_types: list[Any]) -> Any: ...


# While a guard is bound, Data.service.InfoService.fetch serves every request from it, so no tool
# can reach live data or the (undated) shared cache during an agent backtest.
_guard_var: contextvars.ContextVar[PointInTimeData | None] = contextvars.ContextVar(
    "fingent_backtest_guard", default=None
)


def bind_guard(guard: PointInTimeData | None) -> contextvars.Token:
    return _guard_var.set(guard)


def reset_guard(token: contextvars.Token) -> None:
    _guard_var.reset(token)


def active_guard() -> PointInTimeData | None:
    return _guard_var.get()
