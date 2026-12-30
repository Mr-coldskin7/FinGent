"""The holdings a person chose to show the agents, as text for the prompts of one request.

Unset (evals, CLI, backtests, the sentinel) keeps the prompts exactly as they were. Stocks
that are not shared never appear here, and nothing hints that they exist.
"""

from __future__ import annotations

import contextvars
from typing import Any, Sequence

from Data.accounts import weights_of

_note: contextvars.ContextVar[str] = contextvars.ContextVar(
    "fingent_holdings_note", default=""
)


def write_note(rows: Sequence[dict[str, Any]]) -> str:
    shown = [r for r in rows if r["agent_sees"]]
    if not shown:
        return ""
    weights = weights_of(shown)  # among the shown ones only
    lines = []
    for r in shown:
        line = f"- {r['name']}（{r['symbol']}）"
        if r["shares"]:
            line += f"：{r['shares']:g} 股，占下列持仓市值的 {weights[r['symbol']]:.0%}"
            if r["price_usd"]:
                line += f"，市值约 {r['shares'] * r['price_usd']:,.0f} 美元"
        else:
            line += "：只关注，没有持仓"
        lines.append(line)
    return (
        "\n\n【用户的持仓】用户同意你参考以下信息；可能不是全部资产。"
        "与问题有关时结合它给出建议，无关时不要提起。\n" + "\n".join(lines)
    )


def set_note(text: str) -> None:
    _note.set(text)


def holdings_note() -> str:
    """Text to append to a prompt; empty when nothing was shared."""
    return _note.get()
