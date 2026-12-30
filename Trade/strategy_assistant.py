"""Turns a description in plain words into a `RuleSpec`, over as many turns as it takes.

The model only ever returns data. It is checked here, and what the user reads before saving is
written from the checked data, so a wrong reading by the model is visible.
"""

from __future__ import annotations

import json
from typing import Any, Literal, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from LLM.graph import loads_lenient
from LLM.language import language
from Trade.rules import INDICATORS, MAX_DAYS, RuleSpec


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(min_length=1, max_length=2000)


class Draft(BaseModel):
    reply: str
    spec: Optional[RuleSpec] = None


_TABLE = "\n".join(
    f"- {key}: {s.en.format(n='days')}; unit {s.unit}"
    + ("" if s.days else "; takes no days")
    for key, s in INDICATORS.items()
)
_SYSTEM = f"""You help a user write one stock trading strategy for a daily backtest. You turn their words into data. You never write code and never predict returns.

Answer with one JSON object and nothing else:
{{"reply": "one to three short sentences to the user", "strategy": <strategy or null>}}

Strategy:
{{"name": "at most 30 characters",
 "buy": {{"match": "all" | "any", "conditions": [1 to 6 conditions]}},
 "sell": the same shape, or null,
 "position": 0.05 to 1, share of the capital to hold after buying,
 "stop_loss": 0.08 means sell when the close is 8% below cost, or null,
 "take_profit": the same upwards, or null}}
Condition: {{"left": operand, "op": "above" | "below" | "crosses_above" | "crosses_below", "right": operand or number}}
Operand: {{"indicator": name, "days": 2 to {MAX_DAYS}, "of": "stock" | "index", "times": multiplier, default 1}}

Indicators:
{_TABLE}

Rules:
- Percentages are decimals: 5% is 0.05. drawdown is positive: a 10% fall is 0.1. RSI is 0 to 100. A golden cross of MACD is macd crosses_above 0.
- Two operands can be compared only when they have the same unit.
- "of": "index" is the market index of the stock.
- It trades one stock, long only, with daily data: decides after the close, fills at the next open. Selling always closes the whole position. While holding, buy conditions are ignored.
- After a stop loss a buy condition that still holds buys again the next day. With a stop loss prefer crosses_above or crosses_below for buying.
- Fill gaps with common values and say in the reply which ones you chose.
- If the wish needs something not listed here (news, financial statements, intraday prices, short selling, several stocks, scaling in), say so plainly and offer the closest strategy that is possible, or null.
- If the message does not describe a strategy, use null and ask one short question.
- When a current strategy is given, change only what the user asks for and return the whole strategy."""
_LANGUAGE = {
    "zh": "\n\nWrite reply and name in Simplified Chinese.",
    "en": "\n\nWrite reply and name in English.",
}


def _problems(e: ValidationError) -> str:
    return "\n".join(
        f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:6]
    )


async def draft(model: Any, turns: list[Turn], current: Optional[RuleSpec]) -> Draft:
    system = _SYSTEM + _LANGUAGE[language() or "zh"]
    if current:
        system += "\n\nCurrent strategy:\n" + current.model_dump_json(exclude_none=True)
    messages: list[Any] = [SystemMessage(content=system)]
    for t in turns:
        kind = HumanMessage if t.role == "user" else AIMessage
        messages.append(kind(content=t.text))

    # One chance to correct itself; the checks say exactly what is wrong.
    for _ in range(2):
        answer = await model.ainvoke(messages)
        raw = answer.content if isinstance(answer.content, str) else str(answer.content)
        try:
            data = loads_lenient(raw)
            if not isinstance(data, dict):
                raise ValueError("not a JSON object")
            body = data.get("strategy")
            spec = None if body is None else RuleSpec.model_validate(body)
            reply = str(data.get("reply") or "").strip()
            if spec is None and not reply:
                raise ValueError("reply is empty")
            return Draft(reply=reply[:1000], spec=spec)
        except ValidationError as e:
            problem = _problems(e)
        except (json.JSONDecodeError, ValueError) as e:
            problem = str(e)
        messages += [
            AIMessage(content=raw or "(empty)"),
            HumanMessage(
                content=f"That was not accepted:\n{problem}\nSend the whole JSON object again."
            ),
        ]
    raise ValueError("没有整理出可以运行的规则，请换一种说法，或把条件说得更具体")
