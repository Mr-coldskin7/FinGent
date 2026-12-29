"""Question -> criteria (LLM) -> screen (code) -> Chinese markdown answer (code).

The answer is rendered from the screen data only, so no ticker or number in it can come
from the model.
"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timezone
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from Data.providers.yahoo_us import fetch_daily_bars
from Live.collect import Fetcher
from Screener.criteria import (
    FEATURES,
    PRESETS,
    Feature,
    Market,
    Preset,
    ScreenCriteria,
    format_value,
)
from Screener.engine import DISCLAIMER, ScreenResult, screen
from Screener.universe import load_universe

LLM_TIMEOUT = 45.0
MAX_LIMIT = 10

_A_SHARE = re.compile(r"A\s*股|沪深|沪市|深市|创业板|科创板|北交所", re.IGNORECASE)
_HK = re.compile(r"港股|恒生|恒指|香港|\bHK\b", re.IGNORECASE)
_US = re.compile(r"美股|美国|纳斯达克|纳指|标普", re.IGNORECASE)
_UNSUPPORTED = re.compile(
    r"市盈率|市净率|市销率|市值|股息率?|分红|ROE|净利润|营收|毛利率?|现金流|估值|\bP/?[EB]\b",
    re.IGNORECASE,
)
_COUNT = re.compile(
    r"(?:top\s*|前\s*)?(\d+|[一两二三四五六七八九十])\s*(?:只|支|档|个(?!月|交易日|季度|行业|板块|市场))"
)
_TOP = re.compile(r"(?:top|前)\s*(\d+)", re.IGNORECASE)
_CN_DIGITS = dict(zip("一两二三四五六七八九十", (1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10)))

# First match wins: "低风险" must be tested before "风险".
_PRESET_KEYWORDS: tuple[tuple[Preset, str], ...] = (
    (
        "low_volatility",
        r"低波|低风险|(?:风险|波动)[^，。,]{0,3}[低小]|稳健|稳定|防御|保守|抗跌",
    ),
    ("pullback_in_uptrend", r"回调|回踩|低吸"),
    ("oversold", r"超卖|超跌|抄底|反弹"),
    ("high_risk_watch", r"风险|回撤|预警|暴跌|危险|波动[^，。,]{0,3}[大高]|高波动"),
    ("momentum", r"动量|强势|趋势|涨|领先|momentum"),
)


class PickResult(BaseModel):
    question: str
    criteria: ScreenCriteria | None
    criteria_source: Literal["llm", "llm_retry", "fallback", "unsupported"]
    screen: ScreenResult | None
    answer: str  # Chinese markdown
    symbols: list[str] = Field(default_factory=list)  # ranked, best match first
    unsupported: list[str] = Field(default_factory=list)


def _system_prompt(today: str) -> str:
    presets = "\n".join(
        f"- {k}: {p.label}，{p.description}" for k, p in PRESETS.items()
    )
    features = "\n".join(
        f"- {k}: {s.label}" + ("（小数，30% 写 0.3）" if s.kind == "pct" else "")
        for k, s in FEATURES.items()
    )
    return (
        "你把用户的选股问题翻译成筛选条件。只输出一个 JSON 对象，不要解释。"
        "不要推荐或输出任何候选股票，筛选由程序完成。\n"
        f"今天是 {today}。\n\n"
        "字段（除 market 与 preset 外都可省略）：\n"
        '{"market": "US|HK|ALL", "sectors": [], "preset": "...", '
        '"filters": {"vol20": {"max": 0.3}}, "sort_by": "score", "descending": true, '
        '"limit": 5, "exclude": [], "as_of": "YYYY-MM-DD 或 null", "unsupported": []}\n\n'
        f"preset：\n{presets}\n\n"
        f"filters / sort_by 可用指标：\n{features}\n\n"
        f"sectors 可选：{'、'.join(load_universe().sectors)}；空数组表示不限。\n"
        f"limit 为 1 到 {MAX_LIMIT}，未说明时用 5。未说明市场时用 US。\n"
        "只有用户明确给出数值门槛时才写 filters；只有用户明确指定历史日期时才写 as_of。\n"
        "exclude 只写用户明确要求排除的股票代码。\n"
        "用户提到但上述指标无法表达的条件，把原文词语放进 unsupported。"
    )


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b if isinstance(b, str) else str(b.get("text") or "")
            for b in content
            if isinstance(b, (str, dict))
        )
    return str(content)


def _parse(raw: str) -> tuple[ScreenCriteria, list[str]]:
    """Raises ValueError (ValidationError and JSONDecodeError included) on bad output."""
    start = raw.find("{")
    if start < 0:
        raise ValueError("输出中没有 JSON 对象")
    data, _ = json.JSONDecoder().raw_decode(raw[start:])
    unsupported = data.pop("unsupported", None)
    items = unsupported if isinstance(unsupported, list) else []
    clean = {k: v for k, v in data.items() if v is not None}
    return ScreenCriteria.model_validate(clean), [str(i) for i in items]


def _error_text(err: ValueError) -> str:
    if isinstance(err, ValidationError):
        return "；".join(
            f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in err.errors()[:5]
        )
    return str(err)[:300]


def fallback_criteria(question: str) -> ScreenCriteria:
    """Keyword-based criteria for when the model is unavailable or unusable."""
    preset: Preset = "balanced"
    for candidate, pattern in _PRESET_KEYWORDS:
        if re.search(pattern, question, re.IGNORECASE):
            preset = candidate
            break
    hk, us = bool(_HK.search(question)), bool(_US.search(question))
    market: Market = "ALL" if hk and us else "HK" if hk else "US"
    cfg = load_universe()
    sectors = [s for s in cfg.sectors if s in question] or [
        a
        for a in cfg.sector_aliases
        if (
            re.search(r"(?<![A-Za-z])AI(?![A-Za-z])", question)
            if a == "AI"
            else a in question
        )
    ]
    limit = 5
    if m := _COUNT.search(question) or _TOP.search(question):
        limit = _CN_DIGITS.get(m.group(1)) or int(m.group(1))
    return ScreenCriteria(
        market=market,
        sectors=sectors,
        preset=preset,
        limit=min(max(limit, 1), MAX_LIMIT),
    )


async def _criteria_from_llm(
    model: Any, question: str, now: datetime
) -> tuple[ScreenCriteria, list[str], Literal["llm", "llm_retry"]] | None:
    messages: list[Any] = [
        SystemMessage(content=_system_prompt(now.date().isoformat())),
        HumanMessage(content=question),
    ]
    sources: tuple[Literal["llm", "llm_retry"], ...] = ("llm", "llm_retry")
    for source in sources:
        try:
            resp = await asyncio.wait_for(model.ainvoke(messages), LLM_TIMEOUT)
        except Exception as e:
            print(f"⚠️ 选股条件解析调用失败，改用关键词规则: {type(e).__name__}")
            return None
        raw = _text(resp.content)
        try:
            criteria, unsupported = _parse(raw)
            return criteria, unsupported, source
        except ValueError as e:
            messages += [
                AIMessage(content=raw),
                HumanMessage(
                    content=f"上面的输出不合法：{_error_text(e)}。只输出修正后的 JSON 对象。"
                ),
            ]
    return None


_TABLE_FEATURES: tuple[Feature, ...] = ("close", "mom126", "vol20", "dd252", "rsi14")


def render_answer(
    result: ScreenResult, unsupported: list[str], source: str = "llm"
) -> str:
    c = result.criteria
    spec = PRESETS[c.preset]
    markets = load_universe().names
    pool = " + ".join(n for m, n in markets.items() if c.market in ("ALL", m))
    lines = [f"### 选股结果：{spec.label}", ""]
    lines.append(
        f"- 范围：{pool}" + (f"（{'、'.join(c.sectors)}）" if c.sectors else "")
    )
    lines.append(f"- 规则：{spec.description}")
    for feature, r in c.filters.items():
        parts = [
            f"{op} {format_value(feature, b)}"
            for op, b in (("≥", r.min), ("≤", r.max))
            if b is not None
        ]
        lines.append(f"- 附加条件：{FEATURES[feature].label} {' 且 '.join(parts)}")
    if c.sort_by != "score":
        order = "从高到低" if c.descending else "从低到高"
        lines.append(f"- 排序：{FEATURES[c.sort_by].label}{order}")
    if c.exclude:
        lines.append(f"- 已排除：{'、'.join(c.exclude)}")
    lines.append(
        f"- 数据截至 {result.as_of or '无'}；股票池 {result.universe_size} 只，"
        f"实际评估 {result.evaluated} 只，符合条件 {result.matched} 只"
    )
    lines.append("")

    if result.candidates:
        head = ["排名", "代码", "名称", "行业", "得分"]
        head += [FEATURES[f].label for f in _TABLE_FEATURES]
        lines.append("| " + " | ".join(head) + " |")
        lines.append("|" + "---|" * len(head))
        for x in result.candidates:
            cells = [str(x.rank), x.symbol, x.name, x.sector, f"{x.score:.1f}"]
            cells += [format_value(f, x.metrics[f]) for f in _TABLE_FEATURES]
            lines.append("| " + " | ".join(cells) + " |")
        lines += ["", "**入选依据**", ""]
        lines += [
            f"- {x.name}（{x.symbol}）：{'；'.join(x.reasons)}"
            for x in result.candidates
        ]
        lines += ["", "得分为各指标在本次评估范围内的加权百分位（0-100），仅用于排序。"]
    elif result.evaluated:
        lines.append("没有股票同时满足以上条件，可以放宽条件后重试。")
    else:
        lines.append("行情数据暂不可用，本次无法给出筛选结果。")

    gaps = [
        f"{label}：{'、'.join(items)}"
        for label, items in (
            ("未取到行情", result.missing),
            ("历史数据不足", result.short_history),
            ("行情已停更", result.stale),
        )
        if items
    ]
    if gaps:
        lines += ["", "未参与评估：" + "；".join(gaps) + "。"]
    if unsupported:
        lines += [
            "",
            f"以下条件当前数据不支持，未纳入筛选：{'、'.join(unsupported)}。",
        ]
    if source == "fallback":
        lines += ["", "筛选条件由关键词规则得出，可能未完全覆盖问题中的要求。"]
    lines += ["", *result.notes, DISCLAIMER]
    return "\n".join(lines)


async def pick(
    model: Any,
    question: str,
    *,
    fetch: Fetcher = fetch_daily_bars,
    now: datetime | None = None,
) -> PickResult:
    """Pick candidates for a free-text question. `model` may be None (keyword rules only)."""
    if _A_SHARE.search(question) and not (_HK.search(question) or _US.search(question)):
        return PickResult(
            question=question,
            criteria=None,
            criteria_source="unsupported",
            screen=None,
            answer="选股目前只覆盖美股和港股的固定股票池，暂不支持 A 股筛选。"
            "可以直接给出 A 股名称或代码做个股分析。",
            unsupported=["A股"],
        )

    now = now or datetime.now(timezone.utc)
    parsed = await _criteria_from_llm(model, question, now) if model else None
    source: Literal["llm", "llm_retry", "fallback"]
    if parsed:
        criteria, claimed, source = parsed
    else:
        criteria, claimed, source = fallback_criteria(question), [], "fallback"

    # Quote only words the user actually wrote.
    found = _UNSUPPORTED.findall(question) + [
        u for u in claimed if u.strip() and u in question
    ]
    unsupported = [
        u for u in dict.fromkeys(found) if not any(u != o and u in o for o in found)
    ]
    result = await screen(criteria, fetch=fetch, now=now)
    return PickResult(
        question=question,
        criteria=criteria,
        criteria_source=source,
        screen=result,
        answer=render_answer(result, unsupported, source),
        symbols=result.symbols,
        unsupported=unsupported,
    )
