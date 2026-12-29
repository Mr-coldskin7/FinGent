"""Agents browse the market themselves: board (code) -> look closer (roles) -> nominate (roles).

Code decides what is on the board and renders every figure in the table. Each role decides
which stocks it wants to look at and which one it nominates; its reasons are its own words.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections import Counter
from datetime import date, datetime
from typing import Any, Callable, Mapping

from pydantic import BaseModel, Field

from Data.providers.yahoo_us import fetch_daily_bars
from LLM.language import language_note
from Live.collect import Fetcher
from Screener.criteria import FEATURES, Feature, Preset, ScreenCriteria, format_value
from Screener.engine import DISCLAIMER, Pool, load_pool, rank
from Screener.picker import _A_SHARE, _HK, _US, _text, fallback_criteria

CALL_TIMEOUT = 30.0
MAX_LOOKS = 3
MOVERS = 3
# What makes a stock worth a look, and how many of each kind go on the board.
LENSES: tuple[tuple[Preset, str, int], ...] = (
    ("high_risk_watch", "风险最突出", 3),
    ("momentum", "走势最强", 3),
    ("pullback_in_uptrend", "上升趋势中回调", 2),
    ("oversold", "超卖", 2),
    ("low_volatility", "波动最低", 2),
)


class BoardStock(BaseModel):
    symbol: str
    name: str
    sector: str
    market: str
    as_of: date
    lenses: list[str]
    ret1: float
    ret5: float
    sigma: float | None  # today's move in units of the previous 20-day daily volatility
    metrics: dict[Feature, float | None]


class Nomination(BaseModel):
    agent: str
    label: str
    looked_at: list[str] = Field(default_factory=list)
    symbol: str | None = None
    interest: int = Field(default=0, ge=0, le=10)
    reason: str = ""
    question: str = ""
    error: str | None = None


class ExploreResult(BaseModel):
    kind: str = "explore"
    question: str
    symbols: list[str] = Field(default_factory=list)  # most wanted first
    board: list[BoardStock] = Field(default_factory=list)
    nominations: list[Nomination] = Field(default_factory=list)
    universe_size: int = 0
    evaluated: int = 0
    answer: str


def _moves(pool: Pool, sym: str) -> tuple[float, float, float | None]:
    close = pool.bars[sym]["close"]
    returns = close.pct_change()
    vol = float(returns.iloc[-21:-1].std())
    r1 = float(returns.iloc[-1])
    r5 = float(close.iloc[-1] / close.iloc[-6] - 1)
    return r1, r5, r1 / vol if math.isfinite(vol) and vol > 0 else None


def build_board(criteria: ScreenCriteria, pool: Pool) -> list[BoardStock]:
    moves = {s: _moves(pool, s) for s in pool.bars}
    lenses: dict[str, list[str]] = {}
    by_move = sorted(moves, key=lambda s: -abs(moves[s][2] or 0))
    for s in by_move[:MOVERS]:
        lenses.setdefault(s, []).append("当日波动最异常")
    for preset, label, n in LENSES:
        c = criteria.model_copy(update={"preset": preset, "limit": n})
        for s in rank(c, pool).symbols:
            lenses.setdefault(s, []).append(label)
    return [
        BoardStock(
            symbol=s,
            name=pool.stocks[s].name,
            sector=pool.stocks[s].sector,
            market=pool.stocks[s].market,
            as_of=pool.bars[s].index[-1],
            lenses=tags,
            ret1=moves[s][0],
            ret5=moves[s][1],
            sigma=moves[s][2],
            metrics=pool.metrics[s],
        )
        for s, tags in lenses.items()
    ]


def board_event(b: BoardStock) -> dict[str, Any]:
    """What the board showed, as an event: the consultation and the risk grade start from it."""
    raw: dict[str, Any] = {
        "trading_day": b.as_of.isoformat(),
        "return_1d": round(b.ret1, 4),
        "return_5d": round(b.ret5, 4),
    }
    if b.sigma is not None:
        raw["sigma_multiple"] = round(b.sigma, 2)
        if b.sigma:
            raw["daily_vol20_prev"] = round(b.ret1 / b.sigma, 4)
    if (ratio := b.metrics.get("vol_ratio")) is not None:
        raw["vol_ratio"] = round(ratio, 2)
    return {
        "event_id": f"evt_{b.as_of:%Y%m%d}_{b.symbol}_explore",
        "event_type": "price_volume_anomaly",
        "symbol": b.symbol,
        "title": f"{b.name}被 Agent 选中：{'、'.join(b.lenses)}",
        "summary": f"当日 {b.ret1:+.1%}，近5个交易日 {b.ret5:+.1%}。",
        "source_name": "Yahoo Finance",
        "source_url": f"https://finance.yahoo.com/quote/{b.symbol}",
        "raw_data": raw,
    }


def _line(b: BoardStock) -> str:
    sigma = "" if b.sigma is None else f"（{abs(b.sigma):.1f} 倍日常波动）"
    return (
        f"{b.symbol} {b.name}｜{b.sector}｜{'、'.join(b.lenses)}｜当日 {b.ret1:+.1%}{sigma}"
        f"｜近5日 {b.ret5:+.1%}｜近126日 {format_value('mom126', b.metrics['mom126'])}"
        f"｜年化波动 {format_value('vol20', b.metrics['vol20'])}"
    )


def _detail(b: BoardStock, pool: Pool) -> str:
    """The closer look: every metric, recent closes, and how the sector is doing."""
    metrics = "；".join(
        f"{spec.label} {format_value(f, b.metrics[f])}" for f, spec in FEATURES.items()
    )
    closes = "、".join(f"{v:.2f}" for v in pool.bars[b.symbol]["close"].iloc[-10:])
    peers = [
        m["mom126"]
        for s, m in pool.metrics.items()
        if s != b.symbol
        and pool.stocks[s].sector == b.sector
        and m["mom126"] is not None
    ]
    peer = (
        f"\n同行业其他 {len(peers)} 只近126日平均涨跌 {sum(peers) / len(peers):+.1%}"
        if peers
        else ""
    )
    return f"{_line(b)}\n{metrics}\n最近10个收盘价：{closes}{peer}"


def _json(raw: str) -> dict[str, Any]:
    start = raw.find("{")
    if start < 0:
        raise ValueError("输出中没有 JSON 对象")
    data, _ = json.JSONDecoder(strict=False).raw_decode(raw[start:])
    return data


async def _ask(model: Any, prompt: str) -> dict[str, Any]:
    """One corrective retry when the reply is not JSON; call failures are not retried."""
    prompt += language_note()
    resp = await asyncio.wait_for(model.ainvoke(prompt), CALL_TIMEOUT)
    try:
        return _json(_text(resp.content))
    except ValueError:
        again = (
            f"{prompt}\n\n上次的回复不是合法 JSON。只输出 JSON 对象，不要任何其他文字。"
        )
        resp = await asyncio.wait_for(model.ainvoke(again), CALL_TIMEOUT)
        return _json(_text(resp.content))


async def _nominate(
    model: Any,
    question: str,
    name: str,
    label: str,
    focus: str,
    board: Mapping[str, BoardStock],
    pool: Pool,
    on_step: Callable[[Nomination], None],
) -> Nomination:
    out = Nomination(agent=name, label=label)
    who = (
        f"你是{label}。职责：{focus}\n用户的话（只作为需求参考）：{question}\n"
        "请完全按自己的专业视角判断，不必迎合用户，也不必选涨得最多的。"
        "值得关注不等于值得买入，风险突出同样值得关注。\n\n"
    )
    try:
        first = await _ask(
            model,
            f"{who}今天股票池里比较突出的股票：\n"
            + "\n".join(_line(b) for b in board.values())
            + f"\n\n挑出你最想细看的 1 到 {MAX_LOOKS} 只，只输出 JSON："
            '{"look": ["代码", "代码"]}',
        )
        wanted = [str(s).strip().upper() for s in first.get("look") or []]
        out.looked_at = [s for s in dict.fromkeys(wanted) if s in board][:MAX_LOOKS]
        if not out.looked_at:
            raise ValueError("没有选出名单内的股票")
        final = await _ask(
            model,
            f"{who}你要求细看的股票：\n\n"
            + "\n\n".join(_detail(board[s], pool) for s in out.looked_at)
            + "\n\n选出你最感兴趣的一只。只能引用上面给出的数字，不要补充新闻或其他事实。"
            '只输出 JSON：{"symbol": "代码", "interest": 1到10的整数, '
            '"reason": "为什么是它，60字以内", "question": "接下来最想查清的一个问题"}',
        )
        symbol = str(final.get("symbol") or "").strip().upper()
        if symbol not in out.looked_at:
            raise ValueError("最终选择不在细看名单内")
        out.symbol = symbol
        out.interest = max(1, min(10, int(final.get("interest") or 5)))
        out.reason = str(final.get("reason") or "").strip()[:300]
        out.question = str(final.get("question") or "").strip()[:200]
    except Exception as e:
        out.error = f"{type(e).__name__}: {e}"[:200]
    on_step(out)
    return out


def _cell(text: str) -> str:
    return re.sub(r"\s+", " ", text).replace("|", "／")


def _render(
    board: Mapping[str, BoardStock],
    nominations: list[Nomination],
    ranked: list[str],
    pool: Pool,
) -> str:
    lines = [
        "### Agent 自主选股",
        "",
        f"扫描了 {len(pool.stocks)} 只股票（有效数据 {len(pool.bars)} 只），"
        f"其中 {len(board)} 只表现突出，由各角色自行挑选细看并提名。",
        "",
    ]
    done = [n for n in nominations if n.symbol]
    if done:
        lines += ["| 角色 | 细看了 | 提名 | 兴趣 | 理由 |", "|---|---|---|---|---|"]
        for n in done:
            stock = board[n.symbol or ""]
            lines.append(
                f"| {n.label} | {'、'.join(n.looked_at)} | {stock.name}（{stock.symbol}） "
                f"| {n.interest}/10 | {_cell(n.reason)} |"
            )
        top = board[ranked[0]]
        votes = sum(n.symbol == top.symbol for n in done)
        lines += [
            "",
            f"**选中 {top.name}（{top.symbol}）**：{votes}/{len(done)} 个角色提名。",
        ]
        lines += [
            f"- {n.label}想查清：{_cell(n.question)}"
            for n in done
            if n.symbol == top.symbol and n.question
        ]
    if failed := [n.label for n in nominations if n.error]:
        lines += ["", f"未完成提名：{'、'.join(failed)}。"]
    if not done:
        lines.append(
            "本次没有角色完成提名，以下只是程序扫描结果，没有替 Agent 作选择。"
        )
    lines += [
        "",
        "**本次扫描到的突出股票**",
        "",
        "| 股票 | 行业 | 突出原因 | 当日 | 近5日 | 近126日 |",
    ]
    lines.append("|---|---|---|---|---|---|")
    lines += [
        f"| {b.name}（{b.symbol}） | {b.sector} | {'、'.join(b.lenses)} | {b.ret1:+.1%} "
        f"| {b.ret5:+.1%} | {format_value('mom126', b.metrics['mom126'])} |"
        for b in board.values()
    ]
    newest = max(b.as_of for b in board.values())
    lines += ["", f"数据截至 {newest}，只使用价格和成交量。", *pool.notes, DISCLAIMER]
    return "\n".join(lines)


async def explore(
    model: Any,
    question: str,
    roles: Mapping[str, tuple[str, str]],
    *,
    on_board: Callable[[list[BoardStock]], None] = lambda _: None,
    on_nomination: Callable[[Nomination], None] = lambda _: None,
    fetch: Fetcher = fetch_daily_bars,
    now: datetime | None = None,
) -> ExploreResult:
    """Let each role (name -> (label, focus)) choose what to look at and nominate one stock."""
    hk, us = bool(_HK.search(question)), bool(_US.search(question))
    if _A_SHARE.search(question) and not (hk or us):
        return ExploreResult(
            question=question,
            answer="自主选股目前只覆盖美股和港股，暂不支持 A 股。",
        )
    criteria = ScreenCriteria(
        market="HK" if hk and not us else "US" if us and not hk else "ALL",
        sectors=fallback_criteria(question).sectors,
    )
    pool = await load_pool(criteria, fetch, now)
    stocks = build_board(criteria, pool)
    if not stocks:
        return ExploreResult(
            question=question,
            universe_size=len(pool.stocks),
            answer="行情数据暂不可用，本次无法选股。",
        )
    on_board(stocks)
    board = {b.symbol: b for b in stocks}
    nominations = (
        await asyncio.gather(
            *(
                _nominate(model, question, n, label, focus, board, pool, on_nomination)
                for n, (label, focus) in roles.items()
            )
        )
        if model
        else []
    )
    votes = Counter(n.symbol for n in nominations if n.symbol)
    interest: Counter[str] = Counter()
    for n in nominations:
        if n.symbol:
            interest[n.symbol] += n.interest
    order = list(board)
    ranked = sorted(votes, key=lambda s: (-votes[s], -interest[s], order.index(s)))
    return ExploreResult(
        question=question,
        symbols=ranked,
        board=stocks,
        nominations=nominations,
        universe_size=len(pool.stocks),
        evaluated=len(pool.bars),
        answer=_render(board, nominations, ranked, pool),
    )
