"""Agent backtest: LLM roles decide on each date behind the point-in-time guard.

The roles are called directly and combined with LLM/voting.py. The full graph is not used: it also
runs steps (stress test, screening, memory) that fetch live data outside the guard.

What this cannot fix: the model may have read about the period during training. `period_label`
marks every date by the configured knowledge cutoff so the two parts are reported separately.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from langchain_core.callbacks import BaseCallbackHandler

from Data.providers.sec_facts import fetch_company_facts
from LLM.registry import SKILLS_DIR, AgentInfo, instantiate, resolve
from LLM.voting import vote_thresholds, weighted_vote
from Trade.engine import Context, Decision
from Trade.pit_guard import (
    EVIDENCE_TOOLS,
    POLICY_VERSION,
    TOOL_POLICIES,
    FactsLoader,
    HistoryLoader,
    LookaheadError,
    PointInTimeGuard,
    bars_fingerprint,
)

VOTES = {"STRONG_BUY", "BUY", "HOLD", "REDUCE", "SELL", "STRONG_SELL"}
DEFAULT_ROLES = ("technical-nerd", "morefit")
CONTAMINATED = "contaminated"
CLEAN = "clean"
PERIOD_LABELS = {CONTAMINATED: "模型可能已见过", CLEAN: "截止日之后"}

# Per role and date: read the skill file, call a tool or two, answer.
CALLS_TYPICAL = 4
CALLS_MINIMUM = 2

PROMPT = """symbol={symbol}
date={day}
close_price={close:.4f}

这是历史回测，今天是 {day}，当日已收盘，你的决定最早在下一个交易日开盘成交。
- 只能依据工具返回的数据。不要使用你记得的、发生在 {day} 之后的任何信息；如果你认出了后来的走势，也不得据此判断。
- 联网搜索、实时新闻与情绪工具在回测中不可用，不要调用；拿不到的信息如实说明。
- 当前持仓不提供。target_position_pct 请给绝对目标仓位（0 到 1）；HOLD 表示维持原仓位不变。{extra}"""
ANONYMOUS_NOTE = (
    "\n- 标的名称、日期和价格水平已做匿名化处理（日期整体平移，价格按比例缩放），"
    "请不要猜测它是哪家公司。"
)


class BudgetExceeded(RuntimeError):
    """The hard cap on model calls was reached."""


class ModelCallMeter(BaseCallbackHandler):
    """Counts model calls, enforces the cap and checks the tools the model is offered."""

    raise_error = True  # otherwise LangChain logs the exception and goes on
    run_inline = True

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.calls = 0
        self.exceeded = False
        self.guard: Optional[PointInTimeGuard] = None

    def on_chat_model_start(self, serialized, messages, **kwargs: Any) -> None:
        if self.guard is not None:
            self.guard.raise_if_violated()
            offered = (kwargs.get("invocation_params") or {}).get("tools") or []
            names = [
                (t.get("function") or t).get("name", "?")
                for t in offered
                if isinstance(t, dict)
            ]
            self.guard.check_exposed_tools(names)
        if self.calls >= self.limit:
            self.exceeded = True
            raise BudgetExceeded(f"已达到模型调用上限 {self.limit} 次")
        self.calls += 1


# ───────────────────────── contamination ─────────────────────────
def period_label(day: date, cutoff: Optional[date]) -> str:
    """Unknown cutoff counts as contaminated: never claim cleanliness we cannot show."""
    return CLEAN if cutoff is not None and day > cutoff else CONTAMINATED


# ───────────────────────── roles ─────────────────────────
def resolve_roles(names: Optional[Sequence[str]]) -> list[AgentInfo]:
    infos = resolve(list(names or DEFAULT_ROLES))
    blind = [i.name for i in infos if not EVIDENCE_TOOLS & {t.name for t in i.tools}]
    if blind:
        raise ValueError(
            f"角色 {', '.join(blind)} 只依赖实时新闻或联网搜索，没有可回测的历史数据，不能参与回测"
        )
    return infos


def prompt_version(roles: Sequence[AgentInfo]) -> str:
    """Changes whenever a role's skill file, the prompt, or the tool policy changes."""
    parts = [POLICY_VERSION, PROMPT, ANONYMOUS_NOTE, *sorted(TOOL_POLICIES)]
    parts.append(json.dumps(vote_thresholds(None), sort_keys=True))
    for role in sorted(roles, key=lambda r: r.name):
        skill = SKILLS_DIR / (role.skill_name or role.name) / "SKILL.md"
        parts.append(role.name)
        parts.append(skill.read_text(encoding="utf-8") if skill.is_file() else "")
        parts.extend(sorted(t.name for t in role.tools))
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:12]


def parse_role_answer(text: str) -> dict[str, Any]:
    """Vote of one role. Raises ValueError on anything unusable: a broken answer must not turn
    into a HOLD with a made-up position."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("回答里没有 JSON")
    data = json.loads(text[start : end + 1], strict=False)
    decisions = data.get("decisions") if isinstance(data, dict) else None
    item = decisions[0] if isinstance(decisions, list) and decisions else data
    if not isinstance(item, dict):
        raise ValueError("JSON 结构不对")
    vote = str(item.get("vote", "")).strip().upper()
    if vote not in VOTES:
        raise ValueError(f"未知投票: {vote or '空'}")
    raw_target = 0.0 if vote == "STRONG_SELL" else item.get("target_position_pct")
    if raw_target is None:
        raise ValueError("缺少 target_position_pct")
    confidence = float(item.get("confidence") or 0.0)
    return {
        "vote": vote,
        "target_position_pct": min(1.0, max(0.0, float(raw_target))),
        "confidence": min(1.0, confidence / 100 if confidence > 1 else confidence),
        "reason": str(item.get("reason", ""))[:1500],
    }


# ───────────────────────── cache ─────────────────────────
class DecisionCache:
    """One JSON file per decision."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    @staticmethod
    def key(**parts: Any) -> str:
        blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:32]

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> Optional[dict[str, Any]]:
        try:
            return json.loads(self._path(key).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def put(self, key: str, record: Mapping[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self._path(key).with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(
            json.dumps(record, ensure_ascii=False, indent=1, default=str),
            encoding="utf-8",
        )
        tmp.replace(self._path(key))


# ───────────────────────── panel ─────────────────────────
ModelFactory = Callable[[ModelCallMeter], Any]


@dataclass
class AgentPanel:
    """Turns a date into a decision; every decision is cached and its tool calls logged."""

    symbol: str
    roles: list[AgentInfo]
    model_name: str
    temperature: float
    make_model: ModelFactory
    meter: ModelCallMeter
    cache: DecisionCache
    load_history: HistoryLoader
    load_facts: FactsLoader = fetch_company_facts
    anonymize: bool = False
    min_confidence: float = 0.0  # 0..1
    cache_hits: int = 0
    tool_log: list[dict[str, Any]] = field(default_factory=list)
    failures: list[dict[str, str]] = field(default_factory=list)
    _model: Any = None

    def __post_init__(self) -> None:
        self.version = prompt_version(self.roles)

    def cache_key(self, day: date, fingerprint: str, repeat: int) -> str:
        return DecisionCache.key(
            model=self.model_name,
            temperature=self.temperature,
            prompt=self.version,
            symbol=self.symbol,
            date=day.isoformat(),
            roles=sorted(r.name for r in self.roles),
            anonymize=self.anonymize,
            data=fingerprint,
            repeat=repeat,
        )

    async def decide(self, ctx: Context, repeat: int = 0) -> Decision:
        key = self.cache_key(ctx.day, bars_fingerprint(ctx.history), repeat)
        record = self.cache.get(key)
        cached = record is not None
        if record is None:
            record = await self._ask(ctx)
            # Partial answers are used but not kept, so a rerun asks the failed role again.
            if not record["failed"]:
                self.cache.put(key, record)
        else:
            self.cache_hits += 1
        self._audit(record["tool_calls"], ctx.day)
        self.failures += [
            {"date": ctx.day.isoformat(), "role": n, "error": e}
            for n, e in record["failed"].items()
        ]
        return self._combine(record, cached)

    def _audit(self, calls: list[dict[str, Any]], day: date) -> None:
        for call in calls:
            latest = call.get("latest_data_date")
            if call.get("status") == "violation" or (
                latest and latest > day.isoformat()
            ):
                raise LookaheadError(
                    f"数据泄漏：{day} 的决策记录里，工具 {call.get('tool')} 用到了 {latest} 的数据"
                )
        self.tool_log += calls

    async def _ask(self, ctx: Context) -> dict[str, Any]:
        guard = PointInTimeGuard(
            ctx.day, self.symbol, self.load_history, self.load_facts, self.anonymize
        )
        self.meter.guard = guard
        try:
            with guard.bound():
                answers = await asyncio.gather(
                    *(self._ask_role(role, guard, ctx) for role in self.roles),
                    return_exceptions=True,
                )
        finally:
            self.meter.guard = None
        # Frameworks and tools swallow exceptions, so check the recorded state first.
        guard.raise_if_violated()
        if self.meter.exceeded:
            raise BudgetExceeded(
                f"已达到模型调用上限 {self.meter.limit} 次。已完成的决策都已缓存，"
                "提高上限后重跑会从中断处继续。"
            )
        votes: dict[str, Any] = {}
        failed: dict[str, str] = {}
        for role, answer in zip(self.roles, answers):
            if isinstance(answer, asyncio.CancelledError):
                raise answer
            if isinstance(answer, BaseException):
                failed[role.name] = f"{type(answer).__name__}: {str(answer)[:200]}"
            else:
                votes[role.name] = answer
        if not votes:
            raise RuntimeError(f"{ctx.day} 所有角色都没有给出有效判断: {failed}")
        return {
            "date": ctx.day.isoformat(),
            "model": self.model_name,
            "prompt_version": self.version,
            "symbol": self.symbol,
            "votes": votes,
            "failed": failed,
            "tool_calls": guard.log(),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    async def _ask_role(
        self, role: AgentInfo, guard: PointInTimeGuard, ctx: Context
    ) -> dict[str, Any]:
        if self._model is None:
            self._model = self.make_model(self.meter)
        agent = self._build(role, guard)
        close = 100.0 if self.anonymize else float(ctx.history["close"].iloc[-1])
        question = PROMPT.format(
            symbol=guard.visible_symbol,
            day=guard.visible_date.isoformat(),
            close=close,
            extra=ANONYMOUS_NOTE if self.anonymize else "",
        )
        # No `stock` argument and no memory manager: long-term memory was written by later runs.
        response = await agent.achat(
            agent.format_prompt(guard.visible_symbol, question)
        )
        return parse_role_answer(response.final_answer or "")

    def _build(self, role: AgentInfo, guard: PointInTimeGuard) -> Any:
        """The registry's agent, rebuilt with guarded tools and the simulated date.

        `instantiate` takes no tools, so it is only used to find the class.
        """
        stale = os.getenv("FINGENT_SIMULATED_DATE")
        if stale:
            raise RuntimeError(
                "环境变量 FINGENT_SIMULATED_DATE 会覆盖回测日期，请先取消设置"
            )
        cls = type(instantiate(role.name, self._model))
        extra: dict[str, Any] = (
            {} if cls.__name__ != "Agent" else {"skill_name": role.skill_name}
        )
        return cls(
            model=self._model,
            tools=guard.wrap(role.tools),
            simulated_date=guard.visible_date.isoformat(),
            **extra,
        )

    def _combine(self, record: Mapping[str, Any], cached: bool) -> Decision:
        votes: dict[str, Any] = record["votes"]
        tally = weighted_vote(votes, None, **vote_thresholds(None))
        confidence = tally["confidence"] / 100
        vote = tally["final_vote"]
        target: Optional[float] = float(tally["target_pct"])
        note = ""
        if vote == "HOLD":
            target = (
                None  # keep the position; the tally's HOLD target is not a trade signal
            )
        elif confidence < self.min_confidence:
            target, note = None, f"（置信度 {confidence:.0%} 低于门槛，不调仓）"
        reasons = " | ".join(
            f"{name}: {v['vote']} {v['reason'][:160]}" for name, v in votes.items()
        )
        return Decision(
            target,
            vote,
            confidence,
            note + reasons,
            {"votes": votes, "failed": record["failed"], "cached": cached},
        )


def estimate_calls(
    days: Sequence[date], roles: int, repeats: int, cached: int = 0
) -> dict[str, int]:
    units = max(len(days) * repeats - cached, 0) * roles
    return {
        "decision_dates": len(days),
        "roles": roles,
        "repeats": repeats,
        "cached_decisions": cached,
        "minimum_calls": units * CALLS_MINIMUM,
        "estimated_calls": units * CALLS_TYPICAL,
    }


def vote_agreement(runs: Sequence[Sequence[Mapping[str, Any]]]) -> Optional[float]:
    """Mean share of repeated runs that gave the most common vote on a date."""
    if len(runs) < 2:
        return None
    shares = []
    for same_day in zip(*runs):
        counts = Counter(d["vote"] for d in same_day)
        shares.append(counts.most_common(1)[0][1] / len(same_day))
    return sum(shares) / len(shares) if shares else None
