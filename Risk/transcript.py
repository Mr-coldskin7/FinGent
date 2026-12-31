"""Record a whole consultation: every stage, tool call, evidence check and vote, with times.

A recorder is bound per run through a contextvar, so concurrent requests stay separate and
code that runs without one costs nothing. Tool calls arrive through a LangChain callback that
LangGraph passes down to the nested agents.
"""

from __future__ import annotations

import contextvars
import json
import re
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler

from Risk.labels import TOOL_TITLES, agent_label
from Risk.schemas import ConsultationStep, iso

MAX_TEXT = 600
_PHRASE_END = re.compile(r"[\s，。；！？]")

_recorder: contextvars.ContextVar[Optional["Recorder"]] = contextvars.ContextVar(
    "fingent_transcript", default=None
)
_agent: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "fingent_transcript_agent", default=None
)


def _short(v: Any) -> str:
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
    return s if len(s) <= MAX_TEXT else s[:MAX_TEXT] + "…"


_listener: contextvars.ContextVar[Optional[Callable[[dict[str, Any]], None]]] = (
    contextvars.ContextVar("fingent_transcript_listener", default=None)
)


@contextmanager
def listen(callback: Callable[[dict[str, Any]], None]) -> Iterator[None]:
    """Hand every step of the runs started inside this block to `callback` as it happens."""
    token = _listener.set(callback)
    try:
        yield
    finally:
        _listener.reset(token)


class Recorder:
    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self._notify = _listener.get()
        self.steps: list[dict[str, Any]] = []

    def add(self, kind: str, **fields: Any) -> None:
        self.steps.append(
            {
                "seq": len(self.steps) + 1,
                "t_ms": int((time.perf_counter() - self._t0) * 1000),
                "at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "kind": kind,
                **fields,
            }
        )
        if self._notify:
            self._notify(self.steps[-1])

    @property
    def watched(self) -> bool:
        return self._notify is not None

    def tell(self, kind: str, **fields: Any) -> None:
        """Show a passing state to whoever is watching, without keeping it in the record."""
        if self._notify:
            t_ms = int((time.perf_counter() - self._t0) * 1000)
            self._notify({"t_ms": t_ms, "kind": kind, **fields})


class ToolRecorder(AsyncCallbackHandler):
    """Tool start / end / error -> transcript steps; model calls -> passing states."""

    def __init__(self, recorder: Recorder) -> None:
        self._rec = recorder
        self._open: dict[UUID, tuple[str, Optional[str], float]] = {}
        self._pending: dict[UUID, str] = {}  # reasoning not shown yet, per model call
        self.wants_tokens = recorder.watched

    async def on_chat_model_start(
        self, serialized: Any, messages: Any, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self._rec.tell("model_start", agent=_agent.get())

    async def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        for batch in response.generations:
            message = getattr(batch[0], "message", None) if batch else None
            if message is None:
                continue
            extra = getattr(message, "additional_kwargs", None) or {}
            rest = self._pending.pop(run_id, None)
            if rest is None:  # the call was not streamed
                rest = str(extra.get("reasoning_content") or "")
            if rest:
                self._rec.tell("reasoning", agent=_agent.get(), text=rest + "\n\n")
            # Without tool calls the text is the answer itself, which is reported separately.
            if getattr(message, "tool_calls", None) and message.text.strip():
                self._rec.tell("thought", agent=_agent.get(), text=message.text.strip())

    async def on_llm_new_token(
        self, token: str, *, chunk: Any = None, run_id: UUID, **kwargs: Any
    ) -> None:
        extra = getattr(getattr(chunk, "message", None), "additional_kwargs", None)
        text = (extra or {}).get("reasoning_content")
        if not text:
            return
        text = self._pending.get(run_id, "") + text
        # Send whole phrases only: a key or path cut in half could slip past the filter.
        cut = max((m.end() for m in _PHRASE_END.finditer(text)), default=0)
        if cut < 24:
            cut = 0
        if cut:
            self._rec.tell("reasoning", agent=_agent.get(), text=text[:cut])
        self._pending[run_id] = text[cut:]

    async def on_tool_start(
        self, serialized: Any, input_str: str, *, run_id: UUID, **kwargs: Any
    ) -> None:
        name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        agent = _agent.get()
        self._open[run_id] = (name, agent, time.perf_counter())
        self._rec.add("tool_start", agent=agent, tool=name, input=_short(input_str))

    async def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        name, agent, t = self._open.pop(
            run_id, ("tool", _agent.get(), time.perf_counter())
        )
        self._rec.add(
            "tool_end",
            agent=agent,
            tool=name,
            duration_ms=int((time.perf_counter() - t) * 1000),
            output=_short(getattr(output, "content", output)),
        )

    async def on_tool_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        name, agent, t = self._open.pop(
            run_id, ("tool", _agent.get(), time.perf_counter())
        )
        self._rec.add(
            "tool_error",
            agent=agent,
            tool=name,
            duration_ms=int((time.perf_counter() - t) * 1000),
            error=_short(str(error)),
        )


@contextmanager
def bind_recorder(recorder: Recorder) -> Iterator[Recorder]:
    token = _recorder.set(recorder)
    try:
        yield recorder
    finally:
        _recorder.reset(token)


@contextmanager
def agent_scope(name: str) -> Iterator[None]:
    token = _agent.set(name)
    try:
        yield
    finally:
        _agent.reset(token)


def current_agent() -> Optional[str]:
    return _agent.get()


def elapsed_s() -> float:
    """Seconds since the current run started; 0 when nothing is being recorded."""
    rec = _recorder.get()
    return time.perf_counter() - rec._t0 if rec else 0.0


def tell(kind: str, **fields: Any) -> None:
    rec = _recorder.get()
    if rec is not None:
        rec.tell(kind, **{"agent": _agent.get(), **fields})


def record(kind: str, **fields: Any) -> None:
    rec = _recorder.get()
    if rec is not None:
        rec.add(kind, **fields)


_PRIVATE = re.compile(
    r"(?:/Users/|/home/|/private/|[A-Za-z]:\\\\?Users\\\\?)[^\s\"',]*"
    r"|\b(?:sk-|Bearer\s+)[A-Za-z0-9_\-.]{8,}"
)
_CITE = re.compile(r"\[(E\d{1,5})\]")
_INTERNAL_TOOLS = {"read_file", "write_file", "edit_file", "ls", "grep", "glob", "task"}


def redact(text: str) -> str:
    """Hide local paths and keys, keep the layout."""
    return _PRIVATE.sub("[已隐去]", text)


def _clean(text: Any, limit: int = 300) -> str:
    s = _PRIVATE.sub("[已隐去]", " ".join(str(text or "").split()))
    return s if len(s) <= limit else s[:limit] + "…"


def consultation_steps(
    steps: list[dict[str, Any]], evidence_ids: Iterable[str] = ()
) -> list[dict[str, Any]]:
    """Raw transcript -> contract `consultation_steps`. File housekeeping inside the agent
    runtime is left out, and local paths or keys never leave the machine."""
    known = set(evidence_ids)
    out: list[dict[str, Any]] = []

    def add(
        s: dict[str, Any],
        agent: str,
        step_type: str,
        title: str,
        detail: Any,
        **kw: Any,
    ) -> None:
        ids = kw.pop("ids", None) or _CITE.findall(str(detail or ""))
        out.append(
            ConsultationStep.model_validate(
                {
                    "step_id": f"cs_{len(out) + 1:02d}",
                    "timestamp": iso(datetime.fromisoformat(s["at"])),
                    "agent": agent,
                    "agent_label": agent_label(agent),
                    "step_type": step_type,
                    "title": title,
                    "detail": _clean(detail),
                    "evidence_ids": [i for i in dict.fromkeys(ids) if i in known],
                    **kw,
                }
            ).model_dump(mode="json")
        )

    for s in steps:
        kind, agent = s["kind"], s.get("agent") or "system"
        if kind in ("tool_end", "tool_error") and s["tool"] not in _INTERNAL_TOOLS:
            title = TOOL_TITLES.get(s["tool"]) or str(s["tool"])
            add(
                s,
                agent,
                "tool_call",
                title if kind == "tool_end" else f"{title}（失败）",
                s.get("output") or s.get("error"),
                tool_name=s["tool"],
            )
        elif kind == "nomination" and s.get("symbol"):
            add(
                s,
                agent,
                "finding",
                f"看盘后提名：{s['symbol']}",
                f"细看 {'、'.join(s['looked_at'])}。{s.get('reason') or ''}",
            )
        elif kind == "agent_report":
            add(
                s,
                agent,
                "finding",
                f"提交结论：{s.get('vote')}",
                s.get("reason"),
                ids=s.get("cited"),
            )
        elif kind == "agent_error":
            add(s, agent, "finding", "分析未完成", s.get("error"))
        elif kind == "debate":
            for side, title in (
                ("bull", "正方：风险被高估"),
                ("bear", "反方：风险被低估"),
                ("bull_reply", "正方回应"),
                ("bear_reply", "反方回应"),
                ("summary", "裁判结论"),
            ):
                add(s, "debate", "debate", title, s.get(side))
        elif kind in ("debate_error", "debate_skipped"):
            add(s, "debate", "debate", "辩论未完成", s.get("error") or s.get("reason"))
        elif kind == "stress_test":
            worst = min(s["results"], key=lambda r: r["impact_pct"], default=None)
            detail = (
                f"共 {len(s['results'])} 个情景，最差为 {worst['portfolio']}："
                f"{worst['scenario']}时组合约 {worst['impact_pct']:.1%}"
                if worst
                else "没有可测算的情景"
            )
            add(s, "stress-test", "stress_test", "压力测试", detail)
        elif kind == "stress_error":
            add(s, "stress-test", "stress_test", "压力测试未完成", s.get("error"))
        elif kind == "vote_result":
            add(s, "voting", "vote_summary", "加权汇总与风险分级", s.get("detail"))
        elif kind == "aml_result":
            add(s, "voting", "vote_summary", "汇总意见", s.get("detail"))
    return out


def save_consultation(result: dict[str, Any], directory: Path) -> Path:
    """Write one consultation (alert + transcript) as JSON for replay and audit."""
    directory.mkdir(parents=True, exist_ok=True)
    alert = result.get("risk_alert") or {}
    raw = f"{datetime.now():%Y%m%d_%H%M%S}_{alert.get('alert_id') or 'chat'}"
    name = "".join(c if c.isalnum() or c in "-_." else "_" for c in raw)[:120]
    path = directory / f"{name}.json"
    keep = (
        "input",
        "thread_id",
        "status",
        "stock",
        "event",
        "portfolios",
        "relations",
        "risk_alert",
        "final_decision",
        "detailed_analysis",
        "transcript",
    )
    path.write_text(
        json.dumps(
            {k: result.get(k) for k in keep}, ensure_ascii=False, indent=2, default=str
        ),
        encoding="utf-8",
    )
    return path
