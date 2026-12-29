"""Per-step timing for the agentic engine: every LLM request and every tool call.

A `Timing` capability is attached to the orchestrator and every sub-agent run. It writes into
a per-run sink bound via contextvar (so sub-agents, which run without deps, still record),
and labels each record with the role/task currently executing (also a contextvar; asyncio
tasks copy context on creation, so parallel DAG tasks keep separate labels).

Records go to `result["timings"]` and the eval trace — not to the progress stream — so the
frontend and SSE consumers see no extra events.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional

from pydantic_ai.capabilities import AbstractCapability

ORCHESTRATOR_LABEL = "orchestrator"


@dataclass
class TimingSink:
    t0: float = field(default_factory=time.perf_counter)
    records: List[Dict[str, Any]] = field(default_factory=list)

    def add(self, kind: str, start: float, **fields: Any) -> None:
        agent, task_id = _LABEL.get()
        self.records.append(
            {
                "kind": kind,
                "agent": agent,
                "task_id": task_id,
                "t": round(start - self.t0, 3),
                "duration_s": round(time.perf_counter() - start, 3),
                **fields,
            }
        )


_SINK: ContextVar[Optional[TimingSink]] = ContextVar(
    "fingent_timing_sink", default=None
)
_LABEL: ContextVar[tuple] = ContextVar(
    "fingent_timing_label", default=(ORCHESTRATOR_LABEL, None)
)


@contextmanager
def bind_sink(sink: TimingSink) -> Generator[TimingSink]:
    token = _SINK.set(sink)
    try:
        yield sink
    finally:
        _SINK.reset(token)


@contextmanager
def label(agent: str, task_id: Optional[str]) -> Generator[None]:
    token = _LABEL.set((agent, task_id))
    try:
        yield
    finally:
        _LABEL.reset(token)


def _size(value: Any) -> int:
    try:
        return len(value if isinstance(value, str) else str(value))
    except Exception:
        return -1


class Timing(AbstractCapability[Any]):
    """Stateless; a no-op when no sink is bound."""

    async def wrap_model_request(self, ctx, *, request_context, handler):
        sink = _SINK.get()
        if sink is None:
            return await handler(request_context)
        start = time.perf_counter()
        try:
            response = await handler(request_context)
        except BaseException as e:
            sink.add("llm", start, ok=False, error=type(e).__name__)
            raise
        u = response.usage
        sink.add(
            "llm",
            start,
            ok=True,
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
        )
        return response

    async def wrap_tool_execute(self, ctx, *, call, tool_def, args, handler):
        sink = _SINK.get()
        if sink is None:
            return await handler(args)
        start = time.perf_counter()
        try:
            result = await handler(args)
        except BaseException as e:
            sink.add(
                "tool", start, tool=call.tool_name, ok=False, error=type(e).__name__
            )
            raise
        sink.add(
            "tool", start, tool=call.tool_name, ok=True, result_chars=_size(result)
        )
        return result


def summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate timings per agent and per tool (pure; used by the eval)."""
    by_agent: Dict[str, Dict[str, Any]] = {}
    by_tool: Dict[str, Dict[str, Any]] = {}
    for r in records:
        a = by_agent.setdefault(
            r.get("agent") or "?",
            {"llm_calls": 0, "llm_s": 0.0, "tool_calls": 0, "tool_s": 0.0},
        )
        if r["kind"] == "llm":
            a["llm_calls"] += 1
            a["llm_s"] += r["duration_s"]
        elif r["kind"] == "tool":
            a["tool_calls"] += 1
            a["tool_s"] += r["duration_s"]
            t = by_tool.setdefault(
                r.get("tool") or "?", {"calls": 0, "total_s": 0.0, "result_chars": 0}
            )
            t["calls"] += 1
            t["total_s"] += r["duration_s"]
            t["result_chars"] += max(0, r.get("result_chars") or 0)
    for d in (*by_agent.values(), *by_tool.values()):
        for k, v in d.items():
            if isinstance(v, float):
                d[k] = round(v, 2)
    return {"by_agent": by_agent, "by_tool": by_tool}
