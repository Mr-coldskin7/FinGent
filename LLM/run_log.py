"""One saved run: every step a question or a consultation went through, with times.

LangGraph's checkpointer keeps the state needed to continue a conversation, in memory by
default and in a form nobody can read. This is the readable side: built from the live steps
both engines already report, stored with the other history, shown on the page "运行记录".
"""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime
from typing import Any, Optional

from Data import history
from Data.accounts import owner
from Risk.labels import TOOL_TITLES
from Risk.transcript import _INTERNAL_TOOLS, _clean, consultation_steps, redact

KIND = "run"
KEEP = 200  # runs per account
MAX_STEPS = 500
MAX_THOUGHT = 4000

_STAGES = {
    "preprocess": "识别问题",
    "chat": "直接回复",
    "sector": "回答市场问题",
    "screening": "自主选股",
    "clarify": "先确认问题",
    "plan": "安排任务",
    "debate": "正反辩论",
    "voting": "汇总投票",
    "stress_test": "压力测试",
    "risk_assessed": "风险分级",
    "aml_summary": "汇总意见",
    "budget_exhausted": "时间用完，提前收尾",
    "agent_created": "新增临时角色",
}


def wanted() -> bool:
    """Whether the person asking lets their runs be saved."""
    from Sentinel.mine import MineStore  # imports the risk package, which imports this

    try:
        return MineStore(owner()).preferences().save_runs
    except Exception as e:
        print(f"⚠️ 没有读到保存设置，这次不保存: {type(e).__name__}")
        return False


class RunLog:
    def __init__(
        self, source: str, title: str, user_id: str = "", save: bool = True
    ) -> None:
        self.save = save
        self.id = f"run_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
        self.source, self.title, self.user_id = source, title, user_id
        self.status = "stopped"  # until something says otherwise
        self.result = ""
        self.links: dict[str, str] = {}
        self.steps: list[dict[str, Any]] = []
        self.agents: dict[str, dict[str, Any]] = {}
        self._t0 = time.perf_counter()
        self._thinking: dict[str, dict[str, Any]] = {}

    def _now(self) -> int:
        return int((time.perf_counter() - self._t0) * 1000)

    def _add(self, kind: str, agent: str, title: str, **more: Any) -> dict[str, Any]:
        self._thinking.pop(agent, None)
        step = {"t_ms": self._now(), "kind": kind, "agent": agent, "title": title}
        step |= {k: v for k, v in more.items() if v not in (None, "")}
        if len(self.steps) < MAX_STEPS:
            self.steps.append(step)
        return step

    def add(self, step: dict[str, Any]) -> None:
        """Takes the raw steps of `Risk.transcript.listen`. Must never break the run."""
        if not self.save:
            return
        try:
            self._take(step)
        except Exception as e:
            print(f"⚠️ 运行步骤没有记录: {type(e).__name__}: {str(e)[:120]}")

    def _take(self, s: dict[str, Any]) -> None:
        kind, agent = s["kind"], s.get("agent") or ""
        if kind == "stage":
            self._stage(s, agent)
        elif kind == "tool_start":
            if s["tool"] not in _INTERNAL_TOOLS:
                title = TOOL_TITLES.get(s["tool"]) or s["tool"]
                step = self._add(
                    "tool", agent, title, input=_clean(s.get("input"), 400)
                )
                step["tool"] = s["tool"]
        elif kind in ("tool_end", "tool_error"):
            for step in self.steps:
                if (
                    step.get("tool") == s["tool"]
                    and step["agent"] == agent
                    and "ms" not in step
                ):
                    step["ms"] = s["duration_ms"]
                    step["text"] = _clean(s.get("output") or s.get("error"), 1000)
                    if kind == "tool_error":
                        step["failed"] = True
                    break
        elif kind == "thought":
            self._add("thought", agent, "思考", text=_clean(s["text"], 1000))
        elif kind == "reasoning":
            step = self._thinking.get(agent)
            if step is None:
                step = self._add("thought", agent, "思考", text=" ")
                self._thinking[agent] = step
            text = (step["text"] + redact(s["text"])).lstrip()
            step["text"] = text[:MAX_THOUGHT] or " "
            step["ms"] = self._now() - step["t_ms"]
        elif kind == "agent_report":
            seat = self.agents.get(agent)
            if seat is not None:
                seat["confidence"] = s.get("confidence")
            self._add(
                "report",
                agent,
                "提交结论",
                vote=s.get("vote"),
                text=_clean(s.get("reason"), 1000),
            )
        elif kind != "model_start":
            for shown in consultation_steps([s]):
                who = shown["agent"] if shown["agent"] in self.agents else ""
                self._add(shown["step_type"], who, shown["title"], text=shown["detail"])

    def _stage(self, s: dict[str, Any], agent: str) -> None:
        stage = s["stage"]
        if stage == "agent_start":
            self.agents[agent] = {"name": agent, "start_ms": self._now()}
            self._add("start", agent, "开始分析")
        elif stage == "agent_done":
            seat = self.agents.setdefault(agent, {"name": agent, "start_ms": 0})
            seat |= {"end_ms": self._now(), "vote": s.get("vote")}
            if s.get("error"):
                seat["failed"] = True
        elif stage == "route":
            self._add("stage", "", "决定由谁回答", text=_clean(s.get("reason"), 400))
        elif stage in _STAGES:
            self._add("stage", "", _STAGES[stage])

    def finish(self, status: str, result: Any = "", **links: str) -> None:
        self.status, self.result = status, _clean(result, 400)
        self.links |= links

    def _keep(self) -> None:
        summary = {
            "source": self.source,
            "status": self.status,
            "ms": self._now(),
            "result": self.result,
            "agents": list(self.agents.values()),
            "tools": sum(s["kind"] == "tool" for s in self.steps),
            "steps": len(self.steps),
            **self.links,
        }
        history.save(KIND, self.id, self.title, summary, self.user_id)
        history.save(KIND, self.id, self.title, {"steps": self.steps}, self.user_id)
        history.trim(KIND, self.user_id, KEEP)

    async def keep(self) -> None:
        """Best effort, and also for a run that was stopped halfway."""
        if self.save:
            await asyncio.shield(asyncio.to_thread(self._keep))


def summaries(user_ids: set[str], limit: int = 100) -> list[dict[str, Any]]:
    store = history.get_history()
    rows = [r for u in user_ids for r in store.list_with_first(KIND, u, limit)]
    return sorted(rows, key=lambda r: r["created_at"], reverse=True)[:limit]


def load(run_id: str, user_ids: set[str]) -> Optional[dict[str, Any]]:
    store = history.get_history()
    for u in user_ids:
        if found := store.get(KIND, run_id, u):
            items = found.pop("items")
            found.pop("user_id", None)
            steps = items[1]["steps"] if len(items) > 1 else []
            created = found["created_at"]
            return {**items[0], **found, "created_at": created, "steps": steps}
    return None
