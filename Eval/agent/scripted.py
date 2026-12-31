"""Scripted models for the offline layer: one script drives both engines.

Only what the model says is scripted. Parsing, routing, tool validation, the task graph, voting and
citation checks are the real code.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from devtools.fake.scenarios import (
    has_any_tool_return,
    instructions,
    tool_return,
    user_prompt,
)

_ROLE = re.compile(r"You are the \*\*(.+?)\*\* agent")
_SKILL_PATH = re.compile(r"`(/skills/\S+/SKILL\.md)`")


class Script:
    """Holder for the script of the current run."""

    def __init__(self) -> None:
        self.data: Dict[str, Any] = {}
        # Only memory cases opt in. Never include the prompts in saved reports.
        self.prompts: Optional[Dict[str, str]] = None

    def role(self, name: str) -> Dict[str, Any]:
        roles = self.data.get("roles") or {}
        if name not in roles:
            raise RuntimeError(f"script has no role {name}")
        return roles[name]


# ───────────────────────── LangGraph ─────────────────────────
class ScriptedChatModel(BaseChatModel):
    script: Any = None

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:  # pyright: ignore[reportIncompatibleMethodOverride]  # test double
        names = [getattr(t, "name", None) or t["function"]["name"] for t in tools]
        return self.bind(tool_names=names)

    def _generate(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        system = "\n".join(m.text for m in messages if isinstance(m, SystemMessage))
        results = [m for m in messages if isinstance(m, ToolMessage)]
        role = _ROLE.search(system)
        if "financial query parser" in system:
            reply = AIMessage(content=json.dumps(self._parse(), ensure_ascii=False))
        elif role:
            if self.script.prompts is not None and not results:
                self.script.prompts[role.group(1)] = next(
                    (m.text for m in reversed(messages) if isinstance(m, HumanMessage)),
                    "",
                )
            reply = self._act(
                role.group(1), system, results, kwargs.get("tool_names") or []
            )
        else:
            reply = AIMessage(content=self.script.data.get("answer", ""))
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def _parse(self) -> Dict[str, Any]:
        s = self.script.data
        found = [s["symbol"]] if s["mode"] == "analysis" else []
        intent = {"chat": "CHAT", "analysis": "MARKET_DATA"}.get(
            s["mode"], "SUGGESTIONS"
        )
        asking = s["mode"] == "clarify"
        return {
            "status": "clarification_needed" if asking else "ready",
            "intent": {"type": intent},
            "entities": {"symbols": found, "names": [], "code": found},
            "agent_selection": list(s.get("roles") or {}),
            "agent_selection_reason": "scripted",
            "clarification": {"issue_type": "MISSING_SYMBOL", "message": s["answer"]}
            if asking
            else None,
        }

    def _act(
        self, name: str, system: str, results: List[ToolMessage], tools: List[str]
    ) -> AIMessage:
        part = self.script.role(name)
        calls = part.get("calls") or []
        if not results:
            path = _SKILL_PATH.search(system)
            if path is None:
                raise RuntimeError(f"{name}: no skill file in the prompt")
            return _ai_calls([["read_file", {"file_path": path.group(1)}]], tools)
        if len(results) == 1:
            if "FINAL OUTPUT" not in results[0].text and "decisions" not in str(
                results[0].text
            ):
                raise RuntimeError(f"{name}: skill file was not readable")
            if calls:
                return _ai_calls(calls, tools)
        if "raw" in part:
            return AIMessage(content=part["raw"])
        decision = {
            "symbol": self.script.data["symbol"],
            "vote": part["vote"],
            "target_position_pct": part["position"],
            "confidence": 0.7,
            "reason": part["reason"],
        }
        return AIMessage(
            content=json.dumps({"decisions": [decision]}, ensure_ascii=False)
        )


def _ai_calls(calls: List[Any], tools: List[str]) -> AIMessage:
    missing = [name for name, _ in calls if name not in tools]
    if missing:
        raise RuntimeError(f"tools not offered to this role: {missing}")
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": f"call_{i}_{name}"}
            for i, (name, args) in enumerate(calls)
        ],
    )


# ───────────────────────── agentic ─────────────────────────
def _submit(info: AgentInfo, **args: Any) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])


def orchestrator(script: Script) -> FunctionModel:
    def reply(messages: List[ModelMessage], info: AgentInfo) -> ModelResponse:
        s = script.data
        if s["mode"] != "analysis":
            return _submit(info, mode=s["mode"], answer=s["answer"])
        if tool_return(messages, "run_task_graph") is None:
            tasks = [
                {
                    "id": r,
                    "agent": r,
                    "task": f"分析 {s['symbol']}",
                    "symbol": s["symbol"],
                }
                for r in s["roles"]
            ]
            return ModelResponse(
                parts=[ToolCallPart("run_task_graph", {"tasks": tasks})]
            )
        return _submit(
            info,
            mode="analysis",
            answer=s["answer"],
            symbol=s["symbol"],
            final_vote=s["final_vote"],
            target_position_pct=0.15,
            confidence=0.7,
            suggestion="scripted",
        )

    return FunctionModel(reply, model_name="scripted-orchestrator")


def subagent(script: Script) -> FunctionModel:
    def reply(messages: List[ModelMessage], info: AgentInfo) -> ModelResponse:
        hit: Optional[re.Match[str]] = _ROLE.search(instructions(messages))
        if hit is None:
            raise RuntimeError("no role name in the sub-agent instructions")
        if script.prompts is not None:
            script.prompts.setdefault(hit.group(1), user_prompt(messages))
        part = script.role(hit.group(1))
        offered = {t.name for t in info.function_tools}
        calls = part.get("calls") or []
        if calls and not has_any_tool_return(messages):
            missing = [name for name, _ in calls if name not in offered]
            if missing:
                raise RuntimeError(f"tools not offered to this role: {missing}")
            return ModelResponse(parts=[ToolCallPart(n, a) for n, a in calls])
        if "raw" in part:
            return ModelResponse(parts=[TextPart(part["raw"])])
        return _submit(
            info,
            symbol=script.data["symbol"],
            vote=part["vote"],
            target_position_pct=part["position"],
            confidence=0.7,
            reason=part["reason"],
        )

    return FunctionModel(reply, model_name="scripted-subagent")
