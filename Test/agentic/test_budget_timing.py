"""Run-level time budget and per-step timing for the agentic engine (offline)."""

import asyncio
from typing import Any, List

from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from LLM.agentic import capability
from LLM.agentic.timing import summarize
from Test.agentic.conftest import SubModel, call, final, has_tool_return, scripted, task

ANALYSIS = dict(
    mode="analysis",
    answer="ok",
    symbol="NVDA",
    final_vote="HOLD",
    target_position_pct=0.3,
    confidence=0.5,
    suggestion="观望",
)


def tool_returns(messages: List[ModelMessage], name: str) -> List[Any]:
    return [
        p.content
        for m in messages
        for p in getattr(m, "parts", [])
        if isinstance(p, ToolReturnPart) and p.tool_name == name
    ]


class Recorder:
    """Wrap a scripted orchestrator so the test can read what each tool returned."""

    def __init__(self, *steps):
        self.steps = steps
        self.i = 0
        self.last: List[ModelMessage] = []

    def model(self) -> FunctionModel:
        def fn(messages: List[ModelMessage], info: AgentInfo) -> ModelResponse:
            self.last = list(messages)
            step = self.steps[min(self.i, len(self.steps) - 1)]
            self.i += 1
            return step(messages, info)

        return FunctionModel(fn)


# ───────────────────────── timing ─────────────────────────
async def test_timings_cover_llm_and_tool_calls(make_runner):
    runner = make_runner(
        scripted(
            call("run_task_graph", tasks=[task("t1", "alpha")]), final(**ANALYSIS)
        ),
        SubModel(),
    )
    result = await runner.run("NVDA 估值高吗", "t1")
    timings = result["timings"]

    orch = [t for t in timings if t["agent"] == "orchestrator"]
    sub = [t for t in timings if t["agent"] == "alpha"]
    assert [t["kind"] for t in orch].count("llm") == 2
    assert any(t["kind"] == "tool" and t["tool"] == "run_task_graph" for t in orch)
    assert all(t["task_id"] == "t1" for t in sub)
    sub_tools = {t["tool"] for t in sub if t["kind"] == "tool"}
    assert sub_tools == {"get_stock_price", "get_stock_basic_info"}
    assert all(t["result_chars"] > 0 for t in sub if t["kind"] == "tool")
    assert all(t["duration_s"] >= 0 and t["t"] >= 0 for t in timings)

    s = summarize(timings)
    assert s["by_agent"]["alpha"]["tool_calls"] == 2
    assert s["by_tool"]["get_stock_price"]["calls"] == 1


async def test_timings_do_not_enter_progress_stream(make_runner):
    runner = make_runner(scripted(final(mode="chat", answer="hi")))
    events = []
    result = await runner.run("你好", "t1", progress_cb=events.append)
    assert [e["stage"] for e in events] == ["preprocess", "chat"]
    assert [t["kind"] for t in result["timings"]] == ["llm"]


def test_summarize_rounds_and_groups():
    s = summarize(
        [
            {"kind": "llm", "agent": "a", "duration_s": 1.234},
            {"kind": "llm", "agent": "a", "duration_s": 1.0},
            {
                "kind": "tool",
                "agent": "a",
                "tool": "x",
                "duration_s": 0.5,
                "result_chars": 10,
            },
        ]
    )
    assert s["by_agent"]["a"] == {
        "llm_calls": 2,
        "llm_s": 2.23,
        "tool_calls": 1,
        "tool_s": 0.5,
    }
    assert s["by_tool"]["x"] == {"calls": 1, "total_s": 0.5, "result_chars": 10}


# ───────────────────────── budget ─────────────────────────
def hanging_after_tools():
    """Sub-agent model: call its tools once, then hang on the next request."""

    async def fn(messages: List[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not has_tool_return(messages):
            return ModelResponse(
                parts=[ToolCallPart(t.name, {"q": "NVDA"}) for t in info.function_tools]
            )
        await asyncio.sleep(30)
        raise AssertionError("should have been cancelled")

    return FunctionModel(fn)


async def test_timeout_keeps_partial_evidence(make_runner, monkeypatch):
    monkeypatch.setattr(capability, "task_timeout", lambda deps, sub: 0.3)
    monkeypatch.setattr(capability, "MIN_TASK_S", 0.0)
    rec = Recorder(
        call("run_task_graph", tasks=[task("t1", "alpha")]), final(**ANALYSIS)
    )
    runner = make_runner(rec.model(), time_budget_s=None)
    runner.subagent_model = hanging_after_tools()

    result = await runner.run("NVDA 估值高吗", "t1")
    r = result["agent_results"]["alpha"]
    assert r["error"] is True and r["vote"] == "HOLD"
    assert "get_stock_price" in r["partial_evidence"]
    assert "超时前已取得的数据" in r["reason"]
    assert [s["name"] for s in r["tool_chain"] if s["type"] == "tool_call"] == [
        "get_stock_price",
        "get_stock_basic_info",
    ]
    report = tool_returns(rec.last, "run_task_graph")[0]["reports"][0]
    assert (
        report["degraded"] is True and "get_stock_price" in report["partial_evidence"]
    )


async def test_no_redispatch_when_budget_is_low(make_runner):
    rec = Recorder(
        call("run_task_graph", tasks=[task("t1", "alpha")]),
        call("run_task_graph", tasks=[task("t2", "beta")]),
        final(**ANALYSIS),
    )
    # 100s < FINALIZE_RESERVE_S + MIN_DISPATCH_S: the first graph runs, a second one is refused
    runner = make_runner(rec.model(), SubModel(), time_budget_s=100)
    events = []
    result = await runner.run("NVDA 值得买吗", "t1", progress_cb=events.append)

    assert list(result["agent_results"]) == ["alpha"]
    first, second = tool_returns(rec.last, "run_task_graph")
    assert 0 < first["remaining_s"] <= 100
    assert "不足以再派发" in second["error"]
    assert "budget_exhausted" in [e["stage"] for e in events]


async def test_task_not_started_when_budget_spent(make_runner):
    sub = SubModel()
    # budget below FINALIZE_RESERVE_S: clamped timeout < MIN_TASK_S, sub-agent never runs
    runner = make_runner(
        scripted(
            call("run_task_graph", tasks=[task("t1", "alpha")]), final(**ANALYSIS)
        ),
        sub,
        time_budget_s=20,
    )
    result = await runner.run("NVDA 估值高吗", "t1")
    r = result["agent_results"]["alpha"]
    assert r["error"] is True and "时间预算已用完" in r["reason"]
    assert sub.prompts == {}


def test_task_timeout_is_clamped_to_budget():
    deps = capability.OrchestratorDeps(user_input="x", task_timeout_s=240.0)
    assert capability.task_timeout(deps, None) == 240.0
    deps.deadline = capability.time.perf_counter() + 100
    t = capability.task_timeout(deps, None)
    assert t is not None and 74 < t <= 100 - capability.FINALIZE_RESERVE_S


async def test_orchestrator_hard_stop_returns_structured_error(make_runner):
    async def slow(messages, info):
        await asyncio.sleep(30)
        raise AssertionError("should have been cancelled")

    runner = make_runner(FunctionModel(slow), time_budget_s=0.2)
    result = await runner.run("NVDA 估值高吗", "t1")
    assert result["status"] == "error"
    assert "timeout" in result["error"]
    assert result["timings"][0]["ok"] is False
