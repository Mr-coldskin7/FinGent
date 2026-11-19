"""AgenticRunner 的返回契约与 FinGraph.run 对齐：API / 前端 / 评测不用区分引擎。"""

from pydantic_ai.messages import ModelResponse, ToolCallPart

from Eval.reliability import classify_route, evaluate_run
from LLM.agentic.store import InMemoryMessageStore, SqliteMessageStore
from Test.agentic.conftest import (
    SubModel,
    call,
    final,
    first_user_prompt,
    scripted,
    task,
)

ANALYSIS = dict(
    mode="analysis",
    answer="综合偏多。",
    symbol="NVDA",
    final_vote="BUY",
    target_position_pct=0.5,
    confidence=0.7,
    suggestion="分批买入",
)
MULTI = [task("a", "alpha"), task("b", "beta"), task("r", "risk", ["a", "b"])]


async def run_with_events(runner, text, **kw):
    events = []

    async def cb(evt):  # 评测 / SSE 用的是异步回调
        events.append(evt)

    result = await runner.run(text, "t1", progress_cb=cb, **kw)
    return result, events


async def test_multi_result_passes_reliability_eval(make_runner):
    runner = make_runner(
        scripted(call("run_task_graph", tasks=MULTI), final(**ANALYSIS)),
        SubModel(votes={"alpha": "BUY", "beta": "BUY", "risk": "HOLD"}),
    )
    result, events = await run_with_events(runner, "英伟达值得买吗")

    for key in (
        "input",
        "thread_id",
        "status",
        "result",
        "agent_results",
        "final_decision",
        "detailed_analysis",
        "all_tool_chains",
        "route_info",
        "stock",
        "parse_result",
    ):
        assert key in result, key
    assert set(result["final_decision"]) >= {
        "symbol",
        "final_vote",
        "target_position_pct",
        "confidence",
        "suggestion",
    }
    assert isinstance(result["final_decision"]["confidence"], int)
    assert {"agent", "steps"} == set(result["all_tool_chains"][0])

    assert classify_route(events) == "multi"
    ev = evaluate_run(result, events, "multi")
    assert ev["pipeline_ok"] and ev["strict_ok"], ev["reasons"]
    assert ev["final_vote"] == "BUY"


async def test_single_chat_clarify_routes_classified_like_langgraph(make_runner):
    single = make_runner(
        scripted(call("run_task_graph", tasks=[task("a", "alpha")]), final(**ANALYSIS)),
        SubModel(votes={"alpha": "BUY"}),
    )
    result, events = await run_with_events(single, "NVDA 估值高吗")
    assert evaluate_run(result, events, "single")["strict_ok"]

    chat = make_runner(scripted(final(mode="chat", answer="你好")))
    result, events = await run_with_events(chat, "你好")
    assert evaluate_run(result, events, "chat")["strict_ok"]

    sector = make_runner(scripted(final(mode="sector", answer="科技股分化。")))
    result, events = await run_with_events(sector, "科技股还能买吗")
    assert evaluate_run(result, events, "sector")["strict_ok"]

    clarify = make_runner(scripted(final(mode="clarify", answer="哪只股票？")))
    result, events = await run_with_events(clarify, "帮我看看")
    assert classify_route(events) == "clarify"
    assert evaluate_run(result, events, "clarify")["pipeline_ok"]


async def test_degraded_agent_fails_strict_but_not_pipeline(make_runner):
    runner = make_runner(
        scripted(call("run_task_graph", tasks=MULTI), final(**ANALYSIS)),
        SubModel(votes={"beta": "BUY", "risk": "BUY"}, fail={"alpha"}),
    )
    result, events = await run_with_events(runner, "英伟达值得买吗")
    ev = evaluate_run(result, events, "multi")
    assert ev["pipeline_ok"] and not ev["strict_ok"]
    assert ev["degraded_agents"] == ["alpha"]


async def test_orchestrator_crash_returns_structured_error(make_runner):
    def boom(messages, info):
        raise RuntimeError("model down")

    runner = make_runner(scripted(boom))
    result = await runner.run("你好", "t1")
    assert result["status"] == "error"
    assert result["agent_results"] is None and "model down" in result["error"]
    assert "异常" in result["result"]


async def test_orchestrator_crash_after_dispatch_falls_back_to_reference_vote(
    make_runner,
):
    """子 agent 已经跑完、主 agent 汇总时挂了：不丢结果，退回加权投票并如实标记来源。"""

    def boom(messages, info):
        raise RuntimeError("model down")

    runner = make_runner(
        scripted(call("run_task_graph", tasks=MULTI), boom),
        SubModel(votes={"alpha": "BUY", "beta": "BUY", "risk": "BUY"}),
    )
    result = await runner.run("英伟达值得买吗", "t1")
    assert result["status"] == "completed"
    assert result["final_decision"]["final_vote"] == "STRONG_BUY"
    assert result["final_decision"]["source"] == "reference_fallback"
    assert "model down" in result["orchestrator_error"]


async def test_memory_is_injected_recorded_and_weights_applied(
    make_runner, memory_manager
):
    await memory_manager.record_analysis(
        session_id="old",
        stock_symbol="NVDA",
        query="q",
        agent_votes={"alpha": "SELL"},
        final_decision="SELL",
        reasoning_summary="",
        user_id="u1",
    )
    sub = SubModel(votes={"alpha": "BUY", "beta": "BUY"})
    runner = make_runner(
        scripted(
            call("run_task_graph", tasks=[task("a", "alpha"), task("b", "beta")]),
            final(**ANALYSIS),
        ),
        sub,
        memory_manager=memory_manager,
    )
    result = await runner.run("英伟达值得买吗", "t-mem", user_id="u1")

    assert "相关记忆背景" in sub.prompts["alpha"] and "SELL" in sub.prompts["alpha"]
    recent = await memory_manager.get_recent_analyses("u1", "NVDA", limit=5)
    assert {(r.session_id, r.final_decision) for r in recent} == {
        ("old", "SELL"),
        ("t-mem", "BUY"),
    }
    assert all("weight" in d for d in result["detailed_analysis"]["decisions"])


async def test_chat_is_not_recorded_to_memory(make_runner, memory_manager):
    runner = make_runner(
        scripted(final(mode="chat", answer="你好")), memory_manager=memory_manager
    )
    await runner.run("你好", "t1", user_id="u1")
    assert await memory_manager.get_recent_analyses("u1", "NVDA", limit=5) == []


async def test_citations_are_checked_for_filings_evidence(make_runner, skills_dir):
    (skills_dir / "beta" / "SKILL.md").write_text(
        "---\nname: beta\ndescription: Beta\nallowed-tools: search_filings\n---\n\nBe beta.\n",
        encoding="utf-8",
    )
    from LLM import registry

    registry.discover_skills()
    sub = SubModel(
        votes={"beta": "BUY"}, reasons={"beta": "收入增长 [E1]，但有编造 [E9]"}
    )
    runner = make_runner(
        scripted(call("run_task_graph", tasks=[task("b", "beta")]), final(**ANALYSIS)),
        sub,
    )
    result, events = await run_with_events(runner, "NVDA 风险")

    citations = result["agent_results"]["beta"]["citations"]
    assert citations["retrieved"] == ["E1", "E2"]
    assert citations["valid"] == ["E1"] and citations["invalid"] == ["E9"]
    assert any(e["stage"] == "citations" and e["invalid"] == ["E9"] for e in events)


async def test_conversation_history_resumes_after_clarification(make_runner):
    """澄清后的第二轮能看到第一轮（同 thread + 同 user），不同 user 互不可见。"""
    seen = []

    def step(messages, info):
        seen.append(len(messages))
        if len(seen) == 1:
            return final(mode="clarify", answer="哪只股票？")(messages, info)
        return final(mode="chat", answer="好的")(messages, info)

    from pydantic_ai.models.function import FunctionModel

    store = InMemoryMessageStore()
    runner = make_runner(FunctionModel(step), store=store)
    first = await runner.run("帮我看看", "th", user_id="u1")
    assert first["status"] == "waiting_for_clarification"
    await runner.resume("英伟达", "th", user_id="u1")
    assert seen[1] > seen[0]  # 第二轮带上了第一轮的历史
    await runner.run("英伟达", "th", user_id="someone-else")
    assert seen[2] == seen[0]


async def test_sqlite_store_roundtrip(tmp_path):
    from pydantic_ai import Agent
    from pydantic_ai.models.test import TestModel

    store = SqliteMessageStore(str(tmp_path / "conv.db"), max_runs=2)
    agent = Agent(TestModel(custom_output_text="ok"))
    for i in range(3):
        r = await agent.run(f"msg {i}")
        await store.append("th", r.new_messages(), scope="u1")

    loaded = await store.load("th", scope="u1")
    assert first_user_prompt(loaded) == "msg 1"  # 只取最近 2 次运行，且从完整一轮开始
    assert isinstance(loaded[-1], ModelResponse)
    assert await store.load("th", scope="u2") == []
    r = await agent.run("next", message_history=loaded)  # 取出的历史可直接续跑
    assert len(r.all_messages()) == len(loaded) + 2
    await store.clear("th", scope="u1")
    assert await store.load("th", scope="u1") == []


async def test_graph_budget_stops_endless_replanning(make_runner):
    one = call("run_task_graph", tasks=[task("a", "alpha")])
    seen = {}

    def last(messages, info):
        ret = [
            p
            for m in messages
            for p in getattr(m, "parts", [])
            if getattr(p, "tool_name", "") == "run_task_graph"
            and not isinstance(p, ToolCallPart)
        ][-1]
        seen["content"] = ret.content
        return final(**ANALYSIS)(messages, info)

    runner = make_runner(
        scripted(one, one, one, one, last), SubModel(votes={"alpha": "BUY"})
    )
    result = await runner.run("NVDA", "t1")
    assert result["route_info"]["dag"]["graphs"] == 3
    assert "不能再派发" in seen["content"]["error"]
    assert list(result["agent_results"]) == [
        "alpha",
        "alpha#a",
        "alpha#a@3",
    ]  # 同角色重复派发不互相覆盖


async def test_reasoning_is_returned_for_review(make_runner):
    """推理过程（CoT）随结果返回：主 agent 的在 orchestrator_thinking，子 agent 的在各自的 thinking。"""
    from pydantic_ai.messages import ThinkingPart
    from pydantic_ai.models.function import FunctionModel

    plan = call("run_task_graph", tasks=[task("a", "alpha")])
    done = final(**ANALYSIS)

    def orchestrator(messages, info):
        first = not any(
            getattr(p, "tool_name", "") == "run_task_graph"
            for m in messages
            for p in getattr(m, "parts", [])
        )
        resp = (plan if first else done)(messages, info)
        resp.parts.insert(
            0,
            ThinkingPart(
                "只问估值，派 alpha 一个就够" if first else "alpha 看多，证据充分"
            ),
        )
        return resp

    sub = SubModel(votes={"alpha": "BUY"})
    inner = sub.__call__

    async def sub_with_thinking(messages, info):
        resp = await inner(messages, info)
        resp.parts = [ThinkingPart("PE 低于历史中枢"), *resp.parts]
        return resp

    runner = make_runner(FunctionModel(orchestrator))
    runner.subagent_model = FunctionModel(sub_with_thinking)
    result = await runner.run("NVDA 估值高吗", "t1")
    assert result["orchestrator_thinking"] == [
        "只问估值，派 alpha 一个就够",
        "alpha 看多，证据充分",
    ]
    assert result["agent_results"]["alpha"]["thinking"] == [
        "PE 低于历史中枢",
        "PE 低于历史中枢",
    ]
