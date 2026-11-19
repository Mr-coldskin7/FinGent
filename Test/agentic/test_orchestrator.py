"""主 agent 端到端（离线）：自己规划任务图 → 派发子 agent → 汇总。"""

import asyncio
from typing import Any

from pydantic_ai import capture_run_messages
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    ToolCallPart,
)

from Test.agentic.conftest import (
    SubModel,
    call,
    final,
    first_instructions,
    scripted,
    task,
)

ANALYSIS = dict(
    mode="analysis",
    answer="综合来看偏多。",
    symbol="NVDA",
    final_vote="BUY",
    target_position_pct=0.5,
    confidence=0.7,
    suggestion="分批买入",
)


def tool_calls_made(messages):
    return [
        p.tool_name
        for m in messages
        if isinstance(m, ModelResponse)
        for p in m.parts
        if isinstance(p, ToolCallPart)
    ]


async def test_chat_does_not_dispatch_subagents(make_runner, tool_calls):
    sub = SubModel()
    runner = make_runner(
        scripted(final(mode="chat", answer="你好，我是 FinGent。")), sub
    )
    events = []
    result = await runner.run("你好", "t1", progress_cb=events.append)

    assert result["status"] == "completed"
    assert result["result"] == "你好，我是 FinGent。"
    assert result["agent_results"] is None and result["final_decision"] is None
    assert result["route_info"]["mode"] == "chat"
    assert sub.prompts == {} and tool_calls == []
    assert [e["stage"] for e in events] == ["preprocess", "chat"]


async def test_clarify_waits_for_user(make_runner):
    runner = make_runner(scripted(final(mode="clarify", answer="你想分析哪只股票？")))
    result = await runner.run("帮我看看那只股票", "t1")
    assert result["status"] == "waiting_for_clarification"
    assert result["parse_result"]["clarification"] == "你想分析哪只股票？"
    assert result["route_info"]["mode"] == "clarify"


async def test_single_task_graph(make_runner, tool_calls):
    sub = SubModel(votes={"alpha": "BUY"})
    runner = make_runner(
        scripted(
            call("run_task_graph", tasks=[task("t1", "alpha")]), final(**ANALYSIS)
        ),
        sub,
    )
    result = await runner.run("NVDA 估值高吗", "t1")

    assert result["route_info"]["mode"] == "single"
    assert list(result["agent_results"]) == ["alpha"]
    assert result["agent_name"] == "alpha"
    assert result["agent_results"]["alpha"]["vote"] == "BUY"
    # 子 agent 只用了自己 skill 声明的工具
    assert sorted(tool_calls) == ["get_stock_basic_info", "get_stock_price"]
    assert sub.tools_seen["alpha"] == ["get_stock_price", "get_stock_basic_info"]
    assert {
        "type": "tool_call",
        "name": "get_stock_price",
        "args": {"q": "NVDA"},
    } in result["tool_chain"]


async def test_dag_runs_in_dependency_order_and_passes_reports(make_runner):
    """alpha、beta 并行；risk 依赖两者，并能在自己的 prompt 里看到它们的报告。"""
    started, both_running = [], asyncio.Event()

    async def on_start(name):
        started.append(name)
        if name in ("alpha", "beta"):
            if {"alpha", "beta"} <= set(started):
                both_running.set()
            await asyncio.wait_for(both_running.wait(), 2)  # 串行执行会在这里超时

    sub = SubModel(
        votes={"alpha": "BUY", "beta": "BUY", "risk": "HOLD"},
        reasons={"alpha": "基本面稳健", "beta": "舆情偏热"},
        on_start=on_start,
    )
    graph = [
        task("fund", "alpha"),
        task("news", "beta"),
        task("risk", "risk", ["fund", "news"]),
    ]
    runner = make_runner(
        scripted(call("run_task_graph", tasks=graph), final(**ANALYSIS)), sub
    )
    events = []
    result = await runner.run("英伟达值得买吗", "t1", progress_cb=events.append)

    assert started[-1] == "risk" and set(started[:2]) == {"alpha", "beta"}
    assert "基本面稳健" in sub.prompts["risk"] and "舆情偏热" in sub.prompts["risk"]
    assert "上游任务报告" not in sub.prompts["alpha"]

    plan = next(e for e in events if e["stage"] == "plan")
    assert plan["layers"] == [["fund", "news"], ["risk"]]
    assert result["route_info"]["mode"] == "multi"
    assert [t["id"] for t in result["route_info"]["dag"]["tasks"]] == [
        "fund",
        "news",
        "risk",
    ]
    assert sum(e["stage"] == "agent_start" for e in events) == 3
    assert sum(e["stage"] == "agent_done" for e in events) == 3
    assert any(e["stage"] == "voting" for e in events)


async def test_llm_summary_with_reference_vote(make_runner):
    """最终结论来自主 agent；确定性加权投票作为参考值附带，并标出是否一致。"""
    sub = SubModel(votes={"alpha": "BUY", "beta": "BUY", "risk": "BUY"})
    graph = [task("a", "alpha"), task("b", "beta"), task("c", "risk")]
    llm_says_hold = {**ANALYSIS, "final_vote": "HOLD", "answer": "估值已高，先观望。"}
    runner = make_runner(
        scripted(call("run_task_graph", tasks=graph), final(**llm_says_hold)), sub
    )
    result = await runner.run("英伟达值得买吗", "t1")

    fd = result["final_decision"]
    assert fd["final_vote"] == "HOLD" and fd["source"] == "llm"
    assert fd["reference_vote"]["final_vote"] == "STRONG_BUY"
    assert fd["agrees_with_reference"] is False
    assert "估值已高，先观望。" in result["result"]
    assert len(result["detailed_analysis"]["decisions"]) == 3


async def test_reference_vote_is_returned_to_orchestrator(make_runner):
    sub = SubModel(votes={"alpha": "SELL", "beta": "SELL"})
    seen = {}

    def summarize(messages, info):
        ret: Any = [
            p
            for m in messages
            if isinstance(m, ModelRequest)
            for p in m.parts
            if getattr(p, "tool_name", "") == "run_task_graph"
        ][-1]
        seen.update(ret.content)
        return final(
            **{**ANALYSIS, "final_vote": ret.content["reference_vote"]["final_vote"]}
        )(messages, info)

    graph = [task("a", "alpha"), task("b", "beta")]
    runner = make_runner(scripted(call("run_task_graph", tasks=graph), summarize), sub)
    result = await runner.run("英伟达要卖吗", "t1")
    assert seen["reference_vote"]["final_vote"] == "STRONG_SELL"
    assert [r["vote"] for r in seen["reports"]] == ["SELL", "SELL"]
    assert result["final_decision"]["agrees_with_reference"] is True


async def test_failed_subagent_degrades_to_hold_without_blocking(make_runner):
    sub = SubModel(votes={"beta": "BUY", "risk": "BUY"}, fail={"alpha"})
    graph = [task("a", "alpha"), task("b", "beta"), task("r", "risk", ["a", "b"])]
    runner = make_runner(
        scripted(call("run_task_graph", tasks=graph), final(**ANALYSIS)), sub
    )
    events = []
    result = await runner.run("英伟达值得买吗", "t1", progress_cb=events.append)

    alpha = result["agent_results"]["alpha"]
    assert alpha["vote"] == "HOLD" and alpha["error"] is True
    assert result["agent_results"]["risk"]["vote"] == "BUY"  # 下游照常执行
    assert "未能完成" in sub.prompts["risk"]
    assert any(e["stage"] == "agent_done" and e.get("error") for e in events)
    assert result["status"] == "completed"


async def test_text_reply_is_retried_then_degraded(make_runner):
    """子 agent 只能用结构化输出：回一次纯文本 → 框架让它重试，改正后照常；一直回文本 → 任务按失败降级。"""
    sub = SubModel(
        votes={"alpha": "BUY"},
        text_output={"beta": "我觉得还行吧"},
        text_once={"alpha"},
    )
    graph = [task("a", "alpha"), task("b", "beta")]
    runner = make_runner(
        scripted(call("run_task_graph", tasks=graph), final(**ANALYSIS)), sub
    )
    result = await runner.run("英伟达值得买吗", "t1")
    alpha, beta = result["agent_results"]["alpha"], result["agent_results"]["beta"]
    assert alpha["vote"] == "BUY" and not alpha.get("error")
    assert sub.text_replies["alpha"] == 1
    assert beta["vote"] == "HOLD" and beta["error"] is True
    assert result["status"] == "completed"


async def test_invalid_graph_is_sent_back_to_model_for_retry(make_runner):
    sub = SubModel(votes={"alpha": "BUY"})
    cyclic = [task("a", "alpha", ["b"]), task("b", "alpha", ["a"])]
    runner = make_runner(
        scripted(
            call("run_task_graph", tasks=cyclic),
            call("run_task_graph", tasks=[task("a", "nobody")]),
            call("run_task_graph", tasks=[task("a", "alpha")]),
            final(**ANALYSIS),
        ),
        sub,
    )
    with capture_run_messages() as messages:
        result = await runner.run("NVDA 估值", "t1")
    retries = [
        p.content
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, RetryPromptPart)
    ]
    assert len(retries) == 2
    assert "环" in retries[0] and "未知角色 nobody" in retries[1]
    assert result["route_info"]["dag"]["graphs"] == 1  # 只有合法的那张图被执行
    assert list(result["agent_results"]) == ["alpha"]


async def test_create_subagent_persists_skill_and_is_usable(
    make_runner, skills_dir, tool_calls
):
    sub = SubModel(votes={"macro-analyst": "REDUCE"})
    runner = make_runner(
        scripted(
            call(
                "create_subagent",
                name="macro-analyst",
                description="宏观分析师：利率与流动性",
                persona="# 宏观\n只看利率。",
                tools=["bocha_search"],
            ),
            call("run_task_graph", tasks=[task("m", "macro-analyst")]),
            final(**{**ANALYSIS, "final_vote": "REDUCE"}),
        ),
        sub,
    )
    with capture_run_messages() as messages:
        result = await runner.run("加息对英伟达的影响", "t1")

    assert tool_calls_made(messages)[:2] == ["create_subagent", "run_task_graph"]
    skill = skills_dir / "macro-analyst" / "SKILL.md"
    assert skill.is_file() and "只看利率。" in skill.read_text(encoding="utf-8")
    assert sub.tools_seen["macro-analyst"] == ["bocha_search"] and tool_calls == [
        "bocha_search"
    ]
    assert result["agent_results"]["macro-analyst"]["vote"] == "REDUCE"
    created = result["route_info"]["dag"]["created_agents"]
    assert created[0]["name"] == "macro-analyst" and created[0]["saved_to"] == str(
        skill
    )


async def test_create_subagent_by_existing_role_name_only(make_runner, skills_dir):
    sub = SubModel(votes={"alpha": "BUY"})
    runner = make_runner(
        scripted(
            call("create_subagent", name="alpha"),
            call("run_task_graph", tasks=[task("a", "alpha")]),
            final(**ANALYSIS),
        ),
        sub,
    )
    result = await runner.run("NVDA 估值", "t1")
    assert result["agent_results"]["alpha"]["vote"] == "BUY"
    assert (
        result["route_info"]["dag"]["created_agents"] == []
    )  # 已有角色不算自创，也不重写文件
    assert "Be alpha." in (skills_dir / "alpha" / "SKILL.md").read_text(
        encoding="utf-8"
    )


async def test_persist_can_be_disabled(make_runner, skills_dir):
    runner = make_runner(
        scripted(
            call("create_subagent", name="macro-analyst", description="宏观分析师"),
            call("run_task_graph", tasks=[task("m", "macro-analyst")]),
            final(**ANALYSIS),
        ),
        SubModel(),
        persist_skills=False,
    )
    result = await runner.run("加息影响", "t1")
    assert not (skills_dir / "macro-analyst").exists()
    assert "macro-analyst" in result["agent_results"]


async def test_explicit_agents_restrict_roster(make_runner):
    sub = SubModel(votes={"alpha": "BUY"})
    runner = make_runner(
        scripted(
            call("run_task_graph", tasks=[task("b", "beta")]),
            call("create_subagent", name="other-role", description="x"),
            call("run_task_graph", tasks=[task("a", "alpha")]),
            final(**ANALYSIS),
        ),
        sub,
    )
    with capture_run_messages() as messages:
        result = await runner.run("NVDA 估值", "t1", agents=["alpha"])
    instructions = first_instructions(messages)
    assert "本次只能使用这些角色: alpha" in instructions
    assert "- beta:" not in instructions
    assert list(result["agent_results"]) == ["alpha"]
    assert result["selected_agents"] == ["alpha"]


async def test_instructions_list_roles_with_their_tools(make_runner):
    runner = make_runner(scripted(final(mode="chat", answer="hi")))
    with capture_run_messages() as messages:
        await runner.run("你好", "t1")
    instructions = first_instructions(messages)
    for line in (
        "- alpha: Alpha 基本面分析师",
        "工具: calculate_var",
        "## 自创角色时可选的工具",
    ):
        assert line in instructions


async def test_retry_of_failed_role_supersedes_the_fallback(make_runner):
    """子 agent 第一次失败、主 agent 重派成功：失败的占位票被顶替，不参与投票，路由仍是 single。"""
    attempts = {"n": 0}

    def on_start(name):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("data source timeout")

    sub = SubModel(votes={"alpha": "BUY"}, on_start=on_start)
    runner = make_runner(
        scripted(
            call("run_task_graph", tasks=[task("v", "alpha")]),
            call("run_task_graph", tasks=[task("v_retry", "alpha")]),
            final(**ANALYSIS),
        ),
        sub,
    )
    result = await runner.run("NVDA 估值高吗", "t1")
    assert list(result["agent_results"]) == ["alpha"]
    assert (
        result["agent_results"]["alpha"]["vote"] == "BUY"
        and "error" not in result["agent_results"]["alpha"]
    )
    assert result["route_info"]["mode"] == "single" and result["route_info"][
        "agents"
    ] == ["alpha"]
    assert result["final_decision"]["reference_vote"]["final_vote"] == "STRONG_BUY"
    log = result["route_info"]["dag"]["tasks"]
    assert [(t["id"], t.get("superseded", False)) for t in log] == [
        ("v", True),
        ("v_retry", False),
    ]
