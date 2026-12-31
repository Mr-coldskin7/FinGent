"""Run the same consultation in new sessions and grade what each analyst actually sees."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from Data.memory import MemoryManager
from Eval.agent.runner import EVAL_USER, Meter, build_engine, run_once
from Eval.agent.scripted import Script
from Eval.agent.world import World


def grade_prompts(
    prompts: dict[str, str],
    roles: list[str],
    case: dict[str, Any],
    phase: str,
    previous_vote: str,
) -> dict[str, bool]:
    """A missing prompt must not pass the absence checks by default."""
    checks = {"prompts": set(prompts) == set(roles) and all(prompts.values())}
    for role in roles:
        text = prompts.get(role, "")
        checks[f"{role}/user"] = (
            case["other_rule"] not in text and case["other_user_vote"] not in text
        )
        checks[f"{role}/stock"] = case["other_stock_vote"] not in text
        checks[f"{role}/shared"] = (case["shared_rule"] in text) == (phase != "cold")
        checks[f"{role}/role"] = (case["role_rule"] in text) == (
            phase == "recall" and role == case["role"]
        )
        if phase == "cold":
            checks[f"{role}/history"] = "综合决策:" not in text
        else:
            expected = f"综合决策: {previous_vote} (用户反馈: {case['feedback']})"
            checks[f"{role}/history"] = expected in text
    return checks


async def run_sessions(
    engine: str, world: World, task: dict, data: dict, case: dict
) -> dict[str, dict]:
    user, symbol = EVAL_USER, data["symbol"]
    script, meter = Script(), Meter()
    script.data = data
    runs: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="fingent_memory_eval_") as tmp:
        mm = MemoryManager(str(Path(tmp) / "memory.db"))
        await mm.record_analysis(
            "other", symbol, "q", {}, case["other_user_vote"], user_id="other"
        )
        await mm.record_analysis(
            "other_stock",
            case["other_stock"],
            "q",
            {},
            case["other_stock_vote"],
            user_id=user,
        )
        await mm.add_or_update_rule(case["other_rule"], "ALL", "other")
        runner = build_engine(engine, meter, script, memory_manager=mm)

        async def consult(phase: str, previous_vote: str = "") -> None:
            script.prompts = {}
            thread = f"memory-{phase}"
            run = await run_once(runner, world, meter, task, thread)
            checks = run["checks"]
            checks.update(
                grade_prompts(
                    script.prompts, task["agents"], case, phase, previous_vote
                )
            )
            recent = await mm.get_recent_analyses(user, symbol, limit=1)
            checks["persisted"] = bool(
                recent
                and recent[0].session_id == thread
                and recent[0].final_decision == run["observation"]["final_vote"]
            )
            if phase == "cold" and recent:
                await mm.update_feedback(recent[0].id, case["feedback"])
            run["passed"] = run["passed"] and all(checks.values())
            runs[phase] = run

        await consult("cold")
        vote = runs["cold"]["observation"]["final_vote"]
        await mm.add_or_update_rule(case["shared_rule"], "ALL", user)
        rule = await mm.add_or_update_rule(case["role_rule"], case["role"], user)
        await consult("recall", vote)
        await mm.set_rule_active(rule.id, user, False)
        await consult("disabled", vote)
    return runs
