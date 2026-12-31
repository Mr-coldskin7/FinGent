"""The agent evaluation itself: grading, comparison with the baseline, and the offline layer."""

import copy
import json

import pytest

from Eval.agent import baseline as bl
from Eval.agent.__main__ import main
from Eval.agent.grading import grade, observe
from Eval.agent.runner import agreement, run_offline, select, summarise
from Eval.agent.world import World, installed, load_json

LIVE = bl.load_gate("live")
OFFLINE = bl.load_gate("offline")


def task(passed: int, runs: int = 10, errored: int = 0, digest: str = "d") -> dict:
    return {"digest": digest, "passed": passed, "runs": runs, "errored": errored}


def report(tasks: dict, **extra) -> dict:
    base = {
        "status": "ok",
        "layer": "live",
        "engine": "langgraph",
        "model": "m",
        "date": "2026-01-01",
        "commit": "abc",
        "dirty": False,
        "k": 10,
        "stopped_early": None,
        "tasks": tasks,
    }
    return base | extra


# ───────────────────────── comparison ─────────────────────────


def test_a_clear_drop_fails_and_a_small_one_is_only_noted():
    base = report({"a": task(10), "b": task(10)})
    r = bl.compare(base, report({"a": task(9), "b": task(2)}), LIVE)
    assert r["tasks"]["a"]["verdict"] == "maybe_worse"
    assert r["tasks"]["b"]["verdict"] == "worse"
    assert r["exit_code"] == bl.GATE_FAILED


def test_small_drops_everywhere_add_up():
    """No single task is conclusive, the whole set is."""
    names = [f"t{i}" for i in range(12)]
    base = report({n: task(10) for n in names})
    r = bl.compare(base, report({n: task(8) for n in names}), LIVE)
    assert {t["verdict"] for t in r["tasks"].values()} == {"maybe_worse"}
    assert r["exit_code"] == bl.GATE_FAILED and "总体变差" in r["failures"][0]


def test_improvement_and_identical_results_pass():
    base = report({"a": task(2), "b": task(10)})
    better = bl.compare(base, report({"a": task(10), "b": task(10)}), LIVE)
    assert better["tasks"]["a"]["verdict"] == "better" and better["exit_code"] == 0
    same = report({"a": task(10), "b": task(9)})
    assert bl.compare(same, same, LIVE)["exit_code"] == 0


def test_offline_is_exact():
    base = report({"a": task(1, 1), "b": task(1, 1)})
    r = bl.compare(base, report({"a": task(1, 1), "b": task(0, 1)}), OFFLINE)
    assert r["tasks"]["b"]["verdict"] == "worse" and r["exit_code"] == bl.GATE_FAILED


@pytest.mark.parametrize(
    "tasks,extra,reason",
    [
        ({"a": task(10)}, {}, "b 没有运行"),
        ({"a": task(10), "b": task(3, 3)}, {}, "只运行了 3 次"),
        ({"a": task(10), "b": task(10, digest="new")}, {}, "不能和旧基准比"),
        ({"a": task(10), "b": task(10), "c": task(10)}, {}, "c 不在基准里"),
        ({"a": task(10), "b": task(7, errored=3)}, {}, "没有结果"),
        ({"a": task(10), "b": task(10)}, {"stopped_early": "x"}, "提前停止"),
    ],
)
def test_incomplete_evidence_never_passes(tasks, extra, reason):
    base = report({"a": task(10), "b": task(10)})
    r = bl.compare(base, report(tasks, **extra), LIVE)
    assert r["exit_code"] == bl.NOT_COMPARABLE
    assert any(reason in b for b in r["blocked"])
    assert reason in bl.render(base, report(tasks, **extra), r)


def test_missing_baseline_is_not_a_pass():
    base = json.loads((bl.BASELINES / "live-langgraph.json").read_text("utf-8"))
    r = bl.compare({"status": "not_established"}, report({"a": task(10)}), LIVE)
    assert r["exit_code"] == bl.NOT_COMPARABLE
    # A live baseline without real numbers must say so instead of showing some.
    assert base["status"] == "ok" or "tasks" not in base


def test_floor_applies_without_a_baseline():
    r = bl.compare({"status": "not_established"}, report({"a": task(1, 40)}), LIVE)
    assert r["exit_code"] == bl.GATE_FAILED


# ───────────────────────── updating ─────────────────────────


def _full(**extra) -> dict:
    ids = [t["id"] for t in load_json("tasks.json")["tasks"]]
    return report({f"langgraph/{i}": task(9) for i in ids}, **extra)


def test_update_writes_a_file_that_compares_equal(tmp_path):
    path = bl.update(_full(), LIVE, tmp_path)
    assert path.name == "live-langgraph.json"
    saved = json.loads(path.read_text("utf-8"))
    assert {"model", "date", "commit", "k"} <= set(saved)
    assert bl.compare(saved, _full(), LIVE)["exit_code"] == 0


@pytest.mark.parametrize(
    "bad,reason",
    [
        (_full(dirty=True), "未提交"),
        (_full(stopped_early="x"), "提前停止"),
        (report({"langgraph/route_chat": task(9)}), "整套任务"),
        (report({k: task(3, 3) for k in _full()["tasks"]}), "次数不足"),
        (report({k: task(5, errored=5) for k in _full()["tasks"]}), "没有结果"),
    ],
)
def test_update_refuses_a_misleading_baseline(tmp_path, bad, reason):
    with pytest.raises(ValueError, match=reason):
        bl.update(bad, LIVE, tmp_path)
    assert not list(tmp_path.iterdir())


# ───────────────────────── grading ─────────────────────────


def _result(**role) -> dict:
    vote = {"vote": "HOLD", "target_position_pct": 0.1, "confidence": 0.5} | role
    return {"status": "completed", "result": "ok", "agent_results": {"morefit": vote}}


@pytest.mark.parametrize(
    "role,ok",
    [
        ({}, True),
        ({"vote": "MAYBE"}, False),
        ({"target_position_pct": 1.4}, False),
        ({"confidence": None}, False),
        ({"parse_fallback": True}, False),
        ({"error": "timeout"}, False),
    ],
)
def test_vote_check(role, ok):
    assert grade({"votes": True}, observe(_result(**role), [], [])) == {"votes": ok}


def test_no_answer_is_an_error_not_a_wrong_answer():
    assert observe({"status": "error", "error": "401"}, [], [])["error"] == "401"
    assert observe(None, [], [], "timeout")["error"] == "timeout"


def test_misspelled_expectation_is_not_silently_passed():
    with pytest.raises(ValueError, match="unknown expectation"):
        grade({"vote": True}, observe(_result(), [], []))
    with pytest.raises(ValueError, match="unknown tasks"):
        select(load_json("tasks.json")["tasks"], ["typo"])


def test_agreement_and_errored_runs():
    assert agreement(["BUY", "BUY", "SELL", "BUY"]) == 0.75
    assert agreement([]) is None
    good = {
        "observation": observe(_result(), [], []),
        "checks": {"votes": True},
        "errored": False,
        "passed": True,
        "latency_s": 1.0,
        "model_calls": 2,
        "tool_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    }
    bad = copy.deepcopy(good) | {"errored": True, "passed": False}
    row = summarise("d", "x", [good, bad])
    assert (row["passed"], row["errored"]) == (1, 1)
    assert row["checks"] == {"votes": [1, 2]}
    assert row["consistency"]["final_vote"] == 1.0


@pytest.mark.parametrize(
    "fault,failed",
    [
        ("other_rule", "risk-manager/user"),
        ("other_user_vote", "risk-manager/user"),
        ("other_stock_vote", "risk-manager/stock"),
        ("role_rule", "risk-manager/role"),
        ("missing_feedback", "risk-manager/history"),
        ("missing_prompt", "prompts"),
        ("missing_shared", "risk-manager/shared"),
    ],
)
def test_memory_grader_detects_leaks_and_omissions(fault, failed):
    from Eval.agent.memory import grade_prompts

    case = load_json("offline.json")["memory"]
    roles = ["morefit", "risk-manager"]
    text = f"{case['shared_rule']} 综合决策: HOLD (用户反馈: disagree)"
    prompts = {"morefit": text + case["role_rule"], "risk-manager": text}
    assert all(grade_prompts(prompts, roles, case, "recall", "HOLD").values())
    if fault == "missing_feedback":
        prompts["risk-manager"] = text.replace("disagree", "agree")
    elif fault == "missing_prompt":
        del prompts["risk-manager"]
    elif fault == "missing_shared":
        prompts["risk-manager"] = text.replace(case["shared_rule"], "")
    else:
        prompts["risk-manager"] += case[fault]
    checks = grade_prompts(prompts, roles, case, "recall", "HOLD")
    assert not checks[failed]


def test_memory_grader_rejects_a_disabled_rule():
    from Eval.agent.memory import grade_prompts

    case = load_json("offline.json")["memory"]
    text = f"{case['shared_rule']} 综合决策: HOLD (用户反馈: disagree)"
    prompts = {"morefit": text + case["role_rule"]}
    checks = grade_prompts(prompts, ["morefit"], case, "disabled", "HOLD")
    assert not checks["morefit/role"]


# ───────────────────────── fixed tools ─────────────────────────


def test_every_tool_is_replaced_and_put_back():
    from LLM.agentic.tools import tool_catalog
    from LLM.registry import TOOL_CATALOG

    before = dict(TOOL_CATALOG)
    with installed(World()) as world:
        assert set(TOOL_CATALOG) == set(before)
        for name, tool in TOOL_CATALOG.items():
            assert tool is not before[name]
            assert tool.args_schema is before[name].args_schema
        assert set(tool_catalog()) >= set(before)
        assert "NVDA" in world.call("get_stock_price", {"symbol": "英伟达"})
        assert world.calls[0]["symbols"] == ["NVDA"]
    assert TOOL_CATALOG == before


# ───────────────────────── the layers ─────────────────────────


async def test_offline_layer_matches_the_committed_baseline():
    fresh, _ = await run_offline(["langgraph", "agentic"])
    base = json.loads(bl.baseline_path(fresh).read_text("utf-8"))
    result = bl.compare(base, fresh, OFFLINE)
    assert result["exit_code"] == 0, bl.render(base, fresh, result)


def test_live_layer_does_not_run_without_consent(monkeypatch, capsys):
    from Eval.agent import __main__ as cli

    async def never(*args, **kwargs):
        raise AssertionError("must not run")

    monkeypatch.setattr(cli, "run_live", never)
    assert main(["run", "--layer", "live", "--k", "5"]) == bl.NOT_COMPARABLE
    assert "--yes" in capsys.readouterr().err
