"""加权投票纯函数（LangGraph 版 _voting 与 agentic 版共用）。"""

from typing import Any, cast

import pytest

from LLM.voting import vote_thresholds, weighted_vote


def R(vote, pct=0.5):
    return {"vote": vote, "target_position_pct": pct}


@pytest.mark.parametrize(
    "votes, expected",
    [
        (["BUY", "BUY", "BUY", "BUY"], "STRONG_BUY"),
        (["BUY", "BUY", "HOLD", "HOLD"], "BUY"),
        (["SELL", "SELL", "SELL", "SELL"], "STRONG_SELL"),
        (["SELL", "SELL", "HOLD", "HOLD"], "SELL"),
        (["REDUCE", "REDUCE", "HOLD"], "REDUCE"),
        (["BUY", "SELL", "HOLD"], "HOLD"),
        (["HOLD"], "HOLD"),
    ],
)
def test_decision_table(votes, expected):
    results = {f"a{i}": R(v) for i, v in enumerate(votes)}
    assert weighted_vote(results)["final_vote"] == expected


def test_weights_change_outcome():
    results = {"a": R("BUY"), "b": R("SELL")}
    assert weighted_vote(results)["final_vote"] == "HOLD"
    # a 权重压倒性 → 归一化后看多 ≥ 0.75
    assert weighted_vote(results, {"a": 9.0, "b": 1.0})["final_vote"] == "STRONG_BUY"


def test_empty_results_hold():
    out = weighted_vote({})
    assert out["final_vote"] == "HOLD"


def test_thresholds_from_config():
    class C:
        vote_strong_threshold = 0.9
        vote_majority_threshold = 0.5
        vote_reduce_threshold = 0.5

    assert vote_thresholds(C()) == {
        "strong_th": 0.9,
        "majority_th": 0.5,
        "reduce_th": 0.5,
    }
    assert vote_thresholds(None)["strong_th"] == 0.75


async def test_graph_voting_matches_pure_function():
    """抽取后 FinGraph._voting 的结果必须等于纯函数的结果。"""
    from LLM.graph import FinGraph

    results = {
        "a": {
            "symbol": "NVDA",
            "vote": "BUY",
            "target_position_pct": 0.6,
            "confidence": 0.8,
            "reason": "x",
        },
        "b": {
            "symbol": "NVDA",
            "vote": "BUY",
            "target_position_pct": 0.4,
            "confidence": 0.7,
            "reason": "y",
        },
        "c": {
            "symbol": "NVDA",
            "vote": "HOLD",
            "target_position_pct": 0.3,
            "confidence": 0.5,
            "reason": "z",
        },
    }
    out = await cast(Any, FinGraph)._voting(
        type("G", (), {"memory_manager": None})(), {"agent_results": results}
    )
    tally = weighted_vote(results)
    assert out["final_decision"]["final_vote"] == tally["final_vote"] == "BUY"
    assert out["final_decision"]["confidence"] == tally["confidence"]
    assert out["final_decision"]["target_position_pct"] == round(tally["target_pct"], 2)
