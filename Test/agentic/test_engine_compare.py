"""对比评测：两种引擎走同一套评测流程（离线，模型全部脚本化），并排出报告。"""

import json

import pytest

from Eval import engine_compare
from Eval.reliability import build_graph, engine_extra, run_suite
from Test.agentic.conftest import SubModel, call, final, task

CASES = [
    {"id": "chat", "query": "你好", "expect_route": "chat", "timeout_s": 10},
    {
        "id": "multi",
        "query": "英伟达值得买吗",
        "expect_route": "multi",
        "timeout_s": 10,
    },
]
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


class FakeLangGraph:
    """按 FinGraph.run 的契约返回固定结果（固定拓扑：全员并行 + 加权投票）。"""

    async def run(
        self, user_input, thread_id=None, user_id=None, agents=None, progress_cb=None
    ):
        assert progress_cb is not None
        if user_input == "你好":
            await progress_cb({"stage": "chat"})
            return {"status": "completed", "result": "你好"}
        results = {}
        for name in ("alpha", "beta", "risk"):
            await progress_cb({"stage": "agent_start", "agent": name})
            results[name] = {"vote": "BUY"}
            await progress_cb({"stage": "agent_done", "agent": name, "vote": "BUY"})
        return {
            "status": "completed",
            "result": "综合分析",
            "agent_results": results,
            "final_decision": {"final_vote": "STRONG_BUY"},
        }


def agentic_model():
    def step(messages, info):
        prompt = next(
            p.content
            for m in messages
            for p in getattr(m, "parts", [])
            if p.part_kind == "user-prompt"
        )
        if prompt == "你好":
            return final(mode="chat", answer="你好")(messages, info)
        if not any(
            getattr(p, "tool_name", "") == "run_task_graph"
            for m in messages
            for p in getattr(m, "parts", [])
        ):
            return call("run_task_graph", tasks=MULTI)(messages, info)
        return final(**ANALYSIS)(messages, info)

    from pydantic_ai.models.function import FunctionModel

    return FunctionModel(step)


async def test_both_engines_through_same_harness(make_runner, tmp_path):
    agentic = make_runner(
        agentic_model(), SubModel(votes={"alpha": "BUY", "beta": "BUY", "risk": "BUY"})
    )
    reports = {
        "langgraph": await run_suite(
            FakeLangGraph(), CASES, 2, tmp_path / "lg.jsonl", tmp_path / "lg.log"
        ),
        "agentic": await run_suite(
            agentic, CASES, 2, tmp_path / "ag.jsonl", tmp_path / "ag.log"
        ),
    }
    cmp = engine_compare.compare(reports)

    assert cmp["engines"] == ["langgraph", "agentic"]
    assert [c["case_id"] for c in cmp["cases"]] == ["chat", "multi"]
    multi = cmp["cases"][1]["engines"]
    for engine in ("langgraph", "agentic"):
        assert multi[engine]["strict_ok"] == 2 and multi[engine]["routes"] == {
            "multi": 2
        }
    assert multi["langgraph"]["final_votes"] == {"STRONG_BUY": 2}
    assert multi["agentic"]["final_votes"] == {"BUY": 2}

    stats = multi["agentic"]["agentic"]
    assert stats["dag_tasks_mean"] == 3 and stats["dag_layers_mean"] == 2
    assert stats["roles"] == {"alpha": 2, "beta": 2, "risk": 2}
    # 主 agent 说 BUY，加权投票是 STRONG_BUY → 两次都不一致，报告如实反映
    assert (stats["reference_judged"], stats["reference_agree"]) == (2, 0)
    assert stats["decision_sources"] == {"llm": 2}
    assert stats["llm_requests_mean"] and stats["llm_requests_mean"] > 2
    assert "agentic" not in multi["langgraph"]

    chat = cmp["cases"][0]["engines"]["agentic"]["agentic"]
    assert chat["dag_tasks_mean"] == 0 and chat["reference_judged"] == 0

    md = engine_compare.render_markdown(cmp)
    assert "| multi | langgraph | 2/2" in md and "| multi | agentic | 2/2" in md
    assert "alpha×2" in md and "| 0/2 |" in md


def test_engine_extra_for_langgraph_result_has_no_dag():
    extra = engine_extra(
        {"status": "completed", "final_decision": {"final_vote": "BUY"}}
    )
    assert extra["engine"] == "langgraph"
    assert extra["dag_tasks"] is None and extra["agrees_with_reference"] is None


def test_engine_extra_computes_layers_per_graph():
    result = {
        "engine": "agentic",
        "final_decision": {
            "source": "llm",
            "agrees_with_reference": True,
            "reference_vote": {"final_vote": "BUY"},
        },
        "usage": {"requests": 5, "input_tokens": 100, "output_tokens": 20},
        "route_info": {
            "dag": {
                "graphs": 2,
                "created_agents": [{"name": "macro"}],
                "tasks": [
                    {"id": "a", "agent": "alpha", "depends_on": [], "graph": 1},
                    {"id": "b", "agent": "beta", "depends_on": ["a"], "graph": 1},
                    {"id": "c", "agent": "risk", "depends_on": ["b"], "graph": 1},
                    {"id": "a", "agent": "macro", "depends_on": [], "graph": 2},
                ],
            }
        },
    }
    extra = engine_extra(result)
    assert (
        extra["dag_layers"] == 3
        and extra["dag_tasks"] == 4
        and extra["dag_graphs"] == 2
    )
    assert extra["created_agents"] == ["macro"] and extra["reference_vote"] == "BUY"


def test_cli_from_existing_reports(tmp_path, capsys):
    rep = {
        "k": 1,
        "cases": [
            {
                "case_id": "chat",
                "runs": 1,
                "pipeline_ok": 1,
                "pipeline_ci95": [0.2, 1.0],
                "strict_ok": 1,
                "strict_ci95": [0.2, 1.0],
                "latency_p50_s": 1.0,
                "latency_p95_s": 1.0,
                "degraded_run_rate": None,
                "routes": {"chat": 1},
                "final_votes": {},
            }
        ],
        "runs": [{"case_id": "chat", "engine_extra": {"dag_tasks": 0}}],
    }
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(rep))
    b.write_text(json.dumps(rep))
    engine_compare.main(
        ["--from-reports", str(a), str(b), "--out", str(tmp_path / "out")]
    )
    out_dir = next((tmp_path / "out").iterdir())
    assert json.loads((out_dir / "compare.json").read_text())["engines"] == [
        "langgraph",
        "agentic",
    ]
    assert "| chat | agentic | 1/1" in (out_dir / "compare.md").read_text()


def test_build_graph_rejects_unknown_engine():
    with pytest.raises(ValueError, match="未知 engine"):
        build_graph("crewai")
