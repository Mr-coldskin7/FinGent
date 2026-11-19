"""DAG 调度器：纯 asyncio，不涉及 LLM。"""

import asyncio

import pytest

from LLM.agentic.dag import DagError, run_dag, topo_layers
from LLM.agentic.schemas import TaskSpec


def T(id, deps=(), agent="a"):
    return TaskSpec(id=id, agent=agent, task=f"do {id}", depends_on=list(deps))


def test_layers_follow_dependencies():
    tasks = [T("a"), T("b"), T("c", ["a", "b"]), T("d", ["c"])]
    assert topo_layers(tasks) == [["a", "b"], ["c"], ["d"]]


@pytest.mark.parametrize(
    "tasks, msg",
    [
        ([], "为空"),
        ([T("a"), T("a")], "重复"),
        ([T("a", ["zzz"])], "不存在"),
        ([T("a", ["a"])], "依赖了自己"),
        ([T("a", ["b"]), T("b", ["a"])], "环"),
    ],
)
def test_invalid_graphs_rejected(tasks, msg):
    with pytest.raises(DagError, match=msg):
        topo_layers(tasks)


def test_max_tasks():
    with pytest.raises(DagError, match="上限"):
        topo_layers([T("a"), T("b"), T("c")], max_tasks=2)


async def test_independent_tasks_run_concurrently_and_dependents_wait():
    running, peak, order = set(), 0, []
    gate = asyncio.Event()

    async def run(task, upstream):
        nonlocal peak
        running.add(task.id)
        peak = max(peak, len(running))
        if task.id in ("a", "b"):
            if running >= {"a", "b"}:
                gate.set()  # 只有 a、b 同时在跑才会放行，否则超时失败
            await asyncio.wait_for(gate.wait(), 1)
        order.append(task.id)
        running.discard(task.id)
        return task.id.upper()

    results = await run_dag([T("a"), T("b"), T("c", ["a", "b"])], run)
    assert peak == 2
    assert order[-1] == "c"
    assert all(r.ok for r in results.values())
    assert results["c"].output == "C"


async def test_upstream_results_are_passed_downstream():
    seen = {}

    async def run(task, upstream):
        seen[task.id] = {k: v.output for k, v in upstream.items()}
        return f"out-{task.id}"

    await run_dag([T("a"), T("b", ["a"]), T("c", ["a", "b"])], run)
    assert seen == {"a": {}, "b": {"a": "out-a"}, "c": {"a": "out-a", "b": "out-b"}}


async def test_failure_is_contained_and_downstream_still_runs():
    async def run(task, upstream):
        if task.id == "a":
            raise RuntimeError("boom")
        return {dep: res.ok for dep, res in upstream.items()}

    results = await run_dag([T("a"), T("b", ["a"]), T("c")], run)
    assert not results["a"].ok and "boom" in (results["a"].error or "")
    assert results["b"].ok and results["b"].output == {"a": False}
    assert results["c"].ok


async def test_timeout_marks_task_failed():
    async def run(task, upstream):
        await asyncio.sleep(1)

    results = await run_dag([T("a")], run, task_timeout_s=0.01)
    assert not results["a"].ok and "timeout" in (results["a"].error or "")


async def test_concurrency_limit():
    running, peak = 0, 0

    async def run(task, upstream):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1

    await run_dag([T(f"t{i}") for i in range(6)], run, max_concurrency=2)
    assert peak == 2
