"""任务图（DAG）调度器 — 纯 asyncio，不依赖任何编排框架或 LLM。

主 agent 给出带 depends_on 的任务列表，这里负责：
1. 校验（id 唯一、依赖存在、无环）并算出拓扑分层；
2. 每个任务一个 asyncio.Task：先 await 自己的上游，再在并发上限内执行；
3. 单个任务失败/超时只影响它自己——结果标记为失败，下游照常运行并能看到上游失败。
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

from LLM.agentic.schemas import TaskSpec


class DagError(ValueError):
    """任务图不合法（重复 id / 未知依赖 / 自依赖 / 有环 / 为空 / 超过上限）"""


@dataclass
class TaskResult:
    id: str
    agent: str
    ok: bool
    output: Any = None
    error: Optional[str] = None
    started_at: float = 0.0
    ended_at: float = 0.0
    depends_on: List[str] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return round(self.ended_at - self.started_at, 3)


# run_task(task, upstream_results) -> 任意输出；抛异常即视为该任务失败
RunTask = Callable[[TaskSpec, Dict[str, TaskResult]], Awaitable[Any]]


def topo_layers(
    tasks: Sequence[TaskSpec], max_tasks: Optional[int] = None
) -> List[List[str]]:
    """校验任务图并返回拓扑分层（同一层内互不依赖，可并行）。"""
    if not tasks:
        raise DagError("任务图为空：至少需要一个任务")
    if max_tasks is not None and len(tasks) > max_tasks:
        raise DagError(f"任务数 {len(tasks)} 超过上限 {max_tasks}")

    ids = [t.id for t in tasks]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise DagError(f"任务 id 重复: {dup}")

    known = set(ids)
    for t in tasks:
        if t.id in t.depends_on:
            raise DagError(f"任务 {t.id} 依赖了自己")
        unknown = [d for d in t.depends_on if d not in known]
        if unknown:
            raise DagError(f"任务 {t.id} 依赖了不存在的任务: {unknown}")

    sorter = TopologicalSorter({t.id: set(t.depends_on) for t in tasks})
    try:
        sorter.prepare()
    except CycleError as e:
        raise DagError(f"任务图存在环: {e.args[1] if len(e.args) > 1 else e}") from e

    order = {tid: i for i, tid in enumerate(ids)}  # 层内保持模型给出的顺序
    layers: List[List[str]] = []
    while sorter.is_active():
        ready = sorted(sorter.get_ready(), key=order.__getitem__)
        layers.append(ready)
        sorter.done(*ready)
    return layers


async def run_dag(
    tasks: Sequence[TaskSpec],
    run_task: RunTask,
    max_concurrency: int = 4,
    task_timeout_s: Optional[float] = None,
) -> Dict[str, TaskResult]:
    """按依赖关系并发执行任务图，返回 {task_id: TaskResult}（顺序同输入）。"""
    layers = topo_layers(tasks)
    by_id = {t.id: t for t in tasks}
    sem = asyncio.Semaphore(max(1, max_concurrency))
    handles: Dict[str, asyncio.Task] = {}

    async def _run(task: TaskSpec) -> TaskResult:
        # 上游的 _run 从不抛异常（失败已折叠进 TaskResult），所以这里只是等待
        upstream = {dep: await handles[dep] for dep in task.depends_on}
        async with sem:
            started = time.perf_counter()
            try:
                coro = run_task(task, upstream)
                output = await (
                    asyncio.wait_for(coro, task_timeout_s) if task_timeout_s else coro
                )
                ok, error = True, None
            except asyncio.TimeoutError:
                output, ok, error = None, False, f"timeout after {task_timeout_s}s"
            except Exception as e:
                output, ok, error = None, False, f"{type(e).__name__}: {e}"
            return TaskResult(
                id=task.id,
                agent=task.agent,
                ok=ok,
                output=output,
                error=error,
                started_at=started,
                ended_at=time.perf_counter(),
                depends_on=list(task.depends_on),
            )

    # 按拓扑序创建，保证 _run 里引用的上游 handle 已存在
    async with asyncio.TaskGroup() as tg:
        for layer in layers:
            for tid in layer:
                handles[tid] = tg.create_task(_run(by_id[tid]), name=f"dag:{tid}")

    return {t.id: handles[t.id].result() for t in tasks}
