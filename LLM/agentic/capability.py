"""主 agent 的编排能力（Pydantic AI Capability）。

给主 agent 两个工具：
- `create_subagent`：按角色名装配已有角色，或凭名字 + 描述（+ 人格 / 工具）自创一个角色，
  并可把它落盘成 skill 供以后复用；
- `run_task_graph`：提交带依赖关系的任务图（DAG），由 asyncio 调度器并发执行，
  返回各子 agent 的报告 + 加权投票参考值。

主 agent 自己决定要不要派发、派给谁、任务之间谁先谁后，最后自己汇总。
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from pydantic_ai import CallToolsNode, ModelRequestNode, ModelRetry, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness.subagents import SubAgent

from LLM import telemetry as tel
from LLM.agentic.dag import DagError, TaskResult, run_dag, topo_layers
from LLM.agentic.schemas import (
    UNKNOWN_STOCK,
    AgentVote,
    TaskSpec,
    hold_fallback,
)
from LLM.agentic.skill_store import SkillStoreError, save_skill, validate_name
from LLM.agentic.subagents import DEFAULT_TIMEOUT_S, adhoc_subagent, subagent_from_skill
from LLM.agentic.timing import label as timing_label
from LLM.agentic.tools import (
    DEFAULT_TOOL_NAMES,
    ToolAdapterError,
    known_tool_names,
    tools_for,
)
from LLM.holdings_note import holdings_note
from LLM.language import language_note
from LLM.voting import vote_thresholds, weighted_vote
from Risk.transcript import agent_scope, tell

FILINGS_TOOL_NAME = "search_filings"
MAX_REASON_CHARS = 1500

# Time budget (see OrchestratorDeps.deadline):
# - FINALIZE_RESERVE_S: kept back for the orchestrator to write its conclusion after the DAG;
# - MIN_DISPATCH_S: a further task graph (retry / follow-up) needs at least this much left;
# - MIN_TASK_S: below this a task is not started at all.
FINALIZE_RESERVE_S = 25.0
MIN_DISPATCH_S = 90.0
MIN_TASK_S = 5.0
PARTIAL_EVIDENCE_CHARS = 1500


def _noop(_event: dict) -> None:
    return None


@dataclass
class OrchestratorDeps:
    """一次运行的依赖与可变状态（工具通过 ctx.deps 读写）。"""

    user_input: str
    thread_id: str = "default_thread"
    user_id: str = "anonymous"
    model: Any = None  # 子 agent 使用的模型
    allowed_agents: Optional[List[str]] = None  # 用户显式指定的角色（None = 不限制）
    memory_manager: Any = None
    emit: Callable[[dict], None] = _noop
    run_capabilities: List[Any] = field(
        default_factory=list
    )  # 传给子 agent 的（如 Instrumentation）
    tracer_provider: Any = None
    config: Any = None  # Settings（投票阈值）
    skills_dir: Optional[Path] = None
    persist_skills: bool = True
    max_concurrency: int = 4
    max_tasks: int = 8
    max_graphs: int = 3
    max_created: int = 5
    task_timeout_s: Optional[float] = DEFAULT_TIMEOUT_S
    deadline: Optional[float] = (
        None  # time.perf_counter() value; None = no run-level budget
    )

    # ── 运行中累积 ──
    roster: Dict[str, SubAgent] = field(default_factory=dict)
    plans: List[List[TaskSpec]] = field(default_factory=list)
    task_log: List[Dict[str, Any]] = field(default_factory=list)
    agent_results: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    weights: Dict[str, float] = field(default_factory=dict)
    reference: Optional[Dict[str, Any]] = None
    created_agents: List[Dict[str, Any]] = field(default_factory=list)


def remaining_s(deps: OrchestratorDeps) -> Optional[float]:
    """Seconds left in the run budget (None = unbounded)."""
    return None if deps.deadline is None else deps.deadline - time.perf_counter()


def task_timeout(deps: OrchestratorDeps, sub: Optional[SubAgent]) -> Optional[float]:
    """Per-task timeout clamped to the run budget, keeping FINALIZE_RESERVE_S for the summary."""
    base = (sub.timeout_seconds if sub else None) or deps.task_timeout_s
    left = remaining_s(deps)
    if left is None:
        return base
    budget = left - FINALIZE_RESERVE_S
    return budget if base is None else min(base, budget)


# ───────────────────────── 角色解析 ─────────────────────────
def registered_roles(deps: OrchestratorDeps) -> Dict[str, Any]:
    """注册表里本次可用的角色（受 allowed_agents 限制）。"""
    from LLM.registry import all_agents

    roles = all_agents()
    if deps.allowed_agents is not None:
        roles = {n: i for n, i in roles.items() if n in deps.allowed_agents}
    return roles


def resolve_subagent(deps: OrchestratorDeps, name: str) -> Optional[SubAgent]:
    """已创建的直接返回；注册表里有的按 skill 懒装配；都没有返回 None。"""
    if name in deps.roster:
        return deps.roster[name]
    info = registered_roles(deps).get(name)
    if info is None:
        return None
    deps.roster[name] = subagent_from_skill(
        info, deps.model, skills_dir=deps.skills_dir, timeout_s=deps.task_timeout_s
    )
    return deps.roster[name]


def roster_text(deps: OrchestratorDeps) -> str:
    lines = []
    for name, info in registered_roles(deps).items():
        tools = " ".join(info.allowed_tools) or "(全部金融工具)"
        desc = " ".join(str(info.description).split())[:160]
        lines.append(f"- {name}: {desc}\n  工具: {tools}")
    for name, sub in deps.roster.items():
        if name not in registered_roles(deps):
            lines.append(f"- {name}: {sub.description}（本次运行中创建）")
    return "\n".join(lines) or "(暂无角色，请用 create_subagent 创建)"


# ───────────────────────── 消息 → 工具链 / 引用 ─────────────────────────
def _short(text: Any, n: int) -> str:
    s = str(text)
    return s[:n] + "..." if len(s) > n else s


def extract_tool_chain(messages: List[Any]) -> List[Dict[str, Any]]:
    """Pydantic AI 消息 → 前端 ToolChain 的步骤格式（与 LangGraph 版 _extract_tool_chain 同构）。"""
    chain: List[Dict[str, Any]] = []
    output_call_ids = set()
    for msg in messages:
        if isinstance(msg, ModelResponse):
            for part in msg.parts:
                if isinstance(part, ToolCallPart):
                    if part.tool_name.startswith("final_result"):
                        output_call_ids.add(part.tool_call_id)
                        continue
                    chain.append(
                        {
                            "type": "tool_call",
                            "name": part.tool_name,
                            "args": part.args_as_dict(),
                        }
                    )
                elif isinstance(part, TextPart) and part.content.strip():
                    chain.append(
                        {"type": "ai_response", "content": _short(part.content, 60)}
                    )
        elif isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, UserPromptPart):
                    chain.append({"type": "input", "content": _short(part.content, 60)})
                elif (
                    isinstance(part, ToolReturnPart)
                    and part.tool_call_id not in output_call_ids
                ):
                    chain.append(
                        {"type": "tool_result", "content": _short(part.content, 80)}
                    )
    return chain


def extract_thinking(messages: List[Any]) -> List[str]:
    """按顺序取出模型每一步的推理过程（CoT），供人工核对结论是怎么得出来的。"""
    return [
        part.content
        for msg in messages
        if isinstance(msg, ModelResponse)
        for part in msg.parts
        if isinstance(part, ThinkingPart) and (part.content or "").strip()
    ]


class ToolMessage:
    """RAG.citations.filings_tool_outputs 按类型名 `ToolMessage` + name/content 取数，这里做同形适配。"""

    def __init__(self, name: str, content: str):
        self.name = name
        self.content = content


def citations_for(answer: str, messages: List[Any]) -> Optional[Dict[str, Any]]:
    """本次调用过 search_filings 才返回引用校验结果（复用 RAG/citations.py）。"""
    shims = [
        ToolMessage(part.tool_name, str(part.content))
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == FILINGS_TOOL_NAME
    ]
    if not shims:
        return None
    try:
        from RAG.citations import citation_report

        return citation_report(answer or "", shims)
    except Exception as e:  # 校验失败不影响分析结果
        return {"error": f"{type(e).__name__}: {str(e)[:100]}"}


# ───────────────────────── 单个任务的执行 ─────────────────────────
def _today() -> str:
    return os.getenv("FINGENT_SIMULATED_DATE") or datetime.now().strftime("%Y-%m-%d")


def _upstream_text(upstream: Dict[str, TaskResult]) -> str:
    lines = []
    for tid, res in upstream.items():
        r = res.output if isinstance(res.output, dict) else {}
        if not res.ok or r.get("error"):
            lines.append(
                f"- [{tid} / {res.agent}] 未能完成（{res.error or r.get('reason', '失败')}）"
            )
            continue
        lines.append(
            f"- [{tid} / {res.agent}] {r.get('vote', 'HOLD')} "
            f"仓位{r.get('target_position_pct', 0) * 100:.0f}% "
            f"置信度{r.get('confidence', 0) * 100:.0f}%：{_short(r.get('reason', ''), 800)}"
        )
    return "\n".join(lines)


async def build_task_prompt(
    deps: OrchestratorDeps, task: TaskSpec, symbol: str, upstream: Dict[str, TaskResult]
) -> str:
    parts = [
        f"### ⚠️ TODAY IS {_today()} (YYYY-MM-DD). NEVER GUESS DATES.",
        f"【任务】{task.task}",
        f"【股票】{symbol}",
        f"【用户原始问题】{deps.user_input}",
    ]
    if upstream:
        parts.append(
            "【上游任务报告（供参考，可采纳也可反驳）】\n" + _upstream_text(upstream)
        )
    if deps.memory_manager is not None and symbol != UNKNOWN_STOCK:
        try:
            ctx = await deps.memory_manager.build_memory_context(
                deps.user_id, symbol, task.agent
            )
            if ctx:
                parts.append(f"【相关记忆背景】\n{ctx}")
        except Exception as e:
            print(f"⚠️ Memory injection failed: {e}")
    return "\n\n".join(parts) + holdings_note() + language_note()


def partial_evidence(messages: List[Any], limit: int = PARTIAL_EVIDENCE_CHARS) -> str:
    """Tool results a sub-agent already fetched before it was cut off (for a timed-out task)."""
    lines: List[str] = []
    used = 0
    for msg in messages:
        if not isinstance(msg, ModelRequest):
            continue
        for part in msg.parts:
            if not isinstance(part, ToolReturnPart) or part.tool_name.startswith(
                "final_result"
            ):
                continue
            line = f"- {part.tool_name}: {_short(' '.join(str(part.content).split()), 300)}"
            if used + len(line) > limit:
                return "\n".join(lines + ["- ...（其余已截断）"])
            lines.append(line)
            used += len(line)
    return "\n".join(lines)


def _show(node: Any) -> None:
    """Pass what the model is doing on to a page that watches the run."""
    if isinstance(node, ModelRequestNode):
        tell("model_start")
    elif isinstance(node, CallToolsNode):
        parts = node.model_response.parts
        for kind, part_type in (("reasoning", ThinkingPart), ("thought", TextPart)):
            text = "\n".join(p.content for p in parts if isinstance(p, part_type))
            if text.strip():
                tell(kind, text=text.strip() + "\n\n")


async def _run_subagent(
    ctx: RunContext[OrchestratorDeps],
    sub: SubAgent,
    prompt: str,
    timeout: Optional[float],
    seen: List[Any],
) -> Any:
    """Run a sub-agent via iter() so the messages so far survive a timeout (`seen` gets the run)."""

    async def _go() -> Any:
        async with sub.agent.iter(
            prompt,
            usage=ctx.usage,
            usage_limits=sub.usage_limits,
            capabilities=ctx.deps.run_capabilities or None,
        ) as run:
            seen.append(run)
            async for node in run:
                _show(node)
        return run.result

    return await (asyncio.wait_for(_go(), timeout) if timeout else _go())


async def execute_task(
    ctx: RunContext[OrchestratorDeps], task: TaskSpec, upstream: Dict[str, TaskResult]
) -> Dict[str, Any]:
    """跑一个子 agent 任务。从不抛异常：失败一律折叠成带 error 标记的 HOLD 结果。"""
    with timing_label(task.agent, task.id), agent_scope(task.agent):
        return await _execute_task(ctx, task, upstream)


async def _execute_task(
    ctx: RunContext[OrchestratorDeps], task: TaskSpec, upstream: Dict[str, TaskResult]
) -> Dict[str, Any]:
    deps = ctx.deps
    name = task.agent
    symbol = (task.symbol or "").strip() or UNKNOWN_STOCK
    sub = resolve_subagent(deps, name)

    deps.emit({"stage": "agent_start", "agent": name, "task_id": task.id})
    with tel.fingent_span(
        tel.SPAN_DAG_TASK,
        deps.tracer_provider,
        **{
            tel.ATTR_DAG_TASK_ID: task.id,
            tel.ATTR_DAG_DEPENDS_ON: list(task.depends_on),
            tel.ATTR_SUBAGENT_ROLE: name,
            tel.ATTR_SYMBOL: symbol,
            tel.ATTR_THREAD_ID: deps.thread_id,
        },
    ) as span:
        seen: List[Any] = []
        timeout: Optional[float] = None
        try:
            if sub is None:
                raise RuntimeError(f"{name} 未初始化")
            timeout = task_timeout(deps, sub)
            if timeout is not None and timeout < MIN_TASK_S:
                raise TimeoutError("本次运行的时间预算已用完，未启动")
            prompt = await build_task_prompt(deps, task, symbol, upstream)
            result = await _run_subagent(ctx, sub, prompt, timeout, seen)
        except Exception as e:
            if isinstance(
                e, asyncio.TimeoutError
            ):  # TimeoutError is its alias on 3.11+
                detail = str(e) or (f"超时（{timeout:.0f}s）" if timeout else "超时")
            else:
                detail = str(e)[:80]
            print(f"│  ❌ {name} 分析失败，已兜底为观望: {detail}")
            messages = seen[0].all_messages() if seen else []
            evidence = partial_evidence(messages)
            reason = f"{name} 分析暂时不可用（{detail}），暂持观望。"
            if evidence:
                reason += (
                    f"\n超时前已取得的数据（未经该角色分析，仅供参考）：\n{evidence}"
                )
            parsed = hold_fallback(symbol, name, reason)
            parsed["task_id"] = task.id
            if evidence:
                parsed["partial_evidence"] = evidence
                parsed["tool_chain"] = extract_tool_chain(messages)
            tel.set_attrs(span, **{tel.ATTR_VOTE: "HOLD", tel.ATTR_DEGRADED: True})
            deps.emit(
                {
                    "stage": "agent_done",
                    "agent": name,
                    "task_id": task.id,
                    "vote": "HOLD",
                    "error": True,
                }
            )
            return parsed

        output: AgentVote = result.output
        parsed = output.model_dump()
        raw = output.reason
        messages = result.new_messages()
        parsed["tool_chain"] = extract_tool_chain(messages)
        parsed["thinking"] = extract_thinking(messages)
        parsed["raw_output"] = raw
        parsed["agent_name"] = name
        parsed["task_id"] = task.id

        citations = citations_for(raw, messages)
        if citations is not None:
            parsed["citations"] = citations
            deps.emit(
                {
                    "stage": "citations",
                    "agent": name,
                    "retrieved": len(citations.get("retrieved", [])),
                    "cited": len(citations.get("cited", [])),
                    "invalid": citations.get("invalid", []),
                }
            )

        tel.set_attrs(
            span,
            **{
                tel.ATTR_VOTE: parsed.get("vote", "HOLD"),
                tel.ATTR_DEGRADED: False,
            },
        )
        deps.emit(
            {
                "stage": "agent_done",
                "agent": name,
                "task_id": task.id,
                "vote": parsed.get("vote", "HOLD"),
            }
        )
        return parsed


async def compute_reference(deps: OrchestratorDeps) -> Optional[Dict[str, Any]]:
    """对已有的全部子 agent 结果做确定性加权投票（与 LangGraph 版同一公式、同一权重口径）。"""
    if not deps.agent_results:
        return None
    names = list(deps.agent_results)
    weights = {n: 1.0 for n in names}
    if deps.memory_manager is not None:
        try:
            weights.update(
                await deps.memory_manager.resolve_weights(deps.user_id, names)
            )
        except Exception as e:
            print(f"│  ⚠️ 权重加载失败: {e}")
    deps.weights = weights
    tally = weighted_vote(deps.agent_results, weights, **vote_thresholds(deps.config))
    deps.reference = {
        "final_vote": tally["final_vote"],
        "confidence": tally["confidence"],
        "target_position_pct": round(tally["target_pct"], 2),
        "suggestion": tally["suggestion"],
    }
    return deps.reference


# ───────────────────────── 工具 ─────────────────────────
orchestration_tools: FunctionToolset[OrchestratorDeps] = FunctionToolset()


@orchestration_tools.tool
async def create_subagent(
    ctx: RunContext[OrchestratorDeps],
    name: str,
    description: str = "",
    persona: str = "",
    tools: Optional[List[str]] = None,
    save: bool = True,
) -> str:
    """创建一个子 agent，之后可在 run_task_graph 里用它的 name 派发任务。

    两种用法：
    1. 只给已有角色名（name）：直接装配该角色，人格和工具来自它的 skill 文件。
    2. 给新的 name + description（可选 persona / tools）：自创一个角色。

    Args:
        name: 角色名，小写字母/数字/连字符，如 macro-analyst。
        description: 这个角色的职能（一两句话）。自创角色必填。
        persona: 角色的人格与分析方法（Markdown）。不填则由 description 生成。
        tools: 该角色可用的工具名列表（必须来自可用工具清单）。不填则给默认的行情 + 搜索工具。
        save: 是否把自创角色落盘为 skill，供以后的对话直接复用。
    """
    deps = ctx.deps
    try:
        name = validate_name(name)
    except SkillStoreError as e:
        raise ModelRetry(str(e)) from e

    if deps.allowed_agents is not None and name not in deps.allowed_agents:
        raise ModelRetry(
            f"用户已指定本次只使用这些角色: {deps.allowed_agents}，不能创建其他角色。"
        )

    existing = resolve_subagent(deps, name)
    if existing is not None:
        info = registered_roles(deps).get(name)
        tool_list = (
            " ".join(info.allowed_tools)
            if info and info.allowed_tools
            else "见角色清单"
        )
        return f"角色 {name} 已就绪（人格与工具来自已有定义）。工具: {tool_list}。可直接在 run_task_graph 中使用。"

    description = " ".join((description or "").split())
    if not description:
        raise ModelRetry(
            f"没有名为 {name} 的已有角色。要自创角色请同时提供 description。"
        )
    if len(deps.created_agents) >= deps.max_created:
        raise ModelRetry(
            f"本次运行最多自创 {deps.max_created} 个角色，请复用已有角色。"
        )

    tool_names = list(dict.fromkeys(tools or DEFAULT_TOOL_NAMES))
    try:
        tools_for(tool_names)
    except ToolAdapterError as e:
        raise ModelRetry(str(e)) from e

    deps.roster[name] = adhoc_subagent(
        name,
        description,
        persona,
        tool_names,
        deps.model,
        timeout_s=deps.task_timeout_s,
    )

    saved_path: Optional[str] = None
    if save and deps.persist_skills:
        final_persona = (persona or "").strip() or f"## 身份\n{description}"
        try:
            saved_path = str(
                save_skill(
                    name,
                    description,
                    final_persona,
                    tool_names,
                    skills_dir=deps.skills_dir,
                )
            )
        except SkillStoreError as e:
            del deps.roster[name]
            raise ModelRetry(str(e)) from e

    deps.created_agents.append(
        {
            "name": name,
            "description": description,
            "tools": tool_names,
            "saved_to": saved_path,
        }
    )
    deps.emit(
        {
            "stage": "agent_created",
            "agent": name,
            "tools": tool_names,
            "saved": bool(saved_path),
        }
    )
    return (
        f"已创建角色 {name}，工具: {' '.join(tool_names)}。"
        + (f"已落盘到 {saved_path}。" if saved_path else "（未落盘，仅本次运行有效）")
        + "可在 run_task_graph 中使用。"
    )


@orchestration_tools.tool
async def run_task_graph(
    ctx: RunContext[OrchestratorDeps], tasks: List[TaskSpec]
) -> Dict[str, Any]:
    """提交并执行一张任务图（DAG）：每个任务交给一个子 agent，互不依赖的任务并行执行。

    - 每个任务的 task 必须自包含（子 agent 看不到主对话），并写明 symbol。
    - 需要用到别的任务结论的任务，把那些任务 id 写进 depends_on，它们的报告会自动传过去。
    - 没有依赖关系的任务不要串起来，这样它们才能并行。
    返回每个任务的报告，以及对所有报告做加权投票得到的参考结论（reference_vote）。

    Args:
        tasks: 任务列表。
    """
    deps = ctx.deps
    if len(deps.plans) >= deps.max_graphs:
        return {
            "error": f"本次运行已执行 {deps.max_graphs} 张任务图，不能再派发。请基于已有报告直接给出最终结论。"
        }
    left = remaining_s(deps)
    if deps.plans and left is not None and left < FINALIZE_RESERVE_S + MIN_DISPATCH_S:
        deps.emit({"stage": "budget_exhausted", "remaining_s": round(left, 1)})
        return {
            "error": (
                f"本次运行剩余时间约 {max(0, left):.0f}s，不足以再派发任务。"
                "请基于已有报告直接给出最终结论；未完成的角色在 answer 里说明，结论标注为部分结果。"
            ),
            "remaining_s": round(max(0.0, left), 1),
        }
    try:
        layers = topo_layers(tasks, deps.max_tasks)
    except DagError as e:
        raise ModelRetry(f"任务图不合法：{e}。请修正后重新提交。") from e

    for t in tasks:
        if deps.allowed_agents is not None and t.agent not in deps.allowed_agents:
            raise ModelRetry(
                f"任务 {t.id} 使用了角色 {t.agent}，但用户指定本次只使用: {deps.allowed_agents}。"
            )
        if resolve_subagent(deps, t.agent) is None:
            raise ModelRetry(
                f"任务 {t.id} 使用了未知角色 {t.agent}。可用角色:\n{roster_text(deps)}\n"
                "需要新角色请先调用 create_subagent。"
            )

    deps.plans.append(list(tasks))
    plan_view = [
        {
            "id": t.id,
            "agent": t.agent,
            "symbol": t.symbol,
            "depends_on": list(t.depends_on),
        }
        for t in tasks
    ]
    deps.emit({"stage": "plan", "tasks": plan_view, "layers": layers})

    async def _run(task: TaskSpec, upstream: Dict[str, TaskResult]) -> Dict[str, Any]:
        return await execute_task(ctx, task, upstream)

    with tel.fingent_span(
        tel.SPAN_DAG,
        deps.tracer_provider,
        **{
            tel.ATTR_DAG_TASK_COUNT: len(tasks),
            tel.ATTR_DAG_LAYER_COUNT: len(layers),
            tel.ATTR_THREAD_ID: deps.thread_id,
        },
    ):
        results = await run_dag(tasks, _run, max_concurrency=deps.max_concurrency)

    reports = []
    for t in tasks:
        res = results[t.id]
        r = (
            res.output
            if isinstance(res.output, dict)
            else hold_fallback(
                t.symbol or UNKNOWN_STOCK,
                t.agent,
                f"{t.agent} 执行异常（{res.error}），暂持观望。",
            )
        )
        # 同一角色被多次派发时结果不能互相覆盖：角色名 → 角色#任务 → 角色#任务@第几张图
        # 例外：之前那次是失败兜底（error）时，重派的结果直接顶替它，失败的占位票不参与投票和路由判定。
        key = t.agent
        if deps.agent_results.get(key, {}).get("error"):
            for entry in deps.task_log:
                if entry["key"] == key:
                    entry["superseded"] = True
        elif key in deps.agent_results:
            key = f"{t.agent}#{t.id}"
            if key in deps.agent_results:
                key = f"{t.agent}#{t.id}@{len(deps.plans)}"
        deps.agent_results[key] = r
        degraded = bool(r.get("error") or r.get("parse_fallback"))
        deps.task_log.append(
            {
                "id": t.id,
                "agent": t.agent,
                "key": key,
                "depends_on": list(t.depends_on),
                "graph": len(deps.plans),
                "duration_s": res.duration_s,
                "degraded": degraded,
            }
        )
        reports.append(
            {
                "id": t.id,
                "agent": t.agent,
                "symbol": r.get("symbol"),
                "vote": r.get("vote"),
                "target_position_pct": r.get("target_position_pct"),
                "confidence": r.get("confidence"),
                "reason": _short(r.get("reason", ""), MAX_REASON_CHARS),
                "degraded": degraded,
                **(
                    {"partial_evidence": r["partial_evidence"]}
                    if r.get("partial_evidence")
                    else {}
                ),
            }
        )

    if len(deps.agent_results) > 1:
        deps.emit({"stage": "voting"})
    reference = await compute_reference(deps)
    out: Dict[str, Any] = {
        "reports": reports,
        "reference_vote": reference,
        "note": "reference_vote 是确定性加权投票的参考值；degraded=true 的报告是失败兜底，不代表真实观点。",
    }
    left = remaining_s(deps)
    if left is not None:
        out["remaining_s"] = round(max(0.0, left), 1)
    return out


# ───────────────────────── Capability ─────────────────────────
@dataclass
class Orchestration(AbstractCapability[OrchestratorDeps]):
    """把角色清单、工具清单和上面两个工具挂到主 agent 上。"""

    def get_instructions(self):
        def _instructions(ctx: RunContext[OrchestratorDeps]) -> str:
            deps = ctx.deps
            text = (
                "## 可用子 agent 角色\n"
                f"{roster_text(deps)}\n\n"
                "## 自创角色时可选的工具\n"
                f"{' '.join(known_tool_names())}"
            )
            if deps.allowed_agents is not None:
                text += (
                    f"\n\n## 用户指定\n本次只能使用这些角色: {', '.join(deps.allowed_agents)}，"
                    "并且每个都要派发任务；不要创建新角色。"
                )
            return text

        return _instructions

    def get_toolset(self):
        return orchestration_tools
