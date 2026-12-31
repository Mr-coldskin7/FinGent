"""AgenticRunner — agentic 版的对外入口，接口与 LangGraph 版 `FinGraph.run` 对齐。

    result = await runner.run(user_input, thread_id, user_id=..., agents=[...], progress_cb=...)

返回的 dict 与 FinGraph.run 同构（status / result / agent_results / final_decision /
detailed_analysis / all_tool_chains / route_info / stock ...），所以 API、前端、
Eval/reliability.py 不需要区分引擎。区别只在"谁来决定流程"：这里没有图，
由主 agent 自己判断意图、规划任务图、派发子 agent、汇总。
"""

from __future__ import annotations

import asyncio
import inspect
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from pydantic_ai import Agent, InstrumentationSettings
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.usage import UsageLimits

from LLM import telemetry as tel
from LLM.agentic.capability import (
    Orchestration,
    OrchestratorDeps,
    compute_reference,
    extract_thinking,
)
from LLM.agentic.schemas import FinalReport
from LLM.agentic.store import InMemoryMessageStore, MessageStore
from LLM.agentic.timing import Timing, TimingSink, bind_sink
from LLM.agentic.tools import tools_for
from LLM.holdings_note import holdings_note
from LLM.language import language_note
from RAG.point_in_time import as_of_from_input, bind_as_of, reset_as_of
from Risk.transcript import Recorder, bind_recorder

ORCHESTRATOR_NAME = "fingent-orchestrator"
# 主 agent 自己可直接用的工具：只给板块/大盘情绪，用于回答未指定个股的问题
ORCHESTRATOR_TOOL_NAMES = (
    "get_market_sentiment",
    "get_sector_sentiment",
    "get_macro_snapshot",
    "get_macro_indicators",
    "get_financial_news",
)

ORCHESTRATOR_INSTRUCTIONS = """你是 FinGent 的主分析师（orchestrator）。你不亲自分析个股，而是：判断意图 → 规划任务 → 派发给子 agent → 汇总结论。

## 决策流程
1. 闲聊 / 问候 / 问你能做什么 → mode=chat，直接回答，不调用任何工具。
2. 板块 / 大盘 / 宏观问题，且没有具体个股 → mode=sector。可以用 get_sector_sentiment / get_market_sentiment，宏观数据用 get_macro_indicators / get_macro_snapshot，最近的新闻用 get_financial_news，取证后直接回答，不派发子 agent；末尾提示用户可指定个股做深入分析。
3. 想分析个股，但确定不了是哪只股票 → mode=clarify，answer 写你要问用户的问题。
4. 个股分析 → 用 run_task_graph 派发任务：
   - 只问一个维度（如"估值高吗"）→ 只派一个最合适的角色；
   - 综合性问题（"值得买吗 / 给投资建议"）→ 派多个互补角色；
   - 相互独立的任务不要加依赖，让它们并行；确实需要别人结论的任务（典型如风控 / 仓位）用 depends_on 指向上游；
   - 每个任务的 task 要自包含并写明 symbol（子 agent 看不到这段对话）；
   - 现有角色都不合适时，才用 create_subagent 自创角色。
5. 拿到报告后汇总 → mode=analysis，给出 symbol / final_vote / target_position_pct / confidence / suggestion，answer 写综合分析：各方观点、分歧在哪、你的判断依据。

## 约束
- 不要编造数据或股价；你的结论只能基于子 agent 的报告。
- reference_vote 是确定性加权投票的参考值；你的结论与它不同时，在 answer 里说明理由。
- degraded=true 的报告是失败兜底，不代表真实观点，不要据此下结论；带 partial_evidence 的是超时前已取得的原始数据，可作参考但要注明。
- run_task_graph 的结果里 remaining_s 是本次运行剩余的秒数。重新派发（如重试失败的角色）前先看它：剩余不足约 2 分钟就不要再派发，直接基于已有报告汇总，并说明哪些角色未完成。
- 用用户的语言回答。"""


class _Emitter:
    """把进度事件交给 progress_cb（同步或异步均可），并保留一份供评测 / route_info 使用。"""

    def __init__(self, cb: Optional[Callable[[dict], Any]]):
        self._cb = cb
        self._pending: set = set()
        self.events: List[dict] = []

    def __call__(self, event: dict) -> None:
        self.events.append(event)
        if self._cb is None:
            return
        try:
            r = self._cb(event)
            if inspect.isawaitable(r):
                t = asyncio.ensure_future(r)
                self._pending.add(t)
                t.add_done_callback(self._pending.discard)
        except Exception:
            pass  # 进度推送失败不影响主流程

    async def drain(self) -> None:
        if self._pending:
            await asyncio.gather(*list(self._pending), return_exceptions=True)


def _pct(x: Optional[float], default: float = 0.0) -> float:
    return default if x is None else x


class AgenticRunner:
    def __init__(
        self,
        model: Any,
        memory_manager: Any = None,
        store: Optional[MessageStore] = None,
        subagent_model: Any = None,
        config: Any = None,
        skills_dir: Optional[Path] = None,
        tracer_provider: Any = None,
        persist_skills: Optional[bool] = None,
        max_concurrency: Optional[int] = None,
        request_limit: int = 60,
        time_budget_s: Optional[float] = None,
    ):
        self.model = model
        self.subagent_model = subagent_model or model
        self.memory_manager = memory_manager
        self.store: MessageStore = store or InMemoryMessageStore()
        self.config = config
        self.skills_dir = skills_dir
        self.persist_skills = (
            persist_skills
            if persist_skills is not None
            else bool(getattr(config, "agentic_persist_skills", True))
        )
        self.max_concurrency = max_concurrency or int(
            getattr(config, "agentic_max_concurrency", 4)
        )
        self.request_limit = request_limit
        budget = (
            time_budget_s
            if time_budget_s is not None
            else getattr(config, "agentic_time_budget_s", None)
        )
        self.time_budget_s: Optional[float] = float(budget) if budget else None

        # 可观测性：显式 provider（测试）> 进程级 setup_telemetry()；都没有则不埋点
        self.tracer_provider = tracer_provider or tel.setup_telemetry("agentic")
        self.run_capabilities: List[Any] = [Timing()]
        if self.tracer_provider is not None:
            self.run_capabilities += [
                Instrumentation(
                    settings=InstrumentationSettings(
                        tracer_provider=self.tracer_provider,
                        include_content=tel.include_content(),
                    )
                )
            ]

        self.agent: Agent[OrchestratorDeps, FinalReport] = Agent(
            model,
            name=ORCHESTRATOR_NAME,
            deps_type=OrchestratorDeps,
            output_type=FinalReport,
            instructions=ORCHESTRATOR_INSTRUCTIONS,
            tools=tools_for(ORCHESTRATOR_TOOL_NAMES),
            capabilities=[Orchestration()],
            retries=2,
        )

    # ───────────────────────── 对外接口 ─────────────────────────
    async def run(
        self,
        user_input: str,
        thread_id: Optional[str] = None,
        user_id: Optional[str] = None,
        agents: Optional[list] = None,
        progress_cb: Optional[Callable[[dict], Any]] = None,
    ) -> dict:
        thread_id = thread_id or "default_thread"
        user_id = user_id or "anonymous"
        emit = _Emitter(progress_cb)
        as_of_token = bind_as_of(as_of_from_input(user_input))  # 回测时点由系统强制
        try:
            with tel.fingent_span(
                tel.SPAN_RUN,
                self.tracer_provider,
                **{tel.ATTR_THREAD_ID: thread_id, tel.ATTR_USER_ID: user_id},
            ) as span:
                with bind_recorder(Recorder()):
                    result = await self._run_impl(
                        user_input, thread_id, user_id, agents, emit
                    )
                tel.set_attrs(
                    span,
                    **{
                        tel.ATTR_ROUTE: (result.get("route_info") or {}).get("mode"),
                        tel.ATTR_SYMBOL: result.get("stock"),
                        tel.ATTR_FINAL_VOTE: (result.get("final_decision") or {}).get(
                            "final_vote"
                        ),
                        tel.ATTR_REFERENCE_VOTE: (
                            (result.get("final_decision") or {}).get("reference_vote")
                            or {}
                        ).get("final_vote"),
                    },
                )
            return result
        finally:
            await emit.drain()
            reset_as_of(as_of_token)

    async def resume(
        self, user_input: str, thread_id: str, user_id: Optional[str] = None
    ) -> dict:
        """澄清后的回复：历史在 store 里，直接续跑。"""
        return await self.run(user_input, thread_id, user_id=user_id)

    # ───────────────────────── 实现 ─────────────────────────
    def _make_deps(
        self, user_input, thread_id, user_id, agents, emit, deadline=None
    ) -> OrchestratorDeps:
        return OrchestratorDeps(
            user_input=user_input,
            thread_id=thread_id,
            user_id=user_id,
            model=self.subagent_model,
            allowed_agents=list(agents) if agents else None,
            memory_manager=self.memory_manager,
            emit=emit,
            run_capabilities=self.run_capabilities,
            tracer_provider=self.tracer_provider,
            config=self.config,
            skills_dir=self.skills_dir,
            persist_skills=self.persist_skills,
            max_concurrency=self.max_concurrency,
            deadline=deadline,
        )

    async def _run_impl(
        self, user_input, thread_id, user_id, agents, emit: _Emitter
    ) -> dict:
        print(f"\n{'=' * 60}\n🚀 [agentic] 开始运行 | 输入: '{user_input}'\n{'=' * 60}")
        emit({"stage": "preprocess"})
        sink = TimingSink()
        deadline = sink.t0 + self.time_budget_s if self.time_budget_s else None
        deps = self._make_deps(user_input, thread_id, user_id, agents, emit, deadline)
        base = {
            "input": user_input,
            "thread_id": thread_id,
            "user_id": user_id,
            "engine": "agentic",
            "selected_agents": list(agents) if agents else None,
        }

        report: Optional[FinalReport] = None
        usage: Dict[str, Any] = {}
        thinking: List[str] = []
        orchestrator_error: Optional[str] = None
        try:
            history = await self.store.load(thread_id, scope=user_id)
            with bind_sink(sink):
                run = self.agent.run(
                    user_input,
                    deps=deps,
                    instructions=holdings_note() + language_note() or None,
                    message_history=history or None,
                    conversation_id=thread_id,
                    usage_limits=UsageLimits(request_limit=self.request_limit),
                    capabilities=self.run_capabilities or None,
                    metadata={"thread_id": thread_id, "user_id": user_id},
                )
                # Hard stop at the budget: whatever sub-agent reports exist are still
                # assembled below (falling back to the weighted vote).
                run_result = await (
                    asyncio.wait_for(run, self.time_budget_s)
                    if self.time_budget_s
                    else run
                )
            report = run_result.output
            thinking = extract_thinking(run_result.new_messages())
            u = run_result.usage
            usage = {
                "requests": u.requests,
                "input_tokens": u.input_tokens,
                "output_tokens": u.output_tokens,
                "tool_calls": u.tool_calls,
            }
            try:
                await self.store.append(
                    thread_id, run_result.new_messages(), scope=user_id
                )
            except Exception as e:
                print(f"│  ⚠️ 会话持久化失败: {e}")
        except asyncio.TimeoutError:
            orchestrator_error = (
                f"timeout: 超出本次运行的时间预算（{self.time_budget_s:.0f}s）"
            )
            print(f"\n❌ [agentic] {orchestrator_error}")
        except Exception as e:
            traceback.print_exc()
            orchestrator_error = f"{type(e).__name__}: {str(e)[:200]}"
            print(f"\n❌ [agentic] 主 agent 运行失败: {orchestrator_error}")

        if report is None and not deps.agent_results:
            # 顶层兜底：任何异常都转成结构化错误，不向上抛（不会让 API 500）
            return {
                **base,
                "status": "error",
                "result": "分析过程出现异常，请换个问法重试一次，或稍后再试。",
                "parse_result": None,
                "agent_results": None,
                "final_decision": None,
                "error": orchestrator_error,
                "timings": sink.records,
            }

        result = await self._assemble(base, deps, report, emit, orchestrator_error)
        result["usage"] = usage
        result["timings"] = sink.records
        result["orchestrator_thinking"] = (
            thinking  # 主 agent 的推理过程（规划 / 汇总各一段）
        )
        await self._record(result, deps, user_input, thread_id, user_id)
        print(
            f"\n{'=' * 60}\n✅ [agentic] 运行完成 | route={result['route_info']['mode']}\n{'=' * 60}"
        )
        return result

    async def _assemble(
        self,
        base: dict,
        deps: OrchestratorDeps,
        report: Optional[FinalReport],
        emit: _Emitter,
        orchestrator_error: Optional[str],
    ) -> dict:
        agent_results = deps.agent_results
        dag = {
            "graphs": len(deps.plans),
            "tasks": deps.task_log,
            "created_agents": deps.created_agents,
        }

        # ── 没有派发子 agent：闲聊 / 板块 / 澄清 ──
        if not agent_results:
            assert report is not None
            mode = report.mode if report.mode != "analysis" else "chat"
            emit({"stage": mode})
            status = "waiting_for_clarification" if mode == "clarify" else "completed"
            return {
                **base,
                "status": status,
                "result": report.answer,
                "parse_result": {
                    "intent": {"type": mode.upper()},
                    "entities": {"symbols": [report.symbol] if report.symbol else []},
                    **({"clarification": report.answer} if mode == "clarify" else {}),
                },
                "agent_results": None,
                "final_decision": None,
                "route_info": {
                    "mode": mode,
                    "agents": [],
                    "reason": "主 agent 判断无需派发子 agent",
                    "source": "agentic",
                    "dag": dag,
                },
            }

        # ── 个股分析 ──
        reference = deps.reference or await compute_reference(deps) or {}
        first = next(iter(agent_results.values()))
        symbol = (report.symbol if report and report.symbol else None) or first.get(
            "symbol", "UNKNOWN"
        )

        if report is not None and report.final_vote:
            final_vote = report.final_vote
            confidence = int(
                round(
                    _pct(report.confidence, reference.get("confidence", 50) / 100) * 100
                )
            )
            target_pct = _pct(
                report.target_position_pct, reference.get("target_position_pct", 0.3)
            )
            suggestion = report.suggestion or reference.get("suggestion", "")
            summary = report.answer
            source = "llm"
        else:
            # 主 agent 没能给出结论（异常 / 未填 final_vote）：退回确定性投票，如实标记
            final_vote = reference.get("final_vote", "HOLD")
            confidence = reference.get("confidence", 30)
            target_pct = reference.get("target_position_pct", 0.3)
            suggestion = reference.get("suggestion", "")
            summary = (
                report.answer if report else ""
            ) or "主 agent 汇总失败，以下为加权投票的参考结论。"
            source = "reference_fallback"

        mode = "single" if len(agent_results) == 1 else "multi"
        decisions, all_tool_chains, parts = [], [], []
        for name, r in agent_results.items():
            w = deps.weights.get(name, 1.0)
            decisions.append(
                {
                    "agent": name,
                    "symbol": r.get("symbol", symbol),
                    "vote": r.get("vote", "HOLD"),
                    "reason": r.get("reason", ""),
                    "target_position_pct": r.get("target_position_pct", 0.5),
                    "confidence": r.get("confidence", 0.7),
                    "weight": w,
                    **({"citations": r["citations"]} if r.get("citations") else {}),
                }
            )
            if r.get("tool_chain"):
                all_tool_chains.append({"agent": name, "steps": r["tool_chain"]})
            parts.append(
                f"### 🤖 {name} (权重: {w:.2f})\n\n"
                f"**投票**: {r.get('vote', 'HOLD')} | "
                f"**建议仓位**: {r.get('target_position_pct', 0.5) * 100:.0f}% | "
                f"**置信度**: {r.get('confidence', 0.7) * 100:.0f}%\n\n"
                f"**分析理由**:\n{r.get('reason', '暂无分析')}"
            )

        agrees = bool(reference) and reference.get("final_vote") == final_vote
        final_decision = {
            "symbol": symbol,
            "final_vote": final_vote,
            "target_position_pct": round(target_pct, 2),
            "confidence": confidence,
            "suggestion": suggestion,
            "source": source,
            "reference_vote": reference or None,
            "agrees_with_reference": agrees,
        }
        ref_line = (
            f"**加权投票参考**: {reference.get('final_vote')} (置信度: {reference.get('confidence')}%)"
            f"{' — 与综合结论一致' if agrees else ' — 与综合结论不同'}"
            if reference
            else ""
        )
        result_text = (
            f"## 📊 {'多Agent综合分析' if mode == 'multi' else '分析'} - {symbol}\n\n---\n\n"
            + "\n\n---\n\n".join(parts)
            + "\n\n---\n\n### 🎯 综合结论\n\n"
            f"**综合决策**: {final_vote} (置信度: {confidence}%)  \n"
            f"**建议仓位**: {target_pct * 100:.0f}%  \n"
            f"**操作建议**: {suggestion}  \n"
            f"{ref_line}\n\n{summary}"
        )

        out = {
            **base,
            "status": "completed",
            "result": result_text,
            "parse_result": {
                "intent": {"type": "ANALYSIS"},
                "entities": {"symbols": [symbol]},
            },
            "stock": symbol,
            "agent_results": agent_results,
            "final_decision": final_decision,
            "detailed_analysis": {
                "decisions": decisions,
                "portfolio_suggestion": suggestion,
                "final_decision": {
                    "vote": final_vote,
                    "confidence": confidence / 100,
                    "target_position_pct": target_pct,
                    "reason": suggestion,
                },
            },
            "all_tool_chains": all_tool_chains,
            "route_info": {
                "mode": mode,
                "agents": [
                    t["agent"] for t in deps.task_log if not t.get("superseded")
                ],
                "reason": "主 agent 自主规划任务图",
                "source": "agentic",
                "dag": dag,
            },
        }
        if mode == "single":
            only_name, only = next(iter(agent_results.items()))
            out["agent_name"] = only_name
            out["tool_chain"] = only.get("tool_chain", [])
        if orchestrator_error:
            out["orchestrator_error"] = orchestrator_error
        return out

    async def _record(
        self, result: dict, deps: OrchestratorDeps, user_input, thread_id, user_id
    ) -> None:
        """写入 L3 分析历史并做一致性检查（口径同 FinGraph._run_impl）。"""
        if not (
            result.get("status") == "completed"
            and result.get("stock")
            and result.get("agent_results")
            and self.memory_manager
        ):
            return
        try:
            agent_results = result["agent_results"]
            final_decision = result.get("final_decision") or {}
            votes = {name: r.get("vote", "HOLD") for name, r in agent_results.items()}
            final_vote = final_decision.get("final_vote") or "HOLD"
            record_id = await self.memory_manager.record_analysis(
                session_id=thread_id,
                stock_symbol=result["stock"],
                query=user_input,
                agent_votes=votes,
                final_decision=final_vote,
                reasoning_summary=final_decision.get("suggestion", ""),
                user_id=user_id,
                agent_details={
                    name: {
                        "target_position_pct": r.get("target_position_pct"),
                        "confidence": r.get("confidence"),
                    }
                    for name, r in agent_results.items()
                },
            )
            inconsistency = await self.memory_manager.find_inconsistencies(
                user_id=user_id,
                stock_symbol=result["stock"],
                current_decision=final_vote,
                exclude_id=record_id,
            )
            if inconsistency:
                print(f"│  ⚠️ Self-Improve: {inconsistency}")
        except Exception as e:
            print(f"│  ⚠️ L3 record failed: {e}")


def assemble_agentic_runner(
    model: Any = None,
    memory_manager: Any = None,
    store: Optional[MessageStore] = None,
    **kwargs: Any,
) -> AgenticRunner:
    """统一组装入口（api_server / Eval / CLI 共用）。model 缺省按 .env 配置创建。"""
    from config import get_settings

    if model is None:
        from LLM.agentic.model import create_agentic_model

        model = create_agentic_model()
    if store is None:
        from LLM.agentic.store import SqliteMessageStore

        store = SqliteMessageStore()
    kwargs.setdefault("config", get_settings())
    return AgenticRunner(model, memory_manager=memory_manager, store=store, **kwargs)
