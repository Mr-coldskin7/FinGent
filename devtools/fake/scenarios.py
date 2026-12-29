"""fake 模式的脚本化模型：按用户输入里的关键字决定走哪条路径，结果完全确定。

主 agent 和子 agent 都换成 Pydantic AI 的 FunctionModel，编排、任务图调度、投票、
引用校验、SSE 推送等走的全是真实代码，只有"模型说了什么"和"工具返回什么"是写死的。

场景关键字（可组合，例如「英伟达 减仓 慢」）：

| 关键字 | 行为 |
|---|---|
| 你好 / hello / hi / 介绍 | 闲聊（不派发子 agent） |
| 板块 / 大盘 / 行业 | 板块问题（不派发子 agent） |
| 能识别出股票（NVDA、AAPL、英伟达、茅台、600519…） | 多角色分析：技术/基本面/舆情并行 → 风控 |
| 识别不出股票 | 澄清 |
| 减仓 | 所有子 agent 投 REDUCE |
| 降级 | 技术面子 agent 抛异常（按观望兜底） |
| 注入 | 子 agent 的理由里带 XSS 载荷（测前端清洗） |
| 引用 | 基本面子 agent 引用 [E1] 和不存在的 [E99] |
| 慢 | 每次模型调用前等待 FAKE_SLOW_S 秒（测加载状态） |
| 报错 | 主 agent 抛异常（测错误路径） |
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, Dict, List, Optional

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

FAKE_SLOW_S = 3.0

XSS_PAYLOAD = (
    '<img src=x onerror="window.__fingent_xss=1">'
    "<script>window.__fingent_xss=1</script>"
    "[点我](javascript:window.__fingent_xss=1)"
)

_NAMES = {
    "英伟达": "NVDA",
    "苹果": "AAPL",
    "特斯拉": "TSLA",
    "微软": "MSFT",
    "茅台": "600519",
    "贵州茅台": "600519",
    "宁德时代": "300750",
}
_TICKER = re.compile(r"\b([A-Z]{2,5})\b")
_CN_CODE = re.compile(r"\b(\d{6})\b")
_ROLE_LINE = re.compile(r"^- ([a-z0-9][a-z0-9-]*): ", re.M)
_SUB_NAME = re.compile(r"You are the \*\*(.+?)\*\* agent")

# 多角色分析的默认任务图：三个分析角色并行，风控依赖它们
_PARALLEL_ROLES = ("technical-nerd", "morefit", "sentiment-analyzer")
_RISK_ROLE = "risk-manager"
_DEFAULT_VOTES = {
    "technical-nerd": ("BUY", 0.5, 0.72),
    "morefit": ("BUY", 0.6, 0.8),
    "sentiment-analyzer": ("HOLD", 0.4, 0.6),
    "risk-manager": ("HOLD", 0.35, 0.7),
}


# ───────────────────────── 读消息 ─────────────────────────
def user_prompt(messages: List[ModelMessage]) -> str:
    for m in messages:
        if isinstance(m, ModelRequest):
            for p in m.parts:
                if isinstance(p, UserPromptPart):
                    return str(p.content)
    return ""


def instructions(messages: List[ModelMessage]) -> str:
    return next(
        (
            m.instructions
            for m in messages
            if isinstance(m, ModelRequest) and m.instructions
        ),
        "",
    )


def tool_return(messages: List[ModelMessage], name: str) -> Optional[Any]:
    for m in reversed(messages):
        if isinstance(m, ModelRequest):
            for p in m.parts:
                if isinstance(p, ToolReturnPart) and p.tool_name == name:
                    return p.content
    return None


def has_any_tool_return(messages: List[ModelMessage]) -> bool:
    return any(
        isinstance(p, ToolReturnPart)
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
    )


def find_symbol(text: str) -> Optional[str]:
    for name, code in sorted(_NAMES.items(), key=lambda kv: -len(kv[0])):
        if name in text:
            return code
    hit = _TICKER.search(text) or _CN_CODE.search(text)
    return hit.group(1) if hit else None


def flags(text: str) -> set:
    low = text.lower()
    out = set()
    for word in ("减仓", "降级", "注入", "引用", "慢", "报错"):
        if word in text:
            out.add(word)
    if any(w in low for w in ("你好", "hello", "介绍")) or re.search(r"\bhi\b", low):
        out.add("chat")
    if any(w in text for w in ("板块", "大盘", "行业")):
        out.add("sector")
    return out


def _final(info: AgentInfo, **args: Any) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])


# ───────────────────────── 主 agent ─────────────────────────
async def orchestrator(messages: List[ModelMessage], info: AgentInfo) -> ModelResponse:
    text = user_prompt(messages)
    f = flags(text)
    if "慢" in f:
        await asyncio.sleep(FAKE_SLOW_S)
    if "报错" in f:
        raise RuntimeError("fake: 主 agent 按脚本抛异常")
    if "chat" in f:
        return _final(
            info,
            mode="chat",
            answer="你好！我是 FinGent（fake 模式）。可以问我某只股票值不值得买。",
        )

    symbol = find_symbol(text)
    if "sector" in f and not symbol:
        return _final(
            info,
            mode="sector",
            answer="## 半导体板块（fake）\n\n景气度回升，龙头估值偏高，建议分批关注。",
        )
    if not symbol:
        return _final(
            info, mode="clarify", answer="请问你想分析哪只股票？可以给我代码或公司名。"
        )

    graph = tool_return(messages, "run_task_graph")
    if graph is None:
        roles = set(_ROLE_LINE.findall(instructions(messages)))
        parallel = [r for r in _PARALLEL_ROLES if r in roles] or sorted(roles)[:1]
        tasks = [
            {
                "id": r,
                "agent": r,
                "task": f"分析 {symbol}（{r}）",
                "symbol": symbol,
                "depends_on": [],
            }
            for r in parallel
        ]
        if _RISK_ROLE in roles and _RISK_ROLE not in parallel:
            tasks.append(
                {
                    "id": "risk",
                    "agent": _RISK_ROLE,
                    "task": f"综合上游报告评估 {symbol} 的风险与仓位",
                    "symbol": symbol,
                    "depends_on": [t["id"] for t in tasks],
                }
            )
        return ModelResponse(parts=[ToolCallPart("run_task_graph", {"tasks": tasks})])

    ref = (graph.get("reference_vote") or {}) if isinstance(graph, dict) else {}
    vote = ref.get("final_vote") or "HOLD"
    pct = float(ref.get("target_position_pct") or 0.3)
    return _final(
        info,
        mode="analysis",
        answer=f"## {symbol} 综合结论（fake）\n\n各角色报告已汇总，结论：**{vote}**。",
        symbol=symbol,
        final_vote=vote,
        target_position_pct=min(max(pct, 0.0), 1.0),
        confidence=0.7,
        suggestion="分批操作，严格止损（fake）",
    )


# ───────────────────────── 子 agent ─────────────────────────
async def subagent(messages: List[ModelMessage], info: AgentInfo) -> ModelResponse:
    hit = _SUB_NAME.search(instructions(messages))
    role = hit.group(1) if hit else "unknown"
    task_text = user_prompt(messages)
    f = flags(task_text)
    symbol = find_symbol(task_text) or "NVDA"
    if "慢" in f:
        await asyncio.sleep(FAKE_SLOW_S)
    if "降级" in f and role == "technical-nerd":
        raise RuntimeError("fake: 技术面子 agent 按脚本抛异常")

    # 第一轮：把自己的工具各调一次（走真实的工具链记录与引用校验）
    if not has_any_tool_return(messages) and info.function_tools:
        return ModelResponse(
            parts=[ToolCallPart(t.name, {"q": symbol}) for t in info.function_tools]
        )

    vote, pct, conf = _DEFAULT_VOTES.get(role, ("HOLD", 0.3, 0.5))
    if "减仓" in f:
        vote, pct = "REDUCE", 0.15
    reason = f"{role} 对 {symbol} 的分析（fake）：量价与基本面信号按脚本给出。"
    if "引用" in f and role == "morefit":
        reason += " 营收增长见 [E1]，另一处引用 [E99] 不存在。"
    if "注入" in f:
        reason += " " + XSS_PAYLOAD
    return _final(
        info,
        symbol=symbol,
        vote=vote,
        target_position_pct=pct,
        confidence=conf,
        reason=reason,
    )


def orchestrator_model() -> FunctionModel:
    return FunctionModel(orchestrator, model_name="fake-orchestrator")


def subagent_model() -> FunctionModel:
    return FunctionModel(subagent, model_name="fake-subagent")


def scenario_table() -> Dict[str, str]:
    """供 CLI 展示的场景说明（与模块文档一致）。"""
    return {
        "你好": "闲聊",
        "半导体板块怎么样": "板块问题",
        "英伟达值得买吗": "多角色分析（技术/基本面/舆情 → 风控）",
        "帮我分析一下": "澄清（识别不出股票）",
        "英伟达 减仓": "所有子 agent 投 REDUCE",
        "英伟达 降级": "技术面子 agent 失败，按观望兜底",
        "英伟达 注入": "理由里带 XSS 载荷",
        "英伟达 引用": "基本面引用 [E1] 与不存在的 [E99]",
        "英伟达 慢": f"每次模型调用等待 {FAKE_SLOW_S:g}s",
        "英伟达 报错": "主 agent 抛异常",
    }
