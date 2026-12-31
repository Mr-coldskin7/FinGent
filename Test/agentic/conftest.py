"""agentic 测试夹具：全部离线——假工具、临时 skills 目录、脚本化模型。"""

import re
from typing import Any, Callable, Dict, List, Optional

import pytest
from pydantic_ai import Tool, models
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

models.ALLOW_MODEL_REQUESTS = False  # 任何真实模型请求都直接报错


def first_instructions(messages: List[ModelMessage]) -> str:
    """一次运行里第一条请求的 instructions（系统提示）。"""
    req = messages[0]
    assert isinstance(req, ModelRequest)
    return req.instructions or ""


FAKE_TOOL_NAMES = [
    "get_stock_price",
    "get_stock_basic_info",
    "bocha_search",
    "search_filings",
    "calculate_var",
    "search_stock_news",
    "get_macro_snapshot",
    "get_macro_indicators",
    "get_financial_news",
    "get_market_sentiment",
    "get_sector_sentiment",
]

SKILLS = {
    "alpha": ("Alpha 基本面分析师", "get_stock_price get_stock_basic_info"),
    "beta": ("Beta 舆情分析师", "search_stock_news bocha_search"),
    "risk": ("Risk 风控分析师", "calculate_var"),
}


@pytest.fixture
def tool_calls() -> List[str]:
    """记录被真实执行的假工具名。"""
    return []


@pytest.fixture
def fake_tools(monkeypatch, tool_calls):
    """把工具目录换成不联网的假工具（同名）。"""

    def make(name: str) -> Tool:
        def fn(q: str = "") -> str:
            tool_calls.append(name)
            if name == "search_filings":
                return "[E1] NVDA FY2025 10-K Item 7\nRevenue grew.\n\n[E2] NVDA FY2025 10-K Item 1A\nRisks."
            return f"{name} result for {q}"

        fn.__name__ = name
        fn.__doc__ = f"Fake {name}.\n\nArgs:\n    q: query"
        return Tool(fn, takes_ctx=False, name=name)

    catalog = {n: make(n) for n in FAKE_TOOL_NAMES}
    from LLM.agentic import tools as tools_mod

    monkeypatch.setattr(tools_mod, "tool_catalog", lambda: catalog)
    return catalog


@pytest.fixture
def skills_dir(tmp_path, monkeypatch, fake_tools):
    """临时 skills 目录 + 干净的注册表（alpha / beta / risk 三个角色）。"""
    from LLM import registry

    root = tmp_path / "skills"
    for name, (desc, tools) in SKILLS.items():
        d = root / name
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {desc}\nallowed-tools: {tools}\n---\n\n# {name} persona\nBe {name}.\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(registry, "SKILLS_DIR", root)
    monkeypatch.setattr(registry, "_REGISTRY", {})
    registry.discover_skills()
    return root


# ───────────────────────── 脚本化模型 ─────────────────────────
def agent_name_of(messages: List[ModelMessage]) -> str:
    """从子 agent 的 instructions 里取角色名（You are the **name** agent）。"""
    for m in messages:
        if isinstance(m, ModelRequest) and m.instructions:
            hit = re.search(r"You are the \*\*(.+?)\*\* agent", m.instructions)
            if hit:
                return hit.group(1)
    return ""


def first_user_prompt(messages: List[ModelMessage]) -> str:
    for m in messages:
        if isinstance(m, ModelRequest):
            for p in m.parts:
                if isinstance(p, UserPromptPart):
                    return str(p.content)
    return ""


def has_tool_return(
    messages: List[ModelMessage], tool_name: Optional[str] = None
) -> bool:
    return any(
        isinstance(p, ToolReturnPart)
        and (tool_name is None or p.tool_name == tool_name)
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
    )


class SubModel:
    """子 agent 的脚本化模型：先把自己的工具各调一次，再提交结构化投票。"""

    def __init__(
        self,
        votes: Optional[Dict[str, str]] = None,
        fail: Optional[set] = None,
        text_output: Optional[Dict[str, str]] = None,
        text_once: Optional[set] = None,
        reasons: Optional[Dict[str, str]] = None,
        on_start: Optional[Callable[[str], Any]] = None,
    ):
        self.votes = votes or {}
        self.fail = fail or set()
        self.text_output = text_output or {}  # 一直回纯文本（不走输出工具）
        self.text_once = text_once or set()  # 第一次回纯文本，被要求重试后再正常提交
        self.text_replies: Dict[str, int] = {}
        self.reasons = reasons or {}
        self.on_start = on_start
        self.prompts: Dict[str, str] = {}
        self.tools_seen: Dict[str, List[str]] = {}

    async def __call__(
        self, messages: List[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        name = agent_name_of(messages)
        if not has_tool_return(messages):
            self.prompts[name] = first_user_prompt(messages)
            self.tools_seen[name] = [t.name for t in info.function_tools]
            if self.on_start is not None:
                r = self.on_start(name)
                if hasattr(r, "__await__"):
                    await r
            if name in self.fail:
                raise RuntimeError(f"{name} boom")
            if info.function_tools:
                return ModelResponse(
                    parts=[
                        ToolCallPart(t.name, {"q": "NVDA"}) for t in info.function_tools
                    ]
                )
        if name in self.text_output or (
            name in self.text_once and not self.text_replies.get(name)
        ):
            self.text_replies[name] = self.text_replies.get(name, 0) + 1
            return ModelResponse(
                parts=[TextPart(self.text_output.get(name, "先说结论：买"))]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {
                        "symbol": "NVDA",
                        "vote": self.votes.get(name, "HOLD"),
                        "target_position_pct": 0.5,
                        "confidence": 0.8,
                        "reason": self.reasons.get(name, f"{name} says so"),
                    },
                )
            ]
        )

    def model(self) -> FunctionModel:
        return FunctionModel(self.__call__)


def scripted(
    *steps: Callable[[List[ModelMessage], AgentInfo], ModelResponse],
) -> FunctionModel:
    """主 agent 的脚本化模型：第 i 次模型请求执行 steps[i]（超出后重复最后一步）。"""
    state = {"i": 0}

    def fn(messages: List[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = steps[min(state["i"], len(steps) - 1)]
        state["i"] += 1
        return step(messages, info)

    return FunctionModel(fn)


def call(tool_name: str, **args: Any) -> Callable:
    return lambda messages, info: ModelResponse(parts=[ToolCallPart(tool_name, args)])


def final(**args: Any) -> Callable:
    return lambda messages, info: ModelResponse(
        parts=[ToolCallPart(info.output_tools[0].name, args)]
    )


def task(
    id: str, agent: str, depends_on: Optional[List[str]] = None, symbol: str = "NVDA"
) -> dict:
    return {
        "id": id,
        "agent": agent,
        "task": f"analyze {symbol} as {agent}",
        "symbol": symbol,
        "depends_on": depends_on or [],
    }


@pytest.fixture
def make_runner(skills_dir, tmp_path):
    """构造离线 AgenticRunner：主 agent 用脚本模型，子 agent 用 SubModel。"""
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from LLM import telemetry as tel
    from LLM.agentic.runner import AgenticRunner

    def _make(orchestrator_model, sub: Optional[SubModel] = None, **kwargs):
        exporter = InMemorySpanExporter()
        kwargs.setdefault(
            "tracer_provider", tel.build_provider("agentic", exporters=[exporter])
        )
        kwargs.setdefault("skills_dir", skills_dir)
        runner = AgenticRunner(
            orchestrator_model,
            subagent_model=(sub or SubModel()).model(),
            **kwargs,
        )
        runner.exporter = exporter  # pyright: ignore[reportAttributeAccessIssue]  # 供测试读取 span
        return runner

    return _make
