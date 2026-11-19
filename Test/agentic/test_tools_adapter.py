"""LangChain 工具 → Pydantic AI Tool 的适配。"""

from types import SimpleNamespace

import pytest

from LLM.agentic.tools import (
    ToolAdapterError,
    to_pydantic_tool,
    tool_catalog,
    tools_for,
)
from LLM.registry import TOOL_CATALOG


def test_every_registry_tool_adapts_with_same_name_and_params():
    catalog = tool_catalog()
    assert set(catalog) == set(TOOL_CATALOG)
    for name, lc_tool in TOOL_CATALOG.items():
        tool_def = catalog[name].tool_def
        assert tool_def.name == name
        assert tool_def.description
        expected = set(lc_tool.args_schema.model_json_schema().get("properties", {}))
        assert set(tool_def.parameters_json_schema.get("properties", {})) == expected, (
            name
        )


def test_skill_allowed_tools_all_resolve():
    """每个真实 skill 声明的工具都能在 agentic 版里解析到。"""
    from LLM.registry import all_agents

    for info in all_agents().values():
        assert len(tools_for(info.allowed_tools)) == len(info.allowed_tools)


def test_unknown_tool_rejected():
    with pytest.raises(ToolAdapterError, match="未知工具"):
        tools_for(["get_stock_price", "rm_rf"])


def test_tool_without_callable_rejected():
    with pytest.raises(ToolAdapterError):
        to_pydantic_tool(SimpleNamespace(name="x", description="d"))


async def test_adapted_tool_validates_and_calls_underlying_function():
    """经适配器调用：参数先过原 args_schema，再进原函数（这里用一个假 LangChain 工具）。"""
    from pydantic import BaseModel, Field
    from pydantic_ai import Agent
    from pydantic_ai.models.test import TestModel

    class Args(BaseModel):
        symbol: str = Field(description="代码")
        days: int = Field(default=30, description="天数")

    seen = {}

    async def underlying(symbol: str, days: int = 30, hidden: str = "sys") -> str:
        seen.update(symbol=symbol, days=days, hidden=hidden)
        return "ok"

    lc = SimpleNamespace(
        name="px",
        description="price",
        args_schema=Args,
        coroutine=underlying,
        func=None,
    )
    tool = to_pydantic_tool(lc)
    props = tool.tool_def.parameters_json_schema["properties"]
    assert set(props) == {"symbol", "days"} and props["symbol"]["description"] == "代码"

    agent = Agent(TestModel(), tools=[tool])
    await agent.run("go")
    assert seen["hidden"] == "sys" and isinstance(seen["days"], int)
