"""工具适配：LangChain `@tool` → Pydantic AI `Tool`。

两边的 tool calling 格式不同（LangChain 是 BaseTool + args_schema，Pydantic AI 是 Tool +
JSON schema）。这里解包底层函数、沿用原 args_schema，所以业务逻辑一行不用重写。工具名保持一致，SKILL.md 的 allowed-tools 两种引擎通用。
"""

from __future__ import annotations

import inspect
import time
from functools import lru_cache
from typing import Any, Dict, Iterable, List

from pydantic import BaseModel, ValidationError
from pydantic_ai import ModelRetry, Tool

from Risk.transcript import current_agent, record

# 自创 agent 没声明工具时的默认最小工具集
DEFAULT_TOOL_NAMES = ("get_stock_price", "get_stock_basic_info", "bocha_search")


class ToolAdapterError(ValueError):
    """未知工具名 / 无法适配"""


def to_pydantic_tool(lc_tool: Any) -> Tool:
    """把一个 LangChain 工具转成 Pydantic AI Tool（同名、同描述、同参数 schema）。

    有 args_schema 时直接沿用它的 JSON schema：参数说明原样保留，原本就没暴露给模型的
    参数（如 get_stock_price 的 as_of_date，回测时点由系统控制）继续不暴露；
    入参仍先过 args_schema 校验，校验失败让模型重试。
    """
    fn = getattr(lc_tool, "coroutine", None) or getattr(lc_tool, "func", None)
    if fn is None:
        raise ToolAdapterError(
            f"工具 {getattr(lc_tool, 'name', lc_tool)!r} 没有可调用的底层函数"
        )
    name = lc_tool.name
    description = (lc_tool.description or "").strip() or None
    schema = getattr(lc_tool, "args_schema", None)
    if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
        return Tool(fn, takes_ctx=False, name=name, description=description)

    async def call(**kwargs: Any) -> Any:
        try:
            parsed = schema(**kwargs)
        except ValidationError as e:
            raise ModelRetry(f"{name} 参数不合法: {e}") from e
        started = time.perf_counter()
        record("tool_start", agent=current_agent(), tool=name, input=str(kwargs)[:300])
        try:
            result = fn(**{k: getattr(parsed, k) for k in schema.model_fields})
            result = await result if inspect.isawaitable(result) else result
        except Exception as e:
            record("tool_error", agent=current_agent(), tool=name, error=str(e)[:300])
            raise
        record(
            "tool_end",
            agent=current_agent(),
            tool=name,
            duration_ms=int((time.perf_counter() - started) * 1000),
            output=str(result)[:600],
        )
        return result

    call.__name__ = name
    return Tool.from_schema(
        call, name=name, description=description, json_schema=schema.model_json_schema()
    )


@lru_cache(maxsize=1)
def tool_catalog() -> Dict[str, Tool]:
    """allowed-tools 名字 → Pydantic AI Tool（来源仍是 LLM/registry.py::TOOL_CATALOG）。"""
    from LLM.registry import TOOL_CATALOG

    return {name: to_pydantic_tool(t) for name, t in TOOL_CATALOG.items()}


def known_tool_names() -> List[str]:
    return list(tool_catalog())


def tools_for(names: Iterable[str]) -> List[Tool]:
    """按名字取工具；未知名字抛 ToolAdapterError。"""
    catalog = tool_catalog()
    names = list(names)
    missing = [n for n in names if n not in catalog]
    if missing:
        raise ToolAdapterError(f"未知工具: {missing}（可选: {list(catalog)}）")
    return [catalog[n] for n in names]
