"""Pydantic AI 模型工厂 — 与 LLM/llm.py 同一份配置（OpenAI 兼容端点 + opencode session header）。"""

from __future__ import annotations

from typing import Optional

import httpx
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from config import get_settings
from LLM.llm import _session_headers


def create_agentic_model(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = 0.5,
    timeout_s: float = 120.0,
    thinking: Optional[bool] = None,
) -> OpenAIChatModel:
    s = get_settings()
    api_key = api_key or s.qianwen_api_key
    base_url = base_url or s.model_base_url
    model_name = model_name or s.model_name

    headers = _session_headers(base_url, api_key)
    http_client = (
        httpx.AsyncClient(headers=headers, timeout=timeout_s) if headers else None
    )
    provider = OpenAIProvider(
        base_url=base_url, api_key=api_key, http_client=http_client
    )
    return OpenAIChatModel(
        model_name,
        provider=provider,
        settings=model_settings(model_name, temperature, thinking),
    )


def model_settings(
    model_name: str, temperature: float, thinking: Optional[bool] = None
) -> ModelSettings:
    """thinking=None 时取 FINGENT_AGENTIC_THINKING（默认开，保留推理过程）。

    关闭推理用的是 DeepSeek 的请求字段（实测 `thinking=False` / `reasoning_effort=low`
    在该端点上都不能把推理 token 降到 0），所以只对 deepseek 系列模型加，别的模型不动。
    """
    settings = ModelSettings(temperature=temperature)
    if thinking is None:
        thinking = bool(getattr(get_settings(), "agentic_thinking", True))
    if not thinking and "deepseek" in (model_name or "").lower():
        settings["extra_body"] = {"thinking": {"type": "disabled"}}
    return settings
