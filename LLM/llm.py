"""
统一 LLM 工厂 — 所有 ChatOpenAI 实例的构造入口。

职责：
1. 从 Settings 读取 api_key / base_url / model_name，避免各处散落 os.getenv；
2. 针对 opencode zen / Console Go 端点自动注入 `x-opencode-session` header
   （官方要求：缺少该 header 会报 MissingSessionID / 无法高效路由）；
3. session 值来源：FINGENT_OPENCODE_SESSION 环境变量，缺省为进程级稳定 UUID
   （每个进程一个稳定会话即可满足 prompt 缓存优化要求）。
"""

import os
import uuid
from typing import Any, Dict, Optional

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from config import get_settings

# 进程级稳定会话 ID（OpenCode Go 要求每个会话一个稳定 ID 以便路由/缓存）
_PROCESS_SESSION = os.getenv("FINGENT_OPENCODE_SESSION") or str(uuid.uuid4())


def _session_headers(base_url: str, api_key: str) -> Optional[Dict[str, str]]:
    """opencode zen 端点自动附加 x-opencode-session；其他端点不加。"""
    if "opencode" in (base_url or "").lower():
        return {"x-opencode-session": _PROCESS_SESSION}
    return None


def _reasoning(raw: Any) -> str:
    """Reasoning text of a message or delta; providers use one of these two names."""
    raw = raw or {}
    return str(raw.get("reasoning_content") or raw.get("reasoning") or "")


class ReasoningChatOpenAI(ChatOpenAI):
    """ChatOpenAI that keeps the reasoning text, which the base class drops.

    It lands in `additional_kwargs["reasoning_content"]` and is never sent back to the model.
    Calls are streamed only when a callback asks for it, so evals and backtests stay unchanged.
    """

    def _should_stream(
        self, *, async_api: bool, run_manager: Any = None, **kwargs: Any
    ) -> bool:
        handlers = getattr(run_manager, "handlers", None) or []
        if (
            async_api
            and not self.disable_streaming
            and "response_format" not in kwargs
            and any(getattr(h, "wants_tokens", False) for h in handlers)
        ):
            return True
        return super()._should_stream(
            async_api=async_api, run_manager=run_manager, **kwargs
        )

    def _convert_chunk_to_generation_chunk(
        self, chunk: dict, *args: Any, **kwargs: Any
    ) -> Optional[ChatGenerationChunk]:
        out = super()._convert_chunk_to_generation_chunk(chunk, *args, **kwargs)
        choices = chunk.get("choices") or []
        if out and choices and (text := _reasoning(choices[0].get("delta"))):
            out.message.additional_kwargs["reasoning_content"] = text
        return out

    def _create_chat_result(
        self, response: Any, *args: Any, **kwargs: Any
    ) -> ChatResult:
        result = super()._create_chat_result(response, *args, **kwargs)
        raw = response if isinstance(response, dict) else response.model_dump()
        for choice, gen in zip(raw.get("choices") or [], result.generations):
            text = _reasoning(choice.get("message"))
            if text and isinstance(gen.message, AIMessage):
                gen.message.additional_kwargs["reasoning_content"] = text
        return result


def create_chat_model(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = 0.5,
    **kwargs: Any,
) -> ChatOpenAI:
    """构造 ChatOpenAI。缺省参数取自 Settings（.env）。"""
    s = get_settings()
    api_key = api_key or s.qianwen_api_key
    base_url = base_url or s.model_base_url
    model_name = model_name or s.model_name

    headers = _session_headers(base_url, api_key)
    if headers:
        kwargs["default_headers"] = headers

    return ReasoningChatOpenAI(
        # The client refuses to build without a key, and the server builds one at start-up.
        # With a placeholder a fresh install starts, and the key can be entered on the settings page.
        api_key=SecretStr(api_key or os.getenv("OPENAI_API_KEY") or "not-configured"),
        base_url=base_url,
        model=model_name,
        temperature=temperature,
        **kwargs,
    )
