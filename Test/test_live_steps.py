"""What the page sees while roles work, and the language they answer in."""

import asyncio
import json

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from LLM.language import language_note, set_language
from Risk.desk import live_message
from Risk.transcript import Recorder, ToolRecorder, agent_scope, listen


def test_thoughts_are_shown_but_not_recorded():
    seen = []

    async def run():
        with listen(seen.append):
            rec = Recorder()
        hook = ToolRecorder(rec)
        calls = [{"name": "get_stock_price", "args": {}, "id": "1"}]
        with agent_scope("morefit"):
            await hook.on_chat_model_start({}, [], run_id=None)  # pyright: ignore[reportArgumentType]  unused here
            for m in (
                AIMessage("先看 /Users/me/x 的价格", tool_calls=calls),
                AIMessage('{"vote": "BUY"}'),
            ):
                await hook.on_llm_end(
                    LLMResult(generations=[[ChatGeneration(message=m)]]),
                    run_id=None,  # pyright: ignore[reportArgumentType]  unused here
                )
        return rec

    rec = asyncio.run(run())
    shown = [live_message(s) for s in seen]
    assert [m and m["type"] for m in shown] == ["thinking", "thought"]
    assert shown[1] and "/Users/me" not in shown[1]["text"]
    assert rec.steps == []


def test_reasoning_is_streamed_in_whole_phrases():
    from uuid import uuid4

    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    seen = []

    async def run():
        with listen(seen.append):
            hook = ToolRecorder(Recorder())
        assert hook.wants_tokens and not ToolRecorder(Recorder()).wants_tokens
        call = uuid4()
        for part in (
            "先确认价格数据是否完整，再看过去二十个交易日的波动。文件在 /Users/me/se",
            "cret/key 里",
        ):
            chunk = ChatGenerationChunk(
                message=AIMessageChunk(
                    content="", additional_kwargs={"reasoning_content": part}
                )
            )
            await hook.on_llm_new_token("", chunk=chunk, run_id=call)
        final = ChatGeneration(message=AIMessage("{}"))
        await hook.on_llm_end(LLMResult(generations=[[final]]), run_id=call)

    asyncio.run(run())
    texts = [(live_message(s) or {})["text"] for s in seen]
    assert len(texts) >= 2
    assert "me/se" not in "".join(texts) and "cret" not in "".join(texts)


def test_reasoning_survives_the_openai_adapter():
    from LLM.llm import create_chat_model

    model = create_chat_model(api_key="k", base_url="http://x/v1", model_name="m")
    chunk = model._convert_chunk_to_generation_chunk(
        {"choices": [{"delta": {"role": "assistant", "reasoning_content": "想"}}]},
        AIMessage,
        None,
    )
    assert chunk and chunk.message.additional_kwargs["reasoning_content"] == "想"


def test_language_header():
    set_language("en-GB,en;q=0.9")
    assert "in English" in language_note()
    set_language("fr")
    assert language_note() == ""
    set_language(None)


def test_chat_stream_sends_steps(monkeypatch):
    import api_server
    from fastapi.testclient import TestClient
    from LLM.language import language
    from Risk.transcript import bind_recorder, record

    class Fake:
        async def run(self, *a, **kw):
            with bind_recorder(Recorder()):
                record("tool_start", agent="morefit", tool="get_stock_price", input="x")
                record("stage", stage="voting")
            return {"result": language(), "status": "completed"}

    async def runner(_):
        return Fake()

    monkeypatch.setattr(api_server, "pick_runner", runner)
    client = TestClient(api_server.app, client=("127.0.0.1", 50000))
    text = client.post(
        "/api/v1/chat-stream",
        json={"user_input": "hi"},
        headers={"Accept-Language": "en"},
    ).text
    events = [
        (b.split("event: ")[1].split()[0], json.loads(b.split("data: ")[1]))
        for b in text.replace("\r\n", "\n").split("\n\n")
        if "data: " in b
    ]
    assert [e for e, _ in events] == ["step", "result"]
    assert events[0][1]["title"] == "检索行情"
    assert events[1][1]["result"] == "en"
