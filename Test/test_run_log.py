"""Saved runs: every step kept, only for the owner, only when wanted; checkpoints on disk."""

import asyncio
from typing import Any, TypedDict, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.graph import END, START, StateGraph

from Data import history
from LLM import run_log
from LLM.run_log import RunLog
from LLM.sqlite_checkpoints import LocalSaver
from routers.runs import router


@pytest.fixture(autouse=True)
def database(tmp_path, monkeypatch):
    monkeypatch.setenv("FINGENT_DATABASE_URL", f"sqlite:///{tmp_path}/h.db")
    monkeypatch.setenv("FINGENT_SENTINEL_DB", str(tmp_path / "s.db"))


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def play(log: RunLog) -> None:
    end = {"kind": "tool_end", "agent": "morefit", "duration_ms": 80}
    for step in (
        {"kind": "stage", "stage": "route", "reason": "指定了股票"},
        {"kind": "stage", "stage": "agent_start", "agent": "morefit"},
        {"kind": "reasoning", "agent": "morefit", "text": "先看"},
        {"kind": "reasoning", "agent": "morefit", "text": "价格 /Users/me/x"},
        {"kind": "tool_start", "agent": "morefit", "tool": "price", "input": "NVDA"},
        {"kind": "tool_start", "agent": "morefit", "tool": "read_file", "input": "x"},
        {**end, "tool": "price", "output": "100"},
        {"kind": "agent_report", "agent": "morefit", "vote": "BUY", "reason": "便宜"},
        {"kind": "stage", "stage": "agent_done", "agent": "morefit", "vote": "BUY"},
        {"kind": "something new"},
    ):
        log.add({"t_ms": 0, "at": "2026-12-31T00:00:00+00:00", **step})
    log.finish("done", "买入", thread_id="t1")


def test_a_run_can_be_read_back_by_its_owner_only(client):
    log = RunLog("chat", "NVDA 怎么样", "a")
    play(log)
    asyncio.run(log.keep())

    [row] = client.get("/api/v1/runs", params={"user_id": "a"}).json()["runs"]
    assert (row["title"], row["status"], row["tools"]) == ("NVDA 怎么样", "done", 1)
    assert row["agents"][0]["vote"] == "BUY" and row["thread_id"] == "t1"

    url = f"/api/v1/runs/{row['id']}"
    steps = client.get(url, params={"user_id": "a"}).json()["steps"]
    kinds = [s["kind"] for s in steps]
    assert kinds == ["stage", "start", "thought", "tool", "report"]
    assert steps[2]["text"].startswith("先看价格") and "/Users" not in steps[2]["text"]
    assert (steps[3]["input"], steps[3]["text"], steps[3]["ms"]) == ("NVDA", "100", 80)

    assert client.get(url, params={"user_id": "b"}).status_code == 404
    assert client.delete(url, params={"user_id": "b"}).status_code == 404
    assert client.delete(url, params={"user_id": "a"}).status_code == 200
    assert client.get("/api/v1/runs", params={"user_id": "a"}).json()["runs"] == []


def test_only_the_newest_are_kept_and_all_can_be_deleted(client, monkeypatch):
    monkeypatch.setattr(run_log, "KEEP", 2)
    logs = [RunLog("chat", str(i), "a") for i in range(3)]
    for i, log in enumerate(logs):
        log.id = f"run_{i}"
        asyncio.run(log.keep())
    rows = client.get("/api/v1/runs", params={"user_id": "a"}).json()["runs"]
    assert {r["title"] for r in rows} == {"1", "2"} and rows[0]["status"] == "stopped"
    client.delete("/api/v1/runs", params={"user_id": "a"})
    assert client.get("/api/v1/runs", params={"user_id": "a"}).json()["runs"] == []


def test_nothing_is_saved_when_switched_off():
    from Sentinel.mine import MineStore

    assert run_log.wanted()
    MineStore("").prefer({"save_runs": False})
    assert not run_log.wanted()
    log = RunLog("chat", "q", "a", save=False)
    play(log)
    asyncio.run(log.keep())
    assert log.steps == [] and history.get_history().list(run_log.KIND, "a") == []


class State(TypedDict):
    n: int


def test_checkpoints_survive_a_restart_and_can_be_deleted(tmp_path):
    def graph(saver: LocalSaver) -> Any:
        def add(state: State) -> dict[str, int]:
            return {"n": state["n"] + 1}

        g = StateGraph(cast(Any, State))
        g.add_node("add", cast(Any, add))
        g.add_edge(START, "add")
        g.add_edge("add", END)
        return g.compile(checkpointer=saver)

    path = tmp_path / "c.db"
    config = {"configurable": {"thread_id": "chat_1"}}
    first = LocalSaver(path)
    asyncio.run(graph(first).ainvoke({"n": 1}, config))
    first.conn.close()

    again = LocalSaver(path)
    state = asyncio.run(graph(again).aget_state(config))
    assert state.values == {"n": 2}
    asyncio.run(
        graph(again).ainvoke({"n": 1}, {"configurable": {"thread_id": "chat_10"}})
    )
    again.forget("chat_1")
    assert asyncio.run(graph(again).aget_state(config)).values == {}
    other = {"configurable": {"thread_id": "chat_10"}}
    assert asyncio.run(graph(again).aget_state(other)).values == {"n": 2}
    again.trim(0)
    assert asyncio.run(graph(again).aget_state(other)).values == {}
