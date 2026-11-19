"""API 层的引擎切换：同一个 /chat 接口，按 engine 选执行器，响应协议不变。"""

import pytest
from fastapi.testclient import TestClient

import api_server
from Test.agentic.conftest import SubModel, call, final, scripted, task

ANALYSIS = dict(
    mode="analysis",
    answer="综合偏多。",
    symbol="NVDA",
    final_vote="BUY",
    target_position_pct=0.5,
    confidence=0.7,
    suggestion="分批买入",
)


class StubGraph:
    async def run(
        self, user_input, thread_id=None, user_id=None, agents=None, progress_cb=None
    ):
        return {"input": user_input, "status": "completed", "result": "from-langgraph"}


@pytest.fixture
def client(monkeypatch, make_runner):
    runner = make_runner(
        scripted(call("run_task_graph", tasks=[task("a", "alpha")]), final(**ANALYSIS)),
        SubModel(votes={"alpha": "BUY"}),
    )
    monkeypatch.setattr(api_server, "fin_graph", StubGraph())
    monkeypatch.setattr(api_server, "_agentic_runner", runner)
    return TestClient(api_server.app, client=("127.0.0.1", 50000))


def test_default_engine_is_langgraph(client):
    body = client.post("/api/v1/chat", json={"user_input": "NVDA 估值"}).json()
    assert body["success"] and body["result"] == "from-langgraph"
    assert "engine" not in body


def test_request_can_select_agentic_engine(client):
    body = client.post(
        "/api/v1/chat", json={"user_input": "NVDA 估值", "engine": "agentic"}
    ).json()
    assert body["success"] and body["engine"] == "agentic"
    assert body["status"] == "completed" and body["stock"] == "NVDA"
    assert body["final_decision"]["final_vote"] == "BUY"
    assert body["agent_name"] == "alpha" and body["tool_chain"]
    assert body["route_info"]["source"] == "agentic"


def test_env_default_engine(client, monkeypatch):
    monkeypatch.setattr(api_server.settings, "fingent_engine", "agentic")
    body = client.post("/api/v1/chat", json={"user_input": "NVDA 估值"}).json()
    assert body["engine"] == "agentic"


def test_unknown_engine_is_rejected(client):
    body = client.post(
        "/api/v1/chat", json={"user_input": "hi", "engine": "crewai"}
    ).json()
    assert body["success"] is False and "未知 engine" in body["error"]


def test_resolve_engine():
    assert api_server.resolve_engine(None) == "langgraph"
    assert api_server.resolve_engine(" Agentic ") == "agentic"
    with pytest.raises(ValueError):
        api_server.resolve_engine("x")
