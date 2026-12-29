"""/api/v1/chat risk inputs: pass-through, engine rule and validation."""

import pytest
from fastapi.testclient import TestClient

import api_server


class StubGraph:
    def __init__(self):
        self.kwargs: dict = {}

    async def run(self, user_input, thread_id, **kwargs):
        self.kwargs = kwargs
        return {
            "input": user_input,
            "status": "completed",
            "risk_alert": {"risk_level": "HIGH"},
            "transcript": [{"seq": 1}],
        }


@pytest.fixture
def client(monkeypatch):
    stub = StubGraph()
    monkeypatch.setattr(api_server, "fin_graph", stub)
    c = TestClient(api_server.app, client=("127.0.0.1", 50000))
    return c, stub


BODY = {
    "event": {"event_id": "e1", "symbol": "NVDA", "text": "公告"},
    "portfolios": [
        {"portfolio_id": "p", "holdings": [{"symbol": "NVDA", "weight": 0.1}]}
    ],
}


def test_event_reaches_langgraph_and_alert_comes_back(client):
    c, stub = client
    r = c.post("/api/v1/chat", json=BODY).json()
    assert r["success"] and r["risk_alert"]["risk_level"] == "HIGH"
    assert r["transcript"] == [{"seq": 1}]
    assert stub.kwargs["event"].event_id == "e1"
    assert stub.kwargs["portfolios"][0].holdings[0].symbol == "NVDA"


def test_agentic_engine_is_refused_for_risk_inputs(client):
    c, _ = client
    r = c.post("/api/v1/chat", json={**BODY, "engine": "agentic"}).json()
    assert r["success"] is False and "langgraph" in r["error"]


def test_plain_chat_sends_no_risk_arguments(client):
    c, stub = client
    c.post("/api/v1/chat", json={"user_input": "你好", "engine": "langgraph"})
    assert "event" not in stub.kwargs


def test_empty_request_is_rejected(client):
    c, _ = client
    assert c.post("/api/v1/chat", json={}).status_code == 422


def test_risk_analyze_takes_the_contract_input(client):
    c, stub = client
    r = c.post(
        "/api/v1/risk/analyze",
        json={"portfolios": BODY["portfolios"], "events": [BODY["event"], "纯文本"]},
    ).json()
    assert r["success"] and len(r["alerts"]) == 2 and r["failed"] == []
    assert stub.kwargs["alert_seq"] == 1
    assert c.post("/api/v1/risk/analyze", json={"events": []}).status_code == 422


@pytest.mark.parametrize(
    "flow",
    [
        {"nodes": []},
        {"nodes": ["a", "a"]},
        {"nodes": ["a"], "edges": [["a", "b"]]},
        {"nodes": ["a"], "edges": [["a", "a"]]},
        {"nodes": ["a", "b", "c"], "edges": [["a", "b"], ["b", "c"], ["c", "a"]]},
        {"nodes": list("abcdef"), "edges": [list(p) for p in zip("abcde", "bcdef")]},
        {"nodes": list("abcdefghijk")},
    ],
)
def test_bad_workflow_is_rejected(client, flow):
    c, _ = client
    assert c.post("/api/v1/chat", json={**BODY, "workflow": flow}).status_code == 422


def test_workflow_is_passed_through(client):
    c, stub = client
    flow = {"nodes": ["a", "b"], "edges": [["a", "b"], ["a", "b"]]}
    c.post("/api/v1/chat", json={"user_input": "x", "workflow": flow})
    assert stub.kwargs["workflow"].edges == [("a", "b")]
