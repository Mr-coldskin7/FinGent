"""HTTP behaviour the other API tests leave out: access, error codes, streams, stored reports."""

import json

import pytest
from fastapi.testclient import TestClient

import api_server
from api_auth import is_public

LOCAL = ("127.0.0.1", 50000)


@pytest.fixture
def client():
    return TestClient(api_server.app, client=LOCAL)


def events(text: str) -> list[tuple[str, dict]]:
    blocks = text.replace("\r\n", "\n").split("\n\n")
    return [
        (b.split("event: ")[1].split("\n")[0], json.loads(b.split("data: ")[1]))
        for b in blocks
        if "data: " in b
    ]


# ───────────────────────── access ─────────────────────────


def _routes() -> list[tuple[str, str]]:
    return sorted(
        (method, path.replace("{", "").replace("}", ""))
        for path, methods in api_server.app.openapi()["paths"].items()
        if path.startswith("/api/v1/")
        for method in methods
    )


def test_every_route_is_closed_to_other_machines_unless_listed(monkeypatch):
    """A new router cannot be exposed by accident."""
    monkeypatch.setattr(api_server.settings, "api_token", "")
    remote = TestClient(api_server.app, client=("203.0.113.9", 50000))
    routes = _routes()
    assert len(routes) > 40
    opened = {r for r in routes if is_public(r[0], r[1])}
    for method, path in routes:
        if (method, path) not in opened:
            assert remote.request(method.upper(), path).status_code == 403, path
    # Read-only, no user data, no model calls.
    assert {p for _, p in opened} == {
        "/api/v1/market",
        "/api/v1/macro/overview",
        "/api/v1/macro/series/indicator_id",
        "/api/v1/macro/calendar",
        "/api/v1/backtest-chart",
        "/api/v1/eval/runs",
        "/api/v1/eval/runs/run_id",
        "/api/v1/eval/runs/run_id/trace",
        "/api/v1/eval/runs/run_id/log",
        "/api/v1/eval/runs/run_id/report-md",
    }
    assert {m for m, _ in opened} == {"get"}


def test_model_key_is_never_sent_back(client, monkeypatch):
    from config import ModelConfig

    config = ModelConfig(api_key="sk-abcdefghijklmnop")
    monkeypatch.setattr(api_server, "get_model_config", lambda: config)
    r = client.get("/api/v1/model/config")
    assert r.status_code == 200 and "abcdefghijkl" not in r.text


# ───────────────────────── chat stream ─────────────────────────


def _engine(monkeypatch, run):
    class Engine:
        async def run(self, *args, **kwargs):
            return await run(kwargs)

    async def pick(_):
        return Engine()

    monkeypatch.setattr(api_server, "pick_runner", pick)


def test_stream_ends_with_an_error_event_when_the_engine_fails(client, monkeypatch):
    async def run(kwargs):
        await kwargs["progress_cb"]({"stage": "routed", "mode": "single"})
        raise RuntimeError("model unreachable")

    _engine(monkeypatch, run)
    r = client.post("/api/v1/chat-stream", json={"user_input": "NVDA"})
    got = events(r.text)
    assert [e for e, _ in got] == ["progress", "error"]
    assert "model unreachable" in got[-1][1]["error"]


def test_stream_reports_a_timeout_as_an_error_event(client, monkeypatch):
    async def run(kwargs):
        raise TimeoutError

    _engine(monkeypatch, run)
    r = client.post("/api/v1/chat-stream", json={"user_input": "NVDA"})
    [(name, data)] = events(r.text)
    assert name == "error" and "超时" in data["error"]


def test_engine_status_error_is_not_sent_as_a_result(client, monkeypatch):
    async def run(kwargs):
        return {"status": "error", "result": "没有可用角色"}

    _engine(monkeypatch, run)
    r = client.post("/api/v1/chat-stream", json={"user_input": "NVDA"})
    assert events(r.text) == [("error", {"error": "没有可用角色"})]


@pytest.mark.parametrize("path", ["/api/v1/chat", "/api/v1/chat-stream"])
def test_missing_body_fields_are_422(client, path):
    assert client.post(path, json={}).status_code == 422


# ───────────────────────── backtest ─────────────────────────


def test_too_many_backtests_is_an_error_event_not_a_crash(client, monkeypatch):
    def full(_):
        raise ValueError("同时进行的回测太多")

    monkeypatch.setattr(api_server, "get_or_create_session", full)
    body = {"symbol": "NVDA", "start_date": "2024-01-02", "end_date": "2024-02-01"}
    r = client.post("/api/v1/backtest-stream", json=body)
    assert events(r.text) == [("error", {"error": "同时进行的回测太多"})]


def test_cancelling_an_unknown_backtest_says_so(client):
    r = client.post("/api/v1/backtest-cancel", json={"session_id": "nope"})
    assert r.status_code == 200 and r.json()["success"] is False


# ───────────────────────── stored evaluation reports ─────────────────────────


@pytest.fixture
def runs(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    run = root / "20260101_120000"
    run.mkdir(parents=True)
    (run / "report.json").write_text(json.dumps({"k": 2, "cases": []}))
    (run / "run_log.jsonl").write_text(
        '{"level": "INFO", "event": "run_start"}\nbroken\n{"level": "ERROR", "event": "run_end"}\n'
    )
    # What the new agent evaluation writes: must not be mistaken for a reliability run.
    (root / "agent" / "20260101_120000").mkdir(parents=True)
    broken = root / "20260102_120000"
    broken.mkdir()
    (broken / "report.json").write_text("{")
    (tmp_path / "20260103_120000").mkdir()
    monkeypatch.setattr(api_server, "_EVAL_RUNS_DIR", root)
    return root


def test_eval_runs_skip_damaged_reports(client, runs):
    body = client.get("/api/v1/eval/runs").json()
    assert [r["run_id"] for r in body["runs"]] == ["20260101_120000"]


def test_eval_log_filters_and_counts_bad_lines(client, runs):
    base = "/api/v1/eval/runs/20260101_120000"
    body = client.get(f"{base}/log", params={"level": "error"}).json()
    assert body["skipped_lines"] == 1
    assert [r["event"] for r in body["rows"]] == ["run_end"]
    assert client.get(f"{base}/report-md").json()["available"] is False
    assert client.get(f"{base}/trace").status_code == 404


@pytest.mark.parametrize(
    "run_id,status",
    [("latest", 400), ("agent", 400), ("20260103_120000", 404), ("..%2F..", 404)],
)
def test_eval_run_id_cannot_leave_the_folder(client, runs, run_id, status):
    assert client.get(f"/api/v1/eval/runs/{run_id}").status_code == status


# ───────────────────────── alerts ─────────────────────────


@pytest.mark.parametrize("action", ["confirm", "ignore"])
def test_alert_actions_reject_bad_input(client, action):
    assert client.post(f"/api/v1/alerts/none/{action}", json={}).status_code == 404
    bad = {"checked_item_ids": "hc_1", "reason": ["x"]}
    assert client.post(f"/api/v1/alerts/none/{action}", json=bad).status_code == 422


@pytest.mark.parametrize(
    "query", [{"risk_level": "EXTREME"}, {"status": "open"}, {"limit": 0}]
)
def test_alert_list_rejects_unknown_filters(client, query):
    assert client.get("/api/v1/alerts", params=query).status_code == 422


def test_model_builds_without_a_key(monkeypatch):
    """A fresh clone has no key; the server must start so that one can be entered."""
    from LLM import llm

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(llm.get_settings(), "qianwen_api_key", "")
    assert llm.create_chat_model(base_url="http://127.0.0.1:9/v1")
