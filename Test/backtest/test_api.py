"""HTTP surface: both modes, defaults for old clients, cancel, chart path."""

import json

import pytest
from fastapi.testclient import TestClient

import api_server
from Test.backtest.fakes import facts, market, model_factory
from Trade import runner

SOURCES = runner.Sources(market(), facts, model_factory())
WINDOW = {"symbol": "AAPL", "start": "2024-03-01", "end": "2024-05-31"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api_server.settings, "api_token", "")
    monkeypatch.setenv("BACKTEST_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(runner, "AUDIT_DIR", tmp_path)
    monkeypatch.setattr(runner, "Sources", lambda: SOURCES)
    return TestClient(api_server.app, client=("127.0.0.1", 50000))


def _events(response):
    out, name = [], None
    for line in response.text.splitlines():
        if line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:") and name != "ping":
            out.append((name, json.loads(line[5:])))
    return out


def test_strategy_stream(client):
    body = {
        **WINDOW,
        "mode": "strategy",
        "strategy": "ma_cross",
        "params": {"fast": 5, "slow": 20},
        "split": "holdout",
        "session_id": "s1",
    }
    events = _events(client.post("/api/v1/backtest-stream", json=body))
    names = [n for n, _ in events]
    assert names[0] == "start" and names[-1] == "final_result"
    result = events[-1][1]
    assert names.count("daily_update") == result["total_days"]
    assert [s["key"] for s in result["segments"]] == ["in_sample", "out_of_sample"]
    assert set(result["benchmarks"]) == {"buy_and_hold", "market"}
    assert result["strategy"]["params"] == {"fast": 5, "slow": 20}
    # Names the existing result cards read.
    for key in ("total_return_pct", "sharpe_ratio", "max_drawdown_pct", "total_trades"):
        assert key in result


def test_walk_forward_stream(client):
    body = {
        "symbol": "AAPL",
        "start": "2023-06-01",
        "end": "2024-11-29",
        "mode": "strategy",
        "strategy": "momentum",
        "split": "walk_forward",
        "folds": 3,
    }
    result = _events(client.post("/api/v1/backtest-stream", json=body))[-1][1]
    folds = result["walk_forward"]["folds"]
    assert len(folds) == 3
    for fold in folds:
        assert fold["train"]["end"] < fold["test"]["start"]
    assert result["period"]["start"] == folds[0]["test"]["start"]


def test_old_client_body_still_runs_the_agent_mode(client):
    old = {
        **WINDOW,
        "initial_cash": 10000,
        "commission": 0.001,
        "slippage": 0.0005,
        "min_confidence": 0.0,
        "rebalance_threshold": 0.02,
        "temperature": 0.0,
        "session_id": "old",
        "interval": "weekly",
    }
    events = _events(client.post("/api/v1/backtest-stream", json=old))
    assert events[0][1]["estimate"]["decision_dates"] > 0
    name, result = events[-1]
    assert name == "final_result", result
    assert result["mode"] == "agent"
    assert result["agent"]["roles"] == ["technical-nerd", "morefit"]
    assert result["segments"][0]["key"] == "contaminated"
    signals = [d["signal"] for n, d in events if n == "daily_update" and "signal" in d]
    assert signals and all(0 <= s["confidence"] <= 1 for s in signals)


def test_sync_endpoint_and_errors(client):
    ok = client.post("/api/v1/backtest", json={**WINDOW, "mode": "strategy"}).json()
    assert ok["success"] and ok["result"]["mode"] == "strategy"
    for bad in (
        {"mode": "code"},
        {"mode": "strategy", "strategy": "import os"},
        {"mode": "strategy", "params": {"fast": 1e9}},
        {"audit_path": "../../etc/passwd"},
        {"interval": "hourly"},
        {"symbol": "ZZZZ", "mode": "strategy"},
    ):
        got = client.post("/api/v1/backtest", json={**WINDOW, **bad}).json()
        assert got["success"] is False and got["error"], bad


def test_options(client):
    data = client.get("/api/v1/backtest-options").json()
    assert "ma_cross" in [s["name"] for s in data["strategies"]]
    names = [a["name"] for a in data["agents"]]
    assert "technical-nerd" in names and "sentiment-analyzer" not in names


def test_cancel_only_touches_the_named_session(client):
    mine = api_server.BacktestSession("mine")
    other = api_server.BacktestSession("other")
    api_server.backtest_sessions.update(mine=mine, other=other)
    try:
        assert not client.post("/api/v1/backtest-cancel", json={}).json()["success"]
        r = client.post("/api/v1/backtest-cancel", json={"session_id": "mine"}).json()
        assert r["success"] and mine.cancelled and not other.cancelled
    finally:
        api_server.backtest_sessions.clear()


def test_chart_reads_only_audit_files(client, tmp_path):
    client.post("/api/v1/backtest", json={**WINDOW, "mode": "strategy"})
    chart = client.get("/api/v1/backtest-chart").json()
    assert chart["success"] and chart["data"]["candles"]
    outside = client.get("/api/v1/backtest-chart", params={"audit_path": "/etc/passwd"})
    assert outside.json()["success"] is False
