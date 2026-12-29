"""Stores under real conditions: old files, two writers, rows written in the same second."""

import asyncio
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

import Data.memory as M
from LLM.agentic.store import InMemoryMessageStore, SqliteMessageStore
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart
from Sentinel.schemas import Event, HumanConfirmItem, RiskAlert
from Sentinel.store import SentinelStore


# ───────────────────────── Data/memory.py ─────────────────────────


async def _record(mm: M.MemoryManager, decision: str, session: str = "s") -> int:
    return await mm.record_analysis(
        session_id=session,
        stock_symbol="NVDA",
        query="q",
        agent_votes={"morefit": decision},
        final_decision=decision,
        user_id="u",
    )


def _same_second(mm: M.MemoryManager) -> None:
    with sqlite3.connect(mm.db_path) as c:
        c.execute("UPDATE analysis_history SET created_at = '2099-01-01 00:00:00'")


@pytest.mark.parametrize("use_async", [True, False])
async def test_latest_analysis_wins_within_one_second(tmp_db, monkeypatch, use_async):
    """created_at has one-second resolution; feedback must reach the newer answer."""
    if not use_async:
        monkeypatch.setattr(M, "aiosqlite", None)
    mm = M.MemoryManager(tmp_db)
    await _record(mm, "BUY")
    second = await _record(mm, "SELL")
    _same_second(mm)

    record = await mm.get_analysis_record("s", "NVDA")
    assert record is not None and record.id == second
    recent = await mm.get_recent_analyses("u")
    assert [r.final_decision for r in recent] == ["SELL", "BUY"]
    last = await mm.get_last_decision_for_stock("u", "NVDA")
    assert last is not None and last.id == second


async def test_concurrent_writes_lose_nothing(tmp_db):
    mm = M.MemoryManager(tmp_db)
    ids = await asyncio.gather(*(_record(mm, "BUY", f"s{i}") for i in range(20)))
    assert len(set(ids)) == 20
    await asyncio.gather(*(mm.adjust_weight("morefit", 0.01, "u") for _ in range(10)))
    weights = await mm.get_agent_weights("u", ["morefit"])
    assert weights["morefit"] == pytest.approx(1.1)
    await asyncio.gather(
        *(mm.add_or_update_rule("少用形容词", "morefit", "u") for _ in range(8))
    )
    rules = await mm.get_rules("u", min_trigger_count=1)
    assert [r.trigger_count for r in rules] == [8]


def _v2_database(path: str) -> None:
    """A database from before names were unified and before verify_attempts existed."""
    M.MemoryManager(path)
    with sqlite3.connect(path) as c:
        c.execute("ALTER TABLE analysis_history DROP COLUMN verify_attempts")
        c.execute("PRAGMA user_version = 2")


def test_upgrade_keeps_learned_weights_and_rules(tmp_db):
    _v2_database(tmp_db)
    with sqlite3.connect(tmp_db) as c:
        c.executemany(
            "INSERT INTO agent_stats (agent_name, user_id, total_calls, agrees, current_weight) "
            "VALUES (?, ?, ?, ?, ?)",
            [
                ("RiskManager", "u", 4, 3, 1.2),
                # Both spellings exist: counters add up, the unified row keeps its weight.
                ("TECHNICAL_NERD", "u", 2, 1, 0.5),
                ("technical-nerd", "u", 3, 2, 0.9),
            ],
        )
        c.execute(
            "INSERT INTO user_rules (user_id, agent_name, rule_text) VALUES ('u', 'RISK_MANAGER', '止损写清楚')"
        )
    mm = M.MemoryManager(tmp_db)
    with sqlite3.connect(tmp_db) as c:
        rows = c.execute(
            "SELECT agent_name, total_calls, agrees, current_weight FROM agent_stats ORDER BY 1"
        ).fetchall()
    assert rows == [("risk-manager", 4, 3, 1.2), ("technical-nerd", 5, 3, 0.9)]
    rules = asyncio.run(mm.get_rules("u", "risk-manager", min_trigger_count=1))
    assert [r.rule_text for r in rules] == ["止损写清楚"]


def test_interrupted_upgrade_can_continue(tmp_db, monkeypatch):
    """The version number may only move after its own step is done."""
    _v2_database(tmp_db)

    class Interrupted(Exception):
        pass

    real = sqlite3.connect

    class Conn(sqlite3.Connection):
        def execute(self, sql, *args):
            if "ADD COLUMN verify_attempts" in sql:
                raise Interrupted
            return super().execute(sql, *args)

    monkeypatch.setattr(M.sqlite3, "connect", lambda p: real(p, factory=Conn))
    mm = M.MemoryManager.__new__(M.MemoryManager)
    mm.db_path = tmp_db
    conn = mm._connection()
    with pytest.raises(Interrupted):
        mm._migrate(conn)
    conn.commit()  # what an autocommitting step before the failure leaves behind
    conn.close()
    monkeypatch.undo()

    M.MemoryManager(tmp_db)
    with sqlite3.connect(tmp_db) as c:
        columns = {r[1] for r in c.execute("PRAGMA table_info(analysis_history)")}
    assert "verify_attempts" in columns


# ───────────────────────── Sentinel/store.py ─────────────────────────


def _event() -> Event:
    return Event(
        event_id="evt_1",
        event_type="price_volume_anomaly",
        symbol="NVDA",
        title="t",
        summary="s",
        occurred_at="2024-04-10T20:35:00+08:00",
        detected_at="2024-04-10T20:36:00+08:00",
        raw_data={"trading_day": "2024-04-10"},
    )


def _alert(text: str = "first") -> RiskAlert:
    return RiskAlert(
        alert_id="alt_1",
        event_id="evt_1",
        symbol="NVDA",
        title="t",
        risk_level="HIGH",
        confidence=0.8,
        created_at="2024-04-10T20:37:00+08:00",
        affected_holdings=[],
        impact_analysis=text,
        action_recommendations=[],
        human_confirm_items=[
            HumanConfirmItem(id="hc_1", reason_type="high_risk", text="核实公告")
        ],
    )


@pytest.fixture
def alerts(tmp_path):
    store = SentinelStore(tmp_path / "sentinel.db")
    store.save_event(_event())
    store.save_alert(_alert())
    return store


def test_rerun_is_kept_when_a_review_lands_in_between(alerts, monkeypatch):
    """A person confirms after the rerun looked at the alert and before it writes."""
    look = alerts.get_alert

    def confirm_after_looking(alert_id):
        found = look(alert_id)
        monkeypatch.setattr(alerts, "get_alert", look)
        alerts.confirm_alert("alt_1", checked_item_ids=["hc_1"], note="已核实")
        return found

    monkeypatch.setattr(alerts, "get_alert", confirm_after_looking)
    stored = alerts.replace_pending_alert(_alert("second"))

    assert stored.alert_id == "alt_1_2"
    kept, rerun = alerts.get_alert("alt_1"), alerts.get_alert("alt_1_2")
    assert kept.status == "confirmed" and kept.impact_analysis == "first"
    assert rerun is not None and rerun.impact_analysis == "second"


def test_two_reviews_at_once_leave_one_consistent_record(alerts):
    with ThreadPoolExecutor(8) as pool:
        jobs = [
            pool.submit(alerts.confirm_alert, "alt_1", note=f"c{i}")
            if i % 2
            else pool.submit(alerts.ignore_alert, "alt_1", reason=f"r{i}")
            for i in range(16)
        ]
        for job in jobs:
            job.result()
    with sqlite3.connect(alerts.path) as c:
        status, payload = c.execute("SELECT status, payload FROM alerts").fetchone()
    saved = json.loads(payload)
    assert status == saved["status"] == saved["resolution"]["action"]


def test_sentinel_opens_a_version_1_file(tmp_path):
    """Version 1 had no run table; its alerts must survive the upgrade."""
    path = tmp_path / "old.db"
    old = SentinelStore(path)
    old.save_event(_event())
    old.save_alert(_alert())
    with sqlite3.connect(path) as c:
        c.execute("DROP TABLE sentinel_runs")
        c.execute("PRAGMA user_version = 1")
    store = SentinelStore(path)
    assert store.start_run("r1", mode="live")["status"] == "running"
    assert store.get_alert("alt_1") is not None


# ───────────────────────── LLM/agentic/store.py ─────────────────────────


def _turn(text: str) -> list:
    return [
        ModelRequest(parts=[UserPromptPart(text)]),
        ModelResponse(parts=[TextPart(f"re: {text}")]),
    ]


def _prompts(messages) -> list[str]:
    return [m.parts[0].content for m in messages if m.kind == "request"]


@pytest.mark.parametrize("kind", ["sqlite", "memory"])
async def test_conversations_are_separate_and_bounded(tmp_path, kind):
    store = (
        SqliteMessageStore(str(tmp_path / "a.db"), max_runs=2)
        if kind == "sqlite"
        else InMemoryMessageStore(max_runs=2)
    )
    for i in range(3):
        await store.append("t", _turn(f"q{i}"), scope="alice")
    await store.append("t", _turn("other"), scope="bob")
    assert _prompts(await store.load("t", scope="alice")) == ["q1", "q2"]
    assert _prompts(await store.load("t", scope="bob")) == ["other"]
    await store.clear("t", scope="alice")
    assert await store.load("t", scope="alice") == []
    assert await store.load("t", scope="bob") != []


async def test_parallel_turns_are_all_saved(tmp_path):
    path = str(tmp_path / "a.db")
    await asyncio.gather(
        *(SqliteMessageStore(path).append(f"t{i}", _turn("q")) for i in range(12))
    )
    store = SqliteMessageStore(path)
    assert all([len(await store.load(f"t{i}")) == 2 for i in range(12)])


async def test_unreadable_turn_does_not_block_the_conversation(tmp_path):
    """A row from another library version is skipped; otherwise every later question fails."""
    store = SqliteMessageStore(str(tmp_path / "a.db"))
    await store.append("t", _turn("old"))
    with sqlite3.connect(store.db_path) as c:
        c.execute("UPDATE agentic_runs SET messages = ?", (b'[{"kind": "retired"}]',))
    await store.append("t", _turn("new"))
    assert _prompts(await store.load("t")) == ["new"]
