"""Offline tests. All bridge subprocesses operate on synthetic local state."""

import json
import time
from pathlib import Path
from typing import Any

import pytest

import config
from scripts.audit_release_replay import scan
from scripts.wechat_ilink import demo_alert, lock_driver, poll_once, push_test, status
from Sentinel.export_replay import audit_replay_payload
from Sentinel.ilink_bridge import (
    CONTEXT_TTL,
    REFRESH,
    build_ilink_text,
    ilink_paths,
    inspect_ilink_state,
    send_ilink_proactive,
)
from Sentinel.notifier import notify_alert
from Sentinel.store import SentinelStore

FAKE = r"""
import os, sys, json, time
from pathlib import Path
data = Path(os.environ['ILINK_DATA_DIR'])
assert data.is_absolute() and os.environ['PYTHONUTF8']=='1'
args = sys.argv[1:]
with (data/'calls').open('a', encoding='utf-8') as f:
    f.write(json.dumps([args,sys.stdin.read()])+'\n')
if (data/'sleep').exists():
    time.sleep(10)
if args[0] == 'poll':
    print((data/'batch').read_text())
elif args[0] == 'commit':
    print('COMMIT_OK')
elif args[0] == 'health':
    print('mock-user private-health')
elif (data/'fail').exists() or args[1] == 'bad':
    print('mock-user bot_token=mock-secret context_token=mock-context',data,file=sys.stderr)
    print('mock-user mock-secret mock-context',data)
    sys.exit(1)
else:
    print('SEND_ALREADY_SENT' if (data/'repeat').exists() else 'SEND_OK')
"""


def save(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj), encoding="utf-8")


def calls(data: Path) -> list[tuple[list[str], str]]:
    return [
        (args, body)
        for args, body in map(
            json.loads, (data / "calls").read_text(encoding="utf-8").splitlines()
        )
    ]


@pytest.fixture
def bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    script = tmp_path / "fake_ilink.py"
    script.write_text(FAKE, encoding="utf-8")
    save(tmp_path / "session.json", {"bot_token": "mock-secret"})
    save(tmp_path / "owner.json", {"owner_id": "mock-user"})
    save(
        tmp_path / "contacts.json",
        {"mock-user": {"context_token": "mock-context", "updated_at": time.time()}},
    )
    monkeypatch.setenv("ILINK_BRIDGE_PATH", str(script))
    monkeypatch.setenv("ILINK_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ILINK_HOOK_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("FEISHU_WEBHOOK_URL", "")
    monkeypatch.setenv("WECOM_WEBHOOK_URL", "")
    return script


def test_text(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FINGENT_MONITOR_URL", "http://invalid.example")
    alert = demo_alert()
    alert.title = '<font color="red">风险</font>'
    text = build_ilink_text(alert)
    assert text.startswith("【HIGH 风险预警】NVDA — 风险")
    assert "<" not in text and text.count("- [ ]") == 2
    for item in (
        "pf_tech_growth",
        "14.0%",
        "供应链间接传导",
        "pf_semi_supply",
        "1. ",
        alert.impact_analysis,
        alert.event_id,
        alert.alert_id,
        "https://mr-coldskin7.github.io/FinGent/#/monitor",
    ):
        assert item in text
    monkeypatch.setenv("FINGENT_MONITOR_URL", "https://example.org/monitor")
    assert "https://example.org/monitor" in build_ilink_text(alert)


def test_state_and_legacy_owners(bridge: Path):
    data = bridge.parent
    save(
        data / "owner.json",
        {"owner_ids": ["b", "", "b", "a", None], "owner_id": "mock-user"},
    )
    save(
        data / "contacts.json",
        {"a": {"context_token": "x", "updated_at": "1"}, "b": {"context_token": "y"}},
    )
    state = inspect_ilink_state(data, now_ts=45)
    assert state.logged_in and state.owner_ids == ["b", "a", "mock-user"]
    assert state.ages == {"a": 44, "b": None}
    assert "mock-user" not in repr(state)
    save(data / "owner.json", {"owner_ids": "not-list", "owner_id": "mock-user"})
    assert not inspect_ilink_state(data).owner_ids
    save(data / "session.json", {"bot_token": " "})
    assert not inspect_ilink_state(data).logged_in


@pytest.mark.parametrize("repeat", [True, False])
async def test_stdin_and_idempotency(bridge: Path, repeat: bool):
    data = bridge.parent
    if repeat:
        (data / "repeat").touch()
    alert = demo_alert()
    store = SentinelStore(data / "db")
    logs = await notify_alert(
        alert, store, ilink_bridge_path=bridge, ilink_data_dir=data
    )
    assert logs == store.list_push_logs()
    assert logs[0].channel == "wecom" and logs[0].status == "sent"
    assert await notify_alert(alert, store) == []
    assert calls(data) == [
        (
            ["proactive", "mock-user", "-", "--key", f"push_{alert.alert_id}_wecom_0"],
            build_ilink_text(alert),
        )
    ]


@pytest.mark.parametrize(
    "problem", ["session.json", "owner.json", "fail", "expired", "script"]
)
async def test_failure_audit(bridge: Path, problem: str):
    data = bridge.parent
    if problem.endswith(".json"):
        (data / problem).unlink()
    elif problem == "script":
        bridge.unlink()
    else:
        (data / "fail").touch()
        if problem == "expired":
            save(
                data / "contacts.json",
                {
                    "mock-user": {
                        "context_token": "old",
                        "updated_at": time.time() - CONTEXT_TTL - 1,
                    }
                },
            )
    store = SentinelStore(data / "db")
    logs = await notify_alert(demo_alert(), store)
    assert logs == store.list_push_logs()
    log = logs[0]
    assert log.status == "failed" and log.error
    assert all(
        value not in log.error
        for value in ("mock-user", "mock-secret", "mock-context", str(data))
    )
    assert audit_replay_payload(log.model_dump_json()) == []
    scan(log.model_dump(), {})
    if problem == "expired":
        assert log.error == REFRESH
    assert (data / "calls").exists() == (problem in {"expired", "fail"})


async def test_partial_and_timeout(bridge: Path):
    data = bridge.parent
    assert await send_ilink_proactive(
        bridge, data, ["bad", "good"], "正文", idempotency_key="key"
    ) == (True, None)
    assert [args[-1] for args, _ in calls(data)] == ["key_0", "key_1"]
    (data / "sleep").touch()
    ok, reason = await send_ilink_proactive(
        bridge, data, ["mock-user"], "消息", idempotency_key="slow", timeout_s=0.2
    )
    assert not ok and reason and "超时" in reason


@pytest.mark.parametrize("first_failure", ["wecom", "ilink"])
async def test_dual_retry(
    bridge: Path, first_failure: str, monkeypatch: pytest.MonkeyPatch
):
    data = bridge.parent
    store = SentinelStore(data / "db")
    alert = demo_alert()
    sent: list[str] = []
    monkeypatch.setenv("WECOM_WEBHOOK_URL", "fake")

    async def sender(url: str, payload: dict[str, Any]) -> tuple[bool, str | None]:
        sent.append(url)
        if first_failure == "wecom" and len(sent) == 1:
            return False, "failed"
        return True, None

    if first_failure == "ilink":
        (data / "fail").touch()
    first = await notify_alert(alert, store, sender=sender)
    assert sorted(log.status for log in first) == ["failed", "sent"]
    (data / "fail").unlink(missing_ok=True)
    retry = await notify_alert(alert, store, sender=sender)
    assert len(retry) == 1 and retry[0].status == "sent"
    assert await notify_alert(alert, store, sender=sender) == []
    assert len(sent) == 1 + (first_failure == "wecom")
    assert len(calls(data)) == 1 + (first_failure == "ilink")
    assert len(store.list_push_logs()) == 2


async def test_disabled_and_dry_run(bridge: Path, monkeypatch: pytest.MonkeyPatch):
    data = bridge.parent
    monkeypatch.setenv("WECOM_WEBHOOK_URL", "unused")
    monkeypatch.setenv("FEISHU_WEBHOOK_URL", "unused")
    assert await push_test(True) == 0
    assert (
        await notify_alert(demo_alert(), dry_run=True, wecom_url="", feishu_url="")
    )[0].channel == "wecom"
    assert (
        await notify_alert(
            demo_alert(), ilink_bridge_path="", wecom_url="", feishu_url=""
        )
    )[0].channel == "dry_run"
    assert not (data / "calls").exists()
    assert await push_test(False) == 0
    assert len(calls(data)) == 1


def test_dotenv_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    env = tmp_path / "local.env"
    env.write_text("ILINK_BRIDGE_PATH=test.py\nILINK_DATA_DIR=data\n")
    monkeypatch.setattr(config, "ENV_FILE", str(env))
    monkeypatch.delenv("ILINK_BRIDGE_PATH")
    monkeypatch.delenv("ILINK_DATA_DIR")
    assert ilink_paths()[0] is None
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    assert ilink_paths() == (Path("test.py"), Path("data"))
    monkeypatch.setenv("ILINK_BRIDGE_PATH", "")
    assert ilink_paths()[0] is None


async def test_owner_reply_and_commit(
    bridge: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    data = bridge.parent
    path = data / "db"
    monkeypatch.setenv("FINGENT_SENTINEL_DB", str(path))
    SentinelStore(path).save_alert(demo_alert())
    hidden = demo_alert()
    hidden.title = "private-alert"
    SentinelStore(path, owner="different").save_alert(hidden)
    before = path.read_bytes()
    commit = {"cursor": "next", "ids": [1, 2, 3]}
    save(
        data / "batch",
        {
            "msgs": [
                {"from_user_id": uid, "context_token": f"ctx{n}", "message_id": n}
                for n, uid in enumerate(["unknown", "mock-user", "mock-user"], 1)
            ],
            "commit": commit,
        },
    )
    assert await status(bridge, data) == 0
    assert await poll_once(bridge, data) == 0
    health, poll, reply, ack = calls(data)
    assert health[0] == ["health", "--offline"] and poll[0] == ["poll"]
    assert reply[0] == ["send", "mock-user", "ctx3", "-", "--key", "reply_2"]
    assert "NVDA" in reply[1] and "private-alert" not in reply[1]
    assert ack[0] == ["commit"] and json.loads(ack[1]) == commit
    assert path.read_bytes() == before
    output = capsys.readouterr().out
    assert all(
        secret not in output
        for secret in ("mock-user", "ctx3", "private-health", "next")
    )


async def test_no_commit_on_reply_failure(
    bridge: Path, monkeypatch: pytest.MonkeyPatch
):
    data = bridge.parent
    monkeypatch.setenv("FINGENT_SENTINEL_DB", str(data / "missing.db"))
    save(
        data / "batch",
        {
            "msgs": [
                {"from_user_id": "mock-user", "context_token": "ctx", "message_id": 42}
            ],
            "commit": {"cursor": "c", "ids": [42]},
        },
    )
    (data / "fail").touch()
    assert await poll_once(bridge, data) == 1
    assert [a[0] for a, _ in calls(data)] == ["poll", "send"]
    assert not (data / "missing.db").exists()


async def test_poll_lock_and_empty_batch(bridge: Path):
    data = bridge.parent
    with lock_driver(data):
        assert await poll_once(bridge, data) == 1
        assert not (data / "calls").exists()
    save(data / "batch", {"msgs": [], "commit": {"cursor": "next", "ids": []}})
    assert await poll_once(bridge, data) == 0
    assert [a[0] for a, _ in calls(data)] == ["poll", "commit"]
