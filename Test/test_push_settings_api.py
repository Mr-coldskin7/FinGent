"""Exercise the settings router through the real auth stack with offline subprocesses."""

import json
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import api_server
from Sentinel import notifier
from Sentinel.ilink_child import lock_driver

ROOT = "/api/v1/push"
FAKE = r"""
import json, os, sys, time
from pathlib import Path

data = Path(os.environ["ILINK_DATA_DIR"])
def save(name, obj):
    (data/name).write_text(json.dumps(obj))

def _fetch_qrcode():
    return "mock-qr-private"

def _print_qrcode(value):
    if (data/"link").exists():
        print("QR_URL:https://example.org/scan")
    elif not (data/"stale").exists():
        (data/"qrcode.png").write_bytes(b"fake")
        print("QR_IMAGE:", data/"qrcode.png")
    print("QR_CODE:mock-qr-... (full id shown only on an interactive terminal)")
    return value

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "login":
        assert sys.argv[2] == "mock-qr-private"
        if (data/"wait").exists():
            (data/"waiting").touch()
            time.sleep(30)
        if (data/"fail").exists():
            print("mock-secret", data)
            sys.exit(1)
        save("session.json", {"bot_token":"mock-secret"})
    elif cmd == "bind":
        if (data/"wait").exists():
            save("bind.lock", {"pid":os.getpid()})
            time.sleep(30)
        save("owner.json", {"owner_id":"mock-user"})
    elif cmd == "poll":
        save("contacts.json", {"mock-user":{"context_token":"mock-context","updated_at":time.time()}})
        print(json.dumps({"msgs":[{"from_user_id":"mock-user","message_id":1,"context_token":"mock-context"}],
                          "commit":{"ids":[1],"cursor":"next"}}))
    elif cmd in ("send", "commit", "proactive"):
        (data/cmd).touch()
        print("mock-user mock-context mock-secret")
    else:
        sys.exit(1)
"""


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    script = tmp_path / "fake_ilink.py"
    script.write_text(FAKE, encoding="utf8")
    for key, value in {
        "ILINK_BRIDGE_PATH": script,
        "ILINK_DATA_DIR": tmp_path,
        "ILINK_HOOK_STATE_DIR": tmp_path,
        "FINGENT_SENTINEL_DB": tmp_path / "production.db",
        "FEISHU_WEBHOOK_URL": "https://example.org/mock-webhook",
        "WECOM_WEBHOOK_URL": "https://example.org/mock-webhook",
        "FEISHU_WEBHOOK_SECRET": "mock-secret",
    }.items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.setattr(api_server, "_prewarm_market_cache", AsyncMock())
    monkeypatch.setattr(api_server.settings, "api_token", "")
    monkeypatch.setattr(
        notifier, "_default_http_sender", AsyncMock(return_value=(True, None))
    )
    with TestClient(api_server.app, client=("127.0.0.1", 50000)) as local:
        yield local


def check_private(body: str, path: Path):
    for secret in (
        "mock-secret",
        "mock-user",
        "mock-context",
        "mock-qr-private",
        "mock-webhook",
        "bot_token",
        "context_token",
        "owner_id",
        path.name,
        "fake_ilink.py",
    ):
        assert secret not in body


def wait_until(condition):
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.03)


def test_workflow(client, tmp_path, caplog):
    def status():
        result = client.get(ROOT + "/status")
        check_private(result.text, tmp_path)
        return result.json()["ilink"]

    assert status()["bridge_ready"] and not status()["logged_in"]
    assert client.post(ROOT + "/ilink/bind").status_code == 400
    qr = client.post(ROOT + "/ilink/qrcode")
    check_private(qr.text, tmp_path)
    assert qr.headers["cache-control"] == "no-store"
    assert qr.json()["qr_data_url"] == "data:image/png;base64,ZmFrZQ=="
    wait_until(lambda: not status()["login_in_progress"])
    assert status()["logged_in"] and status()["last_event"] == "logged_in"
    with lock_driver(tmp_path):
        blocked = client.post(ROOT + "/ilink/bind")
        assert blocked.status_code == 409 and "watch" in blocked.text
    assert client.post(ROOT + "/ilink/bind").json()["success"]
    wait_until(lambda: not status()["bind_in_progress"])
    assert status()["owner_count"] == 1 and not status()["context_fresh"]
    poll = client.post(ROOT + "/ilink/poll")
    check_private(poll.text, tmp_path)
    assert poll.json()["status"]["channels"] == {
        "wecom": True,
        "email": False,
        "feishu": True,
        "ilink": True,
    }
    assert status()["session_ages_sec"][0] < 10
    assert (tmp_path / "send").exists() and (tmp_path / "commit").exists()
    for dry in (True, False):
        result = client.post(ROOT + "/test", json={"dry_run": dry})
        check_private(result.text, tmp_path)
        logs = result.json()["results"]
        assert [r["channel"] for r in logs] == ["feishu", "wecom", "ilink"]
        assert all(r["status"] == ("dry_run" if dry else "sent") for r in logs)
        assert (tmp_path / "proactive").exists() == (not dry)
        assert not (tmp_path / "production.db").exists()
    (tmp_path / "bind_state.json").write_text("{}")
    (tmp_path / "qrcode.jpg").touch()
    (tmp_path / "other.json").touch()
    assert client.post(ROOT + "/ilink/logout").json()["success"]
    assert not status()["logged_in"] and not status()["owner_count"]
    for name in (
        "session.json",
        "owner.json",
        "contacts.json",
        "qrcode.png",
        "qrcode.jpg",
        "bind_state.json",
    ):
        assert not (tmp_path / name).exists()
    assert (tmp_path / "other.json").exists()
    assert "mock-qr-private" not in caplog.text


def test_cancel_and_replace(client, tmp_path):
    (tmp_path / "wait").touch()
    (tmp_path / "link").touch()
    qr = client.post(ROOT + "/ilink/qrcode")
    assert qr.json()["qr_data_url"] == "https://example.org/scan"
    wait_until((tmp_path / "waiting").exists)
    (tmp_path / "wait").unlink()
    (tmp_path / "fail").touch()
    assert client.post(ROOT + "/ilink/qrcode").status_code == 200
    wait_until(
        lambda: (
            client.get(ROOT + "/status").json()["ilink"]["last_event"] == "login_failed"
        )
    )
    (tmp_path / "session.json").write_text(json.dumps({"bot_token": "mock-secret"}))
    (tmp_path / "wait").touch()
    assert client.post(ROOT + "/ilink/bind").status_code == 200
    wait_until((tmp_path / "bind.lock").exists)
    assert "进行中" in client.post(ROOT + "/ilink/bind").text
    assert client.post(ROOT + "/ilink/logout").json()["success"]
    assert not (tmp_path / "bind.lock").exists()
    assert not client.get(ROOT + "/status").json()["ilink"]["bind_in_progress"]


def test_invalid_config_and_redaction(client, tmp_path, monkeypatch):
    (tmp_path / "session.json").write_text('{"unrelated":true}')
    assert client.post(ROOT + "/ilink/logout").status_code == 409
    assert client.post(ROOT + "/ilink/qrcode").status_code == 409
    assert (tmp_path / "session.json").read_text() == '{"unrelated":true}'
    (tmp_path / "session.json").unlink()
    (tmp_path / ".fingent-ilink").touch()
    (tmp_path / "qrcode.png").write_bytes(b"old")
    (tmp_path / "stale").touch()
    assert client.post(ROOT + "/ilink/qrcode").status_code == 502
    monkeypatch.setenv("ILINK_BRIDGE_PATH", "")
    assert client.post(ROOT + "/ilink/qrcode").status_code == 400
    monkeypatch.setattr(
        notifier,
        "_default_http_sender",
        AsyncMock(return_value=(False, f"mock-secret {tmp_path}")),
    )
    response = client.post(ROOT + "/test", json={})
    assert response.json()["results"][0]["error"]
    check_private(response.text, tmp_path)
    remote = TestClient(api_server.app, client=("203.0.113.9", 50000))
    assert remote.get(ROOT + "/status").status_code == 403
    monkeypatch.setattr(api_server.settings, "require_login", True)
    assert client.get(ROOT + "/status").status_code == 401
