"""Settings page API: what it shows, what it refuses, what it writes."""

import os
import stat
import subprocess

import pytest
from fastapi.testclient import TestClient

import config
import env_settings


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("# my notes\nTIINGO_API_KEY=old-secret\nCUSTOM=keep me\n")
    monkeypatch.setattr(config, "ENV_FILE", str(path))
    before = dict(os.environ)
    os.environ["TIINGO_API_KEY"] = "old-secret"
    yield path
    os.environ.clear()
    os.environ.update(before)
    config.reload_settings()


@pytest.fixture
def client():
    from api_server import app

    return TestClient(app, client=("127.0.0.1", 50000))


def test_secrets_are_never_returned(env_file, client):
    body = client.get("/api/v1/settings")
    assert "old-secret" not in body.text
    field = next(f for f in body.json()["fields"] if f["key"] == "TIINGO_API_KEY")
    assert field["set"] is True and "value" not in field


def test_save_updates_file_and_running_settings(env_file, client):
    shared = config.get_settings()
    r = client.put(
        "/api/v1/settings",
        json={
            "values": {
                "FINGENT_RISK_DEBATE": "false",
                "TIINGO_API_KEY": "new key#1",
                "API_PORT": "9000",
            }
        },
    )
    assert r.json()["restart"] == ["API_PORT"]
    assert "new key#1" not in r.text
    assert shared.risk_debate is False and shared.tiingo_api_key == "new key#1"

    from dotenv import dotenv_values

    text = env_file.read_text()
    assert text.startswith("# my notes\n") and "CUSTOM=keep me" in text
    assert dotenv_values(env_file)["TIINGO_API_KEY"] == "new key#1"
    if os.name == "nt":
        # NTFS permissions are represented by the DACL, not by st_mode.
        subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                """
            $ErrorActionPreference = 'Stop'
            $acl = [IO.File]::GetAccessControl($env:FINGENT_TEST_PATH)
            $sid = [Security.Principal.WindowsIdentity]::GetCurrent().User
            $rules = $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])
            if (!$acl.AreAccessRulesProtected -or $rules.Count -ne 1 -or
                $rules[0].IdentityReference -ne $sid -or $rules[0].AccessControlType -ne 'Allow' -or
                $rules[0].FileSystemRights -ne 'FullControl') { exit 1 }
            """,
            ],
            env={**os.environ, "FINGENT_TEST_PATH": str(env_file)},
            check=True,
        )
    else:
        assert stat.S_IMODE(env_file.stat().st_mode) == 0o600


def test_empty_value_restores_the_default(env_file):
    env_settings.save({"VOTE_STRONG_THRESHOLD": "0.9"})
    env_settings.save({"VOTE_STRONG_THRESHOLD": None})
    assert "VOTE_STRONG_THRESHOLD" not in env_file.read_text()
    assert "VOTE_STRONG_THRESHOLD" not in os.environ


@pytest.mark.parametrize(
    "key,value",
    [
        ("PATH", "/tmp"),
        ("ILINK_BRIDGE_PATH", "evil.py"),
        ("ILINK_DATA_DIR", "data\n"),
        ("ILINK_DATA_DIR", "\t"),
        ("QIANWEN_API_KEY", ""),
        ("MODEL_BASE_URL", "https://elsewhere.example/v1"),
        ("API_PORT", "99999"),
        ("BACKTEST_TIMEOUT", "1.5"),
        ("VOTE_STRONG_THRESHOLD", "nan"),
        ("FINGENT_ENGINE", "other"),
        ("OLLAMA_BASE_URL", "file:///etc/passwd"),
        ("FEISHU_WEBHOOK_URL", "not a url"),
        ("MODEL_NAME", "a\nFINGENT_API_TOKEN=x"),
        ("FINGENT_API_TOKEN", "short"),
        ("BACKTEST_MODEL_CUTOFFS", '{"m": "soon"}'),
        ("FINGENT_RISK_PANEL", "nobody"),
    ],
)
def test_bad_values_change_nothing(env_file, client, key, value):
    before = env_file.read_text()
    r = client.put(
        "/api/v1/settings",
        json={"values": {"CACHE_DEFAULT_TTL": "10", key: value}},
    )
    assert r.status_code == 400 and r.json()["error"].startswith(key)
    assert env_file.read_text() == before


def test_every_option_of_the_example_file_is_covered():
    import re

    example = open(".env.example", encoding="utf-8").read()
    keys = set(re.findall(r"^#? ?([A-Z][A-Z0-9_]+)=", example, re.M))
    assert keys - set(env_settings.BY_KEY) == {"TUSHARE_TOKEN"}  # nothing reads it
