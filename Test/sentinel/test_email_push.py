"""Email as a push channel."""

from __future__ import annotations

import asyncio
import smtplib

import pytest

import env_settings
from routers.push import demo_alert
from Sentinel import email_push, news_push
from Sentinel.email_push import mailbox
from Sentinel.notifier import notify_alert
from Sentinel.store import SentinelStore

KEYS = ("SMTP_USER", "SMTP_PASSWORD", "PUSH_EMAIL_TO", "SMTP_HOST", "SMTP_PORT")
OTHERS = ("FEISHU_WEBHOOK_URL", "WECOM_WEBHOOK_URL", "ILINK_BRIDGE_PATH")


class Server:
    """Stands in for smtplib.SMTP_SSL and smtplib.SMTP."""

    log: list = []
    error: Exception | None = None

    def __init__(self, host, port, **_):
        self.log.append(("connect", host, port))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def starttls(self, **_):
        self.log.append(("tls",))

    def login(self, user, password):
        if self.error:
            raise self.error
        self.log.append(("login", user))

    def send_message(self, message):
        self.log.append(("send", message))


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    for key in (*KEYS, *OTHERS):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("FINGENT_SENTINEL_DB", str(tmp_path / "s.db"))
    monkeypatch.setattr(Server, "log", [])
    monkeypatch.setattr(Server, "error", None)
    monkeypatch.setattr(smtplib, "SMTP_SSL", Server)
    monkeypatch.setattr(smtplib, "SMTP", Server)


def _connect(monkeypatch, **more):
    values = {"SMTP_USER": "me@qq.com", "SMTP_PASSWORD": "code-123", **more}
    for key, value in values.items():
        monkeypatch.setenv(key, value)


def test_a_known_provider_needs_only_address_and_code(monkeypatch):
    assert mailbox() is None
    _connect(monkeypatch)
    box = mailbox()
    assert box and (box.host, box.port, box.to) == ("smtp.qq.com", 465, ("me@qq.com",))
    assert "code-123" not in repr(box)
    monkeypatch.setenv("SMTP_USER", "me@company.example")
    assert mailbox() is None  # its server is not known


def test_an_alert_goes_out_once_by_email(monkeypatch, tmp_path):
    _connect(monkeypatch, PUSH_EMAIL_TO="a@x.com, b@x.com", SMTP_PORT="587")
    store, alert = SentinelStore(tmp_path / "a.db"), demo_alert()
    store.save_alert(alert)
    logs = asyncio.run(notify_alert(alert, store))
    assert [(x.channel, x.status) for x in logs] == [("email", "sent")]
    assert asyncio.run(notify_alert(alert, store)) == []
    assert [x[0] for x in Server.log] == ["connect", "tls", "login", "send"]
    message = Server.log[-1][1]
    assert message["To"] == "a@x.com, b@x.com" and "风险预警" in message["Subject"]
    assert alert.alert_id in message.get_content()


def test_a_wrong_code_is_explained_without_showing_it(monkeypatch):
    _connect(monkeypatch)
    Server.error = smtplib.SMTPAuthenticationError(535, b"bad code-123")
    status, error = asyncio.run(news_push.deliver("t", "x", "k"))
    assert (
        status == "failed" and error and "授权码" in error and "code-123" not in error
    )
    assert news_push.channels() == ["邮箱"]


def test_dry_run_sends_nothing(monkeypatch):
    _connect(monkeypatch)
    logs = asyncio.run(notify_alert(demo_alert(), dry_run=True, preview_all=True))
    assert [x.channel for x in logs] == ["email"] and not Server.log


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("SMTP_USER", "not-an-address"),
        ("SMTP_USER", "a@x.com,b@x.com"),
        ("PUSH_EMAIL_TO", "a@x.com,b"),
        ("SMTP_HOST", "https://smtp.qq.com"),
    ],
)
def test_wrong_settings_are_refused(key, value):
    with pytest.raises(env_settings.SettingsError):
        env_settings._check(env_settings.BY_KEY[key], value)


def test_the_stored_code_is_not_sent_to_another_server(monkeypatch):
    _connect(monkeypatch)
    with pytest.raises(env_settings.SettingsError):
        env_settings.save({"SMTP_HOST": "smtp.other.example"})
    assert email_push.mailbox() is not None
