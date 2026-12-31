"""Alerts and news by email, through the sender's own mailbox (SMTP).

Only an address and an authorisation code are needed for the common providers. The code is
read from the environment and never appears in a log or an error text.
"""

from __future__ import annotations

import asyncio
import os
import re
import smtplib
import ssl
from dataclasses import dataclass, field
from email.message import EmailMessage

ADDRESS = re.compile(r"[^@\s,;<>\"]+@[A-Za-z0-9\-]+(\.[A-Za-z0-9\-]+)+")
HOSTS = {
    "qq.com": "smtp.qq.com",
    "foxmail.com": "smtp.qq.com",
    "163.com": "smtp.163.com",
    "126.com": "smtp.126.com",
    "yeah.net": "smtp.yeah.net",
    "sina.com": "smtp.sina.com",
    "gmail.com": "smtp.gmail.com",
}
MAX_TO = 10
TIMEOUT_S = 15


@dataclass(frozen=True)
class Mailbox:
    host: str
    port: int
    user: str
    password: str = field(repr=False)
    to: tuple[str, ...]


def recipients(raw: str) -> list[str]:
    return list(dict.fromkeys(a for a in re.split(r"[,，;；\s]+", raw) if a))


def mailbox() -> Mailbox | None:
    """None while something is missing."""

    def env(key: str) -> str:
        return os.environ.get(key, "").strip()

    user, password = env("SMTP_USER"), env("SMTP_PASSWORD")
    host = env("SMTP_HOST") or HOSTS.get(user.rpartition("@")[2].lower(), "")
    to = recipients(env("PUSH_EMAIL_TO")) or [user]
    if not (user and password and host):
        return None
    return Mailbox(host, int(env("SMTP_PORT") or 465), user, password, tuple(to))


def _send(box: Mailbox, title: str, text: str) -> None:
    message = EmailMessage()
    message["Subject"] = " ".join(title.split())
    message["From"] = box.user
    message["To"] = ", ".join(box.to)
    message.set_content(text)
    secure = ssl.create_default_context()
    if box.port == 465:
        server = smtplib.SMTP_SSL(box.host, box.port, timeout=TIMEOUT_S, context=secure)
    else:
        server = smtplib.SMTP(box.host, box.port, timeout=TIMEOUT_S)
    with server:
        if box.port != 465:
            server.starttls(context=secure)  # never log in over an open line
        server.login(box.user, box.password)
        server.send_message(message)


async def send_email(box: Mailbox, title: str, text: str) -> tuple[bool, str | None]:
    try:
        await asyncio.to_thread(_send, box, title, text)
        return True, None
    except smtplib.SMTPAuthenticationError:
        return False, "邮箱登录失败，请检查发件邮箱和授权码（不是登录密码）"
    except smtplib.SMTPRecipientsRefused:
        return False, "收件邮箱被拒绝，请检查地址"
    except (smtplib.SMTPException, ssl.SSLError):
        return False, "邮件服务器没有接受这封邮件，请检查服务器和端口"
    except OSError:
        return False, "连不上邮件服务器，请检查服务器、端口和网络"
