"""Key news to Feishu, WeCom, email or WeChat: a few items in one message, never one by one.

Off until somebody switches it on. The backend sends it while it runs, no patrol is needed.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field

from Sentinel.email_push import mailbox, send_email
from Sentinel.ilink_bridge import (
    ilink_paths,
    inspect_ilink_state,
    send_ilink_proactive,
)
from Sentinel.mine import MineStore
from Sentinel.newsroom import SHANGHAI, headlines, key_news, title_key
from Sentinel.notifier import (
    WebhookSender,
    _default_http_sender,
    _feishu_sign,
    sanitize_error,
)
from Sentinel.store import SentinelStore

GAP = timedelta(minutes=30)
NIGHT_END, NIGHT_START = 7, 23
MAX_INSTANT, MAX_DAILY = 6, 10
MAX_TRIES = 3
WHY = {"holding": "你的持仓", "wanted": "你的关注", "macro": "宏观", "marked": "要闻"}


class NewsPush(BaseModel):
    mode: Literal["off", "instant", "daily"] = "off"
    hour: int = Field(default=8, ge=0, le=23)


class PushStore:
    def __init__(self, owner: str = "") -> None:
        self.owner = owner
        self.db = SentinelStore()
        for table in (
            "news_push (owner TEXT PRIMARY KEY, mode TEXT NOT NULL, hour INTEGER NOT NULL, "
            "since TEXT NOT NULL)",
            # Channels are shared by all accounts, so one headline goes out once.
            "news_pushed (title TEXT PRIMARY KEY, at TEXT NOT NULL)",
            "news_push_log (owner TEXT NOT NULL, slot TEXT NOT NULL, at TEXT NOT NULL, "
            "status TEXT NOT NULL, items TEXT NOT NULL, error TEXT, "
            "PRIMARY KEY (owner, slot))",
        ):
            self.db._exec(f"CREATE TABLE IF NOT EXISTS {table}")

    def settings(self) -> tuple[NewsPush, str]:
        """The choice, and since when: older news is never sent."""
        rows = self.db._query("SELECT * FROM news_push WHERE owner = ?", (self.owner,))
        if not rows:
            return NewsPush(), ""
        r = rows[0]
        return NewsPush(mode=r["mode"], hour=r["hour"]), r["since"]

    def save(self, choice: NewsPush, now: datetime) -> None:
        old, since = self.settings()
        if old.mode == "off" or not since:
            since = now.isoformat(timespec="seconds")
        self.db._exec(
            "INSERT OR REPLACE INTO news_push VALUES (?, ?, ?, ?)",
            (self.owner, choice.mode, choice.hour, since),
        )

    def active(self) -> list[str]:
        rows = self.db._query("SELECT owner FROM news_push WHERE mode != 'off'")
        return [r["owner"] for r in rows]

    def unsent(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        sent = {r["title"] for r in self.db._query("SELECT title FROM news_pushed")}
        return [i for i in items if title_key(i["title"]) not in sent]

    def claim(self, slot: str, items: list[dict[str, Any]], now: datetime) -> bool:
        """Written before sending: two processes cannot send the same message."""
        at = now.isoformat(timespec="seconds")
        shown = [{k: i[k] for k in ("title", "url", "why")} for i in items]
        return bool(
            self.db._exec(
                "INSERT OR IGNORE INTO news_push_log VALUES (?, ?, ?, 'sending', ?, NULL)",
                (self.owner, slot, at, json.dumps(shown, ensure_ascii=False)),
            ).rowcount
        )

    def finish(
        self, slot: str, status: str, error: str | None, done: list[dict[str, Any]]
    ) -> None:
        self.db._exec(
            "UPDATE news_push_log SET status = ?, error = ? WHERE owner = ? AND slot = ?",
            (status, error, self.owner, slot),
        )
        at = datetime.now(SHANGHAI).isoformat(timespec="seconds")
        for i in done:
            self.db._exec(
                "INSERT OR IGNORE INTO news_pushed VALUES (?, ?)",
                (title_key(i["title"]), at),
            )

    def log(self, limit: int = 5) -> list[dict[str, Any]]:
        rows = self.db._query(
            "SELECT * FROM news_push_log WHERE owner = ? ORDER BY at DESC, slot DESC LIMIT ?",
            (self.owner, limit),
        )
        return [
            {
                "slot": r["slot"],
                "at": r["at"],
                "status": r["status"],
                "error": r["error"],
                "items": json.loads(r["items"]),
            }
            for r in rows
        ]


def channels() -> list[str]:
    found = [
        name
        for name, key in (("飞书", "FEISHU"), ("企业微信", "WECOM"))
        if os.environ.get(f"{key}_WEBHOOK_URL", "").strip()
    ]
    if mailbox():
        found.append("邮箱")
    script, data = ilink_paths()
    if script and script.is_file() and inspect_ilink_state(data).owner_ids:
        found.append("微信")
    return found


def compose(items: list[dict[str, Any]], more: int, daily: bool) -> tuple[str, str]:
    """Title and plain text. "风险预警" stays in it: robots may be set to need that word."""
    lines = []
    for n, i in enumerate(items, 1):
        symbols = " " + "、".join(i["symbols"][:3]) if i["symbols"] else ""
        at = i["published_at"][5:16].replace("T", " ")
        lines.append(f"{n}. [{WHY[i['why']]}{symbols}] {i['title']}")
        lines.append(f"{i['source']} {at} {i['url']}".strip())
    if more:
        lines.append(f"另有 {more} 条，见「市场动态」。")
    lines.append("以上为新闻摘要，不是风险预警，也不构成投资建议。")
    return "FinGent 每日新闻摘要" if daily else "FinGent 重要新闻", "\n".join(lines)


async def deliver(
    title: str, text: str, key: str, sender: WebhookSender | None = None
) -> tuple[str, str | None]:
    """Send to every configured channel: (sent | failed | dry_run, error)"""
    send = sender or _default_http_sender
    results: list[tuple[str, bool, str | None]] = []
    if url := os.environ.get("FEISHU_WEBHOOK_URL", "").strip():
        body: dict[str, Any] = {
            "msg_type": "text",
            "content": {"text": f"{title}\n{text}"},
        }
        if secret := os.environ.get("FEISHU_WEBHOOK_SECRET", "").strip():
            stamp = str(int(datetime.now().timestamp()))
            body |= {"timestamp": stamp, "sign": _feishu_sign(secret, stamp)}
        results.append(("飞书", *await send(url, body)))
    if url := os.environ.get("WECOM_WEBHOOK_URL", "").strip():
        # WeCom refuses a text over 2048 bytes.
        short = f"{title}\n{text}".encode()[:2040].decode("utf-8", "ignore")
        body = {"msgtype": "text", "text": {"content": short}}
        results.append(("企业微信", *await send(url, body)))
    if box := mailbox():
        results.append(("邮箱", *await send_email(box, title, text)))
    script, data = ilink_paths()
    if script and script.is_file():
        owners = inspect_ilink_state(data).owner_ids
        if owners:
            ok, error = await send_ilink_proactive(
                script, data, owners, f"{title}\n{text}", idempotency_key=key
            )
            results.append(("微信", ok, error))
    if not results:
        return "dry_run", None
    errors = [
        f"{name}：{sanitize_error(e) or '失败'}" for name, ok, e in results if not ok
    ]
    # Resending because of one channel would repeat the message in the others.
    return "sent" if any(ok for _, ok, _ in results) else "failed", (
        "；".join(errors) or None
    )


def _slot(choice: NewsPush, store: PushStore, now: datetime) -> str:
    """The message that is due now, or nothing."""
    log = store.log(20)
    if choice.mode == "daily":
        if now.hour < choice.hour:
            return ""
        day = f"daily:{now:%Y-%m-%d}"
        today = [x for x in log if x["slot"].startswith(day)]
        if len(today) >= MAX_TRIES or any(x["status"] != "failed" for x in today):
            return ""
        return f"{day}:{len(today) + 1}"
    if choice.mode != "instant" or not NIGHT_END <= now.hour < NIGHT_START:
        return ""
    last = next((x["at"] for x in log if x["slot"].startswith("instant")), "")
    if last and now - datetime.fromisoformat(last) < GAP:
        return ""
    return f"instant:{now:%Y-%m-%dT%H:%M}"


async def push_due(
    owner: str, now: datetime | None = None, sender: WebhookSender | None = None
) -> str:
    """Send what is due for this account. Returns the status, empty if nothing was."""
    now = now or datetime.now(SHANGHAI)
    store = PushStore(owner)
    choice, since = store.settings()
    slot = _slot(choice, store, now)
    if not slot:
        return ""
    daily = choice.mode == "daily"
    start = (now - timedelta(days=1)).isoformat(timespec="seconds")
    found = headlines(owner, start if daily else max(start, since))
    # Whoever starred it has already read it.
    found = [i for i in found if not i["starred"]]
    limit = MAX_DAILY if daily else MAX_INSTANT
    wanted = MineStore(owner).preferences().push_news
    items = store.unsent(key_news(found, len(found), now, wanted))
    if not items or not store.claim(slot, items[:limit], now):
        return ""
    title, text = compose(
        items[:limit], len(items) - limit if len(items) > limit else 0, daily
    )
    status, error = await deliver(title, text, f"news_{slot}".replace(":", "-"), sender)
    store.finish(slot, status, error, [] if status == "failed" else items)
    return status
