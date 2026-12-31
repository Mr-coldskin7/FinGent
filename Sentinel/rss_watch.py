"""Feeds that people ask the sentinel to follow.

Each feed belongs to one account, and so do its alerts. What a feed already contains when it
is added is only listed; an alert is raised for matching items that appear later.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from Sentinel.news_monitor import SHANGHAI, match_risk_keywords
from Sentinel.notifier import WebhookSender, notify_alert
from Sentinel.portfolios import (
    DEFAULT_RELATIONS_PATH,
    followed,
    load_portfolios,
    load_relations,
)
from Sentinel.rss import (
    Feed,
    FeedError,
    FeedItem,
    fetch_feed,
    is_recent,
    match_keywords,
)
from Sentinel.schemas import Event, Portfolio, RelationEdge, RiskAlert
from Sentinel.store import RSS_EVENT_PREFIX, SentinelStore

MAX_SOURCES = 20
MAX_KEPT = 500  # items remembered per feed; a feed is read to 100 items
MAX_ALERTS = 10  # per feed and check; the rest follow in the next check
CHECK_GAP_S = 30
INBOX = "inbox:"  # followed by the hash of the key; the key itself is never stored


def inbox_url(key: str) -> str:
    return INBOX + hashlib.sha256(key.encode()).hexdigest()


Analyzer = Callable[[Event, list[Portfolio], list[RelationEdge]], Awaitable[RiskAlert]]
Fetch = Callable[[str], Awaitable[Feed]]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS rss_sources (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    name TEXT NOT NULL,
    url TEXT NOT NULL,
    mode TEXT NOT NULL,
    keywords TEXT NOT NULL,
    symbols TEXT NOT NULL,
    push INTEGER NOT NULL,
    paused INTEGER NOT NULL DEFAULT 0,
    remind INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    last_checked_at TEXT,
    last_ok_at TEXT,
    last_error TEXT,
    UNIQUE(owner, url)
);
CREATE TABLE IF NOT EXISTS rss_items (
    source_id TEXT NOT NULL,
    item_key TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    url TEXT NOT NULL,
    published_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    alert_id TEXT,
    PRIMARY KEY(source_id, item_key)
);
"""


@dataclass(frozen=True)
class RssSource:
    id: str
    owner: str
    name: str
    url: str
    mode: str  # keywords | risk | all
    keywords: list[str]
    symbols: list[str]
    push: bool
    paused: bool
    remind: bool  # say so inside the app
    created_at: str
    last_checked_at: str | None
    last_ok_at: str | None
    last_error: str | None

    @property
    def receives(self) -> bool:
        """True: another system posts messages here. False: we read a feed."""
        return self.url.startswith(INBOX)

    def public(self) -> dict[str, Any]:
        out = {k: v for k, v in self.__dict__.items() if k != "owner"}
        kind = "inbox" if self.receives else "feed"
        return {**out, "kind": kind, "url": "" if self.receives else self.url}


def _now() -> str:
    return datetime.now(SHANGHAI).isoformat(timespec="seconds")


def _source(row: sqlite3.Row) -> RssSource:
    data = dict(row)
    for key in ("keywords", "symbols"):
        data[key] = json.loads(data[key])
    for key in ("push", "paused", "remind"):
        data[key] = bool(data[key])
    return RssSource(**data)


class RssStore:
    """Two more tables in the database of the sentinel."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.db = SentinelStore(path)
        for statement in _SCHEMA.split(";"):
            if statement.strip():
                self.db._exec(statement)
        fields = {r["name"] for r in self.db._query("PRAGMA table_info(rss_sources)")}
        if "remind" not in fields:
            try:
                self.db._exec(
                    "ALTER TABLE rss_sources ADD COLUMN remind INTEGER NOT NULL DEFAULT 1"
                )
            except sqlite3.OperationalError as e:  # another process was faster
                if "duplicate column" not in str(e):
                    raise

    def sources(self, owner: str) -> list[RssSource]:
        rows = self.db._query(
            "SELECT * FROM rss_sources WHERE owner = ? ORDER BY created_at, id",
            (owner,),
        )
        return [_source(r) for r in rows]

    def active(self) -> list[RssSource]:
        rows = self.db._query("SELECT * FROM rss_sources WHERE paused = 0 ORDER BY id")
        return [_source(r) for r in rows]

    def get(self, owner: str, source_id: str) -> RssSource | None:
        rows = self.db._query(
            "SELECT * FROM rss_sources WHERE owner = ? AND id = ?", (owner, source_id)
        )
        return _source(rows[0]) if rows else None

    def by_key(self, key: str) -> RssSource | None:
        rows = self.db._query(
            "SELECT * FROM rss_sources WHERE url = ?", (inbox_url(key),)
        )
        return _source(rows[0]) if rows else None

    def rekey(self, owner: str, source_id: str, key: str) -> None:
        self.db._exec(
            "UPDATE rss_sources SET url = ? WHERE owner = ? AND id = ?",
            (inbox_url(key), owner, source_id),
        )

    def received(
        self, owner: str, limit: int = 100
    ) -> list[tuple[RssSource, FeedItem, str | None]]:
        """What all sources of one account brought in, newest first."""
        found = [
            (s, item, alert_id)
            for s in self.sources(owner)
            for item, alert_id in self.items(s, limit)
        ]
        found.sort(
            key=lambda f: datetime.fromisoformat(f[1].published_at), reverse=True
        )
        return found[:limit]

    def add(self, owner: str, url: str, values: dict[str, Any]) -> RssSource:
        source_id = uuid.uuid4().hex[:16]
        try:
            # Counted in the same statement, so two requests cannot pass the limit together.
            cur = self.db._exec(
                "INSERT INTO rss_sources (id, owner, name, url, mode, keywords, symbols, "
                "push, remind, created_at) SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ? "
                "WHERE (SELECT COUNT(*) FROM rss_sources WHERE owner = ?) < ?",
                (
                    source_id,
                    owner,
                    values["name"],
                    url,
                    values["mode"],
                    json.dumps(values["keywords"], ensure_ascii=False),
                    json.dumps(values["symbols"]),
                    int(values["push"]),
                    int(values.get("remind", True)),
                    _now(),
                    owner,
                    MAX_SOURCES,
                ),
            )
        except sqlite3.IntegrityError as e:
            raise FeedError("这个信息源已经添加过了") from e
        if not cur.rowcount:
            raise FeedError(f"最多添加 {MAX_SOURCES} 个信息源")
        found = self.get(owner, source_id)
        assert found is not None
        return found

    def change(self, owner: str, source_id: str, values: dict[str, Any]) -> bool:
        columns = {
            k: json.dumps(v, ensure_ascii=False)
            if isinstance(v, list)
            else int(v)
            if isinstance(v, bool)
            else v
            for k, v in values.items()
            if k in ("name", "mode", "keywords", "symbols", "push", "paused", "remind")
        }
        if not columns:
            return self.get(owner, source_id) is not None
        cur = self.db._exec(
            f"UPDATE rss_sources SET {', '.join(f'{k} = ?' for k in columns)} "
            "WHERE owner = ? AND id = ?",
            (*columns.values(), owner, source_id),
        )
        return bool(cur.rowcount)

    def remove(self, owner: str, source_id: str) -> bool:
        cur = self.db._exec(
            "DELETE FROM rss_sources WHERE owner = ? AND id = ?", (owner, source_id)
        )
        if cur.rowcount:
            self.db._exec("DELETE FROM rss_items WHERE source_id = ?", (source_id,))
        return bool(cur.rowcount)

    def checked(self, source_id: str, error: str | None) -> None:
        now = _now()
        self.db._exec(
            "UPDATE rss_sources SET last_checked_at = ?, last_error = ?, "
            "last_ok_at = CASE WHEN ? IS NULL THEN ? ELSE last_ok_at END WHERE id = ?",
            (now, error, error, now, source_id),
        )

    def known(self, source_id: str) -> set[str]:
        rows = self.db._query(
            "SELECT item_key FROM rss_items WHERE source_id = ?", (source_id,)
        )
        return {r["item_key"] for r in rows}

    def remember(
        self, source_id: str, item: FeedItem, alert_id: str | None = None
    ) -> None:
        # Nothing is written for a feed that was removed during the check.
        self.db._exec(
            "INSERT INTO rss_items (source_id, item_key, title, summary, url, "
            "published_at, last_seen_at, alert_id) SELECT ?, ?, ?, ?, ?, ?, ?, ? "
            "WHERE EXISTS (SELECT 1 FROM rss_sources WHERE id = ?) "
            "ON CONFLICT(source_id, item_key) DO UPDATE SET "
            "last_seen_at = excluded.last_seen_at",
            (
                source_id,
                item.key,
                item.title,
                item.summary,
                item.url,
                item.published_at,
                _now(),
                alert_id,
                source_id,
            ),
        )

    def forget_old(self, source_id: str) -> None:
        self.db._exec(
            "DELETE FROM rss_items WHERE source_id = ? AND item_key NOT IN ("
            "SELECT item_key FROM rss_items WHERE source_id = ? "
            "ORDER BY last_seen_at DESC, published_at DESC LIMIT ?)",
            (source_id, source_id, MAX_KEPT),
        )

    def items(
        self, source: RssSource, limit: int = 30
    ) -> list[tuple[FeedItem, str | None]]:
        rows = self.db._query(
            "SELECT * FROM rss_items WHERE source_id = ? "
            "ORDER BY published_at DESC, item_key LIMIT ?",
            (source.id, limit),
        )
        return [
            (
                FeedItem(
                    r["item_key"],
                    r["title"],
                    r["summary"],
                    r["url"],
                    r["published_at"],
                ),
                r["alert_id"],
            )
            for r in rows
        ]


def judge(
    item: FeedItem, mode: str, keywords: list[str]
) -> tuple[bool, list[str], str]:
    """Whether the item is wanted, the words found, and how serious it looks."""
    text = f"{item.title} {item.summary}"
    mine = match_keywords(text, keywords)
    risky, severity = match_risk_keywords(text)
    wanted = mode == "all" or bool(mine if mode == "keywords" else risky)
    if severity == "NONE":
        severity = "MEDIUM" if mine else "LOW"
    return wanted, list(dict.fromkeys([*mine, *risky])), severity


def to_event(source: RssSource, item: FeedItem) -> Event:
    _, words, severity = judge(item, source.mode, source.keywords)
    day = item.published_at[:10]
    # The owner is part of the id: two accounts may follow the same feed.
    digest = hashlib.sha256(
        f"{source.owner}|{source.id}|{item.key}".encode()
    ).hexdigest()[:16]
    found = f"命中关键词（{'、'.join(words[:4])}）：" if words else ""
    return Event(
        event_id=f"{RSS_EVENT_PREFIX}{day.replace('-', '')}_{digest}",
        event_type="news_event",
        symbol=source.symbols[0] if len(source.symbols) == 1 else None,
        related_symbols=source.symbols,
        title=f"{source.name}：{item.title}",
        summary=f"{found}{item.summary[:400]}",
        occurred_at=item.published_at,
        detected_at=_now(),
        source_name=source.name,
        source_url=item.url,
        raw_data={
            "trading_day": day,
            "category": "RSS",
            "matched_keywords": words,
            "news_severity": severity,
            "headline": item.title,
            "triggers": ["rss_match"],
        },
    )


def _context(owner: str) -> tuple[list[Portfolio], list[RelationEdge]]:
    try:
        portfolios = followed(owner)[0]
    except (
        Exception
    ):  # the account database may be away; the feed is still worth an alert
        portfolios = load_portfolios()
    return portfolios, load_relations(DEFAULT_RELATIONS_PATH)


async def check_source(
    db: RssStore,
    source: RssSource,
    *,
    analyzer: Analyzer,
    fetch: Fetch = fetch_feed,
    sender: WebhookSender | None = None,
    dry_run_push: bool = False,
    posted: Feed | None = None,
) -> int:
    """Read one feed and return the number of new alerts. Raises FeedError if unreadable.
    `posted` = messages another system sent us; such a source is never fetched."""
    try:
        if source.receives:
            feed = posted or Feed(source.name, [])
        else:
            feed = await fetch(source.url)
    except FeedError as e:
        db.checked(source.id, str(e))
        raise
    known = db.known(source.id)
    fresh = [i for i in feed.items if i.key not in known]
    alerts = 0
    store = SentinelStore(db.db.path, owner=source.owner)
    if source.push:
        await _retry_push(db, store, source, sender, dry_run_push)
    context: tuple[list[Portfolio], list[RelationEdge]] | None = None
    first = source.last_ok_at is None
    for item in reversed(fresh):  # oldest first
        wanted = judge(item, source.mode, source.keywords)[0]
        if first or not wanted or not is_recent(item):
            db.remember(source.id, item)
            continue
        if alerts >= MAX_ALERTS:
            continue  # not remembered, so the next check takes it
        context = context or await asyncio.to_thread(_context, source.owner)
        event = to_event(source, item)
        alert = await analyzer(event, *context)
        store.save_event(event)
        if store.save_alert(alert):
            alerts += 1
        db.remember(source.id, item, alert.alert_id)
        if source.push:
            await notify_alert(alert, store, sender=sender, dry_run=dry_run_push)
    for item in feed.items:
        if item.key in known:
            db.remember(source.id, item)
    db.forget_old(source.id)
    db.checked(source.id, None)
    return alerts


async def _retry_push(
    db: RssStore,
    store: SentinelStore,
    source: RssSource,
    sender: WebhookSender | None,
    dry_run: bool,
) -> None:
    """Try a failed push again for a day."""
    since = (datetime.now(SHANGHAI) - timedelta(days=1)).isoformat()
    for _, alert_id in db.items(source, limit=MAX_KEPT):
        logs = store.list_push_logs(alert_id) if alert_id else []
        if not any(log.status == "failed" and log.sent_at > since for log in logs):
            continue
        alert = store.get_alert(alert_id or "")
        if alert is not None:
            await notify_alert(alert, store, sender=sender, dry_run=dry_run)


def _due(source: RssSource, older_than_s: float) -> bool:
    if not older_than_s or not source.last_checked_at:
        return True
    last = datetime.fromisoformat(source.last_checked_at)
    return (datetime.now(SHANGHAI) - last).total_seconds() >= older_than_s


async def check_all(
    path: Path | str | None = None,
    *,
    analyzer: Analyzer,
    fetch: Fetch = fetch_feed,
    sender: WebhookSender | None = None,
    dry_run_push: bool = False,
    older_than_s: float = 0,
) -> tuple[int, list[str]]:
    """One round over the feeds of all accounts: new alerts, and the ids that failed.
    `older_than_s` leaves out feeds that were read more recently than that."""
    db = RssStore(path)
    gate = asyncio.Semaphore(4)
    failed: list[str] = []

    async def one(source: RssSource) -> int:
        async with gate:
            try:
                return await check_source(
                    db,
                    source,
                    analyzer=analyzer,
                    fetch=fetch,
                    sender=sender,
                    dry_run_push=dry_run_push,
                )
            except Exception as e:  # one feed must not stop the patrol
                if not isinstance(e, FeedError):
                    db.checked(source.id, "处理内容时出错，下一轮会重试")
                failed.append(source.id)
                return 0

    counts = await asyncio.gather(
        *(one(s) for s in db.active() if _due(s, older_than_s))
    )
    return sum(counts), failed
