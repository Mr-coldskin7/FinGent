"""Where messages come from: feeds an account follows, and addresses other systems post to."""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from collections import deque
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, StringConstraints, model_validator

from Data.accounts import owner
from Sentinel.news_monitor import SHANGHAI
from Sentinel.rss import (
    Feed,
    FeedError,
    FeedItem,
    check_url,
    fetch_feed,
    suggested_feeds,
)
from Sentinel.rss_watch import (
    CHECK_GAP_S,
    MAX_ALERTS,
    MAX_SOURCES,
    RssSource,
    RssStore,
    check_source,
    inbox_url,
    judge,
    to_event,
)
from Sentinel.runner import default_rule_analyzer

router = APIRouter(prefix="/api/v1/rss", tags=["rss"])

Mode = Literal["keywords", "risk", "all"]
Name = Annotated[str, StringConstraints(strip_whitespace=True, max_length=60)]
Word = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)
]
Symbol = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, to_upper=True, pattern=r"^[A-Za-z0-9.\-^]{1,12}$"
    ),
]
Words = Annotated[list[Word], Field(max_length=20)]
Symbols = Annotated[list[Symbol], Field(max_length=10)]


class PreviewIn(BaseModel):
    url: str = Field(min_length=1, max_length=2000)
    mode: Mode = "keywords"
    keywords: Words = []


class Rule(BaseModel):
    mode: Mode = "keywords"
    keywords: Words = []
    name: Name = ""
    symbols: Symbols = []
    push: bool = False
    remind: bool = True

    @model_validator(mode="after")
    def _needs_words(self) -> "Rule":
        if self.mode == "keywords" and not self.keywords:
            raise ValueError("请至少填写一个关键词")
        return self


class SourceIn(Rule):
    url: str = Field(min_length=1, max_length=2000)


class InboxIn(Rule):
    name: Annotated[Name, Field(min_length=1)] = Field(default=...)


class SourceChange(BaseModel):
    name: Annotated[Name, Field(min_length=1)] | None = None
    mode: Mode | None = None
    keywords: Words | None = None
    symbols: Symbols | None = None
    push: bool | None = None
    remind: bool | None = None
    paused: bool | None = None


def _mine(db: RssStore, source_id: str) -> RssSource:
    found = db.get(owner(), source_id)
    if found is None:
        raise HTTPException(404, "没有找到这个信息源")
    return found


def _row(item: FeedItem, mode: str, keywords: list[str]) -> dict[str, Any]:
    wanted, words, _ = judge(item, mode, keywords)
    return {
        "title": item.title,
        "url": item.url,
        "published_at": item.published_at,
        "matched": wanted,
        "words": words,
    }


@router.get("/sources")
def list_sources():
    return {
        "success": True,
        "sources": [s.public() for s in RssStore().sources(owner())],
        "suggested": suggested_feeds(),
        "limit": MAX_SOURCES,
    }


@router.post("/preview")
async def preview(req: PreviewIn):
    """Read the feed without saving anything."""
    try:
        feed = await fetch_feed(req.url)
    except FeedError as e:
        raise HTTPException(400, str(e)) from e
    rows = [_row(i, req.mode, req.keywords) for i in feed.items]
    return {
        "success": True,
        "title": feed.title,
        "total": len(rows),
        "matched": sum(r["matched"] for r in rows),
        "items": rows[:8],
    }


@router.post("/sources")
async def add_source(req: SourceIn):
    user, db = owner(), RssStore()
    try:
        url = str(check_url(req.url))
        feed = await fetch_feed(url)
        source = db.add(
            user,
            url,
            {
                "name": req.name or feed.title or check_url(url).host,
                "mode": req.mode,
                "keywords": list(dict.fromkeys(req.keywords)),
                "symbols": list(dict.fromkeys(req.symbols)),
                "push": req.push,
                "remind": req.remind,
            },
        )
    except FeedError as e:
        raise HTTPException(400, str(e)) from e

    async def already_read(_: str):
        return feed

    await check_source(db, source, analyzer=default_rule_analyzer, fetch=already_read)
    return {"success": True, "source": _mine(db, source.id).public()}


@router.patch("/sources/{source_id}")
def change_source(source_id: str, req: SourceChange):
    db = RssStore()
    before = _mine(db, source_id)
    values = req.model_dump(exclude_none=True)
    mode = values.get("mode", before.mode)
    if mode == "keywords" and not values.get("keywords", before.keywords):
        raise HTTPException(400, "请至少填写一个关键词")
    db.change(owner(), source_id, values)
    return {"success": True, "source": _mine(db, source_id).public()}


@router.delete("/sources/{source_id}")
def remove_source(source_id: str):
    if not RssStore().remove(owner(), source_id):
        raise HTTPException(404, "没有找到这个信息源")
    return {"success": True}


@router.post("/sources/{source_id}/check")
async def check_now(source_id: str):
    db = RssStore()
    source = _mine(db, source_id)
    if source.last_checked_at:
        age = datetime.now(SHANGHAI) - datetime.fromisoformat(source.last_checked_at)
        if age.total_seconds() < CHECK_GAP_S:
            raise HTTPException(429, "刚刚检查过，请稍后再试")
    try:
        alerts = await check_source(db, source, analyzer=default_rule_analyzer)
    except FeedError as e:
        raise HTTPException(502, str(e)) from e
    return {
        "success": True,
        "new_alerts": alerts,
        "source": _mine(db, source_id).public(),
    }


@router.get("/sources/{source_id}/items")
def list_items(source_id: str):
    db = RssStore()
    source = _mine(db, source_id)
    return {
        "success": True,
        "items": [
            {
                **_row(item, source.mode, source.keywords),
                "alert_id": alert_id,
                "event": to_event(source, item).model_dump(mode="json"),
            }
            for item, alert_id in db.items(source)
        ],
    }


@router.get("/received")
def list_received():
    """One list of everything that came in, whichever way."""
    return {
        "success": True,
        "items": [
            {
                **_row(item, source.mode, source.keywords),
                "source": source.name,
                "source_id": source.id,
                "remind": source.remind,
                "summary": item.summary[:600],
                "alert_id": alert_id,
                "event": to_event(source, item).model_dump(mode="json"),
            }
            for source, item, alert_id in RssStore().received(owner())
        ],
    }


# ── Addresses that other systems post to ──
MAX_POST_BYTES = 256_000
POSTS_PER_MINUTE = 60
_posts: dict[str, deque[float]] = {}
post_router = APIRouter(prefix="/api/v1/inbox", tags=["inbox"])


@router.post("/inboxes")
def add_inbox(req: InboxIn):
    """The key is shown once. Whoever has it can post, and nothing else."""
    db, key = RssStore(), secrets.token_urlsafe(32)
    try:
        source = db.add(owner(), inbox_url(key), req.model_dump())
    except FeedError as e:
        raise HTTPException(400, str(e)) from e
    # A feed starts with old news that is only listed; here the first message counts.
    db.checked(source.id, None)
    return {"success": True, "source": _mine(db, source.id).public(), "key": key}


@router.post("/inboxes/{source_id}/key")
def new_key(source_id: str):
    """A new address; the old one stops working."""
    db, key = RssStore(), secrets.token_urlsafe(32)
    if not _mine(db, source_id).receives:
        raise HTTPException(400, "这个信息源不是接收地址")
    db.rekey(owner(), source_id, key)
    return {"success": True, "key": key}


def _text(message: dict[str, Any], *names: str) -> str:
    for name in names:
        value = message.get(name)
        if isinstance(value, (str, int, float)) and str(value).strip():
            return str(value).strip()
    return ""


def read_message(message: Any) -> FeedItem:
    """Systems name their fields differently, so the usual names are all accepted."""
    if isinstance(message, str):
        message = {"text": message}
    if not isinstance(message, dict):
        raise HTTPException(400, "每条消息应该是一段文字，或者带 title 的 JSON 对象")
    body = _text(
        message, "text", "summary", "content", "message", "body", "description"
    )
    lines = body.splitlines()
    title = _text(message, "title", "subject", "headline") or (
        lines[0] if lines else ""
    )
    if not title:
        raise HTTPException(400, "消息里没有 title 或 text")
    url = _text(message, "url", "link")
    if not url.startswith(("http://", "https://")):
        url = ""
    now = datetime.now(SHANGHAI)
    try:
        at = datetime.fromisoformat(_text(message, "time", "published_at", "date"))
        at = at.replace(tzinfo=SHANGHAI) if at.tzinfo is None else at
        at = min(at.astimezone(SHANGHAI), now)
    except (ValueError, OverflowError):
        at = now
    key = _text(message, "id") or f"{title}\n{body}\n{url}"
    return FeedItem(
        hashlib.sha256(key.encode()).hexdigest()[:32],
        title[:300],
        body[:4000],
        url[:2000],
        at.isoformat(timespec="seconds"),
    )


def _too_many(source_id: str) -> bool:
    now, seen = time.monotonic(), _posts.setdefault(source_id, deque())
    while seen and now - seen[0] > 60:
        seen.popleft()
    if len(seen) >= POSTS_PER_MINUTE:
        return True
    seen.append(now)
    return False


@post_router.post("/{key}")
async def receive(key: str, request: Request):
    """No login: the key in the address is the permission. See api_auth.py."""
    db = RssStore()
    source = db.by_key(key)
    if source is None:
        raise HTTPException(404, "地址不对，或者已经更换")
    if source.paused:
        raise HTTPException(409, "这个接收地址已暂停")
    if _too_many(source.id):
        raise HTTPException(429, f"每分钟最多 {POSTS_PER_MINUTE} 次")
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_POST_BYTES:
            raise HTTPException(413, f"内容超过 {MAX_POST_BYTES // 1000} KB")
    text = bytes(data).decode("utf-8", errors="replace").strip()
    try:
        body = json.loads(text)
    except (ValueError, RecursionError):
        if text[:1] in ("{", "["):
            raise HTTPException(400, "JSON 格式不正确") from None
        body = text
    messages = body if isinstance(body, list) else [body]
    if not 1 <= len(messages) <= MAX_ALERTS:
        raise HTTPException(400, f"一次发送 1 到 {MAX_ALERTS} 条消息")
    items = [read_message(m) for m in messages]
    known = db.known(source.id)
    alerts = await check_source(
        db, source, analyzer=default_rule_analyzer, posted=Feed(source.name, items)
    )
    return {
        "success": True,
        "received": len({i.key for i in items} - known),
        "new_alerts": alerts,
    }
