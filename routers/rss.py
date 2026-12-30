"""The feeds an account follows: add, test, change, check now, remove."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, StringConstraints, model_validator

from Data.accounts import owner
from Sentinel.news_monitor import SHANGHAI
from Sentinel.rss import FeedError, FeedItem, check_url, fetch_feed, suggested_feeds
from Sentinel.rss_watch import (
    CHECK_GAP_S,
    MAX_SOURCES,
    RssSource,
    RssStore,
    check_source,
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


class SourceIn(PreviewIn):
    name: Name = ""
    symbols: Symbols = []
    push: bool = False

    @model_validator(mode="after")
    def _needs_words(self) -> "SourceIn":
        if self.mode == "keywords" and not self.keywords:
            raise ValueError("请至少填写一个关键词")
        return self


class SourceChange(BaseModel):
    name: Annotated[Name, Field(min_length=1)] | None = None
    mode: Mode | None = None
    keywords: Words | None = None
    symbols: Symbols | None = None
    push: bool | None = None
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
