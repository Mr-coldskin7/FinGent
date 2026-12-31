"""News for the market page and the start page, and its push."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timedelta
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Query

from Data.accounts import owner
from Sentinel.mine import MineStore
from Sentinel.news_push import (
    MAX_DAILY,
    NewsPush,
    PushStore,
    channels,
    compose,
    deliver,
    push_due,
)
from Sentinel.newsroom import SHANGHAI, headlines, key_news, newsroom, to_event
from Sentinel.rss_watch import check_all
from Sentinel.runner import default_rule_analyzer

TICK_S = 60
HOME_ROWS = 3
FEED_GAP_S = 600
log = logging.getLogger(__name__)


async def _push_loop() -> None:
    while True:
        await asyncio.sleep(TICK_S)
        try:
            for user in await asyncio.to_thread(PushStore().active):
                if task := newsroom.start(user):
                    await asyncio.wait([task])
                await push_due(user)
        except Exception as e:  # tried again in a minute
            log.warning("news push failed: %s", type(e).__name__)


async def _feed_loop() -> None:
    """Subscriptions are read while the server runs, also when no patrol is started."""
    while True:
        await asyncio.sleep(TICK_S)
        try:
            await check_all(analyzer=default_rule_analyzer, older_than_s=FEED_GAP_S)
        except Exception as e:  # tried again in a minute
            log.warning("feed check failed: %s", type(e).__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    loops = [asyncio.create_task(f()) for f in (_push_loop, _feed_loop)]
    try:
        yield
    finally:
        for loop in loops:
            loop.cancel()
            with suppress(asyncio.CancelledError):
                await loop
        await newsroom.close()


router = APIRouter(prefix="/api/v1/news", tags=["news"], lifespan=lifespan)


def _since(hours: int) -> str:
    return (datetime.now(SHANGHAI) - timedelta(hours=hours)).isoformat(
        timespec="seconds"
    )


@router.get("")
async def list_news(
    refresh: bool = False,
    important: bool = False,
    followed: bool = False,
    hours: int = Query(24, ge=1, le=168),
    limit: int = Query(1500, ge=1, le=3000),
) -> dict[str, Any]:
    """What is stored, at once. While `updating` is true, ask again for more."""
    user = owner()
    updating = newsroom.start(user, refresh) is not None
    items = await asyncio.to_thread(headlines, user, _since(hours))
    if followed:
        items = [i for i in items if i["follows"]]
    if important:  # the start page: what this account chose to see there
        chosen = MineStore(user).preferences()
        shown = key_news(items, HOME_ROWS, show=chosen.home_news)
    else:
        shown = items[:limit]
    return {
        "success": True,
        "items": shown,
        "total": len(items),
        "updating": updating,
        "updated_at": newsroom.updated_at.get(user, ""),
        "failed": newsroom.failed.get(user, []),
    }


@router.get("/{item_id}/event")
def news_event(item_id: str) -> dict[str, Any]:
    for item in headlines(owner()):
        if item["id"] == item_id:
            return {"success": True, "event": to_event(item).model_dump(mode="json")}
    raise HTTPException(404, "这条新闻已经过期，请刷新列表")


def _digest(user: str) -> list[dict[str, Any]]:
    found = [i for i in headlines(user, _since(24)) if not i["starred"]]
    return key_news(found, MAX_DAILY, show=MineStore(user).preferences().push_news)


def _push_state(user: str) -> dict[str, Any]:
    store = PushStore(user)
    return {
        "success": True,
        **store.settings()[0].model_dump(),
        "channels": channels(),
        "log": store.log(),
    }


@router.get("/push")
def get_push() -> dict[str, Any]:
    return _push_state(owner())


@router.put("/push")
def set_push(choice: NewsPush) -> dict[str, Any]:
    PushStore(owner()).save(choice, datetime.now(SHANGHAI))
    return _push_state(owner())


@router.post("/push/preview")
def preview_push() -> dict[str, Any]:
    """The digest of the last 24 hours as it would be sent."""
    items = _digest(owner())
    title, text = compose(items, 0, True)
    return {"success": True, "title": title, "text": text, "count": len(items)}


@router.post("/push/send")
async def send_now() -> dict[str, Any]:
    """The same digest, sent because the person pressed the button."""
    user = owner()
    items = await asyncio.to_thread(_digest, user)
    if not items:
        raise HTTPException(400, "最近 24 小时没有重要新闻可以发")
    store, now = PushStore(user), datetime.now(SHANGHAI)
    slot = f"manual:{now:%Y-%m-%dT%H:%M}"
    if not store.claim(slot, items, now):
        raise HTTPException(409, "刚刚发过，请一分钟后再试")
    title, text = compose(items, 0, True)
    status, error = await deliver(title, text, f"news_{slot}".replace(":", "-"))
    store.finish(slot, status, error, [] if status == "failed" else items)
    return _push_state(user)
