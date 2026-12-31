"""Followed topics and starred items of an account. Stocks are in routers/accounts.py."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from Data.accounts import owner
from Sentinel.mine import MAX_STARS, MAX_TOPICS, MineStore, NewsKind, Star

router = APIRouter(prefix="/api/v1/mine", tags=["mine"])


def _shown() -> dict[str, Any]:
    store = MineStore(owner())
    return {
        "success": True,
        "topics": store.topics(),
        "stars": store.stars(),
        "preferences": store.preferences().model_dump(),
    }


@router.get("")
def get_mine() -> dict[str, Any]:
    return _shown()


@router.put("/topics")
def follow(word: str = Query(max_length=30)) -> dict[str, Any]:
    word = " ".join(word.split())
    if len(word) < 2:
        raise HTTPException(400, "主题至少要两个字")
    if not MineStore(owner()).follow(word):
        raise HTTPException(400, f"最多关注 {MAX_TOPICS} 个主题")
    return _shown()


@router.delete("/topics")
def unfollow(word: str) -> dict[str, Any]:
    MineStore(owner()).unfollow(word)
    return _shown()


class PreferenceChange(BaseModel):
    """Only what changes."""

    home_news: list[NewsKind] | None = None
    home_alerts: bool | None = None
    home_release: bool | None = None
    home_indicators: list[str] | None = Field(default=None, max_length=12)
    push_news: list[NewsKind] | None = None
    demo_data: bool | None = None
    save_runs: bool | None = None


@router.put("/preferences")
def set_preferences(change: PreferenceChange) -> dict[str, Any]:
    MineStore(owner()).prefer(change.model_dump(exclude_none=True))
    return _shown()


@router.put("/risk-check")
def risk_check(symbol: str, on: bool) -> dict[str, Any]:
    """Whether the risk centre watches this one stock."""
    store = MineStore(owner())
    skip = [s for s in store.preferences().risk_skip if s != symbol]
    store.prefer({"risk_skip": skip if on else [*skip, symbol]})
    return _shown()


@router.put("/stars")
def star(item: Star) -> dict[str, Any]:
    if not MineStore(owner()).star(item):
        raise HTTPException(400, f"最多收藏 {MAX_STARS} 条")
    return _shown()


@router.delete("/stars")
def unstar(kind: str, key: str) -> dict[str, Any]:
    MineStore(owner()).unstar(kind, key)
    return _shown()
