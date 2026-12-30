"""Register, log in, log out; my holdings and the news about them."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from fastapi import APIRouter, Header, HTTPException, Query
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.exc import SQLAlchemyError

from config import get_settings
from Data.accounts import MAX_PASSWORD, AccountError, get_accounts, owner
from Data.find_symbol import find_symbol
from Data.memory import get_memory_manager
from Data.positions import currency_of, positions, quotes_of
from Sentinel.stock_news import stock_news

router = APIRouter(prefix="/api/v1", tags=["accounts"])


class Credentials(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=MAX_PASSWORD * 2)


class Registration(Credentials):
    previous_user_id: str = Field(default="", max_length=64)


class HoldingIn(BaseModel):
    """Neither shares nor amount = only watch the stock."""

    query: str = Field(min_length=1, max_length=60, description="代码或名称")
    shares: Optional[float] = Field(default=None, gt=0, le=1e12)
    amount: Optional[float] = Field(
        default=None, gt=0, le=1e13, description="按现价折成股数，用股票本身的货币"
    )
    agent_sees: bool = Field(default=False, description="是否写进 Agent 的上下文")

    @model_validator(mode="after")
    def _one_way(self) -> "HoldingIn":
        if self.shares and self.amount:
            raise ValueError("股数和金额只能填一个")
        return self


def _signed_in(user: dict) -> dict:
    token = get_accounts().open_session(user["id"])
    return {"success": True, "token": token, "user": user}


# Plain functions run in a thread: hashing and a slow database block nobody.
@router.post("/auth/register")
def register(req: Registration):
    try:
        user = get_accounts().register(req.username, req.password, req.previous_user_id)
    except AccountError as e:
        raise HTTPException(400, str(e)) from e
    if req.previous_user_id:
        get_memory_manager().adopt_user(req.previous_user_id, user["id"])
    return _signed_in(user)


@router.post("/auth/login")
def login(req: Credentials):
    try:
        return _signed_in(get_accounts().login(req.username, req.password))
    except AccountError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/auth/logout")
def logout(x_fingent_session: str = Header(default="")):
    get_accounts().close_session(x_fingent_session)
    return {"success": True}


@router.get("/auth/me")
def me(x_fingent_session: str = Header(default="")):
    """`required` is false when the server runs without accounts."""
    user = get_accounts().user_of(x_fingent_session) if x_fingent_session else None
    return {"required": get_settings().require_login, "user": user}


@router.get("/holdings")
async def list_holdings():
    try:
        return {"success": True, "holdings": await positions(owner())}
    except SQLAlchemyError as e:
        raise HTTPException(503, "账号数据库暂时连不上") from e


async def _look_up(query: str) -> dict[str, Any]:
    found = await asyncio.to_thread(find_symbol, query)
    if found is None:
        raise HTTPException(404, "没有找到这只股票，请换成股票代码再试")
    symbol, name = found
    quote = (await quotes_of([symbol])).get(symbol)
    if quote is None:
        raise HTTPException(404, f"没有取到 {symbol} 的行情，请检查代码，或稍后再试")
    return {
        "symbol": symbol,
        "name": name or quote["name"],
        "price": quote["price"],
        "price_usd": quote["price_usd"],
        "currency": currency_of(symbol),
    }


@router.get("/holdings/lookup")
async def look_up(query: str = Query(min_length=1, max_length=60)):
    """Shown in the form before anything is saved."""
    return {"success": True, **await _look_up(query)}


@router.put("/holdings")
async def save_holding(req: HoldingIn):
    user = owner()
    stock = await _look_up(req.query)
    shares = round(req.amount / stock["price"], 6) if req.amount else req.shares
    if shares is not None and shares <= 0:
        raise HTTPException(400, "金额太小，不足以折成股数")
    try:
        await asyncio.to_thread(
            lambda: get_accounts().save_holding(
                user,
                stock["symbol"],
                stock["name"],
                shares,
                stock["price_usd"],
                req.agent_sees,
            )
        )
    except AccountError as e:
        raise HTTPException(400, str(e)) from e
    return {"success": True, "symbol": stock["symbol"], "shares": shares}


@router.delete("/holdings/{symbol}")
def remove_holding(symbol: str):
    if not get_accounts().remove_holding(owner(), symbol):
        raise HTTPException(404, "列表里没有这只股票")
    return {"success": True}


@router.get("/holdings/news")
async def holdings_news(refresh: bool = Query(False)):
    user = owner()
    rows = await asyncio.to_thread(lambda: get_accounts().holdings(user))
    items, failed = await stock_news([r["symbol"] for r in rows], refresh)
    return {"success": True, "items": items, "failed": failed}
