"""Saved chats and backtests: list, open, delete."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy.exc import SQLAlchemyError

from Data.accounts import owner
from Data.history import get_history
from LLM.checkpointer import forget

router = APIRouter(prefix="/api/v1/history", tags=["history"])
Kind = Literal["chat", "backtest"]
UNAVAILABLE = "历史记录数据库暂时连不上"


# Plain functions: FastAPI runs them in a thread, so a slow database blocks nobody.
@router.get("/{kind}")
def list_records(kind: Kind, user_id: str = "", limit: int = Query(50, ge=1, le=200)):
    try:
        return {"records": get_history().list(kind, owner(user_id), limit)}
    except SQLAlchemyError as e:
        raise HTTPException(503, UNAVAILABLE) from e


@router.get("/{kind}/{record_id}")
def get_record(kind: Kind, record_id: str, user_id: str = ""):
    try:
        found = get_history().get(kind, record_id, owner(user_id))
    except SQLAlchemyError as e:
        raise HTTPException(503, UNAVAILABLE) from e
    if found is None:
        raise HTTPException(404, "这条记录不存在，可能已经删除")
    return found


@router.delete("/{kind}/{record_id}")
def delete_record(kind: Kind, record_id: str, user_id: str = ""):
    try:
        gone = get_history().remove(kind, record_id, owner(user_id))
    except SQLAlchemyError as e:
        raise HTTPException(503, UNAVAILABLE) from e
    if not gone:
        raise HTTPException(404, "这条记录不存在，可能已经删除")
    if kind == "chat":
        try:
            forget(record_id)
        except Exception as e:
            print(f"⚠️ 对话进度没有删除: {type(e).__name__}: {str(e)[:120]}")
    return {"success": True}
