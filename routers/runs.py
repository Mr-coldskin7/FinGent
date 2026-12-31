"""Saved runs: which steps a question or a consultation went through."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy.exc import SQLAlchemyError

from Data.accounts import owner
from Data.history import get_history
from LLM import run_log
from routers.history import UNAVAILABLE

router = APIRouter(prefix="/api/v1/runs", tags=["history"])


def _mine(user_id: str) -> set[str]:
    # Without accounts a chat carries the browser's id and a consultation carries none.
    return {owner(user_id), owner()}


@router.get("")
def list_runs(user_id: str = "", limit: int = Query(100, ge=1, le=200)):
    try:
        return {"runs": run_log.summaries(_mine(user_id), limit)}
    except SQLAlchemyError as e:
        raise HTTPException(503, UNAVAILABLE) from e


@router.get("/{run_id}")
def get_run(run_id: str, user_id: str = ""):
    try:
        found = run_log.load(run_id, _mine(user_id))
    except SQLAlchemyError as e:
        raise HTTPException(503, UNAVAILABLE) from e
    if found is None:
        raise HTTPException(404, "这条记录不存在，可能已经删除")
    return found


@router.delete("")
def delete_all(user_id: str = ""):
    try:
        for u in _mine(user_id):
            get_history().trim(run_log.KIND, u, 0)
    except SQLAlchemyError as e:
        raise HTTPException(503, UNAVAILABLE) from e
    return {"success": True}


@router.delete("/{run_id}")
def delete_run(run_id: str, user_id: str = ""):
    try:
        store = get_history()
        gone = [store.remove(run_log.KIND, run_id, u) for u in _mine(user_id)]
    except SQLAlchemyError as e:
        raise HTTPException(503, UNAVAILABLE) from e
    if not any(gone):
        raise HTTPException(404, "这条记录不存在，可能已经删除")
    return {"success": True}
