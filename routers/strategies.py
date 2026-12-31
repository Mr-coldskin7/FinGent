"""A user's own backtest strategies: draft one with the assistant, save, change, delete."""

from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError

from config import get_model_config
from Data.accounts import owner
from LLM.llm import create_chat_model
from Trade import saved_strategies
from Trade.rules import RuleSpec
from Trade.strategy_assistant import Turn, draft

router = APIRouter(prefix="/api/v1/strategies", tags=["backtest"])
UNAVAILABLE = "数据库暂时连不上，策略没有保存"
ANSWER_S = 90


class DraftIn(BaseModel):
    turns: list[Turn] = Field(min_length=1, max_length=30)
    current: Optional[RuleSpec] = None


def make_model():
    cfg = get_model_config()
    if not cfg.api_key:
        raise HTTPException(400, "还没有填写模型的 API Key，请先到设置里填写")
    return create_chat_model(
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        model_name=cfg.model_name,
        temperature=0,
    )


@router.post("/draft")
async def draft_strategy(req: DraftIn):
    """Calls the model once or twice. Saves nothing."""
    model = make_model()
    try:
        out = await asyncio.wait_for(draft(model, req.turns, req.current), ANSWER_S)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except TimeoutError as e:
        raise HTTPException(504, "模型超时没有回答，请稍后再试") from e
    except Exception as e:
        raise HTTPException(502, f"模型调用失败：{str(e)[:200]}") from e
    spec = out.spec
    return {
        "reply": out.reply,
        "spec": spec and spec.model_dump(exclude_none=True),
        "lines": spec and {k: spec.lines(k) for k in ("zh", "en")},
    }


@router.post("/check")
def check_strategy(spec: RuleSpec):
    """Rules filled in by hand: checked and put into words. No model, saves nothing."""
    return {
        "spec": spec.model_dump(exclude_none=True),
        "lines": {k: spec.lines(k) for k in ("zh", "en")},
    }


def _save(spec: RuleSpec, strategy_id: Optional[str] = None) -> dict:
    try:
        return {"name": saved_strategies.save(spec, owner(), strategy_id)}
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except SQLAlchemyError as e:
        raise HTTPException(503, UNAVAILABLE) from e


@router.post("")
def create_strategy(spec: RuleSpec):
    return _save(spec)


@router.put("/{strategy_id}")
def update_strategy(strategy_id: str, spec: RuleSpec):
    return _save(spec, strategy_id)


@router.delete("/{strategy_id}")
def delete_strategy(strategy_id: str):
    try:
        gone = saved_strategies.remove(strategy_id, owner())
    except SQLAlchemyError as e:
        raise HTTPException(503, UNAVAILABLE) from e
    if not gone:
        raise HTTPException(404, "这个策略不存在，可能已经删除")
    return {"success": True}
