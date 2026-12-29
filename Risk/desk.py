"""Live side of the risk centre: check the holdings, then stream one real consultation.

Detection, portfolios and alert storage belong to `Sentinel`; the alert list, confirm and
ignore endpoints are in `routers/alerts.py`. This module only adds what the page needs to
watch a consultation while it happens.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sse_starlette import EventSourceResponse, ServerSentEvent

from LLM.workflow import Workflow
from Risk.consult import RiskRequest, analyze
from Risk.labels import TOOL_TITLES
from Risk.schemas import BEIJING, MarketEvent, iso
from Risk.transcript import _INTERNAL_TOOLS, _clean, consultation_steps, listen, redact
from Sentinel.detector import (
    DetectorConfig,
    detect_symbol_anomaly,
    fetch_and_detect,
)
from Sentinel.portfolios import load_portfolios, load_relations, universe_symbols
from Sentinel.runner import deterministic_alert_id
from Sentinel.schemas import Event, RiskAlert
from Sentinel.store import SentinelStore

SCAN_TTL_S = 300
RELATIONS = Path(__file__).parent / "examples" / "demo_event.json"
# Every rule off but the first, which always fires: yields the figures of a quiet day.
_MEASURE = DetectorConfig(
    vol_sigma_threshold=-1,
    volume_ratio_threshold=float("inf"),
    check_ma20_breakdown=False,
    check_ma50_breakdown=False,
)

Run = Callable[..., Awaitable[dict[str, Any]]]


class LiveRequest(BaseModel):
    event: MarketEvent | str = Field(description="事件，或一段新闻 / 公告原文")
    agents: Optional[list[str]] = None
    workflow: Optional[Workflow] = None

    def risk_request(self) -> RiskRequest:
        return RiskRequest.model_validate(
            {
                "events": [self.event],
                "agents": self.agents,
                "workflow": self.workflow,
                "portfolios": [p.model_dump(mode="json") for p in load_portfolios()],
                "relations": [
                    r.model_dump(mode="json") for r in load_relations(RELATIONS)
                ],
            }
        )


async def scan() -> dict[str, Any]:
    """Every holding with its latest completed day; `triggers` is empty when nothing is off."""
    portfolios = load_portfolios()
    names = {h.symbol: h.name for p in portfolios for h in p.holdings}
    found, failed, frames = await fetch_and_detect(universe_symbols(portfolios))
    alarms = {e.symbol: e for e in found}
    rows = []
    for symbol, bars in frames.items():
        event = alarms.get(symbol)
        if event is None:
            event = detect_symbol_anomaly(symbol, bars, config=_MEASURE)
            if event is None:
                failed.append(symbol)
                continue
            change = event.raw_data["return_1d"]
            event.raw_data["triggers"] = []
            event.title = f"{names[symbol]} 例行复核：当日 {change:+.2%}"
            event.summary = f"{symbol} 当日 {change:+.2%}，未触发异动规则。"
        raw = event.raw_data
        rows.append(
            {
                "symbol": symbol,
                "name": names[symbol],
                "as_of": raw["trading_day"],
                "return_1d": raw["return_1d"],
                "sigma": raw["sigma_multiple"],
                "triggers": raw["triggers"],
                "event": event.model_dump(mode="json"),
            }
        )
    rows.sort(key=lambda r: (not r["triggers"], -(r["sigma"] or 0)))
    return {
        "scanned_at": iso(datetime.now(BEIJING)),
        "portfolios": [p.name for p in portfolios],
        "holdings": rows,
        "failed": failed,
    }


_STAGE_FIELDS = ("stage", "agent", "vote", "error")


def live_message(step: dict[str, Any]) -> dict[str, Any] | None:
    """One raw transcript step -> what the page needs, without local paths or keys."""
    base = {"t_ms": step["t_ms"]}
    kind = step["kind"]
    if kind == "stage":
        fields = {k: step[k] for k in _STAGE_FIELDS if k in step}
        return {**base, "type": "stage", **fields}
    if kind == "tool_start":
        if step["tool"] in _INTERNAL_TOOLS:
            return None
        title = TOOL_TITLES.get(step["tool"]) or step["tool"]
        return {
            **base,
            "type": "tool",
            "agent": step.get("agent"),
            "title": title,
            "input": _clean(step.get("input"), 160),
        }
    if kind == "model_start":
        return {**base, "type": "thinking", "agent": step.get("agent")}
    if kind == "thought":
        text = _clean(step["text"], 800)
        return {**base, "type": "thought", "agent": step.get("agent"), "text": text}
    if kind == "reasoning":
        text = redact(step["text"])
        return {**base, "type": "reasoning", "agent": step.get("agent"), "text": text}
    if shown := consultation_steps([step]):
        return {**base, "type": "steps", "steps": shown}
    return None


def store_result(result: dict[str, Any], store: SentinelStore) -> str:
    """Keep the event and its alert in the sentinel database; returns the alert id."""
    now = iso(datetime.now(timezone.utc))
    raw = dict(result["event"])
    raw["detected_at"] = raw.get("detected_at") or now
    raw["occurred_at"] = raw.get("occurred_at") or raw["detected_at"]
    event = Event.model_validate(raw)
    alert = RiskAlert.model_validate(result["risk_alert"])
    alert.alert_id = deterministic_alert_id(event)
    store.save_event(event)
    return store.replace_pending_alert(alert).alert_id


async def stream(req: RiskRequest, run: Run) -> AsyncIterator[dict[str, Any]]:
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    def on_step(step: dict[str, Any]) -> None:
        if message := live_message(step):
            queue.put_nowait(message)

    def on_result(result: dict[str, Any]) -> None:
        alert_id = store_result(result, SentinelStore())
        queue.put_nowait({"type": "result", "alert_id": alert_id})

    async def work() -> None:
        try:
            with listen(on_step):
                out = await analyze(req, run, on_result)
            for f in out["failed"]:
                queue.put_nowait({"type": "error", "error": f["error"]})
        except Exception as e:
            text = f"{type(e).__name__}: {str(e)[:200]}"
            queue.put_nowait({"type": "error", "error": text})
        finally:
            queue.put_nowait(None)

    task = asyncio.create_task(work())
    try:
        while (message := await queue.get()) is not None:
            yield message
    finally:
        task.cancel()


def build_router(run: Run) -> APIRouter:
    router = APIRouter(prefix="/api/v1/risk")
    lock = asyncio.Lock()
    latest: tuple[float, dict[str, Any]] | None = None

    @router.get("/scan")
    async def get_scan(refresh: bool = False):
        nonlocal latest
        async with lock:
            if refresh or latest is None or time.time() - latest[0] > SCAN_TTL_S:
                try:
                    found = await scan()
                except Exception as e:
                    raise HTTPException(502, f"行情扫描失败：{str(e)[:200]}") from e
                if not found["holdings"]:
                    raise HTTPException(502, "没有取到行情数据，请稍后重试")
                latest = (time.time(), found)
            return {"success": True, **latest[1]}

    @router.post("/stream")
    async def post_stream(req: LiveRequest):
        async def events():
            async for m in stream(req.risk_request(), run):
                yield {"data": json.dumps(m, ensure_ascii=False, default=str)}

        return EventSourceResponse(
            events(),
            ping=15,
            ping_message_factory=lambda: ServerSentEvent(comment="ping"),
        )

    return router
