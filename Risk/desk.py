"""Live side of the risk centre: check the holdings, then stream one real consultation.

Detection, portfolios and alert storage belong to `Sentinel`; the alert list, confirm and
ignore endpoints are in `routers/alerts.py`. This module only adds what the page needs to
watch a consultation while it happens.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator
from sse_starlette import EventSourceResponse, ServerSentEvent

from Data.accounts import owner
from Data.positions import positions
from config import get_settings
from LLM.run_log import RunLog, wanted
from LLM.holdings_note import set_note, write_note
from LLM.workflow import Workflow
from Risk.aml import AML_ROLES
from Risk.consult import RiskRequest, analyze
from Risk.labels import TOOL_TITLES
from Risk.materials import Material, gather, prompt_blocks
from Risk.policy import ActiveRules, Grading, use_rules
from Risk.schemas import BEIJING, MarketEvent, iso
from Risk.transcript import _INTERNAL_TOOLS, _clean, consultation_steps, listen, redact
from Sentinel.detector import (
    DetectorConfig,
    detect_symbol_anomaly,
    fetch_and_detect,
)
from Sentinel.portfolios import (
    followed,
    load_portfolios,
    load_relations,
    universe_symbols,
)
from Sentinel.runner import deterministic_alert_id
from Sentinel.schemas import Event, Portfolio, RiskAlert
from Sentinel.policy import PolicyStore
from Sentinel.store import SentinelStore, owner_suffix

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
    event: MarketEvent | str | None = Field(
        default=None, description="事件，或一段新闻 / 公告原文"
    )
    alert_id: Optional[str] = Field(
        default=None, description="已有预警的编号，结论写回这条预警"
    )
    agents: Optional[list[str]] = None
    workflow: Optional[Workflow] = None

    @model_validator(mode="after")
    def _one_subject(self) -> "LiveRequest":
        if (self.event is None) == (self.alert_id is None):
            raise ValueError("event 和 alert_id 要且只能给一个")
        # A bank case comes from its stored alert, so its level cannot be sent in.
        if (
            isinstance(self.event, MarketEvent)
            and self.event.event_type == "suspicious_transaction"
        ):
            raise ValueError("可疑交易请从已有的案例发起会诊")
        return self

    def risk_request(self, user_id: str = "") -> RiskRequest:
        """An empty `user_id` means the sample portfolios of the patrol."""
        portfolios, own = followed(user_id)
        if own:  # a stock that is only watched is no position
            for p in portfolios:
                p.holdings = [h for h in p.holdings if h.weight > 0]
            portfolios = [p for p in portfolios if p.holdings]
        return RiskRequest.model_validate(
            {
                "events": [self.event],
                "agents": self.agents,
                "workflow": self.workflow,
                "portfolios": [p.model_dump(mode="json") for p in portfolios],
                "relations": [
                    r.model_dump(mode="json") for r in load_relations(RELATIONS)
                ],
            }
        )


async def scan(
    portfolios: Optional[list[Portfolio]] = None, own: bool = False
) -> dict[str, Any]:
    """Every holding with its latest completed day; `triggers` is empty when nothing is off."""
    portfolios = portfolios or load_portfolios()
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
        "own": own,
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


@dataclass
class Target:
    """A stored alert that asked for a consultation. `owner` is the owner of the row."""

    alert_id: str
    owner: str
    event: Event


def default_team(event: MarketEvent) -> tuple[list[str], list[tuple[str, str]]]:
    """Who works on this event when no workflow is chosen, and who reads whom."""
    if event.event_type == "suspicious_transaction":
        first = [r for r in AML_ROLES if r != "aml-sceptic"]
        return list(AML_ROLES), [(r, "aml-sceptic") for r in first]
    s = get_settings()
    names = s.risk_panel if event.symbol else s.macro_panel
    return [n.strip() for n in names.split(",") if n.strip()], []


async def materials_of(alert_id: str, user_id: str) -> dict[str, Any]:
    """What a consultation about this alert would be given, before it is started."""
    detail = await asyncio.to_thread(
        SentinelStore(owner=user_id).get_alert_detail, alert_id
    )
    if detail is None:
        raise HTTPException(404, f"预警不存在: {alert_id}")
    if detail["event"] is None:
        return {"success": True, "materials": [], "roles": [], "edges": []}
    event = MarketEvent.model_validate(detail["event"].model_dump(mode="json"))
    found = await gather(event, user_id, alert_id)
    roles, edges = default_team(event)
    return {
        "success": True,
        "roles": roles,
        "edges": edges,
        "materials": [m.model_dump(mode="json") for m in found],
    }


def find_target(alert_id: str, user_id: str) -> Target:
    store = SentinelStore(owner=user_id)
    detail = store.get_alert_detail(alert_id)
    if detail is None:
        raise HTTPException(404, f"预警不存在: {alert_id}")
    if detail["alert"].status != "pending":
        raise HTTPException(409, "这条预警已经处理过，不能再会诊")
    if detail["event"] is None:
        raise HTTPException(409, "没有找到这条预警的原始事件，不能会诊")
    owner = user_id if detail["private"] else ""
    return Target(alert_id, owner, detail["event"])


def update_target(result: dict[str, Any], target: Target) -> str:
    """Write the conclusion into the alert that asked for it. If a person has decided in the
    meantime, their decision stays and a market consultation is kept beside it."""
    store = SentinelStore(owner=target.owner)
    before = store.get_alert(target.alert_id)
    if before is None:
        raise RuntimeError("会诊期间这条预警被删除，结论没有保存")
    votes = result["risk_alert"].get("agent_votes") or []
    if votes and all(v.get("degraded") for v in votes):
        raise RuntimeError("所有角色都没有完成，原预警没有改动")
    now = iso(datetime.now(timezone.utc))
    new = {**result["risk_alert"], "consulted_at": now}
    if result["event"]["event_type"] == "suspicious_transaction":
        if before.status != "pending":
            raise RuntimeError("会诊期间已有人工结论，会诊意见没有写入")
        # Title, level, checklist and advice belong to the rule that raised the case.
        kept = (
            "aml_panel",
            "consultation_steps",
            "rule_version",
            "consulted_at",
            "materials",
            "workflow",
        )
        new = {
            **before.model_dump(mode="json"),
            **{k: new[k] for k in kept if k in new},
        }
    alert = RiskAlert.model_validate(
        {
            **new,
            "alert_id": before.alert_id,
            "event_id": before.event_id,
            "created_at": before.created_at,
        }
    )
    return store.replace_pending_alert(alert).alert_id


def store_result(result: dict[str, Any], store: SentinelStore) -> str:
    """Keep the event and its alert in the sentinel database; returns the alert id."""
    now = iso(datetime.now(timezone.utc))
    raw = dict(result["event"])
    raw.pop("background", None)  # what others recorded is no part of the event
    raw["detected_at"] = raw.get("detected_at") or now
    raw["occurred_at"] = raw.get("occurred_at") or raw["detected_at"]
    event = Event.model_validate(raw)
    alert = RiskAlert.model_validate({**result["risk_alert"], "consulted_at": now})
    known = store.alert_for_event(event.event_id)
    # Two people may consult about the same event.
    alert.alert_id = (
        known.alert_id
        if known
        else deterministic_alert_id(event) + owner_suffix(store.owner)
    )
    store.save_event(event)
    return store.replace_pending_alert(alert).alert_id


async def stream(
    req: RiskRequest,
    run: Run,
    user_id: str = "",
    note: str = "",
    target: Optional[Target] = None,
    materials: Optional[list[Material]] = None,
    rules: Optional[ActiveRules] = None,
    log: Optional[RunLog] = None,
) -> AsyncIterator[dict[str, Any]]:
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    def on_step(step: dict[str, Any]) -> None:
        if log:
            log.add(step)
        if message := live_message(step):
            queue.put_nowait(message)

    def on_result(result: dict[str, Any]) -> None:
        result["risk_alert"]["materials"] = [
            m.model_dump(mode="json") for m in materials or []
        ]
        result["risk_alert"]["workflow"] = (
            req.workflow.model_dump(mode="json") if req.workflow else None
        )
        try:
            alert_id = (
                update_target(result, target)
                if target
                else store_result(result, SentinelStore(owner=user_id))
            )
        except RuntimeError as e:
            if log:
                log.finish("error", str(e))
            queue.put_nowait({"type": "error", "error": str(e)})
            return
        if log:
            summary = result["risk_alert"].get("title") or ""
            log.finish("done", summary, alert_id=alert_id)
        queue.put_nowait({"type": "result", "alert_id": alert_id})

    async def work() -> None:
        set_note(note)  # this task has its own context
        use_rules(rules or ActiveRules())
        try:
            with listen(on_step):
                out = await analyze(req, run, on_result)
            for f in out["failed"]:
                if log:
                    log.finish("error", f["error"])
                queue.put_nowait({"type": "error", "error": f["error"]})
        except Exception as e:
            text = f"{type(e).__name__}: {str(e)[:200]}"
            if log:
                log.finish("error", text)
            queue.put_nowait({"type": "error", "error": text})
        finally:
            queue.put_nowait(None)
            if log:
                await log.keep()

    task = asyncio.create_task(work())
    try:
        while (message := await queue.get()) is not None:
            yield message
    finally:
        task.cancel()


def build_router(run: Run) -> APIRouter:
    router = APIRouter(prefix="/api/v1/risk")
    lock = asyncio.Lock()
    # Per list of stocks, not per person: the prices are the same for everybody.
    latest: dict[tuple[str, ...], tuple[float, dict[str, Any]]] = {}

    @router.get("/scan")
    async def get_scan(refresh: bool = False):
        portfolios, own = await asyncio.to_thread(followed, owner())
        if not any(p.holdings for p in portfolios):
            nothing: dict[str, Any] = {"holdings": [], "failed": [], "portfolios": []}
            at = datetime.now(BEIJING).isoformat(timespec="seconds")
            return {"success": True, "scanned_at": at, "own": own, **nothing}
        key = (
            str(own),
            *(f"{h.symbol}|{h.name}" for p in portfolios for h in p.holdings),
        )
        async with lock:
            now = time.time()
            for old in [k for k, v in latest.items() if now - v[0] > SCAN_TTL_S]:
                del latest[old]
            if refresh or key not in latest:
                try:
                    found = await scan(portfolios, own)
                except Exception as e:
                    raise HTTPException(502, f"行情扫描失败：{str(e)[:200]}") from e
                if not found["holdings"]:
                    raise HTTPException(502, "没有取到行情数据，请稍后重试")
                latest[key] = (now, found)
            return {"success": True, **latest[key][1]}

    @router.get("/materials")
    async def get_materials(alert_id: str):
        return await materials_of(alert_id, owner())

    @router.post("/stream")
    async def post_stream(req: LiveRequest):
        user_id = person = owner()
        target = None
        if req.alert_id:
            target = await asyncio.to_thread(find_target, req.alert_id, user_id)
            event = target.event.model_dump(mode="json")
            req = req.model_copy(update={"event": MarketEvent.model_validate(event)})
        event = (
            MarketEvent.from_text(req.event, datetime.now(timezone.utc))
            if isinstance(req.event, str)
            else req.event
        )
        assert event is not None  # the request has an event or an alert
        materials = await gather(event, user_id, req.alert_id or "")
        rules = await asyncio.to_thread(PolicyStore(user_id).active)
        own = rules.grading != Grading() or any(m.private for m in materials)
        if target:
            if not target.owner and user_id and own:
                # Everybody reads a shared alert. With private material or rules the
                # consultation goes into this account's own copy instead.
                copy = await asyncio.to_thread(
                    SentinelStore(owner=user_id).own_copy, target.alert_id
                )
                if copy is not None:
                    target = Target(copy.alert_id, user_id, target.event)
            if not target.owner:
                user_id = ""  # no personal holdings either
        event = event.model_copy(update={"background": prompt_blocks(materials)})
        req = req.model_copy(update={"event": event})
        # Today's prices first: the weights in the request follow from them.
        note = write_note(await positions(user_id)) if user_id else ""
        request = await asyncio.to_thread(req.risk_request, user_id)

        save_run = await asyncio.to_thread(wanted)
        log = RunLog("risk", event.title, person, save_run)

        async def events():
            async for m in stream(
                request, run, user_id, note, target, materials, rules, log
            ):
                yield {"data": json.dumps(m, ensure_ascii=False, default=str)}

        return EventSourceResponse(
            events(),
            ping=15,
            ping_message_factory=lambda: ServerSentEvent(comment="ping"),
        )

    return router
