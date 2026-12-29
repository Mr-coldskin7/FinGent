"""Risk consultation entry point (contract §2): portfolios + events + relations -> alerts.

    uv run python -m Risk.consult Risk/examples/demo_event.json
    uv run python -m Risk.consult case.json --agents risk-manager,my-custom-role

The file holds {"portfolios", "events", "relations"?, "agents"?}. An event may be plain text.
Every consultation is saved as JSON (alert + transcript) and as a Markdown report.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from pydantic import BaseModel, Field

from LLM.workflow import Workflow
from Risk.report import render_report
from Risk.schemas import MarketEvent, Portfolio, RelationEdge
from Risk.transcript import save_consultation

MAX_PARALLEL = 2
RUN_TIMEOUT_S = 300.0


class RiskRequest(BaseModel):
    portfolios: list[Portfolio] = Field(default_factory=list)
    events: list[MarketEvent | str] = Field(min_length=1, max_length=20)
    relations: list[RelationEdge] = Field(default_factory=list)
    agents: Optional[list[str]] = Field(
        default=None, description="会诊名单，缺省按事件类型取默认名单"
    )
    workflow: Optional[Workflow] = Field(
        default=None,
        description="有向无环图：连线 (a, b) 表示 b 能看到 a 的结论；优先于 agents",
    )


async def analyze(
    req: RiskRequest,
    run: Callable[..., Awaitable[dict[str, Any]]],
    on_result: Optional[Callable[[dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    """One alert per event, in input order. A failed event is reported, not dropped."""
    now = datetime.now(timezone.utc)
    events = [
        MarketEvent.from_text(e, now) if isinstance(e, str) else e for e in req.events
    ]
    # Number alerts per (day, symbol) so ids stay unique and identical on a rerun.
    counts: dict[tuple[Any, Any], int] = {}
    seqs = []
    for e in events:
        key = (e.day(), e.symbol)
        counts[key] = counts.get(key, 0) + 1
        seqs.append(counts[key])
    gate = asyncio.Semaphore(MAX_PARALLEL)

    async def one(event: MarketEvent, seq: int) -> dict[str, Any]:
        async with gate:
            try:
                result = await asyncio.wait_for(
                    run(
                        "",
                        f"consult_{uuid.uuid4().hex[:8]}",
                        agents=req.agents,
                        workflow=req.workflow,
                        event=event,
                        portfolios=req.portfolios,
                        relations=req.relations,
                        alert_seq=seq,
                    ),
                    RUN_TIMEOUT_S,
                )
            except Exception as e:
                return {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        if result.get("risk_alert") and on_result:
            on_result(result)
        return result

    results = await asyncio.gather(*(one(e, s) for e, s in zip(events, seqs)))
    alerts = [r["risk_alert"] for r in results if r.get("risk_alert")]
    failed = [
        {
            "event_id": e.event_id,
            "error": str(r.get("error") or r.get("result") or "未生成风险提示")[:200],
        }
        for e, r in zip(events, results)
        if not r.get("risk_alert")
    ]
    out: dict[str, Any] = {
        "success": bool(alerts),
        "alerts": alerts,
        "failed": failed,
    }
    if not alerts:
        out["error"] = "所有事件都没有生成风险提示，原因见 failed"
    return out


async def _run_file(req: RiskRequest, out: Path, paths: list[Path]) -> dict[str, Any]:
    from langgraph.checkpoint.memory import MemorySaver

    from config import get_settings
    from LLM.graph import assemble_fin_graph
    from LLM.llm import create_chat_model
    from LLM.registry import resolve

    s = get_settings()
    names = (
        (req.workflow.nodes if req.workflow else [])
        or req.agents
        or [
            n.strip() for n in f"{s.risk_panel},{s.macro_panel}".split(",") if n.strip()
        ]
    )
    names = list(dict.fromkeys(names))
    resolve(names)  # unknown role -> clear error before any model call
    graph = assemble_fin_graph(create_chat_model(), MemorySaver(), agent_names=names)

    def save(result: dict[str, Any]) -> None:
        path = save_consultation(result, out)
        saved = json.loads(path.read_text(encoding="utf-8"))
        path.with_suffix(".md").write_text(render_report(saved), encoding="utf-8")
        paths.append(path)

    return await analyze(req, graph.run, save)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m Risk.consult")
    ap.add_argument("case", type=Path)
    ap.add_argument("--agents", help="逗号分隔的角色名，缺省按事件类型取默认名单")
    ap.add_argument("--out", type=Path, default=Path("Reports/consultations"))
    args = ap.parse_args(argv)
    req = RiskRequest.model_validate_json(args.case.read_text(encoding="utf-8"))
    if args.agents:
        req.agents = [a.strip() for a in args.agents.split(",") if a.strip()]
    paths: list[Path] = []
    # Progress prints go to stderr so stdout stays valid JSON.
    with contextlib.redirect_stdout(sys.stderr):
        result = asyncio.run(_run_file(req, args.out, paths))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    for p in paths:
        print(f"已保存：{p}（报告：{p.with_suffix('.md').name}）", file=sys.stderr)
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
