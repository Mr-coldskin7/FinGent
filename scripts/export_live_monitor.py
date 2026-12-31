"""Export one isolated Sentinel patrol, or validate the exact file being published."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from config import ENV_FILE
from scripts.audit_release_replay import (
    Violation,
    check_holdings,
    read,
    require,
    scan,
    stamp,
    unique_object,
    write_checked,
)
from scripts.probe_sources import SOURCES, probe_sources
from Sentinel.export_replay import KEY_PREFIX, audit_replay_payload
from Sentinel.notifier import notify_alert
from Sentinel.portfolios import load_portfolios
from Sentinel.runner import SHANGHAI, run_sentinel_cycle
from Sentinel.schemas import Event, PushLog, RiskAlert
from Sentinel.store import SentinelStore

Row = dict[str, Any]
PORTFOLIOS = Path("config/portfolios.yaml")
LEVELS = ("HIGH", "MEDIUM", "LOW")
DISCLAIMER = "本页面仅展示样例机构组合的公开市场风险监测结果，供技术演示使用，不构成任何投资建议。"


def infer_region(event: Event) -> str:
    raw = event.raw_data
    if raw.get("region"):
        return raw["region"]
    symbol = (event.symbol or "").upper()
    source = event.source_name.upper()
    if event.event_type == "macro_event":
        clues = " ".join(
            [
                event.event_id,
                symbol,
                source,
                event.title,
                *(
                    str(raw.get(k, ""))
                    for k in ("macro_node_id", "macro_id", "category")
                ),
            ]
        ).upper()
        if any(x in clues for x in ("HKMA", "HIBOR", "HK_", "金管局")):
            return "HK"
        if "CN_" in clues or "LPR" in clues:
            return "CN"
        return "MACRO"
    if symbol.endswith(".HK") or any(
        x in source for x in ("披露易", "HKEX", "金管局", "HKMA", "证监会", "SFC")
    ):
        return "HK"
    if (
        symbol.endswith((".SS", ".SZ", ".BJ"))
        or "东方财富" in source
        or "EASTMONEY" in source
    ):
        return "CN"
    if (
        str(event.event_type) == "crypto_event"
        or symbol in {"BTC", "ETH", "USDT", "USDC"}
        or symbol.endswith(("-USD", "-USDT"))
    ):
        return "CRYPTO"
    return "US"


def is_simulated(event: Event) -> bool:
    return (
        bool(event.raw_data.get("is_simulated"))
        or str(event.event_type) == "suspicious_transaction"
        or "模拟" in event.source_name
    )


def _publication_time(value: str) -> datetime | None:
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        # Validate the calendar date without assuming midnight.
        date.fromisoformat(value)
        return None
    return stamp(value, "occurred")


def _discovery_delay(occurred_at: str, detected_at: str) -> int | None:
    occurred = _publication_time(occurred_at)
    detected = stamp(detected_at, "detected")
    if occurred is None or detected < occurred:
        return None
    return int((detected - occurred).total_seconds())


def public_alert(event: Event, alert: RiskAlert, push: PushLog | None) -> Row:
    # Positive field list: never serialize raw provider responses, push errors or account details.
    raw = {**(getattr(alert, "raw_data", None) or {}), **event.raw_data}
    return dict(
        alert_id=alert.alert_id,
        event_id=event.event_id,
        symbol=event.symbol or alert.symbol,
        related_symbols=event.related_symbols,
        region=infer_region(event),
        event_type=event.event_type,
        risk_level=alert.risk_level,
        is_simulated=is_simulated(event)
        or bool(raw.get("is_simulated") or getattr(alert, "is_simulated", False)),
        sentiment=raw.get("sentiment", getattr(alert, "sentiment", "")),
        title=alert.title or event.title,
        summary=event.summary,
        impact_analysis=alert.impact_analysis,
        llm_reason=raw.get("llm_reason", getattr(alert, "llm_reason", "")),
        action_recommendations=alert.action_recommendations,
        human_confirm_items=[
            i.model_dump(include={"id", "reason_type", "text"})
            for i in alert.human_confirm_items
        ],
        affected_holdings=[
            h.model_dump(
                include={
                    "portfolio_id",
                    "portfolio_name",
                    "symbol",
                    "relation",
                    "weight",
                    "transmission_path",
                }
            )
            for h in alert.affected_holdings
        ],
        timestamps=dict(
            occurred_at=event.occurred_at,
            detected_at=event.detected_at,
            pushed_at=push.sent_at
            if push and push.status in ("sent", "dry_run")
            else None,
            discovery_delay_sec=_discovery_delay(event.occurred_at, event.detected_at),
        ),
        push_status=push.status if push else "skipped",
        push_channel=push.channel if push else None,
        source_name=event.source_name,
        source_url=event.source_url,
    )


def counts(alerts: list[Row]) -> dict[str, int]:
    return {level: sum(a["risk_level"] == level for a in alerts) for level in LEVELS}


def audit_monitor(data: Row) -> None:
    public = {
        p.portfolio_id: p
        for p in load_portfolios(PORTFOLIOS)
        if "样例" in p.category or "样例" in p.name
    }
    text = json.dumps(data, ensure_ascii=False, allow_nan=False)
    require(not audit_replay_payload(text), "replay privacy")
    scan(data, public)
    decoded = unquote(text)
    require(
        not re.search(
            rf"(?<![a-z0-9]){KEY_PREFIX}[\w-]+|(?<![a-z])[a-z]:[/\\]|/(?:Users|home)/",
            decoded,
            re.I,
        ),
        "credential or local path",
    )
    require(
        not re.search(
            r"(?<![a-z])(?!(?:https)://)[a-z][a-z0-9+.-]*://|(?:javascript|data|mailto):",
            decoded,
            re.I,
        ),
        "non-HTTPS URL",
    )
    for key in (
        "FEISHU_WEBHOOK_URL",
        "FEISHU_WEBHOOK_SECRET",
        "FRED_API_KEY",
        "OPENAI_API_KEY",
    ):
        secret = os.getenv(key)
        require(not secret or secret not in decoded, "environment credential")
    require(
        data["schema_version"] == "1.0"
        and type(data["is_fallback_replay"]) is bool
        and data["disclaimer"] == DISCLAIMER,
        "monitor metadata",
    )
    stamp(data["last_checked_at"], "patrol")
    alerts, sources, summary = data["alerts"], data["sources"], data["summary"]
    require(isinstance(alerts, list) and isinstance(sources, list), "monitor lists")
    require(
        len(sources) == len(SOURCES)
        and {s["source_id"] for s in sources} == {s.source_id for s in SOURCES},
        "source set",
    )
    for s in sources:
        require(
            s["status"] in ("ok", "degraded", "down")
            and s["url"]
            and s["name_en"]
            and s["name_zh"],
            "source status",
        )
    require(
        summary["total_alerts"] == len(alerts)
        and summary["counts_by_level"] == counts(alerts)
        and summary["sources_total"] == len(sources)
        and summary["sources_ok"] == sum(s["status"] == "ok" for s in sources),
        "monitor summary",
    )
    check_holdings(
        {**data, "portfolios": [p.model_dump() for p in public.values()]}, public, False
    )
    for a in alerts:
        require(
            a["risk_level"] in LEVELS and type(a["is_simulated"]) is bool,
            "alert metadata",
        )
        for h in a["affected_holdings"]:
            require(
                h["portfolio_name"] == public[h["portfolio_id"]].name, "non-sample name"
            )
        for key in ("occurred_at", "detected_at", "pushed_at"):
            value = a["timestamps"][key]
            if key == "occurred_at":
                if _publication_time(value) is None:
                    require(
                        a["timestamps"].get("discovery_delay_sec") is None,
                        "day-only latency",
                    )
            elif key != "pushed_at" or value is not None:
                stamp(value, key)


def offline_sources() -> list[Row]:
    # No fabricated successful probes, latencies or outage claims in a historic pack.
    return [
        dict(
            s._asdict(),
            status="degraded",
            http_status=None,
            latency_ms=None,
            checked_at=None,
            note="Offline replay: not probed",
        )
        for s in SOURCES
    ]


async def push_new_high(data: Row, alerts: list[RiskAlert], state: Path):
    """Cache only successful deliveries. A failure remains eligible on the next patrol."""
    sent = read(state) if state.is_file() else {}
    for row, alert in zip(data["alerts"], alerts, strict=True):
        if alert.risk_level != "HIGH" or row["is_simulated"]:
            continue
        key = alert.alert_id
        if key not in sent:
            logs = await notify_alert(alert, wecom_url="")
            if not logs or logs[0].status != "sent":
                row.update(push_status="failed", push_channel="feishu")
                row["timestamps"]["pushed_at"] = None
                continue
            sent[key] = {
                "pushed_at": logs[0].sent_at,
                "detected_at": row["timestamps"]["detected_at"],
            }
        row.update(push_status="sent", push_channel="feishu")
        # A repeated event must show its first detection, not a later cycle's time.
        times = row["timestamps"]
        times["pushed_at"] = sent[key]["pushed_at"]
        times["detected_at"] = sent[key]["detected_at"]
        times["discovery_delay_sec"] = _discovery_delay(
            times["occurred_at"], times["detected_at"]
        )
    audit_monitor(data)
    write_checked(state, dict(list(sent.items())[-2000:]))


async def export(args: argparse.Namespace) -> Row:
    pack: Path | None = args.offline_pack
    if pack:
        require(pack.is_dir() and any(pack.glob("*.csv")), "offline pack missing")
        sources = offline_sources()
    elif args.sources_file:
        sources = json.loads(
            args.sources_file.read_bytes(), object_pairs_hook=unique_object
        )
    else:
        sources = await probe_sources()
    filings = pack / "filings_8k.json" if pack else None
    news = pack / "news.json" if pack else None
    with tempfile.TemporaryDirectory() as temp:
        store = SentinelStore(Path(temp) / "patrol.sqlite3")
        report = await run_sentinel_cycle(
            store=store,
            portfolios_path=PORTFOLIOS,
            relations_path=Path("config/relations.yaml"),
            data_dir=pack,
            target_day=args.date,
            enable_8k=not pack,
            enable_news=not pack,
            enable_macro=True,
            filings_8k_file=filings if filings and filings.is_file() else None,
            news_file=news if news and news.is_file() else None,
            dry_run_push=not args.allow_real_push,
        )
        events = {
            e.event_id: e for e in store.list_events(limit=report.detected_events)
        }
        alerts = store.list_alerts(limit=report.new_alerts)
        pushes = {p.alert_id: p for p in store.list_push_logs()}
        if pack:
            pushes = {
                k: p.model_copy(update={"channel": "dry_run"})
                for k, p in pushes.items()
            }
        rows = [
            public_alert(events[a.event_id], a, pushes.get(a.alert_id)) for a in alerts
        ]
    checked = datetime.now(SHANGHAI).isoformat(timespec="seconds")
    if pack:
        checked = max(
            (e.detected_at for e in events.values()),
            default=f"{args.date}T20:36:00+08:00",
        )
    data: Row = dict(
        schema_version="1.0",
        generated_by="offline-pack"
        if pack
        else ("github-actions" if os.getenv("GITHUB_ACTIONS") else "local"),
        last_checked_at=checked,
        interval_minutes=25,
        is_fallback_replay=bool(pack),
        disclaimer=DISCLAIMER,
        summary=dict(
            scanned_portfolios=len(load_portfolios(PORTFOLIOS)),
            scanned_symbols=report.scanned_symbols,
            total_alerts=len(rows),
            counts_by_level=counts(rows),
            sources_ok=sum(s["status"] == "ok" for s in sources),
            sources_total=len(sources),
        ),
        sources=sources,
        alerts=rows,
        failed_symbols=report.failed_symbols,
        failed_sources=getattr(report, "failed_sources", []),
    )
    audit_monitor(data)
    if args.push_new_high and os.getenv("FEISHU_WEBHOOK_URL", "").strip():
        await push_new_high(data, alerts, args.push_new_high)
    return data


def main() -> int:
    load_dotenv(ENV_FILE, override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--offline-pack", type=Path)
    mode.add_argument("--check", type=Path)
    parser.add_argument("--date", type=date.fromisoformat)
    parser.add_argument("--sources-file", type=Path)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "Frontend/public/monitor.json"
    )
    push = parser.add_mutually_exclusive_group()
    push.add_argument(
        "--allow-real-push",
        action="store_true",
        help="Manual Feishu delivery for HIGH and MEDIUM",
    )
    push.add_argument(
        "--push-new-high",
        type=Path,
        metavar="STATE",
        help="Scheduled Feishu delivery, deduplicated by alert ID",
    )
    args = parser.parse_args()
    if bool(args.offline_pack) != bool(args.date) or (
        args.offline_pack
        and (args.sources_file or args.allow_real_push or args.push_new_high)
    ):
        parser.error("Use --offline-pack with --date only, without live probes or push")
    # The runner also reads WeCom from the environment. This CLI targets Feishu only.
    os.environ.pop("WECOM_WEBHOOK_URL", None)
    try:
        if args.check:
            data = read(args.check)
            audit_monitor(data)
        else:
            data = asyncio.run(export(args))
            write_checked(args.output, data)
        print("PASS (0 violations)", json.dumps(data["summary"]))
        return 0
    except Violation as exc:
        print("Export blocked:", exc, file=sys.stderr)
    except Exception as exc:
        print("Export failed:", type(exc).__name__, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
