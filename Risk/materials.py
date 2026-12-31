"""What the system already knows about the subject of a consultation.

The risk centre collects alerts, filings, bank records, feeds and imported tables. A
consultation should see all of it, not only the event it was started from. Each piece found
here is shown to the person and, as fenced data, to every role.

Two limits: market material is never newer than the event (no hindsight), and private
material is marked, so that it cannot end up in an alert that everybody reads.
"""

from __future__ import annotations

import asyncio
import re
from datetime import date, datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel

from Risk.schemas import BEIJING, MarketEvent
from Sentinel.aml_alerts import split_payments
from Sentinel.financials import fetch_financial_events, load_credit_watch
from Sentinel.imports import ImportStore
from Sentinel.mine import MineStore
from Sentinel.newsroom import NewsStore, mentioned, title_key
from Sentinel.payments import simulated_payments
from Sentinel.portfolios import (
    DEFAULT_RELATIONS_PATH,
    followed,
    load_portfolios,
    load_relations,
    match_affected_holdings,
)
from Sentinel.rss_watch import RssStore
from Sentinel.schemas import Event, normalize_symbol
from Sentinel.store import CATEGORY_LABELS, SentinelStore, owner_suffix
from Sentinel.suspicious_tx import get_simulated_transactions

LOOKBACK_DAYS = 30
FINANCIALS_TIMEOUT_S = 20
MAX_EACH = 6
MAX_CHARS = 2500  # per data source

Kind = Literal[
    "alert",
    "holding",
    "relation",
    "financials",
    "transaction",
    "payment",
    "feed",
    "note",
]
LABELS: dict[Kind, str] = {
    "alert": "相关预警",
    "holding": "受影响的持仓",
    "relation": "上下游关系",
    "financials": "财报",
    "transaction": "银行流水",
    "payment": "付款记录",
    "feed": "信息源",
    "note": "导入的公司备注",
}


class Material(BaseModel):
    kind: Kind
    label: str
    title: str
    detail: str = ""
    date: str = ""
    alert_id: str = ""
    private: bool = False
    simulated: bool = False
    # False: shown to the person and used by the calculation, but not put into prompts.
    for_roles: bool = True


def _m(kind: Kind, title: str, **more: Any) -> Material:
    return Material(kind=kind, label=LABELS[kind], title=title, **more)


def prompt_blocks(materials: list[Material]) -> dict[str, str]:
    """Data source -> its records as text for the roles that are connected to it."""
    found: dict[str, list[str]] = {}
    for m in materials:
        if m.for_roles:
            line = (
                f"[{m.label}]{'（模拟数据）' if m.simulated else ''} {m.date} {m.title}"
            )
            found.setdefault(m.kind, []).append(
                line + (f"：{m.detail}" if m.detail else "")
            )
    # Nothing inside may open or close a fence.
    return {
        kind: "\n".join(lines).replace("<", "‹").replace(">", "›")[:MAX_CHARS]
        for kind, lines in found.items()
    }


def _plain(name: str) -> str:
    """A party name without the synthetic id and brackets around it."""
    inner = re.search(r"SIM-CP-[\w-]+（(.+?)）", name)
    text = inner.group(1) if inner else name
    return re.sub(r"[\s·.,，。]|（.*?）|\(.*?\)", "", text).casefold()


def _same(a: str, b: str) -> bool:
    x, y = _plain(a), _plain(b)
    if min(len(x), len(y)) < 2:
        return False
    # A short name inside a longer one only counts when it is long enough to be a name.
    return x == y or (min(len(x), len(y)) >= 4 and (x in y or y in x))


def _names(user_id: str, companies: list[dict[str, Any]]) -> dict[str, str]:
    """Company name -> symbol, from every list this account can see."""
    portfolios = [*load_portfolios(), *followed(user_id)[0]]
    found = {h.name: h.symbol for p in portfolios for h in p.holdings}
    found |= {c["name"]: c["symbol"] for c in load_credit_watch()["companies"]}
    found |= {c["name"]: c["symbol"] for c in companies}
    return {n: s for n, s in found.items() if len(n) >= 2}


def _alerts(
    store: SentinelStore,
    event: MarketEvent,
    alert_id: str,
    symbols: dict[str, str],
    parties: list[str],
    until: date | None,
    demo: bool,
) -> list[Material]:
    tail = owner_suffix(store.owner)
    base = event.event_id.removesuffix(tail) if tail else event.event_id
    out = []
    since = (until or datetime.now(BEIJING).date()) - timedelta(days=LOOKBACK_DAYS)
    for row in store.list_alert_rows(urgent_first=True, limit=500, simulated=demo):
        alert = row["alert"]
        if alert.alert_id == alert_id or alert.event_id in (event.event_id, base):
            continue
        other = store.get_event(alert.event_id)
        if other is None:
            continue
        why = ""
        if other.event_type == "suspicious_transaction":
            shared = [
                p for p in _parties(other.raw_data) if any(_same(p, q) for q in parties)
            ]
            if shared:
                why = f"出现同一方“{shared[0]}”"
        else:
            day = _day(other)
            if day is None or day < since or (until and day > until):
                continue
            hit = next(
                (s for s in [other.symbol, *other.related_symbols] if s in symbols),
                None,
            )
            why = symbols[hit] if hit else ""
        if why:
            state = {"pending": "待处理", "confirmed": "已确认"}.get(
                alert.status, "已忽略"
            )
            out.append(
                _m(
                    "alert",
                    re.sub(r"^(【模拟数据】|(HIGH|MEDIUM|LOW)：)", "", alert.title),
                    detail=f"{CATEGORY_LABELS[row['category']]}，"
                    f"{alert.risk_level}，{state}；关联：{why}。{other.summary[:240]}",
                    date=other.occurred_at[:10],
                    alert_id=alert.alert_id,
                    # Bank cases are per account by design, also the simulated ones.
                    private=row["private"] and not row["is_simulated"],
                    simulated=row["is_simulated"],
                )
            )
    return out[:MAX_EACH]


def _day(event: Event) -> date | None:
    return MarketEvent.model_validate(event.model_dump(mode="json")).day()


def _parties(raw: dict[str, Any]) -> list[str]:
    """Counterparties, payers and payees of a bank case."""
    rows = [raw.get("payment") or {}, *(raw.get("matched_transactions") or [])]
    names = [
        r.get(k)
        for r in rows
        if isinstance(r, dict)
        for k in ("counterparty", "account_name", "payer", "payee")
    ]
    return list(dict.fromkeys(n for n in names if n))


def _records(
    parties: list[str], known: set[str], imports: ImportStore, demo: bool
) -> list[Material]:
    """Bank records with the same party, beyond those the case already contains."""
    out: list[Material] = []
    mine = imports.rows("transactions")
    built_in = (
        [t.model_dump(mode="json") for t in get_simulated_transactions()]
        if demo
        else []
    )
    for rows, simulated in ((mine, False), (built_in, True)):
        hits = [
            r
            for r in rows
            if r["tx_id"] not in known
            and any(
                _same(p, r[k])
                for p in parties
                for k in ("counterparty", "account_name")
            )
        ]
        for r in sorted(hits, key=lambda r: r["timestamp"], reverse=True)[:MAX_EACH]:
            way = "转入" if r["direction"] == "in" else "转出"
            out.append(
                _m(
                    "transaction",
                    f"{r['account_name']} {way} {r['amount']:,.0f} {r['currency']}",
                    detail=f"对手方 {r['counterparty']}；备注 {r['memo'] or '无'}",
                    date=r["timestamp"][:10],
                    private=not simulated,
                    simulated=simulated,
                )
            )
    paid, waiting = split_payments(imports.rows("payments"))
    sim_paid, sim_waiting = simulated_payments() if demo else ([], [])
    for done, todo, simulated in (
        (paid, waiting, False),
        (sim_paid, sim_waiting, True),
    ):
        hits = [
            (p, state)
            for ps, state in ((done, "已执行"), (todo, "待执行"))
            for p in ps
            if p.payment_id not in known
            and any(_same(q, n) for q in parties for n in (p.payer, p.payee))
        ]
        hits.sort(key=lambda h: h[0].submitted_at, reverse=True)
        for p, state in hits[:MAX_EACH]:
            out.append(
                _m(
                    "payment",
                    f"{p.payer} 向 {p.payee} 付款 HK${p.amount_hkd:,.0f}（{state}）",
                    detail=f"收款账户 {p.payee_account}；备注 {p.memo or '无'}",
                    date=p.submitted_at.date().isoformat(),
                    private=not simulated,
                    simulated=simulated,
                )
            )
    return out


def _feeds(
    user_id: str,
    symbols: dict[str, str],
    names: dict[str, str],
    until: date | None,
    subject: str,
) -> list[Material]:
    """Own feeds, also items that raised no alert, and the stored news of the last days."""
    wanted = {n: s for n, s in names.items() if s in symbols}
    wanted |= {s: s for s in symbols}
    db, out = RssStore(), []
    for source in db.sources(user_id):
        for item, alert_id in db.items(source, limit=100):
            if alert_id or (until and item.published_at[:10] > until.isoformat()):
                continue  # items with an alert are among the alerts
            if mentioned(f"{item.title} {item.summary}", wanted):
                out.append(
                    _m(
                        "feed",
                        item.title,
                        detail=f"{source.name}。{item.summary[:200]}",
                        date=item.published_at[:10],
                        private=bool(user_id),
                    )
                )
    seen = {title_key(m.title) for m in out} | {title_key(subject)}
    for h in NewsStore().read(user_id):
        if title_key(h.title) in seen or (
            until and h.published_at[:10] > until.isoformat()
        ):
            continue
        if set(h.symbols) & set(symbols) or mentioned(h.title, wanted):
            out.append(
                _m(
                    "feed",
                    h.title,
                    detail=f"{h.source}。{h.summary[:200]}",
                    date=h.published_at[:10],
                    # It may come from a feed or a holding only this account has.
                    private=bool(user_id),
                )
            )
    out.sort(key=lambda m: m.date, reverse=True)
    return out[:MAX_EACH]


async def _financials(symbols: list[str], day: date) -> list[Material]:
    snapshots: list[dict[str, Any]] = []
    try:
        await asyncio.wait_for(
            fetch_financial_events(
                symbols=symbols, target_day=day, failed_sources=[], snapshots=snapshots
            ),
            FINANCIALS_TIMEOUT_S,
        )
    except TimeoutError:
        return [_m("financials", "这次没有取到 SEC 财报", for_roles=False)]
    out = []
    for s in snapshots:
        if s["status"] == "failed":
            out.append(
                _m("financials", f"{s['symbol']}：没有取到 SEC 财报", for_roles=False)
            )
        if s["status"] != "ok":
            continue
        figures = "，".join(
            f"{m['label']} {_figure(m['current'])}（上年同期 {_figure(m['previous'])}）"
            for m in s["metrics"][:8]
        )
        flags = "；".join(str(f["text"]) for f in s["findings"])
        out.append(
            _m(
                "financials",
                f"{s['company']} {s['form']}，报告期截至 {s['period_end']}",
                detail=f"异常：{flags or '没有命中规则'}。{figures}（{s['currency']}）",
                date=s["filed"],
            )
        )
    return out


def _figure(value: float) -> str:
    return f"{value / 1e8:,.1f} 亿" if abs(value) >= 1e6 else f"{value:,.2f}"


def _local(
    event: MarketEvent, user_id: str, alert_id: str
) -> tuple[list[Material], list[str]]:
    """Everything in the local databases, and the companies whose filings are worth reading."""
    bank = event.event_type == "suspicious_transaction"
    store, imports = SentinelStore(owner=user_id), ImportStore(user_id)
    companies = imports.rows("companies")
    names = _names(user_id, companies)
    raw = event.raw_data.model_dump(mode="json")
    parties = _parties(raw)
    # Simulated records belong to a simulated case, or to somebody who asked for them.
    demo = bool(raw.get("is_simulated") or MineStore(user_id).preferences().demo_data)
    text = " ".join([event.title, event.summary, event.text, *parties])
    given: list[str] = [s for s in [event.symbol, *event.related_symbols] if s]
    # In a bank case a listed company counts when it is a party.
    found = given or mentioned(text, names)
    subject: list[str] = list(dict.fromkeys(found))[:5]
    symbols = {s: f"同一家公司 {s}" for s in subject}
    out: list[Material] = []

    for edge in load_relations(DEFAULT_RELATIONS_PATH):
        a, b = normalize_symbol(edge.source_id), normalize_symbol(edge.target_id)
        if edge.relation_type != "supplier_of" or not (a in subject or b in subject):
            continue
        other = b if a in subject else a
        if other:
            symbols.setdefault(other, f"上下游 {other}")
        out.append(
            _m(
                "relation",
                f"{edge.source_label} 供应 {edge.target_label}",
                detail=f"{edge.relation_label}。{edge.evidence_source}",
            )
        )
    out = out[:MAX_EACH]

    until = None if bank else event.day()
    out = [*_alerts(store, event, alert_id, symbols, parties, until, demo), *out]

    portfolios, own = followed(user_id)
    plain = Event.model_validate(
        {
            **event.model_dump(mode="json", exclude={"background", "text"}),
            "event_type": "news_event",
            "occurred_at": iso_or_empty(event.occurred_at),
            "detected_at": iso_or_empty(event.detected_at),
            "related_symbols": subject,
        }
    )
    affected = match_affected_holdings(
        plain, portfolios, load_relations(DEFAULT_RELATIONS_PATH)
    )
    for h in [h for h in affected if h.weight > 0][:MAX_EACH]:
        out.append(
            _m(
                "holding",
                f"{h.portfolio_name} 持有 {h.symbol}，权重 {h.weight:.1%}",
                detail="直接持有" if h.relation == "direct" else "经上下游间接影响",
                # Prompts carry only the holdings a person agreed to share.
                for_roles=False,
                private=False if not own else bool(user_id),
            )
        )

    # A company event looks for records with that company; a bank case for its own parties.
    who = parties or [n for n, s in names.items() if s in subject]
    known = set(raw.get("matched_tx_ids") or [])
    records = _records(who, known, imports, demo) if who else []
    if until:
        records = [r for r in records if r.date <= until.isoformat()]
    out += records
    out += _feeds(user_id, symbols, names, until, event.title)
    for c in companies:
        if c["symbol"] in subject:
            out.append(
                _m(
                    "note",
                    f"{c['name']}（{c['symbol']}）在你导入的监测名单里",
                    detail=c["note"],
                    private=bool(user_id),
                )
            )
    if not user_id:  # without accounts there is nobody to hide it from
        out = [m.model_copy(update={"private": False}) for m in out]
    return out, subject


def iso_or_empty(value: datetime | None) -> str:
    return value.isoformat() if value else ""


async def gather(
    event: MarketEvent, user_id: str, alert_id: str = ""
) -> list[Material]:
    found, subject = await asyncio.to_thread(_local, event, user_id, alert_id)
    if subject:
        day = event.day() or datetime.now(BEIJING).date()
        found += await _financials(subject, day)
    order = list(LABELS)
    return sorted(found, key=lambda m: order.index(m.kind))
