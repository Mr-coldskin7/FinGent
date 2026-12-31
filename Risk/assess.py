"""Deterministic risk grading: event + agent reports + holdings -> RiskAlert.

The LLM agents supply opinions and causes; the level, the actions and the items a human must
confirm come from the rules below, so the same inputs always give the same alert and every
level can be explained line by line. The numbers are settings, see Risk/policy.py; bump
RULE_VERSION there whenever the defaults change.
"""

from __future__ import annotations

import math
import re
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Optional, Sequence

from Risk.labels import agent_label
from Risk.policy import Grading, active_rules, points_for
from Risk.schemas import (
    BEIJING,
    AffectedHolding,
    AgentVote,
    Cause,
    ConfirmItem,
    Debate,
    Evidence,
    MarketEvent,
    Portfolio,
    ReasonType,
    RelationEdge,
    RiskAlert,
    RiskLevel,
    StressResult,
    iso,
    normalize_symbol,
)

BULLISH = {"BUY", "STRONG_BUY"}
BEARISH = {"SELL", "STRONG_SELL", "REDUCE"}

REPLAY_AGE = timedelta(days=3)
HIGH_BETA = 1.0
MAX_HOPS = 3

LEVEL_ZH = {"HIGH": "高", "MEDIUM": "中", "LOW": "低"}


def is_degraded(report: Mapping[str, Any]) -> bool:
    return bool(report.get("error") or report.get("parse_fallback"))


def macro_node(event: MarketEvent) -> str:
    """`evt_20240410_US_CPI` -> `US_CPI`, the id of the macro node in the relation graph."""
    m = re.fullmatch(r"evt_\d{8}_(.+)", event.event_id)
    return m.group(1) if m else "MACRO"


def _reach(
    starts: Sequence[str], relations: Sequence[RelationEdge]
) -> dict[str, tuple[list[str], list[RelationEdge]]]:
    """Shortest risk path from the start nodes to every reachable node (at most MAX_HOPS).

    supplier_of carries risk both ways, impacts only forward, belongs_to only from the sector
    down to its members: one company's trouble does not by itself hit the whole sector.
    """
    nxt: dict[str, list[tuple[str, RelationEdge]]] = {}
    for r in relations:
        if r.relation_type in ("supplier_of", "impacts"):
            nxt.setdefault(r.source_id, []).append((r.target_id, r))
        if r.relation_type == "supplier_of":
            nxt.setdefault(r.target_id, []).append((r.source_id, r))
        if r.relation_type == "belongs_to":
            nxt.setdefault(r.target_id, []).append((r.source_id, r))
    seen: dict[str, tuple[list[str], list[RelationEdge]]] = {
        s: ([s], []) for s in starts
    }
    queue = deque(starts)
    while queue:
        node = queue.popleft()
        path, edges = seen[node]
        if len(edges) == MAX_HOPS:
            continue
        for to, edge in nxt.get(node, []):
            if to not in seen:
                seen[to] = ([*path, to], [*edges, edge])
                queue.append(to)
    return seen


def affected_holdings(
    symbol: Optional[str],
    portfolios: Sequence[Portfolio],
    relations: Sequence[RelationEdge] = (),
    related: Sequence[str] = (),
    macro: str = "MACRO",
    betas: Optional[Mapping[str, float]] = None,
) -> list[AffectedHolding]:
    """Direct hits first, then holdings reached through relations, event tags or, for an
    event about the whole market, a beta of at least HIGH_BETA. Largest weight first."""
    root = symbol or macro
    paths = _reach([root], relations)
    out: list[AffectedHolding] = []
    for p in portfolios:
        for h in p.holdings:
            url = ""
            if h.symbol == symbol:
                link, path = "direct", [root]
                note = f"直接持有 {h.symbol}，占组合 {h.weight:.1%}"
            elif h.symbol in paths:
                path, edges = paths[h.symbol]
                link = "indirect"
                labels = "、".join(e.relation_label or e.relation_type for e in edges)
                note = f"间接风险：经“{labels}”传导，占组合 {h.weight:.1%}"
                url = next((e.source_url for e in edges if e.source_url), "")
            elif h.symbol in related:
                link, path = "indirect", [root, h.symbol]
                note = (
                    f"间接风险：事件将 {h.symbol} 列为相关标的，占组合 {h.weight:.1%}"
                )
            elif symbol is None and (betas or {}).get(h.symbol, 0.0) >= HIGH_BETA:
                link, path = "indirect", [root, h.symbol]
                note = (
                    f"间接风险：市场整体事件，{h.symbol} 历史 beta 为 "
                    f"{(betas or {})[h.symbol]:.2f}，占组合 {h.weight:.1%}"
                )
            else:
                continue
            out.append(
                AffectedHolding(
                    portfolio_id=p.portfolio_id,
                    portfolio_name=p.name,
                    symbol=h.symbol,
                    relation="direct" if link == "direct" else "indirect",
                    weight=h.weight,
                    transmission_path=[*path, p.portfolio_id],
                    impact_note=note,
                    source_url=url,
                )
            )
    return sorted(out, key=lambda a: (a.relation != "direct", -a.weight))


def limit_breaches(symbol: Optional[str], portfolios: Sequence[Portfolio]) -> list[str]:
    """Single-name and sector limits exceeded by the event symbol, per portfolio."""
    out = []
    for p in portfolios:
        hit = next((h for h in p.holdings if h.symbol == symbol), None)
        if hit is None:
            continue
        name = p.name or p.portfolio_id
        if p.max_single_weight and hit.weight > p.max_single_weight:
            out.append(
                f"{name}：{hit.symbol} 占 {hit.weight:.1%}，超过单一标的限额 {p.max_single_weight:.0%}"
            )
        total = sum(h.weight for h in p.holdings if h.sector == hit.sector)
        if hit.sector and p.max_sector_weight and total > p.max_sector_weight:
            out.append(
                f"{name}：{hit.sector} 合计 {total:.1%}，超过行业限额 {p.max_sector_weight:.0%}"
            )
    return out


def grade(
    event: Optional[MarketEvent],
    reports: Mapping[str, Mapping[str, Any]],
    final_vote: str,
    affected: Sequence[AffectedHolding],
    rules: Optional[Grading] = None,
) -> tuple[RiskLevel, int, list[str]]:
    """Additive score with a readable driver per rule; see module docstring."""
    rules = rules or active_rules().grading
    score = 0
    drivers: list[str] = []

    def add(points: int, why: str) -> None:
        nonlocal score
        score += points
        drivers.append(f"+{points} {why}")

    raw = event.raw_data if event else None
    if raw and raw.sigma_multiple is not None:
        z = abs(raw.sigma_multiple)
        if points := points_for(z, rules.price_move):
            add(points, f"当日波动为近 20 日日波动的 {z:.1f} 倍")
    if raw and raw.vol_ratio is not None:
        if points := points_for(raw.vol_ratio, rules.volume):
            add(points, f"成交量为近 20 日均量的 {raw.vol_ratio:.1f} 倍")
    if raw and raw.daily_vol20_prev is not None:
        annual = raw.daily_vol20_prev * math.sqrt(252)
        if points := points_for(annual, rules.annual_volatility):
            line = max(s.at for s in rules.annual_volatility if annual >= s.at)
            add(
                points,
                f"事件前 20 个交易日的年化波动率 {annual:.0%}，超过 {line:.0%}",
            )

    valid = {n: r for n, r in reports.items() if not is_degraded(r)}
    if valid:
        bearish = [n for n, r in valid.items() if r.get("vote") in BEARISH]
        share = sum(map(rules.weight_of, bearish)) / sum(map(rules.weight_of, valid))
        if bearish and (points := points_for(share, rules.bearish_share)):
            why = f"{len(bearish)}/{len(valid)} 个有效 Agent 看空或建议减仓"
            if any(rules.weight_of(n) != 1 for n in valid):
                why += f"，按角色权重占 {share:.0%}"
            add(points, why)

    direct = max((a.weight for a in affected if a.relation == "direct"), default=0.0)
    indirect = max((a.weight for a in affected if a.relation == "indirect"), default=0)
    if direct and (points := points_for(direct, rules.direct_weight)):
        add(points, f"单一组合最高直接敞口 {direct:.1%}")
    elif indirect and (points := points_for(indirect, rules.indirect_weight)):
        add(points, "存在间接关联敞口")

    level: RiskLevel = (
        "HIGH"
        if score >= rules.high_score
        else "MEDIUM"
        if score >= rules.medium_score
        else "LOW"
    )
    strong = final_vote == "STRONG_SELL" and rules.strong_sell_is_high
    if strong and valid and level != "HIGH":
        level = "HIGH"
        drivers.append("最终决策为 STRONG_SELL，等级上调为 HIGH")
    # Missing analysis must never read as "safe".
    if not valid and level == "LOW":
        level = "MEDIUM"
        drivers.append("没有任何有效分析结果，无法排除风险，等级不低于 MEDIUM")
    if not drivers:
        drivers.append("未触发任何加分规则")
    return level, score, drivers


def confirm_items(
    event: Optional[MarketEvent],
    reports: Mapping[str, Mapping[str, Any]],
    level: RiskLevel,
    affected: Sequence[AffectedHolding],
    causes: Sequence[Cause],
    portfolios: Sequence[Portfolio],
    now: datetime,
    breaches: Sequence[str] = (),
    stress: Optional[Sequence[StressResult]] = None,
    debate: Optional[Debate] = None,
) -> list[ConfirmItem]:
    items: list[ConfirmItem] = []
    rules = active_rules().grading

    def ask(code: str, reason_type: ReasonType, question: str, why: str) -> None:
        items.append(
            ConfirmItem(
                id=f"hc_{len(items) + 1}",
                reason_type=reason_type,
                text=f"{question}{why}",
                code=code,
            )
        )

    if level == "HIGH":
        ask(
            "HIGH_RISK",
            "high_risk",
            "是否按高风险流程处置？",
            "高风险提示必须由人工确认后才能执行后续动作",
        )
    if breaches:
        ask("LIMIT_BREACH", "high_risk", "是否启动超限处理？", "；".join(breaches[:3]))
    severe = [
        s for s in stress or [] if s.portfolio_impact_pct <= -rules.severe_stress_loss
    ]
    if severe:
        worst = min(severe, key=lambda s: s.portfolio_impact_pct)
        ask(
            "STRESS_LOSS",
            "high_risk",
            "压力情景下的损失是否在可承受范围内？",
            f"{worst.portfolio_name or worst.portfolio_id}：{worst.scenario}时，"
            f"组合约 {worst.portfolio_impact_pct:.1%}",
        )
    valid = {n: r for n, r in reports.items() if not is_degraded(r)}

    def names(of: Any) -> str:
        return "、".join(agent_label(n) for n in sorted(of))

    bulls = [n for n, r in valid.items() if r.get("vote") in BULLISH]
    bears = [n for n, r in valid.items() if r.get("vote") in BEARISH]
    if bulls and bears:
        ask(
            "AGENT_DISAGREEMENT",
            "agent_disagreement",
            "角色方向相反，以哪一方的依据为准？",
            f"看多：{names(bulls)}；看空或减仓：{names(bears)}",
        )
    if debate and debate.unresolved:
        ask(
            "DEBATE_UNRESOLVED",
            "agent_disagreement",
            "辩论后仍未解决，请核实：",
            "；".join(debate.unresolved),
        )
    low = [
        n
        for n, r in valid.items()
        if float(r.get("confidence") or 0) < rules.low_confidence
    ]
    if low:
        ask(
            "LOW_CONFIDENCE",
            "low_confidence",
            "低置信度结论是否需要补充调查？",
            f"置信度低于 {rules.low_confidence:.0%}：{names(low)}",
        )
    if any(not c.supported for c in causes):
        ask(
            "UNSUPPORTED_CAUSE",
            "low_confidence",
            "以下归因没有可核对的证据，是否采纳？",
            "；".join(c.claim for c in causes if not c.supported)[:300],
        )
    invalid = sorted(
        {
            c
            for r in valid.values()
            for c in (r.get("citations") or {}).get("invalid", [])
        }
    )
    if invalid:
        ask(
            "INVALID_CITATION",
            "low_confidence",
            "报告引用了检索结果中不存在的证据，请核对：",
            "、".join(invalid),
        )
    day = event.day() if event else None
    if day and now.astimezone(BEIJING).date() - day > REPLAY_AGE:
        ask(
            "HISTORICAL_REPLAY",
            "low_confidence",
            "这是历史事件，结论不能当作预测能力的证据。",
            "模型和网络搜索可能已经知道事件之后的信息",
        )
    failed = set(reports) - set(valid)
    if failed or not reports:
        ask(
            "ANALYSIS_INCOMPLETE",
            "missing_data",
            "部分分析未完成，是否重跑或人工补充？",
            f"未得到有效结果：{names(failed) or '全部角色'}",
        )
    gaps = [
        f"{agent_label(n)}：{g}"
        for n, r in sorted(valid.items())
        for g in (r.get("data_gaps") or [])
    ]
    if (
        event
        and event.event_type == "price_volume_anomaly"
        and event.raw_data.sigma_multiple is None
    ):
        gaps.append("事件缺少波动倍数 sigma_multiple")
    if gaps:
        ask(
            "DATA_MISSING",
            "missing_data",
            "关键数据缺失，请核对原始来源：",
            "；".join(gaps[:5]),
        )
    if not portfolios:
        ask(
            "NO_PORTFOLIO",
            "missing_data",
            "未提供持仓组合，请确认是否存在相关敞口。",
            "本次无法判断受影响持仓",
        )
    elif stress is None:
        ask(
            "STRESS_UNAVAILABLE",
            "missing_data",
            "压力测试未完成，是否人工测算？",
            "行情数据不可用或超时",
        )
    elif empty := [s.scenario for s in stress if not s.impacts]:
        ask(
            "STRESS_UNAVAILABLE",
            "missing_data",
            "部分压力情景缺少行情，是否人工测算？",
            "；".join(dict.fromkeys(empty)),
        )
    return items


def action_items(
    level: RiskLevel,
    target: str,
    affected: Sequence[AffectedHolding],
    breaches: Sequence[str] = (),
) -> list[str]:
    direct = [a for a in affected if a.relation == "direct"]
    indirect = [a for a in affected if a.relation == "indirect"]

    def held_by(items: Sequence[AffectedHolding]) -> str:
        ids = list(dict.fromkeys(a.portfolio_name or a.portfolio_id for a in items))
        return "、".join(ids[:5])

    if level == "LOW" and not breaches:
        return ["记录事件并保持例行监察"]
    out: list[str] = []
    if breaches:
        out.append(f"启动限额复核：{'；'.join(breaches[:3])}")
    if direct:
        out.append(f"复核{held_by(direct)}的 {target} 仓位敞口与限额")
    if level == "HIGH":
        out.append("复核压力测试结果，评估继续下跌对组合回撤的影响")
        out.append(f"在人工确认前，暂缓新增 {target} 敞口")
        if direct:
            out.append("准备客户风险提示口径，经审批后由客户经理同步")
    else:
        out.append(f"将 {target} 列入重点观察，下一次巡检时复评")
    if indirect:
        syms = "、".join(list(dict.fromkeys(a.symbol for a in indirect))[:5])
        out.append(f"排查关联标的 {syms} 的间接敞口（{held_by(indirect)}）")
    return out


def _vote_level(vote: Any) -> RiskLevel:
    if vote in ("SELL", "STRONG_SELL"):
        return "HIGH"
    return "MEDIUM" if vote == "REDUCE" else "LOW"


def _evidence(
    event: Optional[MarketEvent], reports: Mapping[str, Mapping[str, Any]]
) -> tuple[list[Evidence], dict[str, str]]:
    """Evidence list, plus reference -> id (web pages get W1, W2 ... in order of use)."""
    out: list[Evidence] = []
    ids: dict[str, str] = {}
    if event:
        ids["EVENT"] = "EVENT"
        if event.source_url:
            ids[event.source_url] = "EVENT"
        out.append(
            Evidence(
                id="EVENT",
                title=event.title or event.event_id,
                source_type=event.event_type,
                url=event.source_url,
                published_at=iso(event.occurred_at) if event.occurred_at else None,
                excerpt=(event.summary or event.text)[:500],
            )
        )
    for r in reports.values():
        for cid, e in ((r.get("citations") or {}).get("evidence") or {}).items():
            if cid not in ids:
                ids[cid] = cid
                out.append(
                    Evidence(
                        id=cid,
                        title=e.get("header", ""),
                        source_type="sec_10k",
                        url=e.get("source_url") or "",
                        published_at=str(e["filed_at"]) if e.get("filed_at") else None,
                        excerpt=str(e.get("text", ""))[:500],
                    )
                )
    for r in reports.values():
        for c in r.get("causes") or []:
            for ref in c.get("evidence") or [] if c.get("supported") else []:
                if ref not in ids and ref.startswith("http"):
                    ids[ref] = f"W{sum(i.startswith('W') for i in ids.values()) + 1}"
                    out.append(
                        Evidence(id=ids[ref], title=ref, source_type="web", url=ref)
                    )
    return out, ids


def _votes(
    reports: Mapping[str, Mapping[str, Any]], ids: Mapping[str, str]
) -> list[AgentVote]:
    out = []
    for name, r in reports.items():
        refs = [
            *(r.get("citations") or {}).get("valid", []),
            *(
                e
                for c in r.get("causes") or []
                if c.get("supported")
                for e in c.get("evidence") or []
            ),
        ]
        vote = str(r.get("vote") or "HOLD")
        out.append(
            AgentVote(
                agent=name,
                agent_label=agent_label(name),
                vote=vote,
                risk_level=_vote_level(vote),
                target_position_pct=float(r.get("target_position_pct") or 0.0),
                confidence=float(r.get("confidence") or 0.0),
                summary=str(r.get("reason") or "")[:600],
                evidence_ids=list(dict.fromkeys(ids[x] for x in refs if x in ids)),
                degraded=is_degraded(r),
            )
        )
    return out


def _title(
    level: RiskLevel, what: str, affected: Sequence[AffectedHolding], known: bool
) -> str:
    direct = {a.portfolio_id for a in affected if a.relation == "direct"}
    indirect = {a.portfolio_id for a in affected} - direct
    if not known:
        tail = "持仓未提供"
    elif affected:
        parts = []
        if direct:
            parts.append(f"{len(direct)} 个直接持仓组合")
        if indirect:
            parts.append(f"{len(indirect)} 个间接关联组合")
        tail = "波及 " + "与 ".join(parts)
    else:
        tail = "未发现受影响持仓"
    return f"{LEVEL_ZH[level]}风险：{what}，{tail}"


def assess(
    reports: Mapping[str, Mapping[str, Any]],
    final_vote: str,
    symbol: Optional[str],
    event: Optional[MarketEvent] = None,
    portfolios: Sequence[Portfolio] = (),
    relations: Sequence[RelationEdge] = (),
    thread_id: str = "",
    now: Optional[datetime] = None,
    stress: Optional[Sequence[StressResult]] = None,
    betas: Optional[Mapping[str, float]] = None,
    debate: Optional[Debate] = None,
    confidence: Optional[float] = None,
    seq: int = 1,
) -> RiskAlert:
    """`symbol=None` means the whole market is affected (macro event).
    `stress=None` means it was not run or failed; an empty list means nothing to test."""
    now = now or datetime.now(timezone.utc)
    symbol = (event.symbol if event else None) or (
        normalize_symbol(symbol) if symbol else None
    )
    affected = affected_holdings(
        symbol,
        portfolios,
        relations,
        event.related_symbols if event else (),
        macro_node(event) if event else "MACRO",
        betas,
    )
    level, score, drivers = grade(event, reports, final_vote, affected)
    valid = {n: r for n, r in reports.items() if not is_degraded(r)}
    causes = [
        Cause.model_validate(c) for r in valid.values() for c in r.get("causes") or []
    ]
    # The attribution agent explains the event; without it fall back to the risk officer.
    lead = (
        valid.get("anomaly-attribution")
        or valid.get("risk-manager")
        or next(iter(valid.values()), {})
    )
    if confidence is None:
        scores = [float(r.get("confidence") or 0.0) for r in valid.values()]
        confidence = sum(scores) / len(scores) if scores else 0.0
    breaches = limit_breaches(symbol, portfolios)
    evidence, ids = _evidence(event, valid)
    day = (event.day() if event else None) or now.astimezone(BEIJING).date()
    target = symbol or "权益类资产"
    return RiskAlert(
        alert_id=f"alt_{day:%Y%m%d}_{(symbol or 'MACRO').lstrip('^')}_{seq:03d}",
        event_id=event.event_id if event else f"chat_{thread_id}",
        symbol=symbol,
        title=_title(
            level,
            (event.title if event else "") or f"{target} 分析",
            affected,
            bool(portfolios),
        ),
        risk_level=level,
        confidence=round(min(1.0, max(0.0, confidence)), 2),
        created_at=iso(now),
        affected_holdings=affected,
        impact_analysis=str(lead.get("reason") or "暂无有效分析，请人工核实。"),
        action_recommendations=action_items(level, target, affected, breaches),
        human_confirm_items=confirm_items(
            event,
            reports,
            level,
            affected,
            causes,
            portfolios,
            now,
            breaches,
            stress,
            debate,
        ),
        evidence=evidence,
        agent_votes=_votes(reports, ids),
        risk_score=score,
        risk_drivers=drivers,
        causes=causes,
        stress_tests=list(stress or []),
        debate=debate,
        rule_version=active_rules().version,
        final_vote=final_vote,
    )
