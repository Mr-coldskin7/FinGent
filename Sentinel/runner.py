"""全天候哨兵编排与跨平台 CLI（Windows / macOS / Linux 通用）。

支持全部「必须完成」与「冲刺」能力：
- 必须完成：机构样例组合、2σ 日波动/放量/均线异动、合并去重幂等、入库与 4 接口、飞书/企微推送、回放导出；
- 冲刺项：SEC 8-K 公告监察、CPI/非农/FOMC 宏观日历监察、Yahoo RSS 新闻风险监察、中断后自动断点恢复。

用法示例：
    # 1. 单次全量巡检（行情异动 + 8-K + 宏观日历 + 新闻 + 中断自动恢复）
    uv run python -m Sentinel.runner --once --enable-all --dry-run-push

    # 2. 跨平台定时轮询（每 15 分钟巡检一次，单次异常不崩且自动恢复）
    uv run python -m Sentinel.runner --watch --interval 900 --enable-all

    # 3. 历史数据包确定性回放 + 导出 replay.json（供 4 号评测与 3 号静态站）
    uv run python -m Sentinel.runner --once --date 2024-04-10 --data-dir data/cpi_pack \
        --enable-macro --export-replay replay.json --dry-run-push

    # 4. 仅恢复上次中断的巡检任务
    uv run python -m Sentinel.runner --resume

    # 5. 生成一份符合契约 v1.0 的「CPI 之夜」样例回放文件交给 3 号联调
    uv run python -m Sentinel.runner --demo-sample-replay ../replay_sample.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Awaitable, Callable
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from config import ENV_FILE
from Data.providers.yahoo_us import fetch_daily_bars
from Live.collect import Fetcher
from Sentinel.cn_feeds import fetch_cn_events
from Sentinel.detector import (
    DetectorConfig,
    detect_anomalies_batch,
    fetch_and_detect,
    load_bars_from_dir,
    merge_events,
)
from Sentinel.export_replay import build_replay_bundle, export_replay_file
from Sentinel.intelligence import (
    Judge,
    add_news_context,
    build_judge,
    prepare_news,
    enrich_existing,
    screen_event,
)
from Sentinel.financials import SOURCE_ID as FINANCIALS_SOURCE
from Sentinel.financials import fetch_financial_events, load_credit_watch
from Sentinel.markets import (
    SPOT,
    MarketFetcher,
    fetch_market_events,
    is_crypto,
    region_for,
)
from Sentinel.regulatory import RegulatoryFetcher, fetch_regulatory_events
from Sentinel.stock_news import is_us
from Sentinel.macro_calendar import (
    FredFetcher,
    default_fred_for_release,
    default_fred_latest_value,
    detect_macro_events,
)
from Sentinel.news_monitor import (
    RssFetcher,
    default_yahoo_rss_fetcher,
    fetch_news_events,
    load_news_events_from_file,
)
from Sentinel.notifier import WebhookSender, notify_alert
from Sentinel.portfolios import (
    load_portfolios,
    load_relations,
    match_affected_holdings,
    supplier_watchlist,
    universe_symbols,
)
from Sentinel.recovery import AnalyzerFn, RecoveryReport, recover_interrupted_runs
from Sentinel.rss_watch import check_all as check_rss_sources
from Sentinel.watch_companies import check_all as check_imported_companies
from Sentinel.schemas import (
    AgentVoteItem,
    ConsultationStep,
    ErrorCase,
    EvaluationMetrics,
    EvaluationReport,
    Event,
    EvidenceItem,
    HumanConfirmItem,
    Portfolio,
    PushLog,
    RelationEdge,
    RiskAlert,
    RiskLevel,
)
from Sentinel.sec_8k import (
    SubmissionsFetcher,
    default_sec_fetcher,
    fetch_8k_events,
    load_8k_events_from_file,
)
from Sentinel.store import SentinelStore

SHANGHAI = ZoneInfo("Asia/Shanghai")

BrainAnalyzer = Callable[
    [Event, list[Portfolio], list[RelationEdge]],
    Awaitable[RiskAlert],
]


@dataclass
class SentinelCycleReport:
    run_id: str
    mode: str
    scanned_symbols: int
    detected_events: int
    new_events: int
    new_alerts: int
    pushed_count: int
    recovered_runs: int = 0
    resumed_events: int = 0
    rss_alerts: int = 0
    failed_rss: list[str] = field(default_factory=list)
    imported_alerts: int = 0
    failed_imported: list[str] = field(default_factory=list)
    failed_symbols: list[str] = field(default_factory=list)
    failed_sources: list[dict] = field(default_factory=list)
    market_quotes: list[dict] = field(default_factory=list)
    exported_replay: str | None = None


def build_risk_brain_analyzer(
    agents: list[str] | None = None,
) -> BrainAnalyzer:
    """构造直接调用 1 号风控大脑（Risk/ + LangGraph）的分析器适配器。"""
    from langgraph.checkpoint.memory import MemorySaver

    from config import get_settings
    from LLM.graph import assemble_fin_graph
    from LLM.llm import create_chat_model
    from Risk.consult import RiskRequest, analyze as risk_analyze

    s = get_settings()
    names = agents or [
        n.strip() for n in f"{s.risk_panel},{s.macro_panel}".split(",") if n.strip()
    ]
    names = list(dict.fromkeys(names))
    graph = assemble_fin_graph(create_chat_model(), MemorySaver(), agent_names=names)

    async def _analyze(
        event: Event,
        portfolios: list[Portfolio],
        relations: list[RelationEdge],
    ) -> RiskAlert:
        req = RiskRequest.model_validate(
            {
                "portfolios": [p.model_dump(mode="json") for p in portfolios],
                "events": [event.model_dump(mode="json")],
                "relations": [r.model_dump(mode="json") for r in relations],
                "agents": agents,
            }
        )
        res = await risk_analyze(req, graph.run)
        alerts = res.get("alerts") or []
        if alerts:
            alert = RiskAlert.model_validate(alerts[0])
            # The brain numbers alerts per request, so two events of one stock on one day
            # would share an id and the second would be dropped by save_alert.
            alert.alert_id = deterministic_alert_id(event)
            return alert
        return await default_rule_analyzer(event, portfolios, relations)

    return _analyze


def deterministic_alert_id(event: Event) -> str:
    day = str(event.raw_data.get("trading_day") or event.occurred_at[:10]).replace(
        "-", ""
    )
    sym = event.symbol or str(event.raw_data.get("category") or "MACRO").upper()
    # Keep a reminder distinct from the release even for feeds with a source_id.
    if event.raw_data.get("phase") == "upcoming":
        suffix = "upcoming"
    elif event.raw_data.get("phase") == "pending_actual":
        suffix = "pending"
    elif (
        event.event_type in ("crypto_event", "suspicious_transaction", "news_event")
        or event.raw_data.get("interval")
        or event.raw_data.get("source_id")
    ):
        suffix = hashlib.sha256(event.event_id.encode()).hexdigest()[:16]
    else:
        suffix = event.event_id[-6:] if event.event_type == "filing_event" else "001"
    return f"alt_{day}_{sym}_{suffix}"


def aml_rule_alert(event: Event) -> RiskAlert:
    """The alert of a bank case: level, checklist and advice of its own rule."""
    level = event.raw_data.get("risk_level")
    return RiskAlert(
        alert_id=deterministic_alert_id(event),
        event_id=event.event_id,
        title=event.title
        if event.raw_data.get("imported")
        else f"【模拟数据】{event.title}",
        created_at=event.detected_at,
        risk_level=level if level in ("HIGH", "MEDIUM", "LOW") else "MEDIUM",
        impact_analysis=event.summary,
        action_recommendations=list(event.raw_data.get("action_recommendations", [])),
        human_confirm_items=[
            HumanConfirmItem.model_validate(item)
            for item in event.raw_data.get("human_confirm_items", [])
        ],
        evidence=[
            EvidenceItem(
                id="E01",
                title=event.source_name or "模拟交易",
                source_type="imported_record"
                if event.raw_data.get("imported")
                else "simulated_transaction",
                published_at=event.occurred_at,
                excerpt=event.summary,
            )
        ],
    )


async def default_rule_analyzer(
    event: Event,
    portfolios: list[Portfolio],
    relations: list[RelationEdge],
) -> RiskAlert:
    """1 号风控大脑未接入时的规则化默认分析器（覆盖量价异动 / 宏观 / 8-K / 新闻四类事件）。"""
    if event.event_type == "suspicious_transaction":
        return aml_rule_alert(event)
    triggers = list(event.raw_data.get("triggers") or [])
    ret = event.raw_data.get("return_1d")
    sigma = event.raw_data.get("sigma_multiple")
    vol_ratio = event.raw_data.get("vol_ratio")

    if event.event_type == "macro_event":
        phase = event.raw_data.get("phase", "released")
        surprise = event.raw_data.get("surprise")
        if (
            phase == "released"
            and isinstance(surprise, (int, float))
            and abs(surprise) > 0
        ):
            risk_level: RiskLevel = "HIGH"
        else:
            risk_level = "MEDIUM"
    elif event.event_type == "filing_event":
        risk_level = "HIGH" if event.raw_data.get("high_materiality") else "MEDIUM"
    elif event.event_type == "news_event":
        sev = str(event.raw_data.get("news_severity", "MEDIUM")).upper()
        risk_level = sev if sev in ("HIGH", "LOW") else "MEDIUM"
    else:
        is_negative = isinstance(ret, (int, float)) and ret < 0
        if is_negative and (
            len(triggers) >= 2 or (isinstance(sigma, (int, float)) and sigma >= 2.5)
        ):
            risk_level = "HIGH"
        elif triggers:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

    grade = event.raw_data.get("risk_level")
    if grade in ("HIGH", "MEDIUM", "LOW"):
        risk_level = grade
    reason = event.raw_data.get("llm_reason") or event.raw_data.get("rule_reason")
    affected = match_affected_holdings(event, portfolios, relations)
    direct_count = sum(1 for h in affected if h.relation == "direct")
    indirect_count = sum(1 for h in affected if h.relation == "indirect")

    confirm_items: list[HumanConfirmItem] = []
    if risk_level == "HIGH":
        confirm_items.append(
            HumanConfirmItem(
                id="hc_1",
                reason_type="high_risk",
                text=(
                    "核实市场价格、交易记录及其对核心持仓的影响"
                    if event.event_type == "crypto_event"
                    else "核实 SEC 8-K / 供应商公告或宏观细项是否对核心持仓基本面形成实质冲击"
                ),
            )
        )
    if direct_count > 0 or indirect_count > 0:
        confirm_items.append(
            HumanConfirmItem(
                id="hc_2",
                reason_type=(
                    "agent_disagreement" if risk_level == "HIGH" else "low_confidence"
                ),
                text=(
                    f"确认受影响的 {direct_count} 处直接持仓与 {indirect_count} 处间接传导敞口"
                    "是否需要调整仓位上限或增加对冲"
                ),
            )
        )

    # A financial statement brings its own checklist and advice.
    own_actions: list[str] = []
    if event.raw_data.get("source_id") == FINANCIALS_SOURCE:
        own_actions = list(event.raw_data.get("action_recommendations", []))
        confirm_items = [
            *(
                HumanConfirmItem.model_validate(i)
                for i in event.raw_data.get("human_confirm_items", [])
            ),
            *(i for i in confirm_items if i.id != "hc_1"),
        ]

    source_type_map = {
        "price_volume_anomaly": "market_data",
        "macro_event": "macro_official",
        "filing_event": "sec_8k",
        "news_event": "news_rss",
        "crypto_event": "market_data",
    }
    evidence = [
        EvidenceItem(
            id="E01",
            title=f"{event.source_name or '数据源'} — {event.title or event.event_id}",
            source_type=event.raw_data.get("source_id")
            or source_type_map.get(event.event_type, "market_data"),
            url=event.source_url,
            # 保留时区。日期字符串会被浏览器解析为 UTC 零点，晚于美股收盘。
            published_at=event.occurred_at,
            excerpt=event.summary,
        )
    ]
    step_ts = event.detected_at
    tool_map = {
        "price_volume_anomaly": "detect_symbol_anomaly",
        "macro_event": "detect_macro_events",
        "filing_event": "fetch_8k_events",
        "news_event": "fetch_news_events",
        "crypto_event": "fetch_market_events",
    }
    detail_extra = (
        f"σ倍数={sigma}，量比={vol_ratio}"
        if event.event_type == "price_volume_anomaly"
        and not event.raw_data.get("interval")
        else f"触发信号={', '.join(triggers) or event.event_type}"
    )
    steps = [
        ConsultationStep(
            step_id=f"cs_{event.event_id}_01",
            timestamp=step_ts,
            agent="sentinel-detector",
            agent_label="全天候哨兵",
            step_type="tool_call",
            title=f"多源信号核验（{event.event_type}）",
            tool_name=event.raw_data.get("source_id")
            or tool_map.get(event.event_type, "sentinel_scan"),
            detail=f"{event.summary}（{detail_extra}）",
            evidence_ids=["E01"],
        ),
        ConsultationStep(
            step_id=f"cs_{event.event_id}_02",
            timestamp=step_ts,
            agent="risk-committee",
            agent_label="风控规则兜底评估",
            step_type="vote_summary",
            title="组合敞口映射与风险分级",
            tool_name=None,
            detail=(
                f"风险分级 {risk_level}，扫描到 {direct_count} 处直接持仓与 "
                f"{indirect_count} 处间接传导敞口，生成 {len(confirm_items)} 项人工确认事项。"
            ),
            evidence_ids=["E01"],
        ),
    ]

    actions = [
        "复核受影响组合的单一标的与行业敞口是否触及内部风控阈值",
        "如属高波动回撤或重大事件窗口，评估 T+1 压力测试情景与临时对冲预案",
    ]
    if risk_level == "LOW":
        actions = ["持续观察后续交易日量价与公告进展，暂无需立即调仓"]

    title = event.title or event.event_id
    if event.event_type == "news_event" and event.symbol:
        title = f"{event.symbol} · {title}"
    return RiskAlert(
        alert_id=deterministic_alert_id(event),
        event_id=event.event_id,
        symbol=event.symbol,
        title=f"{risk_level}：{title}",
        risk_level=risk_level,
        confidence=0.82 if risk_level == "HIGH" else 0.72,
        created_at=event.detected_at,
        affected_holdings=affected,
        impact_analysis=f"{event.summary}\n{reason}" if reason else event.summary,
        action_recommendations=own_actions or actions,
        human_confirm_items=confirm_items,
        evidence=evidence,
        agent_votes=[
            AgentVoteItem(
                agent="sentinel-rule",
                agent_label="哨兵规则基线",
                vote="REDUCE" if risk_level == "HIGH" else "HOLD",
                risk_level=risk_level,
                target_position_pct=0.10 if risk_level == "HIGH" else 0.15,
                confidence=0.82 if risk_level == "HIGH" else 0.72,
                summary=event.summary,
                evidence_ids=["E01"],
            )
        ],
        consultation_steps=steps,
        status="pending",
    )


def _screened_analyzer(
    db: SentinelStore,
    analyze: BrainAnalyzer,
    watchlist: list[str],
    judge: Judge | None,
    failures: list[dict],
) -> AnalyzerFn:
    async def run(
        ev: Event, portfolios: list[Portfolio], relations: list[RelationEdge]
    ) -> RiskAlert | None:
        saved = db.alert_for_event(ev.event_id)
        if saved is not None:
            return saved
        if ev.event_type == "suspicious_transaction":
            # Simulated cases have their own rules and review checklist, not a trading vote.
            return await default_rule_analyzer(ev, portfolios, relations)
        if not await screen_event(ev, db, watchlist, judge, failures):
            return None
        alert = await analyze(ev, portfolios, relations)
        if ev.event_type == "news_event":
            add_news_context(ev, alert, db)
        return alert

    return run


async def run_sentinel_cycle(
    *,
    portfolios_path: Path = Path("config/portfolios.yaml"),
    relations_path: Path | None = None,
    evaluation_path: Path | None = None,
    data_dir: Path | None = None,
    target_day: date | None = None,
    extra_events: list[Event] | None = None,
    enable_8k: bool = False,
    enable_macro: bool = False,
    enable_news: bool = False,
    enable_regulatory: bool = False,
    enable_cn: bool = False,
    enable_crypto: bool = False,
    enable_intraday: bool = False,
    enable_aml_demo: bool = False,
    enable_financials: bool = False,
    judge_fn: Judge | None = None,
    regulatory_fetcher: RegulatoryFetcher | None = None,
    cn_fetcher: Callable[[str], Awaitable[str]] | None = None,
    market_fetcher: MarketFetcher | None = None,
    filings_8k_file: Path | None = None,
    macro_calendar_path: Path = Path("config/macro_calendar.yaml"),
    news_file: Path | None = None,
    auto_recover: bool = True,
    store: SentinelStore | None = None,
    brain_fn: BrainAnalyzer | None = None,
    detector_config: DetectorConfig | None = None,
    fetch: Fetcher = fetch_daily_bars,
    sec_fetcher: SubmissionsFetcher = default_sec_fetcher,
    fred_fetcher: FredFetcher | None = default_fred_latest_value,
    rss_fetcher: RssFetcher = default_yahoo_rss_fetcher,
    sender: WebhookSender | None = None,
    dry_run_push: bool = False,
    export_replay_path: Path | None = None,
    story_title: str = "CPI 之夜",
    now_utc: datetime | None = None,
) -> SentinelCycleReport:
    """执行一轮完整的哨兵巡检（含断点恢复 + 多源监测 + 合并去重 + 入库 + 推送 + 导出回放）。"""
    portfolios = load_portfolios(portfolios_path)
    relations = load_relations(relations_path) if relations_path else []
    symbols = universe_symbols(portfolios)
    if data_dir is None:
        symbols = supplier_watchlist(symbols, relations)
    db = store or SentinelStore()
    failed_sources: list[dict] = []
    market_quotes: list[dict] = []
    us_symbols = [s for s in symbols if is_us(s)]
    monitored = list(dict.fromkeys([*symbols, *SPOT])) if enable_crypto else symbols
    analyzer = _screened_analyzer(
        db, brain_fn or default_rule_analyzer, monitored, judge_fn, failed_sources
    )

    # 0. 中断后自动恢复：先补齐之前未跑完的事件与未推完的高/中危预警
    recovery = RecoveryReport()
    if auto_recover:
        recovery = await recover_interrupted_runs(
            db,
            portfolios,
            relations,
            analyzer=analyzer,
            dry_run_push=dry_run_push,
            sender=sender,
        )

    mode = "historical_pack" if data_dir is not None else "live"
    run_id = (
        f"run_{datetime.now(SHANGHAI).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    )
    db.start_run(
        run_id,
        mode=mode,
        target_day=target_day.isoformat() if target_day else None,
        stage="fetch",
    )

    failed_symbols: list[str] = []
    all_events: list[Event] = []
    det_ts = (
        f"{target_day.isoformat()}T20:36:00+08:00"
        if (data_dir is not None and target_day is not None)
        else (now_utc or datetime.now(timezone.utc))
        .astimezone(SHANGHAI)
        .isoformat(timespec="seconds")
    )

    observed = det_ts if now_utc is not None or data_dir is not None else None
    day = target_day or datetime.fromisoformat(det_ts).date()

    def report_failed(source: str, failed: list[str]) -> None:
        for symbol in failed:
            failed_sources.append(
                {
                    "source_id": f"{source}:{symbol}",
                    "status": "failed",
                    "error": "fetch_or_parse_failed",
                }
            )

    async def fred(series: str, release_day: date) -> float | None:
        if fred_fetcher is None:
            return None
        try:
            if fred_fetcher is default_fred_latest_value:
                # Reject last month's number while the new one is not out yet.
                value = await default_fred_for_release(series, release_day)
            else:
                value = await fred_fetcher(series)
        except Exception:
            value = None
        if value is None:
            report_failed("fred", [series])
        return value

    try:
        # 1. 行情异动监测（核心规则：2σ 日波动 / 放量 / MA 跌破）
        if data_dir is not None:
            frames = load_bars_from_dir(data_dir, symbols=symbols)
            price_events = detect_anomalies_batch(
                frames,
                target_day=target_day,
                detected_at=det_ts,
                config=detector_config,
                source_name="Local Historical Pack",
            )
        else:
            price_events, failed_symbols, _frames = await fetch_and_detect(
                [s for s in symbols if not is_crypto(s)],
                now_utc=now_utc,
                target_day=target_day,
                config=detector_config,
                fetch=fetch,
            )
        report_failed("daily", failed_symbols)
        all_events.extend(price_events)

        # Live-only feeds never run when replaying a fixed offline pack.
        if data_dir is None:
            jobs: list[Awaitable[list[Event]]] = []
            if enable_crypto or enable_intraday:
                jobs.append(
                    fetch_market_events(
                        symbols=symbols,
                        target_day=target_day,
                        detected_at=observed,
                        failed_sources=failed_sources,
                        crypto=enable_crypto,
                        intraday=enable_intraday,
                        fetcher=market_fetcher,
                        quotes=market_quotes,
                    )
                )
            if enable_regulatory:
                hk_symbols = [s for s in symbols if region_for(s) == "HK"]
                jobs.append(
                    fetch_regulatory_events(
                        target_day=day,
                        detected_at=observed,
                        failed_sources=failed_sources,
                        symbols=hk_symbols or None,
                        fetcher=regulatory_fetcher,
                    )
                )
            if enable_cn:
                jobs.append(
                    fetch_cn_events(
                        symbols=symbols,
                        target_day=day,
                        detected_at=observed,
                        failed_sources=failed_sources,
                        fetcher=cn_fetcher,
                        include_hk=not enable_regulatory,
                    )
                )
            if enable_financials:
                watch = [c["symbol"] for c in load_credit_watch()["companies"]]
                jobs.append(
                    fetch_financial_events(
                        symbols=[*symbols, *watch],
                        target_day=day,
                        detected_at=observed,
                        failed_sources=failed_sources,
                    )
                )
            for results in await asyncio.gather(*jobs):
                all_events.extend(results)

        # 2. 冲刺源 A：CPI / 非农 / FOMC 宏观事件日历
        if enable_macro:
            macro_events = await detect_macro_events(
                target_day=day,
                calendar_path=macro_calendar_path,
                detected_at=det_ts,
                release_fetcher=None
                if data_dir is not None or fred_fetcher is None
                else fred,
                include_upcoming=(data_dir is None),
            )
            all_events.extend(macro_events)

        # 3. 冲刺源 B：SEC 8-K / 6-K 重大公告
        if (enable_8k and data_dir is None) or filings_8k_file is not None:
            if filings_8k_file is not None:
                filing_events = load_8k_events_from_file(
                    filings_8k_file, symbols=symbols, target_day=target_day
                )
            else:
                filing_events, failed_filings = await fetch_8k_events(
                    us_symbols,
                    target_day=day,
                    fetcher=sec_fetcher,
                    detected_at=observed,
                )
                report_failed("sec_8k", failed_filings)
                for filing in filing_events:
                    filing.raw_data["source_id"] = "sec_8k"
            all_events.extend(filing_events)

        # 4. 冲刺源 C：Yahoo RSS / 离线新闻风控关键词监察
        if (enable_news and data_dir is None) or news_file is not None:
            if news_file is not None:
                news_events = load_news_events_from_file(
                    news_file,
                    symbols=symbols,
                    target_day=target_day,
                    include_unmatched=judge_fn is not None,
                )
            else:
                news_events, failed_news = await fetch_news_events(
                    symbols,
                    target_day=day,
                    fetcher=rss_fetcher,
                    detected_at=observed,
                    include_unmatched=judge_fn is not None,
                )
                report_failed("yahoo_rss", failed_news)
                for item in news_events:
                    item.raw_data["source_id"] = "yahoo_rss"
            all_events.extend(news_events)

        if enable_aml_demo:
            from Sentinel.suspicious_tx import detect_suspicious_events

            for row in detect_suspicious_events():
                demo = Event.model_validate(row)
                if (
                    target_day is None
                    or demo.occurred_at[:10] == target_day.isoformat()
                ):
                    all_events.append(demo)

        if extra_events:
            all_events = [*(e.model_copy(deep=True) for e in extra_events), *all_events]

        for ev in all_events:
            if data_dir is None:
                ev.raw_data.setdefault(
                    "region",
                    "MACRO"
                    if ev.event_type == "macro_event"
                    else region_for(ev.symbol),
                )
            if ev.event_type == "news_event":
                prepare_news(ev, db)
        events = merge_events(all_events)

        # 5. 先将全部事件落库并记录 Checkpoint，确保后续任何一步崩溃都能断点续跑
        new_events = 0
        for index, ev in enumerate(events):
            if db.save_event(ev):
                new_events += 1
            elif (previous := db.get_event(ev.event_id)) is not None:
                if enrich_existing(previous, ev):
                    db.update_event(previous)
                events[index] = previous

        pending_ids = [ev.event_id for ev in events]
        processed_ids: list[str] = []
        db.update_run_checkpoint(
            run_id,
            stage="analyze",
            pending_event_ids=pending_ids,
            processed_event_ids=processed_ids,
            failed_symbols=failed_symbols,
            failed_sources=failed_sources,
            market_quotes=market_quotes,
        )

        # 6. 逐条事件会诊 → 预警入库 → 高/中风险推送 → 刷写断点
        new_alerts = 0
        pushed_count = 0
        for ev in events:
            alert = await analyzer(ev, portfolios, relations)
            if alert is not None and alert.status == "pending":
                if db.save_alert(alert):
                    new_alerts += 1
                persisted = db.get_alert(alert.alert_id) or alert
                push_logs = await notify_alert(
                    persisted,
                    db,
                    dry_run=dry_run_push or ev.raw_data.get("is_simulated") is True,
                    sender=sender,
                    now_iso=persisted.created_at if data_dir is not None else None,
                )
                pushed_count += sum(log.status != "failed" for log in push_logs)
            processed_ids.append(ev.event_id)
            db.update_run_checkpoint(
                run_id,
                stage="analyze",
                processed_event_ids=processed_ids,
                failed_sources=failed_sources,
            )

        # 7. 可选：导出回放文件（内含敏感信息安全审计）
        exported_str: str | None = None
        if export_replay_path is not None:
            db.update_run_checkpoint(run_id, stage="export")
            eval_report: EvaluationReport | None = None
            if evaluation_path is not None and evaluation_path.is_file():
                eval_report = EvaluationReport.model_validate_json(
                    evaluation_path.read_text(encoding="utf-8")
                )
            export_replay_file(
                export_replay_path,
                store=db,
                portfolios=portfolios,
                relations=relations,
                evaluation=eval_report,
                story_title=story_title,
                event_date=target_day.isoformat() if target_day else None,
            )
            exported_str = str(export_replay_path)

        db.finish_run(run_id, "completed", stage="done")
        return SentinelCycleReport(
            run_id=run_id,
            mode=mode,
            scanned_symbols=len(symbols),
            detected_events=len(events),
            new_events=new_events,
            new_alerts=new_alerts,
            pushed_count=pushed_count,
            recovered_runs=recovery.recovered_runs,
            resumed_events=recovery.resumed_events,
            failed_symbols=failed_symbols,
            failed_sources=failed_sources,
            market_quotes=market_quotes,
            exported_replay=exported_str,
        )
    except Exception as exc:
        db.update_run_checkpoint(
            run_id,
            stage="failed",
            failed_sources=failed_sources,
            market_quotes=market_quotes,
        )
        db.finish_run(
            run_id,
            "failed",
            stage="failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        raise


def generate_cpi_night_sample_replay(
    output_path: Path,
    portfolios_path: Path = Path("config/portfolios.yaml"),
) -> Path:
    """生成一份符合契约 v1.0 的「CPI 之夜」全 7 幕样例回放文件，供 3 号立刻开发静态网站。"""
    portfolios = load_portfolios(portfolios_path)
    relations = [
        RelationEdge(
            edge_id="rel_cpi_semi",
            source_id="US_CPI",
            source_type="macro",
            source_label="美国 CPI 超预期",
            target_id="NVDA",
            target_type="company",
            target_label="英伟达 (NVDA)",
            relation_type="impacts",
            relation_label="长端利率上行压制高久期科技估值",
            strength="high",
            evidence_source="BLS CPI Release & 利率敏感度模型（示意）",
            source_url="https://www.bls.gov/cpi/",
        ),
        RelationEdge(
            edge_id="rel_tsm_nvda",
            source_id="TSM",
            source_type="company",
            source_label="台积电 (TSM)",
            target_id="NVDA",
            target_type="company",
            target_label="英伟达 (NVDA)",
            relation_type="supplier_of",
            relation_label="核心先进制程晶圆代工供应商",
            strength="high",
            evidence_source="NVIDIA FY2024 Form 10-K Item 1A",
            source_url="https://www.sec.gov/edgar/browse/?CIK=0001045810",
        ),
        RelationEdge(
            edge_id="rel_asml_tsm",
            source_id="ASML",
            source_type="company",
            source_label="阿斯麦 (ASML)",
            target_id="TSM",
            target_type="company",
            target_label="台积电 (TSM)",
            relation_type="supplier_of",
            relation_label="EUV 光刻设备核心供应商",
            strength="medium",
            evidence_source="TSMC Form 20-F Supply Chain Disclosure",
            source_url="https://www.sec.gov/edgar/browse/?CIK=0001046179",
        ),
    ]

    cpi_event = Event(
        event_id="evt_20240410_US_CPI",
        event_type="macro_event",
        symbol=None,
        related_symbols=["NVDA", "MSFT", "AVGO"],
        title="美国 3 月 CPI 同比 3.5% 高于预期（3.4%）",
        summary="美国劳工统计局公布 3 月 CPI 同比 3.5%、核心 CPI 同比 3.8%，双双高于一致预期，触发美债收益率快速跳升。",
        occurred_at="2024-04-10T20:30:00+08:00",
        detected_at="2024-04-10T20:30:08+08:00",
        source_name="US BLS (示例回放)",
        source_url="https://www.bls.gov/cpi/",
        raw_data={
            "trading_day": "2024-04-10",
            "macro_node_id": "US_CPI",
            "actual": 0.035,
            "forecast": 0.034,
            "previous": 0.032,
        },
    )
    nvda_event = Event(
        event_id="evt_20240410_NVDA_anomaly",
        event_type="price_volume_anomaly",
        symbol="NVDA",
        related_symbols=["NVDA", "TSM", "ASML"],
        title="NVDA 触发异动预警：涨跌幅超近20日日波动2倍 + 成交量异常放大 + 向下跌破MA20",
        summary="NVDA 当日下跌 -4.82%；超过近 20 日日波动（2.10%）的 2.30 倍；成交量达近 20 日均量 2.41 倍；向下跌破 MA20。",
        occurred_at="2024-04-10T20:35:00+08:00",
        detected_at="2024-04-10T20:35:12+08:00",
        source_name="Yahoo Finance (示例回放)",
        source_url="https://finance.yahoo.com/quote/NVDA",
        raw_data={
            "trading_day": "2024-04-10",
            "close": 85.35,
            "prev_close": 89.68,
            "return_1d": -0.0482,
            "daily_vol20_prev": 0.021,
            "sigma_multiple": 2.30,
            "vol_ratio": 2.41,
            "ma20": 87.13,
            "triggers": ["volatility_2sigma", "volume_spike", "ma20_breakdown"],
        },
    )

    affected = match_affected_holdings(nvda_event, portfolios, relations, max_hops=2)
    alert = RiskAlert(
        alert_id="alt_20240410_NVDA_001",
        event_id=nvda_event.event_id,
        symbol="NVDA",
        title="高风险：CPI 超预期叠加 NVDA 放量破位，波及直接持仓与供应链间接组合",
        risk_level="HIGH",
        confidence=0.84,
        created_at="2024-04-10T20:37:45+08:00",
        affected_holdings=affected,
        impact_analysis=(
            "受美国 3 月 CPI 超预期触发利率重定价影响 [E15]，高估值科技龙头 NVDA 出现放量破位（-4.82%，2.30σ）。"
            "结合年报披露的晶圆代工供应链集中特征 [E12]，风险同时向半导体产业链组合（TSM/ASML）间接传导，建议立即复核组合敞口。"
        ),
        action_recommendations=[
            "复核北美科技成长组合半导体板块总敞口（当前接近 35% 内部阈值）",
            "对 NVDA 及上游代工链运行 10% 压力测试情景，评估临时对冲方案",
            "向相关客户经理同步 CPI 归因摘要与风险提示口径",
        ],
        human_confirm_items=[
            HumanConfirmItem(
                id="hc_1",
                reason_type="high_risk",
                text="核实供应商最新公告 / SEC 8-K 是否涉及订单或产能指引调整",
            ),
            HumanConfirmItem(
                id="hc_2",
                reason_type="agent_disagreement",
                text="基本面角色维持中性偏多，风控与异动归因提示高风险；请风控经理确认是否下调单一标的敞口上限",
            ),
        ],
        evidence=[
            EvidenceItem(
                id="E12",
                title="NVIDIA FY2024 Form 10-K — Item 1A Risk Factors",
                source_type="sec_10k",
                url="https://www.sec.gov/edgar/browse/?CIK=0001045810",
                published_at="2024-02-21",
                excerpt="We rely on third-party foundries such as TSMC for substantially all of our wafer manufacturing.",
            ),
            EvidenceItem(
                id="E15",
                title="US BLS — CPI Release Summary",
                source_type="macro_official",
                url="https://www.bls.gov/cpi/",
                published_at="2024-04-10",
                excerpt="CPI-U increased 0.4% MoM and 3.5% YoY, above consensus expectations.",
            ),
        ],
        agent_votes=[
            AgentVoteItem(
                agent="anomaly-attribution",
                agent_label="异动归因分析师",
                vote="REDUCE",
                risk_level="HIGH",
                target_position_pct=0.10,
                confidence=0.86,
                summary="CPI 超预期引发估值回撤与量价破位共振 [E15]",
                evidence_ids=["E15"],
            ),
            AgentVoteItem(
                agent="risk-manager",
                agent_label="风控分析师",
                vote="REDUCE",
                risk_level="HIGH",
                target_position_pct=0.10,
                confidence=0.88,
                summary="20 日波动与回撤抬升，建议压缩半导体敞口 [E12]",
                evidence_ids=["E12"],
            ),
            AgentVoteItem(
                agent="morefit",
                agent_label="基本面分析师",
                vote="HOLD",
                risk_level="MEDIUM",
                target_position_pct=0.14,
                confidence=0.72,
                summary="核心算力壁垒未破，但短期估值对美债利率敏感 [E12]",
                evidence_ids=["E12"],
            ),
        ],
        consultation_steps=[
            ConsultationStep(
                step_id="cs_01",
                timestamp="2024-04-10T20:36:05+08:00",
                agent="anomaly-attribution",
                agent_label="异动归因分析师",
                step_type="tool_call",
                title="核验行情波动与放量突破指标",
                tool_name="get_stock_price",
                detail="确认单日跌幅 -4.82%（2.30σ），成交量达 20 日均量 2.41 倍并跌破 MA20。",
                evidence_ids=["E15"],
            ),
            ConsultationStep(
                step_id="cs_02",
                timestamp="2024-04-10T20:36:35+08:00",
                agent="risk-manager",
                agent_label="风控分析师",
                step_type="tool_call",
                title="检索 10-K 风险条款并测算组合回撤",
                tool_name="search_filings",
                detail="定位供应链集中风险条款 [E12]，并完成 10% 压力测试。",
                evidence_ids=["E12"],
            ),
            ConsultationStep(
                step_id="cs_03",
                timestamp="2024-04-10T20:37:20+08:00",
                agent="voting",
                agent_label="风险委员会汇总",
                step_type="vote_summary",
                title="多角色会诊汇总与分歧检测",
                tool_name=None,
                detail="2 票 REDUCE / 1 票 HOLD，判定为 HIGH 风险并自动生成 2 项人工确认事项。",
                evidence_ids=["E12", "E15"],
            ),
        ],
        status="pending",
    )

    push_log = PushLog(
        push_id="push_alt_20240410_NVDA_001_feishu",
        alert_id=alert.alert_id,
        channel="feishu",
        risk_level="HIGH",
        sent_at="2024-04-10T20:37:52+08:00",
        status="dry_run",
        title="【HIGH 风险预警】NVDA — CPI 超预期叠加放量破位",
        preview_lines=[
            "直接持仓组合：北美科技成长组合(NVDA 14%)",
            "间接传导组合：半导体产业链组合(TSM)、半导体产业链组合(ASML)",
            "待人工确认：2 项（请进入指挥中心复核）",
        ],
    )

    evaluation = EvaluationReport(
        dataset_name="2024 美股历史异动与宏观窗口盲标评测集（样例占位，待 4 号填入真实结果）",
        sample_size=25,
        positive_samples=12,
        negative_samples=13,
        horizon_days=5,
        methodology="先由人工盲标 25 个历史窗口（含不应报警样本），运行哨兵与风控大脑，再按 T+5 超额回撤核算误报率与漏报率。",
        metrics=EvaluationMetrics(
            false_positive_rate=round(2 / 13, 4),
            false_negative_rate=round(1 / 12, 4),
            precision=round(11 / 13, 4),
            recall=round(11 / 12, 4),
            citation_valid_rate=1.0,
        ),
        error_cases=[
            ErrorCase(
                case_id="err_01",
                type="false_positive",
                symbol="AMD",
                date="2024-03-08",
                what_happened="盘中冲高回落触发 2.1σ 预警，但次日迅速修复，T+5 超额收益 +1.2%",
                root_cause="未区分趋势破位与单日获利回吐",
                candidate_rule="收盘未跌破 MA20 且无负面公告时，2σ 波动降级为 MEDIUM 观察",
                rule_status="pending_approval",
            )
        ],
    )

    bundle = build_replay_bundle(
        events=[cpi_event, nvda_event],
        alerts=[alert],
        push_logs=[push_log],
        portfolios=portfolios,
        relations=relations,
        evaluation=evaluation,
        story_title="CPI 之夜",
        event_date="2024-04-10",
    )
    export_replay_file(output_path, bundle=bundle)
    return output_path


def _parse_date(val: str | None) -> date | None:
    return date.fromisoformat(val) if val else None


async def _run_cli_cycle(
    args: argparse.Namespace, brain_fn: BrainAnalyzer | None, judge_fn: Judge | None
) -> SentinelCycleReport:
    return await run_sentinel_cycle(
        portfolios_path=args.portfolios,
        relations_path=args.relations,
        evaluation_path=args.evaluation,
        data_dir=args.data_dir,
        target_day=_parse_date(args.date),
        enable_8k=args.enable_all or args.enable_8k,
        enable_macro=args.enable_all or args.enable_macro,
        enable_news=args.enable_all or args.enable_news,
        enable_regulatory=args.enable_all or args.enable_regulatory,
        enable_crypto=args.enable_all or args.enable_crypto,
        enable_intraday=args.enable_all or args.enable_intraday,
        enable_aml_demo=args.enable_aml_demo,
        enable_cn=args.enable_all or args.enable_cn,
        enable_financials=args.enable_all or args.enable_financials,
        judge_fn=judge_fn,
        filings_8k_file=args.filings_8k_file,
        macro_calendar_path=args.macro_calendar,
        news_file=args.news_file,
        auto_recover=not args.no_recover,
        brain_fn=brain_fn,
        dry_run_push=args.dry_run_push,
        export_replay_path=args.export_replay,
    )


async def _patrol(
    args: argparse.Namespace, brain_fn: BrainAnalyzer | None, judge_fn: Judge | None
) -> SentinelCycleReport:
    """One round: the fixed sources, then the feeds people added."""
    report = await _run_cli_cycle(args, brain_fn, judge_fn)
    if args.data_dir is None and (args.enable_all or args.enable_rss):
        report.rss_alerts, report.failed_rss = await check_rss_sources(
            analyzer=brain_fn or default_rule_analyzer,
            dry_run_push=args.dry_run_push,
        )
    if args.data_dir is None and args.enable_all:
        (
            report.imported_alerts,
            report.failed_imported,
        ) = await check_imported_companies(brain_fn or default_rule_analyzer)
    return report


async def _run_watch(
    args: argparse.Namespace,
    brain_fn: BrainAnalyzer | None = None,
    judge_fn: Judge | None = None,
) -> None:
    interval = max(10, int(args.interval))
    backoff = 10
    while True:
        try:
            report = await _patrol(args, brain_fn, judge_fn)
            backoff = 10
            print(json.dumps(asdict(report), ensure_ascii=False))
            next_run = datetime.now(timezone.utc) + timedelta(seconds=interval)
            print(
                f"[Sentinel] 下次巡检时间(UTC): {next_run.isoformat(timespec='seconds')}"
            )
            await asyncio.sleep(interval)
        except Exception as exc:
            print(f"[Sentinel] 本轮巡检异常（{backoff}s 后自动恢复重试）: {exc}")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, interval)


def main(argv: list[str] | None = None) -> None:
    load_dotenv(ENV_FILE, override=False)
    parser = argparse.ArgumentParser(
        description="全天候哨兵（Role 2）多源巡检、断点恢复与回放导出 CLI"
    )
    parser.add_argument("--once", action="store_true", help="执行一次巡检并退出")
    parser.add_argument(
        "--watch", action="store_true", help="定时循环巡检（跨平台、异常自动恢复）"
    )
    parser.add_argument(
        "--resume", action="store_true", help="仅恢复上次中断的巡检任务并补推失败预警"
    )
    parser.add_argument(
        "--interval", type=int, default=900, help="watch 模式轮询秒数，默认 900"
    )
    parser.add_argument(
        "--portfolios", type=Path, default=Path("config/portfolios.yaml")
    )
    graph = Path(__file__).resolve().parents[1] / "config" / "relations.yaml"
    parser.add_argument(
        "--relations",
        type=Path,
        default=graph if graph.is_file() else None,
        help="关系图谱路径（默认加载项目中存在的 config/relations.yaml）",
    )
    parser.add_argument("--evaluation", type=Path, default=None)
    parser.add_argument(
        "--data-dir", type=Path, default=None, help="离线历史数据包目录"
    )
    parser.add_argument(
        "--date", type=str, default=None, help="指定历史交易日 YYYY-MM-DD"
    )
    parser.add_argument(
        "--enable-all",
        action="store_true",
        help="开启全部实时数据源和自定义 RSS（模型筛选和交易演练单独开启）",
    )
    parser.add_argument(
        "--enable-8k", action="store_true", help="开启 SEC 8-K/6-K 公告监察"
    )
    parser.add_argument(
        "--enable-macro", action="store_true", help="开启 CPI/非农/FOMC 宏观日历监察"
    )
    parser.add_argument(
        "--enable-news", action="store_true", help="开启新闻风险关键词监察"
    )
    parser.add_argument(
        "--enable-rss", action="store_true", help="检查用户在页面里添加的 RSS 信息源"
    )
    parser.add_argument(
        "--enable-regulatory",
        action="store_true",
        help="披露易、金管局、证监会、SEC 新闻稿",
    )
    parser.add_argument(
        "--enable-financials",
        action="store_true",
        help="SEC 财报经营异常：持仓、供应商和贷后观察名单",
    )
    parser.add_argument(
        "--enable-cn", action="store_true", help="东财快讯与 A/H 股公告"
    )
    parser.add_argument(
        "--enable-crypto",
        action="store_true",
        help="四种现货、稳定币脱锚与永续资金费率",
    )
    parser.add_argument(
        "--enable-aml-demo",
        action="store_true",
        help="额外载入银行模拟交易案例，仅模拟推送，不随 --enable-all 启用",
    )
    parser.add_argument("--enable-intraday", action="store_true", help="盘中五分钟异动")
    parser.add_argument(
        "--judge-news",
        action="store_true",
        help="用配置的模型筛选新闻和公告，可能产生费用",
    )
    parser.add_argument("--8k-file", dest="filings_8k_file", type=Path, default=None)
    parser.add_argument(
        "--macro-calendar", type=Path, default=Path("config/macro_calendar.yaml")
    )
    parser.add_argument("--news-file", type=Path, default=None)
    parser.add_argument(
        "--no-recover", action="store_true", help="禁用启动时自动恢复中断任务"
    )
    parser.add_argument(
        "--use-risk-brain",
        action="store_true",
        help="接入 1 号 LangGraph 风控大脑（Risk/）做真实 LLM 会诊",
    )
    parser.add_argument(
        "--dry-run-push", action="store_true", help="推送仅记录模拟日志，不外发"
    )
    parser.add_argument(
        "--export-replay", type=Path, default=None, help="导出 replay.json 路径"
    )
    parser.add_argument(
        "--demo-sample-replay",
        type=Path,
        default=None,
        help="生成一份符合契约 v1.0 的「CPI 之夜」样例回放文件给 3 号联调",
    )
    args = parser.parse_args(argv)

    if args.demo_sample_replay is not None:
        out = generate_cpi_night_sample_replay(
            args.demo_sample_replay, portfolios_path=args.portfolios
        )
        print(
            json.dumps({"success": True, "sample_replay": str(out)}, ensure_ascii=False)
        )
        return

    brain_fn = build_risk_brain_analyzer() if args.use_risk_brain else None

    judge_fn = build_judge() if args.judge_news else None

    if args.resume:
        portfolios = load_portfolios(args.portfolios)
        relations = load_relations(args.relations) if args.relations else []
        db = SentinelStore()
        failures: list[dict] = []
        watchlist = supplier_watchlist(universe_symbols(portfolios), relations)
        if args.enable_all or args.enable_crypto:
            watchlist = list(dict.fromkeys([*watchlist, *SPOT]))
        rec = asyncio.run(
            recover_interrupted_runs(
                db,
                portfolios,
                relations,
                analyzer=_screened_analyzer(
                    db, brain_fn or default_rule_analyzer, watchlist, judge_fn, failures
                ),
                dry_run_push=args.dry_run_push,
            )
        )
        print(
            json.dumps(
                {**asdict(rec), "failed_sources": failures},
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.watch:
        asyncio.run(_run_watch(args, brain_fn=brain_fn, judge_fn=judge_fn))
        return

    report = asyncio.run(_patrol(args, brain_fn, judge_fn))
    print(json.dumps(asdict(report), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
