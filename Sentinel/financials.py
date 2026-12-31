"""Operating trouble in SEC financial statements (XBRL company facts).

The newest reported period is compared with the same period one year earlier. Whatever cannot be
compared like for like is listed in `not_computed` with a reason; nothing is estimated.
Rules and thresholds are explained in docs/FINANCIALS.md.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import yaml

from Data.providers.sec_facts import fetch_facts_by_cik
from Sentinel.markets import region_for
from Sentinel.schemas import Event
from Sentinel.sec_8k import load_cik_map

SHANGHAI = ZoneInfo("Asia/Shanghai")
CREDIT_WATCH_PATH = (
    Path(__file__).resolve().parent.parent / "config" / "credit_watch.yaml"
)
SOURCE_ID = "sec_financials"

# ── Thresholds (reasons in docs/FINANCIALS.md). Shares are fractions: 0.05 = 5 points. ──
REVENUE_DROP, REVENUE_DROP_STRONG = 0.10, 0.25
MARGIN_DROP, MARGIN_DROP_STRONG = 0.05, 0.10
LOSS_TO_REVENUE_STRONG = 0.10
CASH_TO_PROFIT_MIN = 0.5
LIABILITIES_HIGH, LIABILITIES_RISE = 0.80, 0.05
CURRENT_RATIO_LOW, CURRENT_RATIO_VERY_LOW, CURRENT_RATIO_FALL = 1.0, 0.5, 0.15
EVENT_MAX_AGE_DAYS = 30  # older filings give a snapshot but no event
# A newer report should exist by then: one period plus the longest filing time and some slack.
STALE_AFTER_DAYS = {"quarterly": 230, "annual": 500}

CACHE_TTL_S = 6 * 3600
MAX_CONCURRENT = 3

# One tag must cover both periods, so a tag switch never mixes two definitions.
TAGS: dict[str, dict[str, tuple[str, ...]]] = {
    "us-gaap": {
        "revenue": (
            "Revenues",
            "RevenuesNetOfInterestExpense",
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "SalesRevenueNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
        ),
        "gross_profit": ("GrossProfit",),
        "operating_income": ("OperatingIncomeLoss",),
        "net_income": ("NetIncomeLoss", "ProfitLoss"),
        "operating_cash_flow": (
            "NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        ),
        "assets": ("Assets",),
        "liabilities": ("Liabilities",),
        "equity": (
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
            "StockholdersEquity",
        ),
        "current_assets": ("AssetsCurrent",),
        "current_liabilities": ("LiabilitiesCurrent",),
    },
    "ifrs-full": {
        "revenue": ("Revenue", "RevenueFromContractsWithCustomers"),
        "gross_profit": ("GrossProfit",),
        "operating_income": ("ProfitLossFromOperatingActivities",),
        "net_income": ("ProfitLossAttributableToOwnersOfParent", "ProfitLoss"),
        "operating_cash_flow": ("CashFlowsFromUsedInOperatingActivities",),
        "assets": ("Assets",),
        "liabilities": ("Liabilities",),
        "equity": ("Equity",),
        "current_assets": ("CurrentAssets",),
        "current_liabilities": ("CurrentLiabilities",),
    },
}
LABELS = {
    "revenue": ("revenue", "营业收入"),
    "operating_margin": ("profitability", "营业利润率"),
    "gross_margin": ("profitability", "毛利率"),
    "net_income": ("profitability", "净利润"),
    "operating_cash_flow": ("cash_flow", "经营现金流"),
    "liabilities_to_assets": ("debt", "负债占资产的比例"),
    "current_ratio": ("debt", "流动比率"),
}
AREAS = {
    "revenue": "收入",
    "profitability": "盈利",
    "cash_flow": "经营现金流",
    "debt": "负债与流动性",
}
ACTIONS = {
    "revenue": "向公司了解收入下降的原因，核对主要客户和订单的变化",
    "profitability": "查看财报附注，区分一次性损失和主营业务恶化",
    "cash_flow": "核对应收账款、存货和现金余额，评估短期还款来源",
    "debt": "核对债务到期安排、授信额度和贷款约定条款",
}
CURRENCIES = {
    "USD": "美元",
    "EUR": "欧元",
    "CNY": "元人民币",
    "TWD": "新台币",
    "HKD": "港元",
    "JPY": "日元",
    "GBP": "英镑",
}
PERIODIC_FORMS = ("10-K", "10-Q", "20-F", "40-F")

FactsFetcher = Callable[[str], Awaitable[Mapping[str, Any]]]
Period = tuple[str | None, str]  # (start, end); start is None for balance sheet dates


@dataclass(frozen=True)
class _Fact:
    period: Period
    value: float
    form: str
    filed: str
    accession: str


@dataclass(frozen=True)
class _Pair:
    now: _Fact
    before: _Fact


def _days(period: Period) -> int:
    start, end = period
    if start is None:
        return 0
    return (date.fromisoformat(end) - date.fromisoformat(start)).days + 1


def _year_earlier(now: Period, before: Period) -> bool:
    """Same length, one year apart. The slack covers leap days and 52/53-week years."""
    if (now[0] is None) != (before[0] is None):
        return False
    gap = (date.fromisoformat(now[1]) - date.fromisoformat(before[1])).days
    return 350 <= gap <= 380 and abs(_days(now) - _days(before)) <= 10


class _Book:
    """Facts known on one day, in one taxonomy and one currency."""

    def __init__(self, facts: Mapping[str, Any], as_of: str) -> None:
        # (taxonomy, tag, unit) -> period -> the value filed last
        self.series: dict[tuple[str, str, str], dict[Period, _Fact]] = {}
        own_end: dict[tuple[str, str, str], str] = {}  # (filed, accession, form)
        used: dict[str, Counter[tuple[str, str]]] = {}
        for taxonomy, concepts in TAGS.items():
            source = (facts.get("facts") or {}).get(taxonomy) or {}
            for tag in dict.fromkeys(t for tags in concepts.values() for t in tags):
                units = (source.get(tag) or {}).get("units") or {}
                for unit, rows in units.items():
                    if not re.fullmatch(r"[A-Z]{3}", unit):
                        continue
                    series = self.series.setdefault((taxonomy, tag, unit), {})
                    for row in rows:
                        filed, end = row.get("filed"), row.get("end")
                        value, accession = row.get("val"), row.get("accn")
                        if not filed or not end or value is None or not accession:
                            continue
                        if filed > as_of or end > filed:
                            continue
                        form = str(row.get("form") or "")
                        fact = _Fact(
                            (row.get("start"), end), value, form, filed, accession
                        )
                        old = series.get(fact.period)
                        if old is None or (filed, accession) >= (
                            old.filed,
                            old.accession,
                        ):
                            series[fact.period] = fact
                        if form.startswith(PERIODIC_FORMS):
                            key = (filed, accession, form)
                            own_end[key] = max(own_end.get(key, ""), end)
                            used.setdefault(accession, Counter())[taxonomy, unit] += 1
        self.filing: tuple[str, str, str] | None = None
        if own_end:
            self.end = max(own_end.values())
            # An amendment of the newest period replaces the original filing.
            self.filing = max(k for k, end in own_end.items() if end == self.end)
            # A convenience translation covers one year only, so the real currency wins.
            counts = used[self.filing[1]]
            self.taxonomy, self.unit = max(counts, key=lambda k: (counts[k], k))

    def _rows(self, tag: str, unit: str | None = None) -> dict[Period, _Fact]:
        return self.series.get((self.taxonomy, tag, unit or self.unit), {})

    def periods(self, *concepts: str) -> list[Period]:
        """Durations of these lines that end with the newest period."""
        return [
            period
            for concept in concepts
            for tag in TAGS[self.taxonomy][concept]
            for period in self._rows(tag)
            if period[1] == self.end and period[0] is not None
        ]

    def reports(self, concept: str, period: Period) -> bool:
        return any(period in self._rows(t) for t in TAGS[self.taxonomy][concept])

    def pair(self, concept: str, period: Period) -> _Pair | str:
        """The value and its year-earlier value under one tag, or why there is none."""
        tags = TAGS[self.taxonomy][concept]
        if concept == "revenue":
            # Some tags hold only a part of revenue; the total is the largest one.
            values = {
                t: r[period].value for t in tags if period in (r := self._rows(t))
            }
            tags = tuple(t for t in values if values[t] == max(values.values()))
        reported = False
        for tag in tags:
            rows = self._rows(tag)
            if period not in rows:
                continue
            reported = True
            earlier = [p for p in rows if _year_earlier(period, p)]
            if earlier:
                best = min(earlier, key=lambda p: abs(_days(p) - _days(period)))
                return _Pair(rows[period], rows[best])
        if not reported:
            return "最新一期财报的数据里没有这个科目"
        every = TAGS[self.taxonomy][concept]
        if any(_year_earlier(period, p) for tag in every for p in self._rows(tag)):
            return "今年和去年用了不同的科目，口径可能不同，不做比较"
        for (taxonomy, tag, unit), rows in self.series.items():
            if (taxonomy, unit) != (self.taxonomy, self.unit) and any(
                tag in names[concept] for names in TAGS.values()
            ):
                if any(_year_earlier(period, p) for p in rows):
                    return "去年同期使用另一种货币或会计准则，不做比较"
        return "找不到时间长度相同的去年同期数据"


def _money(value: float, unit: str) -> str:
    name = CURRENCIES.get(unit, unit)
    if abs(value) >= 1e7:
        return f"{value / 1e8:,.2f} 亿{name}"
    return f"{value / 1e4:,.2f} 万{name}"


def _span(period: Period) -> str:
    return f"{period[0]} 至 {period[1]}" if period[0] else period[1]


def _ratio(top: _Pair | str, bottom: _Pair | str) -> _Pair | str:
    if isinstance(top, str):
        return top
    if isinstance(bottom, str):
        return f"缺少计算比例用的另一个数：{bottom}"
    if top.before.period != bottom.before.period:
        return "两个科目的去年同期时间不一致"
    if bottom.now.value <= 0 or bottom.before.value <= 0:
        return "用作分母的数为零或负数，比例没有意义"

    def divide(a: _Fact, b: _Fact) -> _Fact:
        last = max(a, b, key=lambda f: f.filed)
        return _Fact(a.period, a.value / b.value, last.form, last.filed, last.accession)

    return _Pair(divide(top.now, bottom.now), divide(top.before, bottom.before))


def _liabilities(book: _Book, period: Period, assets: _Pair | str) -> _Pair | str:
    """Many companies do not tag total liabilities; assets minus equity is an identity."""
    direct = book.pair("liabilities", period)
    if not isinstance(direct, str) or isinstance(assets, str):
        return direct
    equity = book.pair("equity", period)
    if isinstance(equity, str) or equity.before.period != assets.before.period:
        return direct

    def subtract(a: _Fact, b: _Fact) -> _Fact:
        return _Fact(a.period, a.value - b.value, a.form, a.filed, a.accession)

    return _Pair(
        subtract(assets.now, equity.now), subtract(assets.before, equity.before)
    )


def _grade(findings: list[dict[str, Any]], computed: int) -> tuple[str | None, str]:
    """One area alone is never HIGH, however bad it looks."""
    areas = list(dict.fromkeys(f["area"] for f in findings))
    strong = any(f["severity"] == "strong" for f in findings)
    if not areas:
        return None, f"能计算的 {computed} 项指标都没有超过阈值"
    names = "、".join(AREAS[a] for a in areas)
    if len(areas) >= 3 or (len(areas) == 2 and strong):
        level = "HIGH"
    elif len(areas) == 2 or strong:
        level = "MEDIUM"
    else:
        level = "LOW"
    extra = "，其中有明显恶化的指标" if strong else ""
    return (
        level,
        f"四个方面中有 {len(areas)} 个出现异常（{names}）{extra}，按固定规则分级",
    )


def build_snapshot(
    facts: Mapping[str, Any], as_of: date, symbol: str = ""
) -> dict[str, Any]:
    """Newest reported period against the year before, using filings up to `as_of` only."""
    snapshot: dict[str, Any] = {
        "symbol": symbol,
        "company": facts.get("entityName") or symbol,
        "as_of": as_of.isoformat(),
        "status": "no_data",
        "metrics": [],
        "findings": [],
        "not_computed": [],
        "risk_level": None,
        "rule_reason": "",
    }
    book = _Book(facts, as_of.isoformat())
    if book.filing is None:
        snapshot["rule_reason"] = "截至当天，SEC 数据里没有可用的定期财报"
        return snapshot
    filed, accession, form = book.filing
    unit = book.unit
    cik = str(facts.get("cik") or "").lstrip("0")
    folder = accession.replace("-", "")
    snapshot.update(
        status="ok",
        cik=cik.zfill(10),
        form=form,
        filed=filed,
        accession_number=accession,
        period_end=book.end,
        currency=unit,
        stale=(as_of - date.fromisoformat(book.end)).days
        > STALE_AFTER_DAYS["quarterly" if form.startswith("10-Q") else "annual"],
        source_url=(
            f"https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{accession}-index.htm"
        ),
    )
    metrics: dict[str, _Pair] = {}

    def skip(metric: str, reason: str) -> None:
        area, label = LABELS[metric]
        snapshot["not_computed"].append(
            {"metric": metric, "area": area, "label": label, "reason": reason}
        )

    def keep(metric: str, pair: _Pair | str, *, ratio: bool = False) -> None:
        if isinstance(pair, str):
            skip(metric, pair)
            return
        metrics[metric] = pair
        now, before = pair.now, pair.before
        # A percentage is misleading once a figure is zero or negative.
        relative = not ratio and before.value > 0 and now.value >= 0
        area, label = LABELS[metric]
        snapshot["metrics"].append(
            {
                "metric": metric,
                "area": area,
                "label": label,
                "current": now.value,
                "previous": before.value,
                "change": now.value / before.value - 1
                if relative
                else now.value - before.value,
                "change_type": "relative" if relative else "difference",
                "unit": "ratio" if ratio else unit,
                "period": _span(now.period),
                "previous_period": _span(before.period),
                "form": now.form,
                "filed": now.filed,
                "previous_form": before.form,
                "previous_filed": before.filed,
            }
        )

    def flag(metric: str, strong: bool, text: str) -> None:
        row = next(m for m in snapshot["metrics"] if m["metric"] == metric)
        snapshot["findings"].append(
            {**row, "severity": "strong" if strong else "weak", "text": text}
        )

    annual = not form.startswith("10-Q")

    def pick(periods: list[Period], longest: bool) -> Period | None:
        low = 340 if annual else 75
        fitting = [p for p in periods if low <= _days(p) <= 385]
        return (max if longest else min)(fitting, key=_days, default=None)

    # Quarterly reports: three months for income lines, year to date for cash flow.
    income_period = pick(book.periods("revenue", "net_income"), longest=False)
    cash_period = pick(book.periods("operating_cash_flow"), longest=True)
    no_period = (
        "最新一期不是完整的一年，可能换了财年"
        if annual
        else "最新一期没有可用的单季数据"
    )

    def income(concept: str) -> _Pair | str:
        return book.pair(concept, income_period) if income_period else no_period

    # Banks and insurers have no current part in the balance sheet. Their revenue tags often hold
    # one line only, and the cash flow and debt thresholds do not fit them.
    point: Period = (None, book.end)
    current_assets = book.pair("current_assets", point)
    current_liabilities = book.pair("current_liabilities", point)
    unclassified = not (
        book.reports("current_assets", point)
        or book.reports("current_liabilities", point)
    )
    not_suited = "最新一期没有流动资产和流动负债（银行、保险公司通常如此），这类公司不适用此项指标"

    # 1. Revenue. With a week more or less in the period, compare the daily average.
    revenue = not_suited if unclassified else income("revenue")
    if not isinstance(revenue, str) and revenue.before.value <= 0:
        revenue = "去年同期收入为零或负数，无法计算变化"
    keep("revenue", revenue)
    if not isinstance(revenue, str):
        now, before = revenue.now, revenue.before
        change = now.value / before.value - 1
        days, days_before = _days(now.period), _days(before.period)
        uneven = abs(days - days_before) >= 5
        if uneven:
            change = (now.value / days) / (before.value / days_before) - 1
        if change <= -REVENUE_DROP:
            flag(
                "revenue",
                change <= -REVENUE_DROP_STRONG,
                f"营业收入 {_money(now.value, unit)}，去年同期 {_money(before.value, unit)}，"
                + (
                    f"两期分别为 {days} 天和 {days_before} 天，按日均计算下降 {-change:.1%}"
                    if uneven
                    else f"下降 {-change:.1%}"
                ),
            )

    # 2. Profitability
    margin_name = "operating_margin"
    margin = not_suited if unclassified else _ratio(income("operating_income"), revenue)
    if isinstance(margin, str) and not unclassified:
        gross = _ratio(income("gross_profit"), revenue)
        if not isinstance(gross, str):
            skip("operating_margin", margin + "，改用毛利率")
            margin_name, margin = "gross_margin", gross
    keep(margin_name, margin, ratio=True)
    if not isinstance(margin, str):
        fall = margin.before.value - margin.now.value
        if fall >= MARGIN_DROP:
            flag(
                margin_name,
                fall >= MARGIN_DROP_STRONG,
                f"{LABELS[margin_name][1]} {margin.now.value:.1%}，去年同期 "
                f"{margin.before.value:.1%}，下降 {fall * 100:.1f} 个百分点",
            )
    net = income("net_income")
    keep("net_income", net)
    if not isinstance(net, str) and net.now.value < 0:
        loss = -net.now.value
        heavy = (
            not isinstance(revenue, str)
            and loss >= LOSS_TO_REVENUE_STRONG * revenue.now.value
        )
        flag(
            "net_income",
            heavy,
            f"净亏损 {_money(loss, unit)}，去年同期"
            + (
                f"盈利 {_money(net.before.value, unit)}"
                if net.before.value >= 0
                else f"亏损 {_money(-net.before.value, unit)}"
            ),
        )

    # 3 and 4. Cash flow, debt and liquidity
    if unclassified:
        for name in ("operating_cash_flow", "liabilities_to_assets", "current_ratio"):
            skip(name, not_suited)
    else:
        cash = (
            book.pair("operating_cash_flow", cash_period)
            if cash_period
            else "最新一期没有可用的经营现金流数据"
        )
        keep("operating_cash_flow", cash)
        if not isinstance(cash, str) and cash_period:
            # Net income over exactly the same months as the cash flow.
            profit = book.pair("net_income", cash_period)
            now_value, was = cash.now.value, cash.before.value
            earned = None if isinstance(profit, str) else profit.now.value
            text = (
                f"经营现金流 {_money(now_value, unit)}（{_span(cash_period)}），"
                f"去年同期 {_money(was, unit)}"
            )
            if earned is None:
                skip("operating_cash_flow", "缺少同一时间段的净利润，无法与现金流对照")
            else:
                text += f"，同期净利润 {_money(earned, unit)}"
            # A seasonal business can be negative in the same months every year.
            if now_value < 0 and (annual or now_value < was):
                flag("operating_cash_flow", earned is not None and earned < 0, text)
            elif (
                earned is not None
                and earned > 0
                and 0 <= now_value < CASH_TO_PROFIT_MIN * earned
                and now_value < was
            ):
                flag("operating_cash_flow", False, text)

        assets = book.pair("assets", point)
        debt = _ratio(_liabilities(book, point, assets), assets)
        keep("liabilities_to_assets", debt, ratio=True)
        if not isinstance(debt, str):
            level, was = debt.now.value, debt.before.value
            if level >= LIABILITIES_HIGH and level - was >= LIABILITIES_RISE:
                flag(
                    "liabilities_to_assets",
                    level > 1,
                    f"负债占资产 {level:.1%}，去年同期 {was:.1%}"
                    + ("，负债已超过资产" if level > 1 else ""),
                )
        liquidity = _ratio(current_assets, current_liabilities)
        keep("current_ratio", liquidity, ratio=True)
        if not isinstance(liquidity, str):
            level, was = liquidity.now.value, liquidity.before.value
            if level < CURRENT_RATIO_LOW and was - level >= CURRENT_RATIO_FALL:
                flag(
                    "current_ratio",
                    level < CURRENT_RATIO_VERY_LOW,
                    f"流动比率 {level:.2f}，去年同期 {was:.2f}，流动资产不够覆盖流动负债",
                )

    snapshot["risk_level"], snapshot["rule_reason"] = _grade(
        snapshot["findings"], len(snapshot["metrics"])
    )
    if not snapshot["metrics"]:
        snapshot["rule_reason"] = "没有任何指标可以计算，不能判断是否异常"
    if snapshot["stale"]:
        snapshot["rule_reason"] += (
            f"。注意：SEC 数据里最新一期只到 {book.end}，可能已经过时"
        )
    return snapshot


def snapshot_to_event(snapshot: Mapping[str, Any], detected_at: str) -> Event:
    symbol, filed = snapshot["symbol"], snapshot["filed"]
    findings, missing = snapshot["findings"], snapshot["not_computed"]
    areas = list(dict.fromkeys(f["area"] for f in findings))
    confirm = [
        {
            "id": "fin_source",
            "reason_type": "high_risk"
            if snapshot["risk_level"] == "HIGH"
            else "low_confidence",
            "text": "打开 SEC 原文，核对上面的数字，并确认变化是否来自一次性项目、业务出售或并购",
        }
    ]
    if missing:
        names = "、".join(dict.fromkeys(m["label"] for m in missing))
        confirm.append(
            {
                "id": "fin_missing",
                "reason_type": "missing_data",
                "text": f"以下指标无法计算，需要人工查看财报：{names}",
            }
        )
    return Event(
        event_id=f"evt_{filed.replace('-', '')}_{symbol}_fin_"
        f"{snapshot['accession_number'].replace('-', '')}",
        event_type="filing_event",
        symbol=symbol,
        related_symbols=[symbol],
        title=f"{symbol} 财报出现经营异常：{'、'.join(AREAS[a] for a in areas)}",
        summary=(
            f"{snapshot['company']} 于 {filed} 提交 {snapshot['form']}，"
            f"报告期截至 {snapshot['period_end']}。"
            + "；".join(f["text"] for f in findings)
            + "。"
        ),
        occurred_at=filed,
        detected_at=detected_at,
        source_name="SEC 财务报表",
        source_url=snapshot["source_url"],
        raw_data={
            "source_id": SOURCE_ID,
            "trading_day": filed,
            "time_precision": "day",
            "latency_eligible": False,
            # Already graded here: without this the keyword screen would replace the grade.
            "judgment_source": "rules",
            "relevant": True,
            "risk_level": snapshot["risk_level"],
            "rule_reason": snapshot["rule_reason"],
            "form": snapshot["form"],
            "cik": snapshot["cik"],
            "accession_number": snapshot["accession_number"],
            "report_date": snapshot["period_end"],
            "currency": snapshot["currency"],
            "findings": findings,
            "not_computed": missing,
            "human_confirm_items": confirm,
            "action_recommendations": [ACTIONS[a] for a in areas],
            "triggers": [f"fin_{f['metric']}" for f in findings],
        },
    )


_cache: dict[str, tuple[float, Mapping[str, Any]]] = {}


async def _cached_facts(cik: str) -> Mapping[str, Any]:
    hit = _cache.get(cik)
    if hit and time.monotonic() - hit[0] < CACHE_TTL_S:
        return hit[1]
    raw = await fetch_facts_by_cik(cik)
    # Keep the tags used here only: a full file takes tens of MB once parsed.
    facts = {
        "cik": raw.get("cik"),
        "entityName": raw.get("entityName"),
        "facts": {
            taxonomy: {
                tag: source[tag]
                for tags in concepts.values()
                for tag in tags
                if tag in source
            }
            for taxonomy, concepts in TAGS.items()
            if (source := (raw.get("facts") or {}).get(taxonomy))
        },
    }
    _cache[cik] = (time.monotonic(), facts)
    return facts


async def fetch_financial_events(
    *,
    symbols: list[str],
    target_day: date,
    detected_at: str | None = None,
    failed_sources: list[dict[str, Any]],
    fetcher: FactsFetcher | None = None,
    snapshots: list[dict[str, Any]] | None = None,
) -> list[Event]:
    """One event per company whose recent filing is flagged. `fetcher` takes a 10-digit CIK."""
    fetch = fetcher or _cached_facts
    ciks = load_cik_map()
    results: dict[str, dict[str, Any]] = {}
    companies: dict[str, list[str]] = {}  # share classes of one company go together
    wanted = list(dict.fromkeys(s for raw in symbols if (s := raw.strip().upper())))

    def without_data(symbol: str, status: str, reason: str) -> dict[str, Any]:
        return {
            "symbol": symbol,
            "company": symbol,
            "as_of": target_day.isoformat(),
            "status": status,
            "metrics": [],
            "findings": [],
            "not_computed": [],
            "risk_level": None,
            "rule_reason": reason,
        }

    for symbol in wanted:
        cik = ciks.get(symbol) or ciks.get(symbol.replace(".", "-"))
        if region_for(symbol) != "US" or symbol.startswith("^"):
            results[symbol] = without_data(
                symbol, "not_covered", "不是美国上市公司，SEC 没有它的财报"
            )
        elif not cik:
            results[symbol] = without_data(
                symbol, "not_covered", "本地的 SEC 公司代码表里没有这个代码"
            )
        else:
            companies.setdefault(cik, []).append(symbol)

    limit = asyncio.Semaphore(MAX_CONCURRENT)

    async def read(cik: str, names: list[str]) -> Event | None:
        error = ""
        try:
            async with limit:
                facts = await fetch(cik)
            detected = detected_at or datetime.now(SHANGHAI).isoformat(
                timespec="seconds"
            )
            snapshot = build_snapshot(facts, target_day, names[0])
            results.update({name: {**snapshot, "symbol": name} for name in names})
            if (
                snapshot["findings"]
                and (target_day - date.fromisoformat(snapshot["filed"])).days
                <= EVENT_MAX_AGE_DAYS
            ):
                event = snapshot_to_event(snapshot, detected)
                event.related_symbols = names
                return event
            return None
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                reason = "SEC 没有这家公司的结构化财报（例如基金）"
                results.update(
                    {n: without_data(n, "not_covered", reason) for n in names}
                )
                return None
            error = f"http_{exc.response.status_code}"
        except (httpx.TimeoutException, TimeoutError):
            error = "timeout"
        except (KeyError, TypeError, ValueError, AttributeError):
            error = "invalid_response"
        except Exception:
            error = "fetch_failed"
        for name in names:
            results[name] = without_data(name, "failed", "这次没有取到 SEC 财报数据")
            failed_sources.append(
                {
                    "source_id": f"{SOURCE_ID}:{name}",
                    "status": "failed",
                    "error": error,
                }
            )
        return None

    events = await asyncio.gather(*(read(c, names) for c, names in companies.items()))
    if snapshots is not None:
        snapshots.extend(results[s] for s in wanted)
    return [event for event in events if event is not None]


def load_credit_watch(path: Path = CREDIT_WATCH_PATH) -> dict[str, Any]:
    """The post-loan watch list. A missing file means the list is not in use."""
    if not path.is_file():
        return {"demo": False, "notice": "", "companies": []}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {
        # Shown as a demonstration unless the file says otherwise.
        "demo": raw.get("demo", True) is not False,
        "notice": str(raw.get("notice") or ""),
        "companies": [
            {
                "symbol": str(row["symbol"]).strip().upper(),
                "name": str(row.get("name") or row["symbol"]),
            }
            for row in raw.get("companies") or []
        ],
    }
