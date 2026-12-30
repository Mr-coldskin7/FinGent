"""SEC 8-K 重大事项公告监察（冲刺项：实时 SEC EDGAR API + 离线历史包双入口）。

关键设计：
- 复用仓库已有的 Data/us_stock_cik_map.csv 做美股代码 → CIK 映射，兼容 float 脏格式（如 1045810.0）；
- 遵守 SEC EDGAR 访问规范（带 User-Agent，遵守速率限制）；
- 严格无前视：仅采集 filing_date <= target_day 且 >= target_day - lookback_days 的 8-K 公告；
- 识别高敏感 SEC 8-K Item 编号（如 2.02 业绩披露、4.02 财报重述、5.02 高管变动、1.01 重大协议等），
  输出标准 Event(event_type="filing_event") 并带可点击的 SEC 原文链接。
"""

from __future__ import annotations

import asyncio
import csv
import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional
from zoneinfo import ZoneInfo

import httpx

from config import get_settings
from Sentinel.schemas import Event

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CIK_MAP = PROJECT_ROOT / "Data" / "us_stock_cik_map.csv"
SHANGHAI = ZoneInfo("Asia/Shanghai")

# SEC Form 8-K 常见重大条款编号映射（按风控敏感度标注）
ITEM_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "1.01": ("签署重大实质性协议", "MEDIUM"),
    "1.02": ("终止重大实质性协议", "HIGH"),
    "1.03": ("破产或接管程序", "HIGH"),
    "2.01": ("完成重大资产收购或处置", "MEDIUM"),
    "2.02": ("经营业绩与财务状况披露", "HIGH"),
    "2.04": ("触发重大债务加速到期或违约", "HIGH"),
    "2.05": ("重大重组或裁员退市相关成本", "HIGH"),
    "2.06": ("重大资产减值", "HIGH"),
    "3.01": ("退市通知或不符合上市规则", "HIGH"),
    "4.01": ("审计机构变更", "HIGH"),
    "4.02": ("已披露财务报表不可依赖/重述", "HIGH"),
    "5.02": ("董事或核心高管离任/任命", "HIGH"),
    "7.01": ("公平披露条例（Reg FD）重大说明", "MEDIUM"),
    "8.01": ("其他重大事项公告", "MEDIUM"),
}

HIGH_MATERIALITY_ITEMS = frozenset(
    k for k, (_desc, sev) in ITEM_DESCRIPTIONS.items() if sev == "HIGH"
)

# 常用美股兜底 CIK（当 CSV 中缺失或格式异常时补充）
FALLBACK_CIKS: dict[str, str] = {
    "NVDA": "0001045810",
    "MSFT": "0000789019",
    "AAPL": "0000320193",
    "AVGO": "0001730168",
    "AMD": "0000002488",
    "META": "0001326801",
    "TSM": "0001046179",
    "ASML": "0000937966",
    "AMAT": "0000006951",
    "LRCX": "0000707549",
    "MU": "0000723125",
    "KLAC": "0000319201",
    "INTC": "0000050863",
    "QCOM": "0000804328",
}

SubmissionsFetcher = Callable[[str], Awaitable[Optional[dict[str, Any]]]]


@dataclass(frozen=True)
class Filing8K:
    symbol: str
    cik: str
    accession_number: str
    filing_date: str
    report_date: str
    form: str
    primary_document: str
    items: list[str]
    description: str = ""
    source_url: str = ""
    accepted_at: str = ""


def _normalize_cik(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return None
    if "." in s:
        s = s.split(".", 1)[0]
    if not s.isdigit():
        return None
    return s.zfill(10)


def load_cik_map(csv_path: Path = DEFAULT_CIK_MAP) -> dict[str, str]:
    """加载美股 ticker → 10 位 CIK 映射表，叠加常用半导体/科技兜底表。"""
    mapping = dict(FALLBACK_CIKS)
    if not csv_path.is_file():
        return mapping
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sym = (
                (
                    row.get("symbol")
                    or row.get("ticker")
                    or row.get("Symbol")
                    or row.get("Ticker")
                    or ""
                )
                .strip()
                .upper()
            )
            cik = _normalize_cik(row.get("cik") or row.get("CIK") or row.get("cik_str"))
            if sym and cik:
                mapping[sym] = cik
    return mapping


def build_sec_filing_url(cik: str, accession_number: str, primary_doc: str) -> str:
    cik_int = str(int(cik)) if cik.isdigit() else cik
    acc_nodash = accession_number.replace("-", "")
    if primary_doc:
        return f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{primary_doc}"
    return f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/"


def parse_submissions_8k(
    symbol: str,
    cik: str,
    payload: dict[str, Any],
    *,
    target_day: date | None = None,
    lookback_days: int = 7,
) -> list[Filing8K]:
    """从 SEC EDGAR submissions JSON 解析窗口内（严格 <= target_day）的 8-K / 6-K 公告。"""
    recent = (payload.get("filings") or {}).get("recent") or {}
    accepted = recent.get("acceptanceDateTime") or []
    forms = recent.get("form") or []
    filing_dates = recent.get("filingDate") or []
    report_dates = recent.get("reportDate") or []
    accessions = recent.get("accessionNumber") or []
    primary_docs = recent.get("primaryDocument") or []
    items_col = recent.get("items") or []
    descs = recent.get("primaryDocDescription") or []

    end_day = target_day or date.today()
    start_day = end_day - timedelta(days=max(0, lookback_days))
    out: list[Filing8K] = []

    for i, form in enumerate(forms):
        form_upper = str(form or "").strip().upper()
        # 8-K（美国本土公司）与 6-K（如 TSM / ASML 等外国发行人重大公告）一并纳入
        if form_upper not in ("8-K", "8-K/A", "6-K"):
            continue
        fdate_str = str(filing_dates[i]) if i < len(filing_dates) else ""
        if len(fdate_str) < 10:
            continue
        try:
            fdate = date.fromisoformat(fdate_str[:10])
        except ValueError:
            continue
        # 严格无前视：绝不返回 target_day 之后披露的公告
        if fdate > end_day or fdate < start_day:
            continue

        acc = str(accessions[i]) if i < len(accessions) else ""
        pdoc = str(primary_docs[i]) if i < len(primary_docs) else ""
        rdate = str(report_dates[i]) if i < len(report_dates) else fdate_str
        raw_items = items_col[i] if i < len(items_col) else []
        if isinstance(raw_items, str):
            items = [x.strip() for x in raw_items.split(",") if x.strip()]
        elif isinstance(raw_items, list):
            items = [str(x).strip() for x in raw_items if str(x).strip()]
        else:
            items = []
        desc = str(descs[i]) if i < len(descs) else ""

        out.append(
            Filing8K(
                symbol=symbol.strip().upper(),
                cik=cik,
                accession_number=acc,
                filing_date=fdate.isoformat(),
                report_date=rdate[:10] if rdate else fdate.isoformat(),
                form=form_upper,
                primary_document=pdoc,
                items=items,
                description=desc,
                source_url=build_sec_filing_url(cik, acc, pdoc),
                accepted_at=str(accepted[i]) if i < len(accepted) else "",
            )
        )

    return out


def filing_to_event(
    filing: Filing8K,
    *,
    detected_at: str | None = None,
    source_name: str = "SEC EDGAR",
) -> Event:
    """将单条 8-K/6-K 公告转换为契约 v1.0 标准 Event。"""
    item_labels = [
        f"Item {code}({ITEM_DESCRIPTIONS[code][0]})"
        if code in ITEM_DESCRIPTIONS
        else f"Item {code}"
        for code in filing.items
    ]
    is_high = any(code in HIGH_MATERIALITY_ITEMS for code in filing.items)
    acc_short = filing.accession_number.replace("-", "")[-8:] or "00000000"
    compact_day = filing.filing_date.replace("-", "")
    event_id = f"evt_{compact_day}_{filing.symbol}_{filing.form.lower().replace('/', '')}_{acc_short}"

    label_str = (
        "、".join(item_labels)
        if item_labels
        else (filing.description or "重大事项披露")
    )
    occurred_at = filing.filing_date
    if filing.accepted_at:
        try:
            accepted = datetime.fromisoformat(filing.accepted_at.replace("Z", "+00:00"))
            if accepted.tzinfo is not None:
                occurred_at = accepted.astimezone(SHANGHAI).isoformat(
                    timespec="seconds"
                )
        except ValueError:
            pass
    historical = source_name == "SEC EDGAR (Offline Pack)"
    if historical and not filing.accepted_at:
        occurred_at = f"{filing.filing_date}T20:30:00+08:00"
    detected = detected_at or datetime.now(SHANGHAI).isoformat(timespec="seconds")

    return Event(
        event_id=event_id,
        event_type="filing_event",
        symbol=filing.symbol,
        related_symbols=[filing.symbol],
        title=f"{filing.symbol} 发布 SEC {filing.form} 公告：{label_str}",
        summary=(
            f"{filing.symbol} 于 {filing.filing_date} 向 SEC 披露 {filing.form} 公告"
            f"（{label_str}），建议核查是否涉及业绩指引、高管变动或供应链重大变化。"
        ),
        occurred_at=occurred_at,
        detected_at=detected,
        source_name=source_name,
        source_url=filing.source_url,
        raw_data={
            "trading_day": filing.filing_date,
            **(
                {"time_precision": "day", "latency_eligible": False}
                if occurred_at == filing.filing_date
                else {}
            ),
            "form": filing.form,
            "cik": filing.cik,
            "accession_number": filing.accession_number,
            "report_date": filing.report_date,
            "items": filing.items,
            "high_materiality": is_high,
            "triggers": [
                f"sec_{filing.form.lower()}",
                *(f"item_{c}" for c in filing.items),
            ],
        },
    )


async def default_sec_fetcher(cik: str) -> dict[str, Any] | None:
    """请求 SEC EDGAR 官方 submissions JSON（带合法 User-Agent）。"""
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    ua = get_settings().sec_user_agent or "FinGent Research contact@example.com"
    try:
        async with httpx.AsyncClient(
            timeout=12.0,
            headers={"User-Agent": ua, "Accept-Encoding": "gzip, deflate"},
        ) as client:
            resp = await client.get(url)
        if resp.status_code != 200:
            return None
        return resp.json()
    except Exception:
        return None


def load_8k_events_from_file(
    path: Path,
    *,
    symbols: list[str] | None = None,
    target_day: date | None = None,
    lookback_days: int = 7,
) -> list[Event]:
    """从本地离线 JSON 文件加载历史 8-K/6-K 公告（供 4 号评测与 CPI 之夜回放）。"""
    if not path.is_file():
        raise FileNotFoundError(f"8-K 离线数据包不存在: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    records = raw.get("filings") if isinstance(raw, dict) else raw
    if not isinstance(records, list):
        raise ValueError(f"8-K 离线文件格式错误: {path}")

    wanted = {s.strip().upper() for s in symbols} if symbols else None
    end_day = target_day
    start_day = (
        end_day - timedelta(days=max(0, lookback_days)) if end_day is not None else None
    )

    events: list[Event] = []
    for row in records:
        sym = str(row.get("symbol", "")).strip().upper()
        if not sym or (wanted is not None and sym not in wanted):
            continue
        fdate_str = str(row.get("filing_date", ""))[:10]
        if len(fdate_str) < 10:
            continue
        fdate = date.fromisoformat(fdate_str)
        if end_day is not None and fdate > end_day:
            continue
        if start_day is not None and fdate < start_day:
            continue
        cik = _normalize_cik(row.get("cik")) or FALLBACK_CIKS.get(sym, "0000000000")
        acc = str(row.get("accession_number", f"{fdate_str}-offline"))
        pdoc = str(row.get("primary_document", ""))
        filing = Filing8K(
            symbol=sym,
            cik=cik,
            accession_number=acc,
            filing_date=fdate.isoformat(),
            report_date=str(row.get("report_date", fdate.isoformat()))[:10],
            form=str(row.get("form", "8-K")).upper(),
            primary_document=pdoc,
            items=[str(x) for x in (row.get("items") or [])],
            description=str(row.get("description", "")),
            source_url=str(
                row.get("source_url") or build_sec_filing_url(cik, acc, pdoc)
            ),
        )
        events.append(
            filing_to_event(
                filing,
                detected_at=f"{fdate.isoformat()}T20:32:00+08:00",
                source_name="SEC EDGAR (Offline Pack)",
            )
        )
    return events


async def fetch_8k_events(
    symbols: list[str],
    *,
    target_day: date | None = None,
    lookback_days: int = 7,
    cik_map: dict[str, str] | None = None,
    fetcher: SubmissionsFetcher = default_sec_fetcher,
    detected_at: str | None = None,
) -> tuple[list[Event], list[str]]:
    """批量拉取多只美股近期 8-K/6-K 公告并转为 Event；单标失败不阻断其他标的。"""
    ciks = cik_map if cik_map is not None else load_cik_map()
    sem = asyncio.Semaphore(3)  # SEC EDGAR 要求每秒 <= 10 请求，限制低并发避免 429
    failed: list[str] = []
    events: list[Event] = []

    async def _one(sym: str) -> None:
        s = sym.strip().upper()
        cik = ciks.get(s)
        if not cik:
            failed.append(s)
            return
        try:
            async with sem:
                payload = await fetcher(cik)
            if not payload or "recent" not in payload.get("filings", {}):
                raise ValueError("Missing SEC filings")
            filings = parse_submissions_8k(
                s, cik, payload, target_day=target_day, lookback_days=lookback_days
            )
        except Exception:
            failed.append(s)
            return
        for fl in filings:
            events.append(filing_to_event(fl, detected_at=detected_at))

    await asyncio.gather(*(_one(s) for s in symbols))
    return events, failed
