"""Record one batch review for the website: the evening before Silicon Valley Bank was closed.

uv run python scripts/record_review_case.py Frontend/src/site/review-demo.json

The announcements are real and link to their source. The fund, its holdings and its payment
are invented. A temporary database is used, and tools are off: they would return data from
after that evening. The model may still know how the story ended, and the page says so.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

FOLDER = tempfile.mkdtemp(prefix="fingent_review_case_")
for name in ("SENTINEL", "AML", "MEMORY"):
    os.environ[f"FINGENT_{name}_DB"] = f"{FOLDER}/{name.lower()}.db"
os.environ["FINGENT_DATABASE_URL"] = f"sqlite:///{FOLDER}/history.db"
os.environ["FINGENT_DEMO_DATA"] = "true"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import Risk.materials  # noqa: E402  # the databases above must be set first
import Risk.review as review  # noqa: E402  # as above
from LLM.llm import create_chat_model  # noqa: E402  # as above
from Risk.reviewers import SkillStore  # noqa: E402  # as above
from Risk.schemas import BEIJING  # noqa: E402  # as above
from Sentinel.news_monitor import match_risk_keywords  # noqa: E402  # as above
from Sentinel.payments import Payment, check_payment, to_event  # noqa: E402  # as above
from Sentinel.schemas import Event, Portfolio, RiskAlert  # noqa: E402  # as above
from Sentinel.store import SentinelStore  # noqa: E402  # as above

NOW = "2023-03-10T08:30:00+08:00"
FUND, BANK = "模拟基金·维港创投", "Silicon Valley Bank"
SEC = "https://www.sec.gov/Archives/edgar/data"
CASE: list[dict[str, Any]] = [
    {
        "type": "news_event",
        "symbol": "SIVB",
        "at": "2023-03-09T05:30:00+08:00",
        "title": "硅谷银行母公司卖出约 210 亿美元证券，税后亏损约 18 亿美元，并计划募资",
        "text": "SVB Financial Group 公告：已出售约 210 亿美元可供出售证券，一季度将产生约 18 亿美元税后亏损；"
        "拟发行 12.5 亿美元普通股和 5 亿美元存托股份，另由 General Atlantic 认购 5 亿美元普通股。",
        "source": "SVB Financial Group 公告（SEC 8-K）",
        "url": f"{SEC}/719739/000119312523064680/d430920d8k.htm",
    },
    {
        "type": "price_volume_anomaly",
        "symbol": "SIVB",
        "at": "2023-03-10T05:00:00+08:00",
        "title": "SIVB 单日下跌约 60%",
        "text": "SVB Financial 股价 3 月 9 日收于 106.04 美元，前一个交易日收于 267.83 美元，下跌约 60%。",
        "source": "Fast Company",
        "url": "https://fastcompany.com/90863719/whats-happening-svb-financial-panic-as-stock-tumbles",
        "level": "HIGH",
    },
    {
        "type": "filing_event",
        "symbol": "SIVB",
        "at": "2023-02-24T21:00:00+08:00",
        "title": "硅谷银行 2022 年报：超过存款保险上限的美国存款约 1,515 亿美元",
        "text": "SVB Financial 2022 年年报披露：截至 2022 年 12 月 31 日，美国境内超过 FDIC 保险上限的存款估计为 1,515 亿美元，"
        "上年同期为 1,660 亿美元；另有 139 亿美元海外存款不受美国联邦或州存款保险保障。",
        "source": "SVB Financial 2022 年年报（SEC 10-K）",
        "url": f"{SEC}/719739/000071973923000021/sivb-20221231.htm",
        "raw": {"source_id": "sec_financials"},
    },
    {
        "type": "news_event",
        "symbol": "SI",
        "at": "2023-03-09T05:30:00+08:00",
        "title": "Silvergate Capital 宣布有序结束业务，自愿清算 Silvergate Bank",
        "text": "Silvergate Capital 公告：考虑到近期行业和监管变化，决定有序结束银行业务并自愿清算，方案包括全额偿还存款。",
        "source": "Silvergate Capital 公告（SEC 8-K）",
        "url": f"{SEC}/1312109/000131210923000058/ex991sipressrelease3x8x23.htm",
    },
    {
        "type": "macro_event",
        "symbol": None,
        "at": "2023-03-07T23:00:00+08:00",
        "title": "鲍威尔：最终利率可能高于此前预期，必要时可以加快加息",
        "text": "美联储主席鲍威尔在参议院作证：最新经济数据强于预期，最终利率水平可能高于此前预期；"
        "如果整体数据表明需要更快收紧，准备加快加息步伐。",
        "source": "美联储官网，证词全文",
        "url": "https://www.federalreserve.gov/newsevents/testimony/powell20230307a.htm",
    },
    {
        "type": "news_event",
        "symbol": "ASML",
        "at": "2023-03-09T02:00:00+08:00",
        "title": "ASML 回应荷兰新增出口管制（export control）",
        "text": "ASML 声明：荷兰政府公布即将实施的半导体设备出口管制，最先进的浸没式 DUV 设备出口需要申请许可证；"
        "公司预计对 2023 年及更长期的财务展望没有重大影响。",
        "source": "ASML 声明",
        "url": "https://www.asml.com/en/news/press-releases/2023/statement-regarding-additional-export-controls",
    },
]
FUNDS = Portfolio.model_validate(
    {
        "portfolio_id": "demo_fund",
        "name": f"{FUND}（模拟）",
        "holdings": [
            {"symbol": "SIVB", "name": BANK, "weight": 0.04},
            {"symbol": "JPM", "name": "JPMorgan Chase", "weight": 0.06},
        ],
    }
)


def pay(number: int, amount: float, when: str) -> Payment:
    return Payment.model_validate(
        {
            "payment_id": f"SIM-PAY-{number}",
            "payer": FUND,
            "payee": f"{FUND}在 {BANK} 的运营账户",
            "payee_account": "SIM-SVB-33020118",
            "amount_hkd": amount,
            "submitted_at": f"{when}:00+08:00",
            "memo": "转入运营账户，准备下周的投资款和工资",
        }
    )


def fill(store: SentinelStore) -> list[dict[str, Any]]:
    """Stores the alerts and returns what the page shows about each of them."""
    earlier = [
        pay(3001, 3_900_000, "2022-12-09T10:00"),
        pay(3002, 4_100_000, "2023-01-10T10:00"),
        pay(3003, 3_800_000, "2023-02-10T10:00"),
    ]
    held = check_payment(pay(3004, 39_000_000, "2023-03-10T08:10"), earlier)
    events = [(Event.model_validate(to_event(held)), held.risk_level)]
    for n, c in enumerate(CASE, 1):
        words, level = match_risk_keywords(f"{c['title']} {c['text']}")
        level = c.get("level") or ("LOW" if level == "NONE" else level)
        event = Event(
            event_id=f"evt_case_{n}",
            event_type=c["type"],
            symbol=c["symbol"],
            title=c["title"],
            summary=c["text"],
            occurred_at=c["at"],
            detected_at=c["at"],
            source_name=c["source"],
            source_url=c["url"],
            raw_data={"matched_keywords": words, **c.get("raw", {})},
        )
        events.append((event, level))
    for n, (event, level) in enumerate(events):
        store.save_event(event)
        store.save_alert(
            RiskAlert.model_validate(
                {
                    "alert_id": f"case_{n}",
                    "event_id": event.event_id,
                    "symbol": event.symbol,
                    "title": event.title,
                    "risk_level": level,
                    "created_at": event.detected_at,
                }
            )
        )
    about = {f"case_{n}": e for n, (e, _) in enumerate(events)}
    items = [i for i in review.open_items("") if i["alert_id"] in about]
    for i in items:
        event = about[i["alert_id"]]
        i |= {"detail": event.summary, "url": event.source_url}
        i["source"] = event.source_name
    return items


async def nothing(*_a: Any, **_kw: Any) -> list[Any]:
    return []


async def main(target: Path) -> None:
    for module in (review, Risk.materials):
        vars(module)["followed"] = lambda *_a, **_kw: ([FUNDS], False)
    Risk.materials.load_portfolios = lambda *_a, **_kw: [FUNDS]
    Risk.materials._financials = nothing  # today's filings are no part of the case
    items = fill(SentinelStore())
    skills = SkillStore("").all()
    team = [
        s.model_copy(
            update={
                "tools": [],
                "body": f"现在是 {NOW}（香港时间）。你不知道这一刻之后发生的任何事，"
                f"也不要暗示你知道。你服务的客户是{FUND}。这次没有工具可用，只用给出的材料。\n\n{s.body}",
            }
        )
        for s in skills
    ]
    run = review.Review(
        review_id="case",
        started_at=datetime.now(BEIJING).isoformat(timespec="seconds"),
        matters=review.to_matters(items),
        reviewers=[s.name for s in team],
    )
    start, steps = time.perf_counter(), []

    def tell(message: dict[str, Any]) -> None:
        steps.append(
            {
                "t": round(time.perf_counter() - start, 1),
                **json.loads(json.dumps(message)),
            }
        )

    # The endpoint sends the first and the last message, not the review itself.
    plan = [m.model_dump(mode="json") for m in run.matters]
    tell({"type": "plan", "review_id": run.review_id, "matters": plan})
    await review.run_review(run, team, create_chat_model(), "", tell)
    failed = [o.error for m in run.matters for o in m.opinions if o.error]
    if failed or not run.chain or run.chain.error:
        raise SystemExit(f"有角色没有完成，没有写文件：{failed or run.chain}")
    run.finished = True
    tell({"type": "done", "review": run.model_dump(mode="json")})
    body = {
        "now": NOW,
        "recorded_at": run.started_at,
        "items": items,
        "skills": [s.model_dump() for s in skills],
        "steps": steps,
    }
    target.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n", "utf-8")
    for m in run.matters:
        print(m.rule_level, "→", m.level, m.title, "|", m.why)
    print(json.dumps(run.chain.model_dump(), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
