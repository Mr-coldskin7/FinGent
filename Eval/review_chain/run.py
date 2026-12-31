"""Run one method on one batch, in its own process with its own empty database.

uv run python -m Eval.review_chain.run all          # everything that is still missing
uv run python -m Eval.review_chain.run one chain real R01 1
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

# Which question set: a folder with cases.json; the answers go to its runs/.
HERE = Path(os.environ.get("REVIEW_EVAL_DIR") or Path(__file__).parent / "v2")
RUNS = HERE / "runs"
PARALLEL = 6
PLAN = [
    *(("single", "real", n) for n in range(1, 6)),  # 1-3 are method B, 1-5 vote for C
    *(("chain", "real", n) for n in range(1, 4)),
    ("single", "renamed", 1),
    ("chain", "renamed", 1),
]


class Metered:
    """The model, counting what it is asked."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.calls = self.tokens_in = self.tokens_out = 0

    async def ainvoke(self, messages: Any, config: Any = None) -> Any:
        reply: Any = None
        for attempt in range(3):
            try:
                reply = await self.model.ainvoke(messages, config)
                break
            except Exception:
                if attempt == 2:
                    raise
                await asyncio.sleep(5 * (attempt + 1))
        self.calls += 1
        used = reply.usage_metadata or {}
        self.tokens_in += used.get("input_tokens", 0)
        self.tokens_out += used.get("output_tokens", 0)
        return reply


def load(variant: str, batch_id: str) -> dict[str, Any]:
    cases = json.loads((HERE / "cases.json").read_text("utf-8"))
    return next(b for b in cases[variant] if b["id"] == batch_id)


def fill(batch: dict[str, Any]) -> list[dict[str, Any]]:
    """Store the batch as the patrol would: production titles, levels and payment rules."""
    from Risk.review import open_items
    from Sentinel.payments import Payment, check_payment, to_event
    from Sentinel.runner import default_rule_analyzer
    from Sentinel.schemas import Portfolio, RiskAlert
    from Sentinel.sec_8k import Filing8K, filing_to_event
    from Sentinel.store import SentinelStore

    store = SentinelStore()
    fund = Portfolio.model_validate(
        {"portfolio_id": "eval", "name": "模拟客户组合", "holdings": batch["holdings"]}
    )

    def put(event: Any, level: str, number: str) -> None:
        store.save_event(event)
        store.save_alert(
            RiskAlert.model_validate(
                {
                    "alert_id": number,
                    "event_id": event.event_id,
                    "symbol": event.symbol,
                    "title": event.title,
                    "risk_level": level,
                    "created_at": event.detected_at,
                }
            )
        )

    for n, item in enumerate(batch["items"], 1):
        event = filing_to_event(
            Filing8K(
                symbol=item["symbol"],
                cik="0",
                accession_number=f"eval-{n:08d}",
                filing_date=item["date"],
                report_date=item["date"],
                form="8-K",
                primary_document="",
                items=item["codes"],
                source_url=item["url"],
            ),
            detected_at=f"{item['date']}T20:00:00+08:00",
        )
        level = asyncio.run(default_rule_analyzer(event, [fund], [])).risk_level
        event.summary = (
            f"{item['company']}（{item['symbol']}）公告原文节选：{item['text']}"
        )
        put(event, level, f"case_{n}")

    def pay(number: int, amount: float, when: str) -> Payment:
        return Payment.model_validate(
            {
                "payment_id": f"SIM-{number}",
                "payer": "模拟客户",
                "payee": batch["payee"],
                "payee_account": "SIM-7731",
                "amount_hkd": amount,
                "submitted_at": f"{when}T09:00:00+08:00",
                "memo": "货款",
            }
        )

    year = batch["day"][:4]
    earlier = [pay(i, 400_000, f"{year}-0{i}-10") for i in (3, 5, 7)]
    held = check_payment(pay(9, 4_000_000, batch["day"]), earlier)
    from Sentinel.schemas import Event

    put(Event.model_validate(to_event(held)), held.risk_level, "payment")
    return [i for i in open_items("") if i["alert_id"].startswith(("case_", "payment"))]


_ALL_IN_ONE = """

# 这次的任务
你一个人完成上面全部角色的工作：逐件查证、自己复核、定级，再看几件事之间有没有联系。
等级是对这位客户而言的风险。每一件都要写，不要漏。
只输出 JSON：
{"matters": [{"id": "A1", "headline": "一句话，不超过 40 字", "level": "HIGH|MEDIUM|LOW|UNSURE",
"summary": "一到两句结论", "facts": [{"text": "一条事实", "sources": ["A1-S1"]}], "unknown": []}],
"summary": "一到两句总结", "links": [{"matters": ["A1", "A3"], "text": "怎么联系", "sure": true}],
"first": "A1", "first_why": "为什么先处理它"}
facts 每件 1 到 4 条；links 可以是空列表；matters 和 first 只填编号；sure 为 false 表示只是推断。"""


async def single(matters: list[Any], team: list[Any], model: Metered) -> Any:
    """Method B: the same instructions and the same records, in one question."""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    from LLM.graph import loads_lenient
    from Risk import review

    parts = []
    for n, m in enumerate(matters, 1):
        m.sources, m.relation = await review.collect(m, "")
        m.sources = {f"A{n}-{k}": s for k, s in m.sources.items()}
        parts.append(
            f"## A{n}\n等级来自规则：{m.rule_level}（只是关键词或阈值，不代表已核实）\n"
            f"和持仓的关系：{'；'.join(m.relation) or '没有'}\n{review._listed(m.sources)}"
        )
    skills = "\n\n".join(f"# {s.label}\n{s.body}" for s in team)
    messages: list[Any] = [
        SystemMessage(
            content=skills
            + review._COMMON[: review._COMMON.rindex("- 最后")]
            + _ALL_IN_ONE
        ),
        HumanMessage(content=review._fence("\n\n".join(parts))),
    ]
    found: Any = None
    for _ in range(2):  # one repair, as each role of the chain gets
        reply = await asyncio.wait_for(model.ainvoke(messages), 400)
        try:
            found = loads_lenient(review._text(reply))
            if isinstance(found, dict) and isinstance(found.get("matters"), list):
                break
        except json.JSONDecodeError:
            pass
        found = None
        messages += [
            AIMessage(content=review._text(reply) or "…"),
            HumanMessage(content="格式不对。只输出一个 JSON 对象。"),
        ]
    if found is None:
        raise ValueError("回答不符合格式")
    by_id = {str(x.get("id")): x for x in found["matters"] if isinstance(x, dict)}
    judge = team[0].model_copy(update={"name": "single", "label": "单个模型"})
    for n, m in enumerate(matters, 1):
        opinion = review.read_opinion(judge, by_id.get(f"A{n}", {}), m.sources)
        m.opinions, m.done = [opinion], True
        bank = m.kinds == ["payment"]
        m.level = m.rule_level if bank or not opinion.level else opinion.level
    names = {f"A{n}": m.key for n, m in enumerate(matters, 1)}
    links = []
    for x in found.get("links") or []:
        ids = x.get("matters") if isinstance(x, dict) else None
        keys = [names[str(i)] for i in ids or [] if str(i) in names]
        if len(set(keys)) > 1:
            links.append(
                review.Link(
                    matters=keys,
                    text=str(x.get("text"))[:400],
                    sure=x.get("sure") is True,
                )
            )
    return review.Chain(
        summary=str(found.get("summary") or "")[:400],
        links=links[:5],
        first=names.get(str(found.get("first")), ""),
    )


async def one(method: str, variant: str, batch_id: str, repeat: int) -> None:
    from LLM.llm import create_chat_model
    from Risk import review
    from Risk.reviewers import defaults
    from Sentinel.schemas import Portfolio

    batch = load(variant, batch_id)
    items = await asyncio.to_thread(fill, batch)
    fund = Portfolio.model_validate(
        {"portfolio_id": "eval", "name": "模拟客户组合", "holdings": batch["holdings"]}
    )

    async def nothing(*_a: Any, **_kw: Any) -> list[Any]:
        return []

    # This process does nothing else, so the replacements are never undone.
    for module in ("Risk.review", "Risk.materials"):
        patch(f"{module}.followed", lambda *_a, **_kw: ([fund], False)).start()
    patch("Risk.materials._financials", nothing).start()
    team = [s.model_copy(update={"tools": []}) for s in defaults().values()]
    run = review.Review(
        review_id="eval", started_at="", matters=review.to_matters(items), reviewers=[]
    )
    model = Metered(create_chat_model())
    start, error = time.perf_counter(), ""
    try:
        if method == "single":
            run.chain = await single(run.matters, team, model)
        else:
            await review.run_review(run, team, model, "", lambda _m: None)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"[:300]
    body = {
        "method": method,
        "variant": variant,
        "batch": batch_id,
        "repeat": repeat,
        "error": error,
        "seconds": round(time.perf_counter() - start, 1),
        "calls": model.calls,
        "tokens_in": model.tokens_in,
        "tokens_out": model.tokens_out,
        "matters": [m.model_dump(mode="json") for m in run.matters],
        "chain": run.chain.model_dump() if run.chain else None,
    }
    path(method, variant, batch_id, repeat).write_text(
        json.dumps(body, ensure_ascii=False, indent=1) + "\n", "utf-8"
    )


def path(method: str, variant: str, batch_id: str, repeat: int) -> Path:
    return RUNS / f"{variant}-{method}-{batch_id}-{repeat}.json"


async def everything() -> None:
    RUNS.mkdir(exist_ok=True)
    ids = [b["id"] for b in json.loads((HERE / "cases.json").read_text())["real"]]
    todo = [
        (m, v, b, r) for m, v, r in PLAN for b in ids if not path(m, v, b, r).exists()
    ]
    gate = asyncio.Semaphore(PARALLEL)
    left = len(todo)

    async def work(job: tuple[str, str, str, int]) -> None:
        nonlocal left
        async with gate:
            with tempfile.TemporaryDirectory(prefix="fingent_eval_") as folder:
                env = os.environ | {
                    f"FINGENT_{n}_DB": f"{folder}/{n.lower()}.db"
                    for n in ("SENTINEL", "AML", "MEMORY")
                }
                env["FINGENT_DATABASE_URL"] = f"sqlite:///{folder}/history.db"
                env["FINGENT_DEMO_DATA"] = "true"
                args = [sys.executable, "-m", "Eval.review_chain.run", "one"]
                done = await asyncio.to_thread(
                    subprocess.run,
                    [*args, *map(str, job)],
                    env=env,
                    capture_output=True,
                    text=True,
                )
        left -= 1
        print(left, *job, done.stderr[-300:] if done.returncode else "", flush=True)

    await asyncio.gather(*(work(j) for j in todo))


if __name__ == "__main__":
    if sys.argv[1] == "all":
        asyncio.run(everything())
    else:
        _, _, how, which, number, again = sys.argv
        asyncio.run(one(how, which, number, int(again)))
