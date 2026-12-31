"""Check a drawn set before it is frozen. Every problem found is printed; none may be left.

uv run python -m Eval.review_chain.audit <folder with the collected filings> v2
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

from Eval.review_chain.build import (
    FORMAL,
    HERE,
    alike,
    full,
    names,
    only_cause,
    short_name,
    usable,
)

# Ordinary words that are also the first word of a company's name.
WORDS = 7


def problems(cases: dict[str, Any], folder: Path, seen: set[str]) -> list[str]:
    texts = json.loads((folder / "texts.json").read_text())
    others = json.loads((folder / "others.json").read_text())
    pool = {
        (f["ticker"], f["date"]): f
        for f in json.loads((folder / "filings.json").read_text())
    }
    out: list[str] = []
    everyone = Counter(i["company"] for b in cases["real"] for i in b["items"])
    out += [f"{n} 出现了 {k} 次" for n, k in everyone.items() if k > 1]
    out += [f"{n} 在之前的题里出现过" for n in everyone if n in seen]
    for b, r in zip(cases["real"], cases["renamed"], strict=True):
        truth, held = b["truth"], {h["symbol"] for h in b["holdings"]}
        links = {frozenset(x) for x in truth["links"]}
        partners = {s for x in links if "payment" not in x for s in x}
        found = {i["symbol"]: pool[i["symbol"], i["date"]] for i in b["items"]}

        def bad(symbol: str, text: str, number: str = b["id"]) -> None:
            out.append(f"{number} {symbol}：{text}")

        for i in b["items"]:
            s, f = i["symbol"], found[i["symbol"]]
            r1, r5 = truth["reaction"][s]
            fell = bool(FORMAL & set(f["items"])) or (r1 <= -8 and r5 <= -10)
            if truth["severe"][s] != fell or truth["alert"][s] != (fell and s in held):
                bad(s, "答案和股价、持仓对不上")
            if not fell and (r1 < -2 or r5 < -3):
                bad(s, "不够平静")
            if not i["url"].startswith("https://www.sec.gov/"):
                bad(s, "没有原始链接")
            if "[Press release]" in i["text"] and not i["press_url"]:
                bad(s, "新闻稿没有链接")
            if not re.match(r"(?i)item\s*\d\.\d\d", i["text"]) or len(i["text"]) < 400:
                bad(s, f"原文开头不对或太短：{i['text'][:60]!r}")
            original = re.sub(r"\s+", "", full(f, texts))
            for part in i["text"].split(" [Press release] "):
                if re.sub(r"\s+", "", part) not in original:
                    bad(s, "文字和原文不一致")
            if s in partners:
                continue
            if not only_cause(f, others):
                bad(s, "同时期还有别的公告")
            if not usable(f, texts):
                bad(s, "公告类型解释不了涨跌")
        for x, y in combinations(b["items"], 2):
            a, c = found[x["symbol"]], found[y["symbol"]]
            linked = frozenset((x["symbol"], y["symbol"])) in links
            shown = names(x["text"], y["company"]) or names(y["text"], x["company"])
            either = names(full(a, texts), c["name"]) or names(
                full(c, texts), a["name"]
            )
            if linked and not shown:
                bad(x["symbol"], f"和 {y['symbol']} 的联系在给出的原文里看不到")
            if either and not linked:
                bad(x["symbol"], f"和 {y['symbol']} 只有一方提到对方，答案含糊")
        own = [found[s] for s in held - partners]
        falls = [f for f in own if truth["alert"][f["ticker"]]]
        still = [f for f in own if not truth["alert"][f["ticker"]]]
        if b["kind"] != "quiet" and not any(alike(f, s) for f in falls for s in still):
            bad("", "持有的公司里，大跌和没跌的公告类型不同")
        text = json.dumps(r, ensure_ascii=False)
        for i in b["items"]:
            short = short_name(i["company"])
            words = short.split()
            tries = {short, " ".join(words[:2]) if len(words) > 1 else short}
            tries |= {w for w in words[:1] if len(w) > WORDS}
            for t in tries:
                if len(t) > 4 and (
                    re.search(rf"(?i)(?<![a-z]){re.escape(t)}", text)
                    or re.search(rf"(?<=[a-z]){re.escape(t.title())}", text)
                ):
                    bad(i["symbol"], f"改名版漏了真名 {t}")
        if re.search(r"sec\.gov|https?://|@", text):
            bad("", "改名版里有网址或邮箱")
    return out


def earlier(version: str) -> set[str]:
    return {
        item["company"]
        for file in HERE.glob("v*/cases.json")
        if file.parent.name < version
        for b in json.loads(file.read_text("utf-8"))["real"]
        for item in b["items"]
    }


if __name__ == "__main__":
    folder, version = Path(sys.argv[1]), sys.argv[2]
    cases = json.loads((HERE / version / "cases.json").read_text("utf-8"))
    wrong = problems(cases, folder, earlier(version))
    print("\n".join(wrong) or "没有发现问题")
    alerts = [
        (b["truth"]["alert"][i["symbol"]], "2.02" in i["codes"])
        for b in cases["real"]
        for i in b["items"]
        if i["symbol"] in {h["symbol"] for h in b["holdings"]}
    ]
    print("持有的公司（应报警, 业绩类）", dict(Counter(alerts)))
    sys.exit(bool(wrong))
