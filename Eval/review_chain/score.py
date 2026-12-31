"""Score the runs as PROTOCOL.md says. No model is used; the same runs give the same report.

uv run python -m Eval.review_chain.score            # writes report.json and REPORT.md
"""

from __future__ import annotations

import json
import os
import random
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

HERE = Path(os.environ.get("REVIEW_EVAL_DIR") or Path(__file__).parent / "v2")
METHODS = {
    "A": "关键词和事项规则",
    "B": "单个大模型",
    "C": "单个大模型，5 次投票",
    "D": "完整审查链路",
    "E": "审查链路，去掉反方复核",
    "O": "改进前的审查链路",
    # Added after the results were seen: how much of the gain is this one rule?
    "G": "单个大模型，加上没有持仓就定低的规则",
    "H": "单个大模型 5 次投票，加上没有持仓就定低的规则",
}
RESAMPLES = 2000
ALARM = {"MEDIUM", "HIGH"}
Pair = frozenset[str]


def _pairs(links: list[list[str]]) -> set[Pair]:
    return {
        frozenset(p) for group in links for p in combinations(sorted(set(group)), 2)
    }


def _links(run: dict[str, Any]) -> set[Pair]:
    chain = run["chain"] or {}
    return _pairs([x["matters"] for x in chain.get("links") or []])


def levels(run: dict[str, Any], sceptic: bool = True) -> dict[str, str]:
    """Level per company; nothing at all for a run that failed. Payments are not scored."""
    from Risk.review import Opinion, grade

    if run["error"]:
        return {}
    out = {}
    for m in run["matters"]:
        if not m["symbol"]:
            continue
        level = m["level"]
        if not sceptic:
            first = [
                Opinion.model_validate(o)
                for o in m["opinions"]
                if o["reviewer"] != "sceptic"
            ]
            level = grade(first, [], m["rule_level"], False, apart=not m["relation"])[0]
        out[m["symbol"]] = level
    return out


def count(truth: dict[str, Any], got: dict[str, str], links: set[Pair]) -> Counter[str]:
    c: Counter[str] = Counter()
    for symbol, real in truth["alert"].items():
        said = got.get(symbol, "") in ALARM
        c[("tp" if said else "fn") if real else ("fp" if said else "tn")] += 1
        if said and not real:
            c["fp_severe" if truth["severe"][symbol] else "fp_calm"] += 1
    real_links = _pairs(truth["links"])
    c["link_hit"] = len(links & real_links)
    c["link_wrong"] = len(links - real_links)
    c["link_missed"] = len(real_links - links)
    return c


def _rate(a: float, b: float) -> float | None:
    return round(a / b, 4) if b else None


def rates(c: Counter[str]) -> dict[str, float | None]:
    hit, wrong, missed = c["link_hit"], c["link_wrong"], c["link_missed"]
    return {
        "false_positive_rate": _rate(c["fp"], c["fp"] + c["tn"]),
        "false_negative_rate": _rate(c["fn"], c["fn"] + c["tp"]),
        "precision": _rate(c["tp"], c["tp"] + c["fp"]),
        "link_precision": _rate(hit, hit + wrong),
        "link_recall": _rate(hit, hit + missed),
    }


def _numbers(text: str) -> set[str]:
    found = re.findall(r"\d[\d,]*(?:\.\d+)?", text)
    return {
        n.replace(",", "").rstrip("0").rstrip(".") if "." in n else n.replace(",", "")
        for n in found
    }


def grounded(run: dict[str, Any]) -> Counter[str]:
    """Facts with a number, and how many have every number in a source they cite.

    Chinese units rescale amounts (3.5 亿 for $350 million), so digits are compared
    without the decimal point and trailing zeros. That is lenient, equally for all methods.
    """

    def digits(n: str) -> str:
        return n.replace(".", "").strip("0")

    c: Counter[str] = Counter()
    for m in run["matters"]:
        for o in m["opinions"]:
            for f in o["facts"]:
                asked = {digits(n) for n in _numbers(f["text"])} - {""}
                if not asked:
                    continue
                cited = " ".join(
                    f"{s['title']} {s['date']} {s['detail']}"
                    for k, s in m["sources"].items()
                    if k in f["sources"]
                )
                have = {digits(n) for n in _numbers(cited)}
                c["facts"] += 1
                c["supported"] += asked <= have
    return c


def vote(runs: list[dict[str, Any]]) -> tuple[dict[str, str], set[Pair]]:
    need = len(runs) // 2 + 1
    alarms = Counter(s for r in runs for s, v in levels(r).items() if v in ALARM)
    links = Counter(p for r in runs for p in _links(r))
    return (
        {s: "MEDIUM" for s, n in alarms.items() if n >= need},
        {p for p, n in links.items() if n >= need},
    )


def rule_only(batch: dict[str, Any], run: dict[str, Any]) -> dict[str, str]:
    held = {h["symbol"] for h in batch["holdings"]}
    return {
        m["symbol"]: m["rule_level"] if m["symbol"] in held else "LOW"
        for m in run["matters"]
        if m["symbol"]
    }


def held_only(batch: dict[str, Any], got: dict[str, str]) -> dict[str, str]:
    held = {h["symbol"] for h in batch["holdings"]}
    return {s: level if s in held else "LOW" for s, level in got.items()}


def scored(batch: dict[str, Any]) -> dict[str, Any]:
    """The truth without companies whose invented ticker came out in mixed case.

    One company is named like its ticker; the product writes tickers in capitals, so
    in the renamed version its answers cannot be matched for any method.
    """
    t = batch["truth"]
    alert = {s: v for s, v in t["alert"].items() if s == s.upper()}
    return {**t, "alert": alert}


Scores = dict[str, dict[str, Counter[str]]]  # method -> batch -> counts


def interval(values: list[float]) -> list[float] | None:
    if not values:
        return None
    values.sort()
    return [round(values[int(len(values) * q)], 4) for q in (0.025, 0.975)]


def spread(scores: Scores) -> dict[str, Any]:
    """95% intervals from resampling whole batches; differences use the same draw."""
    ids, rng = sorted(next(iter(scores.values()))), random.Random(20261231)
    seen: dict[tuple[str, str], list[float]] = defaultdict(list)
    gaps: dict[tuple[str, str], list[float]] = defaultdict(list)
    for _ in range(RESAMPLES):
        draw = rng.choices(ids, k=len(ids))
        now = {
            m: rates(sum((by[b] for b in draw), Counter())) for m, by in scores.items()
        }
        for m, r in now.items():
            for name, v in r.items():
                if v is None:
                    continue
                seen[m, name].append(v)
                mine = now.get("D", {}).get(name)
                if m != "D" and mine is not None:
                    gaps[m, name].append(mine - v)
    return {
        "rates": {
            m: {n: interval(seen[m, n]) for n in rates(Counter())} for m in scores
        },
        "d_minus": {
            m: {n: interval(gaps[m, n]) for n in rates(Counter())}
            for m in scores
            if m != "D"
        },
    }


def add(runs: list[Counter[str]]) -> Counter[str]:
    return sum(runs, Counter())


def report() -> dict[str, Any]:
    cases = json.loads((HERE / "cases.json").read_text("utf-8"))
    runs: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for file in sorted((HERE / "runs").glob("*.json")):
        r = json.loads(file.read_text("utf-8"))
        runs[r["variant"], r["method"], r["batch"]].append(r)
    out: dict[str, Any] = {
        "cases_sha256": cases["sha256"],
        "model": "deepseek-v4.1-flash",
    }
    for variant in ("real", "renamed"):
        scores: Scores = defaultdict(dict)
        for b in cases[variant]:
            single = runs[variant, "single", b["id"]]
            chain = runs[variant, "chain", b["id"]]
            t = scored(b)
            some = next(r for r in [*chain, *single] if len(r["matters"]) > 1)
            scores["A"][b["id"]] = count(t, rule_only(b, some), set())
            scores["B"][b["id"]] = add(
                [count(t, levels(r), _links(r)) for r in single[:3]]
            )
            scores["G"][b["id"]] = add(
                [count(t, held_only(b, levels(r)), _links(r)) for r in single[:3]]
            )
            if variant == "real":
                voted, agreed = vote(single)
                scores["C"][b["id"]] = count(t, voted, agreed)
                scores["H"][b["id"]] = count(t, held_only(b, voted), agreed)
            scores["D"][b["id"]] = add([count(t, levels(r), _links(r)) for r in chain])
            scores["E"][b["id"]] = add(
                [count(t, levels(r, sceptic=False), _links(r)) for r in chain]
            )
            if old := runs[variant, "chain_old", b["id"]]:
                scores["O"][b["id"]] = add(
                    [count(t, levels(r), _links(r)) for r in old]
                )
        order = [m for m in METHODS if m in scores]
        scores = {m: scores[m] for m in order}
        totals = {m: add(list(by.values())) for m, by in scores.items()}
        out[variant] = {
            "counts": {m: dict(c) for m, c in totals.items()},
            "rates": {m: rates(c) for m, c in totals.items()},
            "by_kind": {
                kind: {
                    m: dict(
                        add([by[b["id"]] for b in cases[variant] if b["kind"] == kind])
                    )
                    for m, by in scores.items()
                }
                for kind in ("linked", "decoy", "quiet")
            },
            "intervals": spread(scores),
        }
    extra: dict[str, Any] = {}
    truth = {b["id"]: b for b in cases["real"]}
    for name, method in (("B", "single"), ("D", "chain")):
        groups = {b: runs["real", method, b][:3] for b in truth}
        flat = [r for g in groups.values() for r in g]
        same = total = 0
        for g in groups.values():
            said = [levels(r) for r in g]
            for symbol in set().union(*said):
                total += 1
                same += len({s.get(symbol) for s in said}) == 1
        right = asked = 0
        for r in flat:
            t = truth[r["batch"]]["truth"]
            good = {s for s, v in t["alert"].items() if v}
            if any("payment" in p for p in t["links"]):
                good.add("payment")
            if good:
                asked += 1
                right += (r["chain"] or {}).get("first") in good
        facts = add([grounded(r) for r in flat])
        seconds = sorted(r["seconds"] for r in flat)
        extra[name] = {
            "runs": len(flat),
            "failed": sum(bool(r["error"]) for r in flat),
            "opinions_missing": sum(
                bool(o["error"])
                for r in flat
                for m in r["matters"]
                for o in m["opinions"]
            ),
            "same_level_all_repeats": _rate(same, total),
            "first_right": _rate(right, asked),
            "facts_with_numbers": facts["facts"],
            "facts_supported": _rate(facts["supported"], facts["facts"]),
            "seconds_median": seconds[len(seconds) // 2],
            "calls_per_run": round(sum(r["calls"] for r in flat) / len(flat), 1),
            "tokens_per_run": round(
                sum(r["tokens_in"] + r["tokens_out"] for r in flat) / len(flat)
            ),
        }
    out["extra"] = extra
    out["failures"] = [
        [r["variant"], r["method"], r["batch"], r["repeat"], r["error"]]
        for g in runs.values()
        for r in g
        if r["error"]
    ]
    return out


if __name__ == "__main__":
    found = report()
    (HERE / "report.json").write_text(
        json.dumps(found, ensure_ascii=False, indent=1) + "\n", "utf-8"
    )
    print(json.dumps(found, ensure_ascii=False, indent=1))
