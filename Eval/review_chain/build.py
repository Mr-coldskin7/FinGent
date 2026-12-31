"""Draw the batches from collected filings and derive every answer from facts. No model is used.

uv run python -m Eval.review_chain.build <folder with filings.json and texts.json> v2
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
# Seed; batches with a link, of one industry only, quiet; most days between two filings.
SETS = {"v2": (20270101, 5, 13, 6, 30)}
SIZE = 6  # filings in a batch
LONG = (2500, 4000)  # characters of the report and of its press release
SHIFT = timedelta(days=-1127)  # dates of the renamed version
# Reports that say something about the business, not votes, dividends or appointments.
CONTENT = {"1.02", "1.03", "2.02", "2.04", "2.05", "2.06", "3.01", "3.02", "4.02"}
FORMAL = {"1.03", "2.04", "4.02"}
SUFFIX = re.compile(
    r"[,.]?\s+(inc|corp|corporation|co|company|ltd|limited|plc|llc|lp|l\.p|n\.v|s\.a|holdings?|group|trust|/[a-z]{2}/?)\.?$",
    re.I,
)
MONTHS = (
    "January February March April May June July August September October November "
    "December"
).split()
FAKE = (
    "Alderan Brookvale Castmere Dunholt Eastwick Farrow Glenmoor Harwick Ironbridge "
    "Juniper Kestrel Larkfield Marlowe Northgate Oakhurst Pemberly Quarrystone Redfern "
    "Silverlake Thornbury Underhill Valemont Westbrook Yarrow Ashcombe Birchall "
    "Coldwater Drayton Elmstead Foxley Greystoke Hollis Inverness Kingsley Lanford "
    "Merrow Norwell Osborne Prescott Ravenna Stanmore Tilbury Uxley Vernham Whitcombe "
    "Yelverton Aldgate Benbrook Cranmore Dunmore Everly Fenwick Garston Hatfield "
    "Ilford Jarrow Kelso Lytham Morley Newbury Ormond Penrose Ripley Selwyn Tarleton "
    "Upminster Varley Winslow"
).split()


def short_name(name: str) -> str:
    """The name without its legal form: how other companies write it."""
    old, name = "", re.sub(r"\s*\\.*$|\s*/[A-Z]{2,3}/?$", "", name).strip()
    while old != name:
        old, name = name, SUFFIX.sub("", name).strip(" ,.")
    return name


def names(text: str, other: str) -> bool:
    short = short_name(other)
    if len(short) < 5 or " " not in short and len(short) < 7:
        return False  # too likely to be an ordinary word
    return bool(re.search(rf"\b{re.escape(short)}\b", text, re.I))


def excerpt(main: str, exhibit: str) -> str:
    # A heading, not "described in Item 5.03 below".
    starts = [
        m.start()
        for m in re.finditer(r"\b(?:Item|ITEM)\s*\d\.\d\d", main)
        if not re.search(
            r"(?i)\b(in|under|to|and|of|by|see|this)\W*$", main[: m.start()]
        )
        and not re.match(r"\W*(above|below|of|is|and|to|in|by)\b", main[m.end() :])
    ]
    body = re.split(r"\bSIGNATURES?\b", main[starts[0] :] if starts else main)[0]
    # The table of contents line EDGAR puts first: "EX-99.1 2 ex99-1.htm EX-99.1".
    exhibit = re.sub(r"^\s*EX-99\S*\s+\d+\s+\S+\.html?\s+", "", exhibit)
    said = re.sub(r"(?is)\bItem\s*9\.01.*$", "", body).strip()[: LONG[0]]
    return f"{said} [Press release] {exhibit[: LONG[1]]}" if exhibit else said


def only_cause(f: dict[str, Any], others: dict[str, Any]) -> bool:
    """No other 8-K of the company from four days before to a week after."""
    day = date.fromisoformat(f["date"])
    return f["cik"] in others and not any(
        number != f["adsh"] and -4 <= (date.fromisoformat(d) - day).days <= 7
        for number, d, _ in others[f["cik"]]
    )


def usable(f: dict[str, Any], texts: dict[str, Any]) -> bool:
    """The report can explain a price move: it is about the business and its text is here."""
    codes, t = set(f["items"]), texts[f["adsh"]]
    shell = f["sic"] == "6770" or re.search(r"(?i)\b(acquisition|spac)\b", f["name"])
    return bool(
        codes & CONTENT
        and not shell
        and (t["ex"] or "2.02" not in codes)  # results without the press release
    )


def alike(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return ("2.02" in a["items"]) == ("2.02" in b["items"])


def full(f: dict[str, Any], texts: dict[str, Any]) -> str:
    return f"{texts[f['adsh']]['main']} {texts[f['adsh']]['ex']}"


def near(a: dict[str, Any], b: dict[str, Any], days: int) -> bool:
    gap = date.fromisoformat(a["date"]) - date.fromisoformat(b["date"])
    return abs(gap.days) <= days


def linked_pairs(
    pool: list[dict[str, Any]], texts: dict[str, Any]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Two companies whose own filings name each other within a week."""
    body = {f["adsh"]: full(f, texts) for f in pool}
    out = []
    for i, a in enumerate(pool):
        for b in pool[i + 1 :]:
            if a["cik"] == b["cik"] or not near(a, b, 7):
                continue
            if names(body[a["adsh"]], b["name"]) and names(body[b["adsh"]], a["name"]):
                out.append((a, b))
    return out


def rename(value: str, table: list[tuple[str, str]]) -> str:
    for real, fake in table:
        value = re.sub(rf"(?<!\w){re.escape(real)}(?!\w)", fake, value, flags=re.I)
        if len(real) > 4:  # BrazeAI, OlinHuntsman
            for word in {real, real.title()}:
                value = re.sub(
                    rf"(?<!\w){re.escape(word)}(?=[A-Z])|(?<=[a-z]){re.escape(word)}\b",
                    fake,
                    value,
                )

    value = re.sub(
        r"(?i)\b(https?://|www\.)\S+|\S*@\w\S*|\b[\w-]+\.(com|net|org|io|ai|htm)\b",
        "[website]",
        value,
    )

    def moved(m: re.Match[str]) -> str:
        try:
            if m["iso"]:
                return (date.fromisoformat(m["iso"]) + SHIFT).isoformat()
            if m["month"]:
                month = [str(x) for x in MONTHS].index(m["month"].title()) + 1
                day = date(int(m["y"]), month, int(m["d"])) + SHIFT
                return f"{MONTHS[day.month - 1]} {day.day}, {day.year}"
        except ValueError:
            return m[0]
        # A year alone: "fiscal 2026", "third quarter of 2025".
        return str(int(m["year"]) - 3)

    # One pass, so that a date already moved is not moved again.
    return re.sub(
        r"\b(?P<iso>20\d\d-\d\d-\d\d)\b"
        rf"|\b(?P<month>{'|'.join(MONTHS)})\s+(?P<d>\d{{1,2}}),\s+(?P<y>\d{{4}})\b"
        r"|\b(?P<year>20[2-4]\d)\b",
        moved,
        value,
        flags=re.I,
    )


def disguise(batch: dict[str, Any], start: int) -> dict[str, Any]:
    table: list[tuple[str, str]] = []
    for n, item in enumerate(batch["items"]):
        fake = FAKE[(start + n) % len(FAKE)]
        real, code = item["company"], item["symbol"]
        table += [(real, f"{fake} Inc."), (short_name(real), fake)]
        words = short_name(real).split()
        if len(words) > 2:  # "FG Imperii" for FG Imperii Acquisition
            table.append((" ".join(words[:2]), fake))
        first = words[0]
        if len(first) > 4:  # "the Bancorp" is a word, "Verizon" is the company
            table.append((first, fake))
        table.append((code, f"{fake[:3].upper()}{n}"))
    # Longest first, so that a full name is not cut by its own first word.
    table = sorted(dict(table).items(), key=lambda p: -len(p[0]))
    codes = {i["symbol"]: rename(i["symbol"], table) for i in batch["items"]}

    def walk(v: Any) -> Any:
        if isinstance(v, str):
            return "" if v.startswith("http") else rename(v, table)
        if isinstance(v, list):
            return [walk(x) for x in v]
        return (
            {codes.get(k, k): walk(x) for k, x in v.items()}
            if v is not None and isinstance(v, dict)
            else v
        )

    out = walk({k: v for k, v in batch.items() if k not in ("id", "kind")})
    return {"id": batch["id"], "kind": batch["kind"], **out}


def build(folder: Path, version: str, seen: set[str]) -> dict[str, Any]:
    """`seen`: companies of earlier sets, which are not asked about again."""
    seed, linked, decoy, quiet, apart = SETS[version]
    texts = json.loads((folder / "texts.json").read_text())
    pool = [
        f
        for f in json.loads((folder / "filings.json").read_text())
        if f["name"] not in seen
        and re.match(
            r"(?is)item\s*\d\.\d\d.{380}",
            excerpt(texts[f["adsh"]]["main"], texts[f["adsh"]]["ex"]),
        )
    ]
    rng = random.Random(seed)
    pool.sort(key=lambda f: f["adsh"])
    rng.shuffle(pool)
    pairs = linked_pairs(pool, texts)
    others = json.loads((folder / "others.json").read_text())
    pool = [f for f in pool if only_cause(f, others) and usable(f, texts)]
    used: set[str] = set()

    body = {f["adsh"]: full(f, texts) for f in pool}
    for pair in pairs:
        body |= {f["adsh"]: full(f, texts) for f in pair}

    def strangers(f: dict[str, Any], others_in: list[dict[str, Any]]) -> bool:
        """One naming the other would leave the answer open."""
        return not any(
            names(body[f["adsh"]], g["name"]) or names(body[g["adsh"]], f["name"])
            for g in others_in
        )

    def take(n: int, test: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for f in pool:
            if len(out) == n:
                break
            if f["cik"] not in used and test(f):
                used.add(f["cik"])
                out.append(f)
        if len(out) < n:
            raise SystemExit(f"题目不够：要 {n} 件，只有 {len(out)} 件")
        return out

    severe = [f for f in pool if f["cls"] == "severe"]
    batches: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]] = []
    rng.shuffle(pairs)
    for a, b in pairs:
        if len(batches) == linked:
            break
        shown = [
            excerpt(texts[f["adsh"]]["main"], texts[f["adsh"]]["ex"]) for f in (a, b)
        ]
        if {a["cik"], b["cik"]} & used or not (
            names(shown[0], b["name"]) or names(shown[1], a["name"])
        ):
            continue
        used |= {a["cik"], b["cik"]}
        batches.append(("linked", [a, b], [a]))
    if len(batches) < linked:
        raise SystemExit(f"有联系的公司不够：{len(batches)} 对")
    # Same industry, same days, neither names the other.
    decoys: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for a in severe:
        for b in pool:
            if len(decoys) == decoy or a["cik"] in used:
                break
            if (
                b["cik"] not in used | {a["cik"]}
                and a["sic"][:3] == b["sic"][:3]
                and near(a, b, 5)
                and not names(full(a, texts), b["name"])
                and not names(full(b, texts), a["name"])
            ):
                used |= {a["cik"], b["cik"]}
                decoys.append((a, b))
    if len(decoys) < decoy:
        raise SystemExit(f"同行业的对照不够：{len(decoys)} 对")
    batches += [("decoy", [a, b], [a]) for a, b in decoys]
    batches += [("quiet", [], []) for _ in range(quiet)]

    out = []
    for number, (kind, chosen, held) in enumerate(batches, 1):

        def close(f: dict[str, Any], seeds: list[dict[str, Any]] = chosen) -> bool:
            return all(near(f, s, apart) for s in seeds)

        chosen, held = list(chosen), list(held)

        def fits(
            f: dict[str, Any], kind: str, now: list[dict[str, Any]] = chosen
        ) -> bool:
            return f["cls"] == kind and close(f) and strangers(f, now)

        if kind != "quiet":
            own = take(1, lambda f, ok=fits: ok(f, "severe"))[0]
            chosen.append(own)
            other = take(1, lambda f, ok=fits: ok(f, "severe"))[0]
            chosen.append(other)
            # A held company with the same sort of report and no fall: the type tells nothing.
            calm = take(1, lambda f, ok=fits, o=own: ok(f, "calm") and alike(f, o))[0]
            chosen.append(calm)
            held += [own, calm]
        else:
            other = take(1, lambda f: f["cls"] == "severe")[0]
            chosen.append(other)
        while len(chosen) < SIZE:
            chosen += take(
                1,
                lambda f, ok=fits, o=other: ok(f, "calm") and near(f, o, apart),
            )
            if kind == "quiet" and len(held) < 2:
                held.append(chosen[-1])
        rng.shuffle(chosen)
        rng.shuffle(held)  # the weight tells nothing either
        day = max(f["date"] for f in chosen)
        # In every second batch that is not quiet, money goes to one of the companies.
        payee = other if kind != "quiet" and number % 2 else None
        items = [
            {
                "symbol": f["ticker"],
                "company": f["name"],
                "date": f["date"],
                "codes": f["items"],
                "url": texts[f["adsh"]]["url"],
                "press_url": texts[f["adsh"]]["ex_url"],
                "text": excerpt(texts[f["adsh"]]["main"], texts[f["adsh"]]["ex"]),
            }
            for f in chosen
        ]
        links = [
            [a["ticker"], b["ticker"]]
            for i, a in enumerate(chosen)
            for b in chosen[i + 1 :]
            if names(full(a, texts), b["name"]) and names(full(b, texts), a["name"])
        ]
        if payee:
            links.append([payee["ticker"], "payment"])
        out.append(
            {
                "id": f"R{number:02d}",
                "kind": kind,
                "day": day,
                "holdings": [
                    {"symbol": f["ticker"], "name": f["name"], "weight": w}
                    for f, w in zip(held, (0.12, 0.09, 0.07), strict=False)
                ],
                "payee": payee["name"] if payee else f"模拟供应商·启明办公 {number}",
                "items": items,
                "truth": {
                    "alert": {
                        f["ticker"]: f["cls"] == "severe" and f in held for f in chosen
                    },
                    "severe": {f["ticker"]: f["cls"] == "severe" for f in chosen},
                    "reaction": {f["ticker"]: [f["r1"], f["r5"]] for f in chosen},
                    "links": links,
                },
            }
        )
    renamed = [disguise(b, n * SIZE) for n, b in enumerate(out)]
    body = {"seed": seed, "real": out, "renamed": renamed}
    text = json.dumps(body, ensure_ascii=False, sort_keys=True)
    return {"sha256": hashlib.sha256(text.encode()).hexdigest(), **body}


if __name__ == "__main__":
    version = sys.argv[2]
    from Eval.review_chain.audit import earlier

    seen = earlier(version)
    cases = build(Path(sys.argv[1]), version, seen)
    target = HERE / version / "cases.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(cases, ensure_ascii=False, indent=1) + "\n", "utf-8")
    for b in cases["real"]:
        t = b["truth"]
        print(
            b["id"],
            b["kind"],
            b["day"],
            {k: (v, t["reaction"][k]) for k, v in t["alert"].items()},
            t["links"],
        )
    print(cases["sha256"])
