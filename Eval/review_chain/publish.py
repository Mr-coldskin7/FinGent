"""Write what the website shows: scores and links, without the texts of the filings.

uv run python -m Eval.review_chain.publish
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from Eval.review_chain.score import ALARM, HERE, levels

TARGET = Path(__file__).parents[2] / "Frontend/src/site/review-eval.json"


def published() -> dict[str, Any]:
    cases = json.loads((HERE / "cases.json").read_text("utf-8"))
    report = json.loads((HERE / "report.json").read_text("utf-8"))
    said: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for file in sorted((HERE / "runs").glob("real-chain-*.json")):
        run = json.loads(file.read_text("utf-8"))
        got = levels(run)
        for m in run["matters"]:
            seen = said[run["batch"], m["symbol"]]
            seen[0] += got.get(m["symbol"], "") in ALARM
            seen[1] += 1
    filings = [
        {
            "batch": b["id"],
            "symbol": i["symbol"],
            "company": i["company"],
            "date": i["date"],
            "url": i["url"],
            "press": i["press_url"],
            "held": i["symbol"] in {h["symbol"] for h in b["holdings"]},
            "alert": b["truth"]["alert"][i["symbol"]],
            "reaction": b["truth"]["reaction"][i["symbol"]],
            "said": said[b["id"], i["symbol"]],
        }
        for b in cases["real"]
        for i in b["items"]
    ]
    return {
        "sha256": cases["sha256"],
        "model": report["model"],
        "batches": len(cases["real"]),
        "companies": len(filings),
        "alerts": sum(f["alert"] for f in filings),
        "links": sum(len(b["truth"]["links"]) for b in cases["real"]),
        "rates": report["real"]["rates"],
        "spans": report["real"]["intervals"]["rates"],
        "gaps": report["real"]["intervals"]["d_minus"],
        "renamed": report["renamed"]["rates"],
        "filings": filings,
    }


if __name__ == "__main__":
    TARGET.write_text(
        json.dumps(published(), ensure_ascii=False, indent=1) + "\n", "utf-8"
    )
