"""Import a shared news pool or collect a new stratified RSS sample."""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from Sentinel.export_replay import audit_replay_payload
from Sentinel.news_monitor import match_risk_keywords
from Sentinel.portfolios import load_portfolios, universe_symbols

Row = dict[str, Any]
FIELDS = (
    "sample_id",
    "queried_symbols",
    "published_at",
    "fetched_at",
    "source_name",
    "url",
    "title",
    "summary",
)
ANNOTATIONS = (
    "is_relevant",
    "sentiment",
    "gold_risk_level",
    "duplicate_group",
    "annotator_note",
)
IDS = [f"N{i:02d}" for i in range(1, 21)]
HASH_METHOD = "UTF-8 JSON, ensure_ascii=False, sort_keys=True, separators=(comma,colon). Each record excludes its own sha256. Pool hashes the ordered samples array including record hashes. Feed hashes cover the original HTTP response content."


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def audit(text: str) -> None:
    if audit_replay_payload(text) or re.search(
        r"(?i)(?<!\w)[a-z]:[\\/]|wxid_[\w-]+|@im\.(wechat|bot)|(?:bot_token|context_token|owner_id|api_key|webhook_url)\b|[?&](?:token|key|signature)=",
        text,
    ):
        raise ValueError("Private information detected; export refused")


def dump(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    audit(text)
    return text


def read(path: Path) -> Any:
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix.lower() == ".csv":
            return list(csv.DictReader(f))
        return json.load(f)


def symbols(value: str | list[str]) -> list[str]:
    if isinstance(value, str):
        value = (
            json.loads(value) if value.startswith("[") else re.split(r"[,;|\s]+", value)
        )
    if not isinstance(value, list):
        raise ValueError("Expected a symbol list")
    return list(dict.fromkeys(s.strip().upper() for s in value if s.strip()))


def instant(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("Timestamps must include a timezone")
    return dt


def canonical(url: str) -> str:
    p = urlsplit(url)
    if (
        p.scheme != "https"
        or not p.hostname
        or p.username
        or p.password
        or any(c.isspace() for c in url)
    ):
        raise ValueError("Expected a public HTTPS news link")
    query = sorted(
        (k, v)
        for k, v in parse_qsl(p.query)
        if k not in {".tsrc", "ref", "guccounter"} and not k.lower().startswith("utm_")
    )
    return urlunsplit(
        ("https", p.netloc.lower(), p.path.rstrip("/"), urlencode(query), "")
    )


def normalize(source: Any) -> dict[str, Any]:
    data = source if isinstance(source, dict) else {"samples": source}
    items = data["samples"]
    if len(items) != len(IDS):
        raise ValueError("Exactly 20 samples required")
    out = []
    for sid, item in zip(IDS, items, strict=True):
        row = {k: item.get(k, "") for k in FIELDS}
        row["sample_id"] = row["sample_id"] or sid
        row["queried_symbols"] = symbols(row["queried_symbols"])
        if not all(
            isinstance(row[k], str) and row[k].strip()
            for k in ("title", "source_name", "url")
        ):
            raise ValueError(f"{sid}: missing source")
        if not isinstance(row["summary"], str) or row["sample_id"] != sid:
            raise ValueError(f"{sid}: invalid summary or sample order")
        canonical(row["url"])
        for key in ("published_at", "fetched_at"):
            if row[key]:
                instant(row[key])
        row["sha256"] = digest(row)
        if item.get("sha256", row["sha256"]) != row["sha256"]:
            raise ValueError(f"{sid}: record fingerprint mismatch")
        out.append(row)
    if data.get("sha256", digest(out)) != digest(out):
        raise ValueError("Pool fingerprint mismatch")
    sources = [
        {
            k: s[k]
            for k in (
                "source_key",
                "feed_url",
                "fetched_at",
                "feed_sha256",
                "eligible_items",
            )
            if k in s
        }
        for s in data.get("sources", [])
    ]
    return {
        "lookback_days": data.get("lookback_days"),
        "sample_count": len(out),
        "sources": sources,
        "sha256_method": HASH_METHOD,
        "sha256": digest(out),
        "samples": out,
    }


def blind_sheet(pool: Row) -> list[Row]:
    return [
        {**{k: item[k] for k in FIELDS}, **dict.fromkeys(ANNOTATIONS, "")}
        for item in pool["samples"]
    ]


def select(items: list[Row]) -> list[Row]:
    """Take from each required stratum first, then alternate hits and controls."""
    by_link: dict[str, Row] = {}
    for item in sorted(items, key=lambda x: instant(x["fetched_at"])):
        row = by_link.setdefault(canonical(item["url"]), dict(item))
        row["queried_symbols"] = symbols(
            row["queried_symbols"] + item["queried_symbols"]
        )
    rows = sorted(
        by_link.values(), key=lambda x: instant(x["published_at"]), reverse=True
    )
    hits = [r for r in rows if match_risk_keywords(r["title"] + " " + r["summary"])[0]]
    controls = [r for r in rows if r not in hits]
    cross = [r for r in rows if len(r["queried_symbols"]) > 1]
    if len(rows) < 20 or not hits or not controls or not cross:
        raise ValueError(
            "Not enough real RSS articles or a missing stratum; no pool written"
        )
    chosen = []
    for group in (cross, hits, controls):
        if group[0] not in chosen:
            chosen.append(group[0])
    for name in ("SEC", "HKEX", "HKMA"):
        sample = next((r for r in rows if r["source_name"] == name), None)
        if sample and sample not in chosen:
            chosen.append(sample)
    for i in range(len(rows)):
        for group in (hits, controls):
            if i < len(group) and group[i] not in chosen:
                chosen.append(group[i])
    return chosen[:20]


async def live() -> Row:
    feeds = {
        s: f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={s}&region=US&lang=en-US"
        for s in universe_symbols(load_portfolios())
    }
    agencies = {
        "SEC": "https://www.sec.gov/news/pressreleases.rss",
        "HKEX": "https://www.hkex.com.hk/Services/RSS-Feeds/News-Releases?sc_lang=en",
        "HKMA": "https://www.hkma.gov.hk/eng/other-information/rss/rss_press-release.xml",
    }
    feeds.update(agencies)

    async def fetch(key: str, url: str):
        try:
            resp = await client.get(url)
            resp.raise_for_status()
            fetched = datetime.now(timezone.utc).replace(microsecond=0)
            xml = ET.fromstring(resp.content)
        except (httpx.HTTPError, ET.ParseError):
            return None, []
        rows = []
        for node in xml.findall(".//item"):
            title = (node.findtext("title") or "").strip()
            link = (node.findtext("link") or "").strip()
            try:
                canonical(link)
                published = parsedate_to_datetime(node.findtext("pubDate") or "")
                if (
                    not title
                    or not fetched - timedelta(days=14) <= published <= fetched
                ):
                    continue
            except (TypeError, ValueError, OverflowError):
                continue
            rows.append(
                dict(
                    title=title,
                    url=link,
                    summary=(node.findtext("description") or "").strip(),
                    published_at=published.isoformat(),
                    fetched_at=fetched.isoformat(),
                    source_name=key if key in agencies else "Yahoo Finance RSS",
                    queried_symbols=[] if key in agencies else [key],
                )
            )
        return dict(
            source_key=key,
            feed_url=url,
            fetched_at=fetched.isoformat(),
            feed_sha256=hashlib.sha256(resp.content).hexdigest(),
            eligible_items=len(rows),
        ), rows

    async with httpx.AsyncClient(
        timeout=15,
        follow_redirects=True,
        headers={"User-Agent": "FinGent RSS evaluation"},
    ) as client:
        batches = await asyncio.gather(*(fetch(k, v) for k, v in feeds.items()))
    return {
        "samples": select([r for _, rows in batches for r in rows]),
        "sources": [s for s, _ in batches if s],
        "lookback_days": 14,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--from-file", type=Path)
    mode.add_argument("--fetch-live", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    pool = normalize(read(args.from_file) if args.from_file else asyncio.run(live()))
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    target = out / "news_pool_20.json"
    if target.exists() and read(target)["sha256"] != pool["sha256"]:
        parser.error("A different pool is already frozen. Choose a new --output-dir.")
    target.write_text(dump(pool), encoding="utf8")
    (out / "blind_sheet_20.json").write_text(dump(blind_sheet(pool)), encoding="utf8")
    print("Frozen", pool["sample_count"], pool["sha256"])


if __name__ == "__main__":
    main()
