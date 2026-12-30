"""uv run python scripts/build_cpi_pack.py [--verify] [--replay-dir Frontend/tests/fixtures]

Build from Yahoo and EDGAR with SEC_USER_AGENT set to an organization + contact
email. --verify uses only the checked-in pack. Run from any working directory.
"""

import argparse
import asyncio
import csv
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import get_settings
from Data.providers.yahoo_us import fetch_daily_bars
from Sentinel.detector import detect_anomalies_batch, load_bars_from_dir
from Sentinel.portfolios import load_portfolios, universe_symbols
from Sentinel.sec_8k import build_sec_filing_url, load_cik_map, parse_submissions_8k

PACK = ROOT / "Data/cpi_20220913_pack"
START, DAY, END = date(2021, 9, 1), date(2022, 9, 13), date(2022, 10, 14)
SINCE = date(2022, 8, 25)
COLUMNS = ["date", "open", "high", "low", "close", "volume"]
METRICS = (
    "close",
    "prev_close",
    "return_1d",
    "daily_vol20_prev",
    "sigma_multiple",
    "vol_ratio",
    "ma20",
    "ma50",
    "triggers",
)


def read_sec(name, agent):
    url = f"https://data.sec.gov/submissions/{name}"
    attempt = 0
    while True:
        time.sleep(0.3 * 2**attempt)
        try:
            response = requests.get(url, headers={"User-Agent": agent}, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            if attempt == 2:
                raise
            attempt += 1


def filings_for(symbol, cik, agent):
    filings = read_sec(f"CIK{cik}.json", agent)["filings"]
    recent = filings["recent"]
    pages = [recent]
    if min(recent["filingDate"], default="9999") > SINCE.isoformat():
        for meta in filings["files"]:
            if (
                meta["filingFrom"] <= DAY.isoformat()
                and meta["filingTo"] >= SINCE.isoformat()
            ):
                # Historical files store the column arrays directly.
                pages.append(read_sec(meta["name"], agent))
        if len(pages) == 1:
            raise ValueError(
                f"{symbol}: SEC history does not cover the requested dates"
            )
    return [
        # Keep the frozen historical pack schema independent of live receipt times.
        {key: value for key, value in asdict(row).items() if key != "accepted_at"}
        for page in pages
        for row in parse_submissions_8k(
            symbol,
            cik,
            {"filings": {"recent": page}},
            target_day=DAY,
            lookback_days=(DAY - SINCE).days,
        )
    ]


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


async def download(folder, holdings):
    agent = get_settings().sec_user_agent
    if not agent or "@" not in agent or "example.com" in agent:
        raise ValueError("Set SEC_USER_AGENT to an organization and real contact email")
    ciks = load_cik_map()
    rows = []
    for symbol in holdings:
        rows.extend(filings_for(symbol, ciks[symbol], agent))
    rows.sort(key=lambda r: (r["filing_date"], r["symbol"], r["accession_number"]))
    write_json(folder / "filings_8k.json", {"filings": rows})
    for symbol in [*holdings, "SPY", "QQQ"]:
        bars = []
        for attempt in range(3):
            bars = await fetch_daily_bars(symbol, START, END, timeout=30)
            if bars:
                break
            await asyncio.sleep(2**attempt)
        if not bars:
            raise ValueError(f"{symbol}: Yahoo returned no prices")
        print(symbol, len(bars), flush=True)
        with (folder / f"{symbol}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(bars)


def manifest(folder, holdings):
    frames = load_bars_from_dir(folder)
    if set(frames) != {*holdings, "SPY", "QQQ"}:
        raise ValueError("Incomplete or unexpected price universe")
    days = list(frames["SPY"].index)
    if (
        len(days) != 283
        or (days[0], days[-1]) != (START, END)
        or days.index(DAY) < 252
        or len(days) - days.index(DAY) <= 20
    ):
        raise ValueError("Incomplete market window")
    for symbol in frames:
        path = folder / f"{symbol}.csv"
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            if next(reader) != COLUMNS:
                raise ValueError(f"{symbol}: wrong header")
            dates = []
            for day, o, h, low, c, v in reader:
                dates.append(date.fromisoformat(day))
                op, high, lo, close, volume = map(float, (o, h, low, c, v))
                if not (
                    0 < lo <= min(op, close) <= max(op, close) <= high
                    and all(math.isfinite(x) for x in (lo, op, high, close, volume))
                    and volume > 0
                ):
                    raise ValueError(f"{symbol}: invalid OHLCV on {day}")
            if dates != days or dates != sorted(set(dates)):
                raise ValueError(f"{symbol}: inconsistent trading dates")

    events = detect_anomalies_batch(frames, target_day=DAY)
    metrics = {
        event.symbol: {key: event.raw_data[key] for key in METRICS} for event in events
    }
    # All 14 actually triggered on this fixed session. Do not relax thresholds.
    if metrics.keys() != frames.keys():
        raise ValueError("Incomplete detector output")
    filings = folder / "filings_8k.json"
    rows = json.loads(filings.read_bytes())["filings"]
    if not rows or len({r["accession_number"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate filings")
    ciks = load_cik_map()
    for row in rows:
        if not (
            row["symbol"] in holdings
            and row["cik"] == ciks[row["symbol"]]
            and SINCE <= date.fromisoformat(row["filing_date"]) <= DAY
            and row["form"] in {"8-K", "8-K/A", "6-K"}
            and row["primary_document"]
            and row["source_url"]
            == build_sec_filing_url(
                row["cik"], row["accession_number"], row["primary_document"]
            )
        ):
            raise ValueError(f"Invalid filing {row['accession_number']}")
    paths = sorted(folder.glob("*.csv")) + [filings]
    return {
        "target_day": DAY.isoformat(),
        "start": START.isoformat(),
        "end": END.isoformat(),
        "sessions": len(days),
        "prices": "Yahoo Finance chart (OHLC, split-adjusted, no dividend adjustment)",
        "filing_start": SINCE.isoformat(),
        "filing_end": DAY.isoformat(),
        "filing_count": len(rows),
        "metrics": {s: metrics[s] for s in [*holdings, "SPY", "QQQ"]},
        "sha256": {
            p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in paths
        },
    }


def export_cpi_story(full_path: Path, story_path: Path):
    """Select the CPI release and its tagged stocks. Keep original alerts unchanged."""
    from Sentinel.export_replay import build_replay_bundle, export_replay_file
    from Sentinel.schemas import ReplayBundle

    full = ReplayBundle.model_validate_json(full_path.read_bytes())
    (cpi,) = [e for e in full.events if e.event_id == "evt_20220913_US_CPI"]
    events = [cpi] + [
        e
        for e in full.events
        if e.event_type == "price_volume_anomaly"
        and e.raw_data.get("trading_day") == DAY.isoformat()
        and e.symbol in cpi.related_symbols
    ]
    event_ids = {e.event_id for e in events}
    alerts = [a for a in full.alerts if a.event_id in event_ids]
    alert_ids = {a.alert_id for a in alerts}
    story = build_replay_bundle(
        events=events,
        alerts=alerts,
        push_logs=[p for p in full.push_logs if p.alert_id in alert_ids],
        portfolios=full.portfolios,
        relations=full.relations,
        story_title="CPI 之夜 · CPI 公布及六只相关科技股异动",
        event_date=full.meta.event_date,
        exported_at=full.meta.exported_at,
        evaluation=full.evaluation,
    )
    export_replay_file(story_path, bundle=story)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="verify locally without network"
    )
    parser.add_argument(
        "--replay-dir",
        type=Path,
        help="export the complete cycle (_full.json) and the CPI-themed subset (.json)",
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        default=ROOT / "Eval/risk_blind/evaluation_report.json",
        help="attach the v1 scorecard or a specified EvaluationReport to both replays",
    )
    args = parser.parse_args()
    if args.replay_dir and not args.evaluation.is_file():
        parser.error(f"Missing evaluation report: {args.evaluation}")
    holdings = universe_symbols(load_portfolios())
    if args.verify:
        result = manifest(PACK, holdings)
        if json.loads((PACK / "manifest.json").read_bytes()) != result:
            raise ValueError("Pack differs from manifest")
    else:
        # A failed fetch must not leave a partly downloaded historical pack.
        with TemporaryDirectory(dir=ROOT) as temp:
            folder = Path(temp)
            asyncio.run(download(folder, holdings))
            result = manifest(folder, holdings)
            write_json(folder / "manifest.json", result)
            PACK.mkdir(exist_ok=True, parents=True)
            for path in folder.iterdir():
                path.replace(PACK / path.name)
    print(
        f"{len(result['metrics'])} symbols, {result['sessions']} sessions, {result['filing_count']} filings"
    )

    if args.replay_dir:
        from Sentinel.runner import run_sentinel_cycle
        from Sentinel.store import SentinelStore

        full_path = args.replay_dir / "replay_20220913_full.json"
        with TemporaryDirectory() as temp:
            asyncio.run(
                run_sentinel_cycle(
                    store=SentinelStore(Path(temp) / "sentinel.db"),
                    portfolios_path=ROOT / "config/portfolios.yaml",
                    relations_path=ROOT / "config/relations.yaml",
                    data_dir=PACK,
                    target_day=DAY,
                    enable_macro=True,
                    filings_8k_file=PACK / "filings_8k.json",
                    dry_run_push=True,
                    export_replay_path=full_path,
                    evaluation_path=args.evaluation,
                )
            )
        export_cpi_story(full_path, args.replay_dir / "replay_20220913.json")


if __name__ == "__main__":
    main()
