"""Offline reference labels. Run with --write once, then verify without options."""

import argparse
import csv
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from Data.outcome import compute_outcome

PRICES = ROOT / "Data/cpi_20220913_pack"
CALENDAR = ROOT / "config/macro_calendar.yaml"
FILINGS = HERE / "filings_2022.json"
OUTPUT = HERE / "blind_set_v1.json"
EXCLUDED = {"2022-09-06", "2022-09-08", "2022-09-13"}

# Fixed event roster. Only official facts and observed losses determine labels.
MACRO = (
    "US_CPI_20220210",
    "US_FOMC_20220504",
    "US_CPI_20220610",
    "US_CPI_20220810",
    "US_NFP_20220902",
    "US_FOMC_20220921",
)
# Transcribed from the indicated primary documents, pending planner sign-off.
# Item numbers alone do not establish whether there is a material risk.
DISCLOSURES = {
    "0001193125-22-074595": ("vote", "AMAT 8-K 5.07 仅报告年度股东大会五项议案投票。"),
    "0001564590-22-013903": ("monthly", "TSM 6-K 例行披露三月营收，同比增加 33.2%。"),
    "0001193125-22-156161": ("vote", "AMD 8-K 5.07 披露年度股东大会三项提案均获通过。"),
    "0001045810-22-000133": (
        "shortfall",
        "NVDA 8-K 2.02 附件 99.1 预计季度营收 67 亿美元，低于原指引 81 亿美元。",
    ),
    "0000723125-22-000039": (
        "outlook",
        "MU 8-K 7.01 预计四季度营收接近或低于指引下限，下季自由现金流预计为负。",
    ),
    "0001045810-22-000146": (
        "license",
        "NVDA 8-K 8.01 披露对中国及俄罗斯出口 A100、H100 新增许可要求。",
    ),
}
# Curated windows, not a search over system outputs. Each date is used once.
EQUITIES = (
    ("META", "02-03"),
    ("MU", "02-28"),
    ("MSFT", "04-05"),
    ("NVDA", "05-09"),
    ("ASML", "06-16"),
    ("AMD", "06-27"),
    ("TSM", "07-01"),
    ("LRCX", "08-15"),
    ("ASML", "02-14"),
    ("MSFT", "03-25"),
    ("AAPL", "04-18"),
    ("META", "08-18"),
    ("AVGO", "01-31"),
    ("META", "04-28"),
    ("AMAT", "05-26"),
    ("KLAC", "07-07"),
)


def digest(obj):
    canonical = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def read_bars(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = [
            {
                "date": date.fromisoformat(r["date"]),
                "open": float(r["open"]),
                "close": float(r["close"]),
            }
            for r in csv.DictReader(f)
        ]
    dates = [r["date"] for r in rows]
    if dates != sorted(set(dates)):
        raise ValueError(f"{path.name}: non-unique or unsorted dates")
    return rows


def facts(bars, price_symbol, day):
    """T+0 uses the previous close. Forward measurement begins at T+1 open."""
    target = date.fromisoformat(day)
    spy = bars["SPY"]
    days = [x["date"] for x in spy]
    i = days.index(target)
    if i < 90 or len(days) - i - 1 < 10:
        raise ValueError(f"{day}: insufficient history or follow-up")

    def change(symbol):
        frame = bars[symbol]
        return frame[i]["close"] / frame[i - 1]["close"] - 1

    stock = bars[price_symbol]
    forward = compute_outcome(stock, spy, target, 5)
    if forward is None:
        raise ValueError(f"{day}: missing forward outcome")
    return {
        "price_symbol": price_symbol,
        "day_return": change(price_symbol),
        "spy_day_return": change("SPY"),
        "qqq_day_return": change("QQQ"),
        "prior_close": stock[i - 1]["close"],
        "close": stock[i]["close"],
        "t1_close": stock[i + 1]["close"],
        "entry_date": forward["entry_date"],
        "entry_open": forward["entry_price"],
        "exit_date": forward["exit_date"],
        "exit_close": forward["exit_price"],
        "t5_return": forward["stock_return"],
        "spy_t5_return": forward["bench_return"],
        "t5_excess_return": forward["excess_return"],
    }


# US Federal Reserve, 2022-09-21 SEP table 1, current and previous projections.
YEAR_END_RATE = {"US_FOMC_20220921": (3.4, 4.4)}


def macro_label(item, m):
    category = item["category"]
    actual, forecast = item["actual"], item["forecast"]
    if category == "CPI":
        hawkish = actual > forecast
        reason = f"CPI 同比 {actual}%，预期 {forecast}%。"
    elif category == "FOMC":
        # Same-day September SEP, table 1. Both target-rate decisions met expectations.
        projections = YEAR_END_RATE.get(item["macro_id"])
        hawkish = actual > forecast or (
            projections is not None and projections[1] > projections[0]
        )
        reason = (
            f"加息 {(actual - item['previous']) * 100:.0f} bp，目标上限 {actual:g}%。"
        )
        if projections:
            reason += f"年末利率预测中位数由 {projections[0]}% 升至 {projections[1]}%。"
    elif category == "NFP":
        hawkish = False
        reason = f"非农初报新增 {actual / 10:g} 万，接近预期 {forecast / 10:g} 万。"
    else:
        raise ValueError(category)
    down = m["spy_day_return"] <= -0.015 or m["qqq_day_return"] <= -0.02
    return (
        hawkish and down,
        reason + f"SPY {m['spy_day_return']:+.2%}，QQQ {m['qqq_day_return']:+.2%}。",
    )


def persistent_loss(m):
    return m["t5_return"] <= -0.05 and m["t5_excess_return"] <= -0.03


def equity_label(m):
    # A full recovery means the next close regained the pre-shock close.
    # The selected up days have no adverse disclosure and no persistent loss.
    day = m["day_return"]
    if day <= -0.035 and m["t1_close"] < m["prior_close"]:
        return "acute", True, f"当日 {day:+.2%}，次日收盘仍未收复前收盘价。"
    if day <= 0 and persistent_loss(m):
        return (
            "persistent",
            True,
            f"当日 {day:+.2%}，五日 {m['t5_return']:+.2%}，相对 SPY {m['t5_excess_return']:+.2%}。",
        )
    if abs(day) <= 0.005 and not persistent_loss(m):
        return (
            "quiet",
            False,
            f"当日 {day:+.2%}，五日 {m['t5_return']:+.2%}，无持续超额损失。",
        )
    if day >= 0.04 and not persistent_loss(m):
        return (
            "rally",
            False,
            f"当日上涨 {day:.2%}，该股当日无入库申报，未达持续损失阈值。",
        )
    raise ValueError("Equity window needs review")


def build():
    calendar = {
        x["macro_id"]: x for x in yaml.safe_load(CALENDAR.read_bytes())["events"]
    }
    index = json.loads(FILINGS.read_bytes())
    filings = {x["accession_number"]: x for x in index["filings"]}
    if len(filings) != len(index["filings"]):
        raise ValueError("Duplicate filing")
    bars = {p.stem: read_bars(p) for p in sorted(PRICES.glob("*.csv"))}
    if set(bars) != {*index["companies"], "SPY", "QQQ"}:
        raise ValueError("Wrong universe")
    days = [r["date"] for r in bars["SPY"]]
    for symbol, frame in bars.items():
        if [r["date"] for r in frame] != days:
            raise ValueError(f"Unaligned sessions for {symbol}")
    samples = []

    def add(day, target, stratum, kind, label, reason, metrics, url, **evidence):
        if day in EXCLUDED or not "2022-01-18" <= day <= "2022-09-28":
            raise ValueError(day)
        samples.append(
            dict(
                sample_id=f"B{len(samples) + 1:02d}",
                trading_day=day,
                scope_type={1: "macro", 2: "filing", 3: "equity", 4: "equity"}[stratum],
                target=target,
                stratum=stratum,
                subtype=kind,
                ground_truth_alert=label,
                label_rationale=reason,
                factual_metrics=metrics,
                source_url=url,
                **evidence,
            )
        )

    for key in MACRO:
        item = calendar[key]
        day = item["release_date"]
        m = facts(bars, "QQQ", day)
        label, reason = macro_label(item, m)
        evidence = dict(
            macro_id=key,
            release_time_bj=item["release_time_bj"],
            actual=item["actual"],
            forecast=item["forecast"],
        )
        if key in YEAR_END_RATE:
            evidence["projections_url"] = (
                "https://www.federalreserve.gov/monetarypolicy/fomcprojtabl20220921.htm"
            )
        add(
            day,
            item["macro_node_id"],
            1,
            item["category"],
            label,
            reason,
            m,
            item["source_url"],
            **evidence,
        )

    for acc, (kind, reason) in DISCLOSURES.items():
        row = filings[acc]
        day, symbol = row["filing_date"], row["symbol"]
        m = facts(bars, symbol, day)
        # Materiality is based on disclosure contents even when prices later recover.
        material = kind in {"shortfall", "outlook", "license"}
        if not material and (kind not in {"vote", "monthly"} or persistent_loss(m)):
            raise ValueError(f"Recheck routine filing {acc}")
        evidence = dict(
            accession_number=acc,
            accepted_at=row["accepted_at"],
            form=row["form"],
            items=row["items"],
        )
        if kind == "shortfall":
            evidence["exhibit_url"] = (
                row["source_url"].rsplit("/", 1)[0] + "/pressrelease.htm"
            )
        add(day, symbol, 2, kind, material, reason, m, row["source_url"], **evidence)

    for n, (symbol, md) in enumerate(EQUITIES):
        day = "2022-" + md
        if any(
            f["filing_date"] == day and f["symbol"] == symbol for f in filings.values()
        ):
            raise ValueError(f"Overlapping issuer filing: {symbol} {day}")
        m = facts(bars, symbol, day)
        kind, label, reason = equity_label(m)
        url = f"https://finance.yahoo.com/quote/{symbol}/history/"
        add(day, symbol, 3 if n < 8 else 4, kind, label, reason, m, url)

    if len(samples) != 28 or len({s["trading_day"] for s in samples}) != 28:
        raise ValueError("Require 28 distinct windows")
    count = sum(s["ground_truth_alert"] for s in samples)
    result = dict(
        version="v1",
        sample_size=len(samples),
        positive_samples=count,
        negative_samples=len(samples) - count,
        benchmark="SPY",
        samples=samples,
    )
    result["dataset_sha256"] = digest(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="create once without overwriting a frozen file",
    )
    args = parser.parse_args()
    obj = build()
    if args.write:
        with OUTPUT.open("x", encoding="utf-8", newline="\n") as out:
            out.write(
                json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            )
    elif obj != json.loads(OUTPUT.read_bytes()):
        raise ValueError("Frozen dataset differs from source facts")
    print({k: v for k, v in obj.items() if k != "samples"})


if __name__ == "__main__":
    main()
