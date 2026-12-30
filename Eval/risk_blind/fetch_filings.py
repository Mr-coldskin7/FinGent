"""Refresh the independent EDGAR filing index. No credentials are stored."""

import csv
import json
import os
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
SYMBOLS = "NVDA MSFT AAPL AVGO AMD META TSM ASML AMAT LRCX MU KLAC".split()
FIRST, LAST = "2022-01-18", "2022-09-28"


def fetch(name):
    agent = os.environ["SEC_USER_AGENT"]
    if "@" not in agent or "example.com" in agent:
        raise ValueError("Provide a real contact in SEC_USER_AGENT")
    url = f"https://data.sec.gov/submissions/{name}"
    for delay in (0.4, 1, 3):
        time.sleep(delay)
        try:
            response = requests.get(url, headers={"User-Agent": agent}, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            if delay == 3:
                raise
    raise RuntimeError(name)


def records(symbol, cik):
    source = f"CIK{cik}.json"
    index = fetch(source)["filings"]
    pages = {source: index["recent"]}
    if min(index["recent"]["filingDate"], default="9999") > FIRST:
        for meta in index["files"]:
            if meta["filingFrom"] <= LAST and meta["filingTo"] >= FIRST:
                pages[meta["name"]] = fetch(meta["name"])
        if len(pages) == 1:
            raise ValueError(f"Missing historical submissions for {symbol}")
    for name, page in pages.items():
        for i, day in enumerate(page["filingDate"]):
            form = page["form"][i]
            if form not in {"8-K", "6-K", "8-K/A"} or not FIRST <= day <= LAST:
                continue
            acc = page["accessionNumber"][i]
            doc = page["primaryDocument"][i]
            url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{doc}"
            yield dict(
                symbol=symbol,
                cik=cik,
                filing_date=day,
                report_date=page["reportDate"][i],
                accepted_at=page["acceptanceDateTime"][i],
                form=form,
                accession_number=acc,
                primary_document=doc,
                items=[x.strip() for x in page["items"][i].split(",") if x.strip()],
                description=page["primaryDocDescription"][i],
                source_url=url,
                submissions_file=name,
            )


def main():
    with (HERE.parents[1] / "Data/us_stock_cik_map.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        ciks = {
            r["ticker"]: r["cik"].zfill(10)
            for r in csv.DictReader(f)
            if r["ticker"] in SYMBOLS
        }
    rows = []
    for symbol in SYMBOLS:
        found = list(records(symbol, ciks[symbol]))
        print(symbol, len(found), flush=True)
        rows.extend(found)
    rows.sort(key=lambda r: (r["filing_date"], r["symbol"], r["accession_number"]))
    if len({r["accession_number"] for r in rows}) != len(rows):
        raise ValueError("Duplicate accessions")
    payload = dict(start=FIRST, end=LAST, companies=ciks, filings=rows)
    (HERE / "filings_2022.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
