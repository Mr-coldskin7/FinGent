"""Audit the reference set without evaluating any of its observations."""

import ast
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from Eval.risk_blind import build_blind_set as blind
from Sentinel.export_replay import audit_replay_payload

PIN = "f2d8bf59613455701d704f242aa87322c588fec04116fde74258d05f17b93a62"
DATA = json.loads(blind.OUTPUT.read_bytes())
ROWS = DATA["samples"]
EDGAR = json.loads(blind.FILINGS.read_bytes())


def test_rebuild_and_fingerprint():
    assert blind.build() == DATA
    payload = {k: v for k, v in DATA.items() if k != "dataset_sha256"}
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    assert hashlib.sha256(raw.encode()).hexdigest() == DATA["dataset_sha256"] == PIN
    assert (
        hashlib.sha256(blind.FILINGS.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == "31c10b814c6c79f517db62895ff683fc650e75ec054699057ed68943ce289224"
    )


def test_frame_and_separation():
    assert DATA["sample_size"] == len(ROWS) == 28
    assert (
        len({r["sample_id"] for r in ROWS})
        == len({r["trading_day"] for r in ROWS})
        == 28
    )
    assert {r["target"] for r in ROWS if r["scope_type"] != "macro"} == set(
        EDGAR["companies"]
    )
    assert all(
        type(r["ground_truth_alert"]) is bool and r["label_rationale"].strip()
        for r in ROWS
    )
    positives = sum(r["ground_truth_alert"] for r in ROWS)
    assert 12 <= positives <= 14 and DATA["positive_samples"] == positives
    assert 14 <= 28 - positives <= 16 and DATA["negative_samples"] == 28 - positives
    assert Counter((r["stratum"], r["scope_type"]) for r in ROWS) == {
        (1, "macro"): 6,
        (2, "filing"): 6,
        (3, "equity"): 8,
        (4, "equity"): 8,
    }
    assert Counter(r["subtype"] for r in ROWS if r["scope_type"] == "equity") == {
        "acute": 4,
        "persistent": 4,
        "quiet": 4,
        "rally": 4,
    }
    for row in ROWS:
        day = row["trading_day"]
        assert "2022-01-18" <= day <= "2022-09-28"
        assert day not in {"2022-09-13", "2022-09-06", "2022-09-08"}


def test_no_prediction_dependencies_or_outputs():
    forbidden = (
        "sentinel.detector",
        "sentinel.runner",
        "risk.assess",
        "sigma_multiple",
        "vol_ratio",
        "daily_vol20_prev",
        "volatility_2sigma",
        "volume_spike",
        "ma20_breakdown",
        "ma50_breakdown",
        "triggers",
        "risk_level",
        "risk_score",
        "predicted_alert",
        "prediction",
        "alert_id",
    )
    for path in [Path(blind.__file__), blind.HERE / "fetch_filings.py", blind.OUTPUT]:
        text = path.read_text(encoding="utf-8")
        assert not any(token in text.lower() for token in forbidden)
        if path.suffix != ".py":
            continue
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Import):
                assert all(
                    n.name.split(".")[0] not in {"Risk", "Sentinel"} for n in node.names
                )
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] not in {"Risk", "Sentinel"}
            if isinstance(node, ast.Call):
                assert ast.unparse(node.func).split(".")[-1] not in {
                    "__import__",
                    "import_module",
                    "exec",
                    "eval",
                }


def test_edgar_and_sources():
    for path in (blind.OUTPUT, blind.FILINGS):
        assert audit_replay_payload(path.read_text(encoding="utf-8")) == []
    by_acc = {r["accession_number"]: r for r in EDGAR["filings"]}
    assert len(by_acc) == len(EDGAR["filings"]) == 131
    assert len(EDGAR["companies"]) == 12
    for acc, f in by_acc.items():
        assert f["form"] in {"8-K", "8-K/A", "6-K"}
        assert "2022-01-18" <= f["filing_date"] <= "2022-09-28"
        assert EDGAR["companies"][f["symbol"]] == f["cik"]
        assert f["source_url"] == (
            f"https://www.sec.gov/Archives/edgar/data/{int(f['cik'])}/"
            f"{acc.replace('-', '')}/{f['primary_document']}"
        )
    for row in ROWS:
        for name, value in row.items():
            if name.endswith("_url"):
                u = urlsplit(value)
                assert u.scheme == "https" and u.netloc in {
                    "www.sec.gov",
                    "www.bls.gov",
                    "www.federalreserve.gov",
                    "finance.yahoo.com",
                }
                assert u.path and "..." not in value
        if row["scope_type"] == "filing":
            f = by_acc[row["accession_number"]]
            assert (
                row["target"],
                row["trading_day"],
                row["source_url"],
                row["accepted_at"],
            ) == (f["symbol"], f["filing_date"], f["source_url"], f["accepted_at"])
        elif row["scope_type"] == "equity":
            assert all(
                (f["symbol"], f["filing_date"]) != (row["target"], row["trading_day"])
                for f in by_acc.values()
            )


def test_independent_prices_and_labels():
    prices = {}
    for path in blind.PRICES.glob("*.csv"):
        with path.open(encoding="utf-8", newline="") as f:
            prices[path.stem] = {
                r["date"]: (float(r["open"]), float(r["close"]))
                for r in csv.DictReader(f)
            }
    days = list(prices["SPY"])
    assert all(list(data) == days for data in prices.values())
    for row in ROWS:
        day = row["trading_day"]
        i = days.index(day)
        assert i >= 90 and len(days) - i - 1 >= 10
        m = row["factual_metrics"]
        symbol = "QQQ" if row["scope_type"] == "macro" else row["target"]
        assert m["price_symbol"] == symbol
        assert (m["entry_date"], m["exit_date"]) == (days[i + 1], days[i + 5])
        for s, key in [
            (symbol, "day_return"),
            ("SPY", "spy_day_return"),
            ("QQQ", "qqq_day_return"),
        ]:
            assert m[key] == pytest.approx(
                prices[s][day][1] / prices[s][days[i - 1]][1] - 1
            )
        forward = prices[symbol][days[i + 5]][1] / prices[symbol][days[i + 1]][0] - 1
        spy = prices["SPY"][days[i + 5]][1] / prices["SPY"][days[i + 1]][0] - 1
        assert m["t5_return"] == pytest.approx(forward)
        assert m["spy_t5_return"] == pytest.approx(spy)
        assert m["t5_excess_return"] == pytest.approx(forward - spy)
        loss = forward <= -0.05 and forward - spy <= -0.03
        if row["scope_type"] == "macro":
            tight = day in {"2022-02-10", "2022-06-10", "2022-09-21"}
            expected = tight and (
                m["spy_day_return"] <= -0.015 or m["qqq_day_return"] <= -0.02
            )
        elif row["scope_type"] == "filing":
            expected = row["accession_number"] in {
                "0001045810-22-000133",
                "0000723125-22-000039",
                "0001045810-22-000146",
            }
            assert expected or not loss
        else:
            recovered = prices[symbol][days[i + 1]][1] >= prices[symbol][days[i - 1]][1]
            expected = (m["day_return"] <= -0.035 and not recovered) or (
                m["day_return"] <= 0 and loss
            )
            assert expected == (row["stratum"] == 3)
            if row["subtype"] == "quiet":
                assert (
                    abs(m["day_return"]) <= 0.005 and abs(m["spy_day_return"]) <= 0.005
                )
            if row["subtype"] == "rally":
                assert m["day_return"] >= 0.04 and not loss
        assert row["ground_truth_alert"] is expected
