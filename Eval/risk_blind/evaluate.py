"""Offline v1 blind benchmark. Run from the repo with uv run python Eval/risk_blind/evaluate.py [--verify]."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import date, datetime, time
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import Any
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from Risk import schemas as risk
from Risk.assess import assess
from Sentinel.detector import detect_symbol_anomaly, load_bars_from_dir
from Sentinel.macro_calendar import detect_macro_events, load_macro_calendar
from Sentinel.notifier import PUSHABLE_LEVELS
from Sentinel.portfolios import load_portfolios, load_relations, universe_symbols
from Sentinel.runner import default_rule_analyzer
from Sentinel.schemas import (
    ErrorCase,
    EvaluationMetrics,
    EvaluationReport,
    Event,
    EvidenceItem,
)
from Sentinel.sec_8k import load_8k_events_from_file

PIN = "f2d8bf59613455701d704f242aa87322c588fec04116fde74258d05f17b93a62"
SEC_PIN = "31c10b814c6c79f517db62895ff683fc650e75ec054699057ed68943ce289224"
PACK = ROOT / "Data/cpi_20220913_pack"
ET = ZoneInfo("America/New_York")
Row = dict[str, Any]


def frozen_samples(folder: Path = HERE) -> list[Row]:
    data = json.loads((folder / "blind_set_v1.json").read_bytes())
    claimed = data.pop("dataset_sha256")
    raw = json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    if claimed != PIN or hashlib.sha256(raw.encode()).hexdigest() != PIN:
        raise ValueError("blind_set_v1.json dataset_sha256 mismatch")
    return data["samples"]


def blind_input(row: Row) -> dict[str, str]:
    keys = ["trading_day", "scope_type", "target"]
    if row["scope_type"] == "filing":
        keys.append("accession_number")
    return {k: row[k] for k in keys}


def citation_valid(event: Event, item: EvidenceItem) -> bool:
    """Strict primary-source measure. A vendor quote page is not a regulator release."""
    if (
        not item.excerpt.strip()
        or item.excerpt != event.summary
        or item.url != event.source_url
    ):
        return False
    try:
        url = urlsplit(item.url)
    except ValueError:
        return False
    if url.scheme != "https" or any(c.isspace() for c in item.url):
        return False
    if event.event_type == "filing_event":
        return url.netloc == "www.sec.gov" and url.path.startswith(
            "/Archives/edgar/data/"
        )
    if event.event_type == "macro_event":
        if event.raw_data["macro_node_id"] == "US_FOMC":
            return url.netloc == "www.federalreserve.gov" and url.path.startswith(
                "/newsevents/pressreleases/"
            )
        return url.netloc == "www.bls.gov" and url.path.startswith(
            "/news.release/archives/"
        )
    return False


class Engine:
    def __init__(self, temp: Path):
        self.snapshot = temp / "snapshot.json"
        filings = (HERE / "filings_2022.json").read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(filings).hexdigest() != SEC_PIN:
            raise ValueError("SEC index sha256 mismatch")
        self.filings = json.loads(filings)["filings"]
        self.calendar = load_macro_calendar(ROOT / "config/macro_calendar.yaml")
        self.portfolios = load_portfolios(ROOT / "config/portfolios.yaml")
        # Keep the fixed scenario graph, withhold its retrospective document citations.
        self.relations = [
            edge.model_copy(update={"source_url": "", "evidence_source": ""})
            for edge in load_relations(ROOT / "config/relations.yaml")
        ]
        self.risk_pf = [
            risk.Portfolio.model_validate(p.model_dump()) for p in self.portfolios
        ]
        self.risk_edges = [
            risk.RelationEdge.model_validate(e.model_dump()) for e in self.relations
        ]
        self.bars = load_bars_from_dir(PACK, symbols=universe_symbols(self.portfolios))

    async def predict(
        self,
        trading_day: str,
        scope_type: str,
        target: str,
        accession_number: str | None = None,
    ) -> Row:
        day = date.fromisoformat(trading_day)
        event: Event | None
        accepted = None
        if scope_type == "macro":
            items = [r for r in self.calendar if r["release_date"] <= trading_day]
            self.snapshot.write_text(json.dumps(items), encoding="utf-8")
            start = perf_counter_ns()
            events = await detect_macro_events(
                calendar_path=self.snapshot,
                target_day=day,
                lookback_days=0,
                include_upcoming=False,
                fred_fetcher=None,
                detected_at=datetime.combine(day, time(16), ET).isoformat(),
            )
            event = next(
                (e for e in events if e.raw_data["macro_node_id"] == target), None
            )
            if event:
                event.detected_at = event.occurred_at
        elif scope_type == "filing":
            rows = [r for r in self.filings if r["filing_date"] <= trading_day]
            (source,) = [
                r
                for r in rows
                if r["accession_number"] == accession_number
                and r["symbol"] == target
                and r["filing_date"] == trading_day
            ]
            accepted = source["accepted_at"]
            cutoff = datetime.fromisoformat(accepted)
            if cutoff.astimezone(ET).date() != day:
                raise ValueError("SEC acceptance outside observation day")
            visible = [
                r for r in rows if datetime.fromisoformat(r["accepted_at"]) <= cutoff
            ]
            self.snapshot.write_text(json.dumps(visible), encoding="utf-8")
            start = perf_counter_ns()
            events = load_8k_events_from_file(
                self.snapshot, symbols=[target], target_day=day, lookback_days=0
            )
            event = next(
                (
                    e
                    for e in events
                    if e.raw_data["accession_number"] == accession_number
                ),
                None,
            )
            if event:
                # The offline loader assigns synthetic times. Evaluate only upon SEC acceptance.
                event.occurred_at = event.detected_at = accepted
        elif scope_type == "equity":
            frame = self.bars[target].loc[:day].copy()
            if frame.empty or frame.index.max() != day:
                raise ValueError(f"Missing observation for {target} {day}")
            start = perf_counter_ns()
            event = detect_symbol_anomaly(
                target,
                frame,
                target_day=day,
                detected_at=datetime.combine(day, time(16), ET).isoformat(),
            )
        else:
            raise ValueError(scope_type)
        alert = (
            await default_rule_analyzer(event, self.portfolios, self.relations)
            if event
            else None
        )
        elapsed = (perf_counter_ns() - start) / 1e6
        level = alert.risk_level if alert else "NONE"
        baseline = None
        evidence = []
        if event and alert:
            market = risk.MarketEvent.model_validate(event.model_dump())
            result = assess(
                {},
                "HOLD",
                market.symbol,
                market,
                self.risk_pf,
                self.risk_edges,
                now=market.detected_at,
            )
            baseline = {
                "risk_level": result.risk_level,
                "risk_score": result.risk_score,
            }
            evidence = [
                dict(item.model_dump(), valid=citation_valid(event, item))
                for item in alert.evidence
            ]
        return {
            "accepted_at": accepted,
            "event": event.model_dump(mode="json") if event else None,
            "alert_id": alert.alert_id if alert else None,
            "risk_level": level,
            "predicted_alert": level in PUSHABLE_LEVELS,
            "high_only": level == "HIGH",
            "baseline": baseline,
            "evidence": evidence,
            "engine_ms": elapsed,
        }


def cell(actual: bool, predicted: bool) -> str:
    return ("T" if actual == predicted else "F") + ("P" if predicted else "N")


def metrics(rows: list[Row], key: str) -> Row:
    counts = Counter(r[key] for r in rows)
    tp, fp, fn, tn = (counts[k] for k in ("TP", "FP", "FN", "TN"))

    def ratio(a: int, b: int):
        return round(a / b, 6) if b else None

    return {
        "matrix": dict(tp=tp, fp=fp, fn=fn, tn=tn),
        "false_positive_rate": ratio(fp, fp + tn),
        "false_negative_rate": ratio(fn, tp + fn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
    }


def latency(rows: list[Row]) -> Row:
    values = sorted(r["engine_ms"] for r in rows)
    return {f"p{p}_ms": values[math.ceil(p * len(values) / 100) - 1] for p in (50, 95)}


async def evaluate() -> Row:
    samples = frozen_samples()
    inputs = [blind_input(s) for s in samples]
    with TemporaryDirectory() as temp:
        engine = Engine(Path(temp))
        outputs = [await engine.predict(**query) for query in inputs]

    rows = []
    for sample, query, output in zip(samples, inputs, outputs, strict=True):
        truth = sample["ground_truth_alert"]
        rows.append(
            dict(
                sample_id=sample["sample_id"],
                input=query,
                **output,
                ground_truth_alert=truth,
                stratum=sample["stratum"],
                subtype=sample["subtype"],
                outcome=cell(truth, output["predicted_alert"]),
                high_only_outcome=cell(truth, output["high_only"]),
            )
        )

    def summary(group: list[Row]):
        return {
            "medium_plus": metrics(group, "outcome"),
            "high_only": metrics(group, "high_only_outcome"),
        }

    evidence = [e for r in rows for e in r["evidence"]]
    graded = [r["baseline"] for r in rows if r["baseline"]]
    holdings = set(universe_symbols(engine.portfolios))
    observed = {q["target"] for q in inputs} & holdings
    return {
        "dataset_sha256": PIN,
        "filings_sha256": SEC_PIN,
        **summary(rows),
        "strata": {
            f"S{i}": summary([r for r in rows if r["stratum"] == i])
            for i in range(1, 5)
        },
        "coverage": {
            "windows": len(rows),
            "holdings": len(holdings),
            "observed": sorted(observed),
            "portfolios": len(engine.portfolios),
            "events": len(graded),
        },
        "citations": {
            "valid": sum(e["valid"] for e in evidence),
            "total": len(evidence),
        },
        "baseline": {
            "levels": dict(Counter(b["risk_level"] for b in graded)),
            "scores": dict(Counter(str(b["risk_score"]) for b in graded)),
        },
        "latency": latency(rows),
        "samples": rows,
    }


# Human review of observed errors. These notes are only joined after both predictions.
CASES = {
    "B04": (
        "FP",
        "CPI 同比 8.5%，低于预期 8.7%，仍被判 HIGH",
        "宏观分级只检查偏离是否非零，未区分通胀降温与升温",
        "CPI 低于预期且无独立利空时仅观察，高于预期时再评估下行敞口",
    ),
    "B07": (
        "FP",
        "AMAT 盘后仅披露股东大会投票，仍被判 MEDIUM",
        "普通申报默认进入推送，未识别纯程序性 Item 5.07",
        "仅含 5.07 且核实为例行投票时降为观察，混合事项或正文缺失时保留复核",
    ),
    "B26": (
        "FP",
        "META 当日上涨 17.59%，波动与放量同时触发 MEDIUM",
        "绝对波动和量比能双向触发，正收益未排除下行推送",
        "多头正收益且仅触发波动或放量时改发信息提示，独立利空另行分级",
    ),
    "B15": (
        "FN",
        "MSFT 当日下跌 1.30% 未触发事件，随后五日相对 SPY 亏损 5.65 个百分点",
        "当日未触发波动、放量或均线下穿，检测器缺少累计相对弱势信号",
        "逐日计算截至当日的 5 日相对 SPY 收益，低于过去 60 个窗口的第 10 百分位时提请复核",
    ),
}


def make_report(full: Row) -> EvaluationReport:
    rows = {r["sample_id"]: r for r in full["samples"]}
    cases = []
    for key, (kind, what, cause, rule) in CASES.items():
        row = rows[key]
        if row["outcome"] != kind:
            raise ValueError(f"{key} changed, review error cases")
        cases.append(
            ErrorCase(
                case_id=key,
                type="false_positive" if kind == "FP" else "false_negative",
                symbol=row["input"]["target"],
                date=row["input"]["trading_day"],
                what_happened=what,
                root_cause=cause,
                candidate_rule=rule,
                rule_status="pending_approval",
            )
        )
    primary = full["medium_plus"]
    citations = full["citations"]
    positives = sum(r["ground_truth_alert"] for r in rows.values())
    return EvaluationReport(
        dataset_name="FinGent 下行风险盲标集 v1 (f2d8bf59)",
        sample_size=len(rows),
        positive_samples=positives,
        negative_samples=len(rows) - positives,
        horizon_days=5,
        methodology="2022 年分层回溯选例，排除 CPI 演示日。按美东观察日截断，申报按 SEC 实际接收时点可用。先预测再关联冻结标签，HIGH 或 MEDIUM 记为推送。证据按官方机构 HTTPS 原址和事件摘要一致计，排除第三方行情。",
        metrics=EvaluationMetrics(
            **{k: v for k, v in primary.items() if k != "matrix"},
            citation_valid_rate=round(citations["valid"] / citations["total"], 6),
        ),
        error_cases=cases,
    )


def rounded(value: Any) -> Any:
    """Processors disagree on the last digits of a float. Twelve are enough to compare."""
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return float(f"{value:.12g}") if isinstance(value, float) else value


def verify(full: Row, report: EvaluationReport, folder: Path = HERE) -> None:
    stored = json.loads((folder / "full_results_v1.json").read_bytes())
    if json.loads(
        (folder / "evaluation_report.json").read_bytes()
    ) != report.model_dump(mode="json"):
        raise ValueError("evaluation_report.json differs from recomputation")
    # Timings vary across runs. Check each snapshot's own order statistics.
    for result in (stored, full):
        if any(
            not math.isfinite(r["engine_ms"]) or r["engine_ms"] <= 0
            for r in result["samples"]
        ):
            raise ValueError("Invalid engine time")
        if latency(result["samples"]) != result["latency"]:
            raise ValueError("Invalid latency percentiles")

    def stable(result: Row) -> Row:
        return {
            **result,
            "latency": None,
            "samples": [
                {k: v for k, v in r.items() if k != "engine_ms"}
                for r in result["samples"]
            ],
        }

    if rounded(stable(stored)) != rounded(stable(full)):
        raise ValueError("full_results_v1.json differs from recomputation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="recompute without writing"
    )
    args = parser.parse_args()
    full = asyncio.run(evaluate())
    report = make_report(full)
    if args.verify:
        verify(full, report)
        print("Verified both v1 results")
    else:
        for filename, data in [
            ("full_results_v1.json", full),
            ("evaluation_report.json", report.model_dump(mode="json")),
        ]:
            (HERE / filename).write_text(
                json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
    print(full["medium_plus"], full["high_only"], full["latency"])


if __name__ == "__main__":
    main()
