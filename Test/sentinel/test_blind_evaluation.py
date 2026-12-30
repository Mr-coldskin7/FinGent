"""Check the production call boundary as well as the exported v1 scorecard."""

import json
import socket
from collections import Counter
from datetime import datetime, time

import pytest

from Eval.risk_blind import evaluate as bench
from Sentinel.schemas import EvaluationReport, Event, EvidenceItem, ReplayBundle


@pytest.mark.parametrize("field", ["digest", "label"])
def test_mismatch_stops_before_detection(tmp_path, field):
    data = json.loads((bench.HERE / "blind_set_v1.json").read_bytes())
    if field == "digest":
        data["dataset_sha256"] = "0" * 64
    else:
        data["samples"][0]["ground_truth_alert"] = False
    (tmp_path / "blind_set_v1.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset_sha256"):
        bench.frozen_samples(tmp_path)


async def test_offline_production_boundaries(monkeypatch):
    original_macro = bench.detect_macro_events
    original_sec = bench.load_8k_events_from_file
    original_stock = bench.detect_symbol_anomaly
    original_analyzer = bench.default_rule_analyzer
    calls = Counter()
    accepted = {}

    def no_network(*args, **kwargs):
        pytest.fail("network call in offline evaluation")

    async def macro(**kwargs):
        calls["macro"] += 1
        assert kwargs["lookback_days"] == 0 and not kwargs["include_upcoming"]
        assert kwargs["fred_fetcher"] is None
        records = json.loads(kwargs["calendar_path"].read_bytes())
        assert (
            max(r["release_date"] for r in records) == kwargs["target_day"].isoformat()
        )
        return await original_macro(**kwargs)

    def sec(path, *, symbols, target_day, lookback_days):
        calls["filing"] += 1
        assert lookback_days == 0 and len(symbols) == 1
        records = json.loads(path.read_bytes())
        assert max(r["filing_date"] for r in records) == target_day.isoformat()
        for row in records:
            if (
                row["filing_date"] == target_day.isoformat()
                and row["symbol"] in symbols
            ):
                accepted[row["accession_number"]] = row["accepted_at"]
                assert all(r["accepted_at"] <= row["accepted_at"] for r in records)
        return original_sec(
            path, symbols=symbols, target_day=target_day, lookback_days=0
        )

    def stock(target, frame, **kwargs):
        calls["equity"] += 1
        assert frame.index.max() == kwargs["target_day"]
        assert set(frame.columns) == {"open", "high", "low", "close", "volume"}
        return original_stock(target, frame, **kwargs)

    async def analyzer(event, portfolios, relations):
        calls["analyzed"] += 1
        assert (
            not {
                "stratum",
                "subtype",
                "ground_truth_alert",
                "factual_metrics",
                "sample_id",
            }
            & event.raw_data.keys()
        )
        assert all(not e.source_url and not e.evidence_source for e in relations)
        if event.event_type == "filing_event":
            stamp = accepted[event.raw_data["accession_number"]]
            assert event.occurred_at == event.detected_at == stamp
        return await original_analyzer(event, portfolios, relations)

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(bench, "detect_macro_events", macro)
    monkeypatch.setattr(bench, "load_8k_events_from_file", sec)
    monkeypatch.setattr(bench, "detect_symbol_anomaly", stock)
    monkeypatch.setattr(bench, "default_rule_analyzer", analyzer)
    full = await bench.evaluate()
    bench.verify(full, bench.make_report(full))
    assert calls == {"macro": 6, "filing": 6, "equity": 16, "analyzed": 19}
    assert {
        r["sample_id"]
        for r in full["samples"]
        if r["accepted_at"]
        and datetime.fromisoformat(r["accepted_at"]).astimezone(bench.ET).time()
        > time(16)
    } == {"B07", "B09", "B12"}


def test_outcomes_metrics_and_errors():
    full = json.loads((bench.HERE / "full_results_v1.json").read_bytes())
    data = json.loads((bench.HERE / "evaluation_report.json").read_bytes())
    report = EvaluationReport.model_validate(data)
    assert report.model_dump(mode="json") == data
    assert (
        report.sample_size,
        report.positive_samples,
        report.negative_samples,
        report.horizon_days,
    ) == (28, 14, 14, 5)
    actual = {}
    for r, source in zip(full["samples"], bench.frozen_samples(), strict=True):
        keys = {"trading_day", "scope_type", "target"}
        if source["scope_type"] == "filing":
            keys.add("accession_number")
        assert r["input"] == {k: source[k] for k in keys}
        assert r["sample_id"] == source["sample_id"]
        level = r["risk_level"]
        assert (level == "NONE") == (r["event"] is None) == (r["baseline"] is None)
        for key, flag, predicted in [
            ("outcome", "predicted_alert", level in {"MEDIUM", "HIGH"}),
            ("high_only_outcome", "high_only", level == "HIGH"),
        ]:
            assert r[flag] is predicted
            assert (
                r[key]
                == {
                    (True, True): "TP",
                    (False, True): "FP",
                    (True, False): "FN",
                    (False, False): "TN",
                }[source["ground_truth_alert"], predicted]
            )
        actual[r["sample_id"]] = r["outcome"]
    assert Counter(actual.values()) == {"TP": 11, "FP": 8, "FN": 3, "TN": 6}
    assert full["high_only"]["matrix"] == {"tp": 5, "fp": 2, "fn": 9, "tn": 12}
    assert report.metrics.model_dump() == {
        "false_positive_rate": round(8 / 14, 6),
        "false_negative_rate": round(3 / 14, 6),
        "precision": round(11 / 19, 6),
        "recall": round(11 / 14, 6),
        "citation_valid_rate": round(12 / 19, 6),
    }
    assert full["baseline"]["levels"] == {"HIGH": 2, "MEDIUM": 17}
    assert len(report.error_cases) == 4
    for case in report.error_cases:
        assert actual[case.case_id] == ("FP" if case.type == "false_positive" else "FN")
        assert case.rule_status == "pending_approval" and case.candidate_rule.strip()


def test_citation_checks_source_and_excerpt():
    record = json.loads((bench.HERE / "full_results_v1.json").read_bytes())["samples"][
        0
    ]
    event = Event.model_validate(record["event"])
    item = EvidenceItem.model_validate(record["evidence"][0])
    assert bench.citation_valid(event, item)
    for excerpt in ("", " ", "different"):
        assert not bench.citation_valid(
            event, item.model_copy(update={"excerpt": excerpt})
        )
    for url in (
        "http://www.bls.gov/news.release/archives/test.htm",
        "https://www.bls.gov.invalid/news.release/archives/test.htm",
    ):
        assert not bench.citation_valid(
            event.model_copy(update={"source_url": url}),
            item.model_copy(update={"url": url}),
        )


@pytest.mark.parametrize("suffix", ["", "_full"])
def test_real_evaluation_in_replays(suffix):
    path = bench.ROOT / f"Frontend/tests/fixtures/replay_20220913{suffix}.json"
    replay = ReplayBundle.model_validate_json(path.read_bytes())
    assert replay.evaluation == EvaluationReport.model_validate_json(
        (bench.HERE / "evaluation_report.json").read_bytes()
    )
    assert sum(entry.kind == "evaluation" for entry in replay.timeline) == 1
