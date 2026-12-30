"""Offline checks for the news scorecard and the two annotation sheets."""

import argparse
import csv
import json
import sys

import httpx
import pytest

from Eval.news_blind import evaluate_news as ev
from Eval.news_blind import judge
from Eval.news_blind import prepare_pool as prep
from Sentinel.export_replay import audit_replay_payload


@pytest.fixture
def pool():
    return prep.normalize(prep.read(prep.HERE / "news_pool_20.json"))


def test_blind_sheet_and_fingerprints(pool):
    sheet = prep.blind_sheet(pool)
    assert sheet == prep.read(prep.HERE / "blind_sheet_20.json")
    assert [r["sample_id"] for r in sheet] == prep.IDS
    assert all(set(r) == set(prep.FIELDS + prep.ANNOTATIONS) for r in sheet)
    assert all(r[key] == "" for r in sheet for key in prep.ANNOTATIONS)
    assert all(r["url"].startswith("https://") for r in sheet)
    assert len(prep.select(pool["samples"])) == 20
    pool["samples"][0]["summary"] += " changed"
    with pytest.raises(ValueError, match="fingerprint"):
        prep.normalize(pool)


def test_cross_symbol_and_title_dedup(pool):
    row = pool["samples"][0]
    rows: list[prep.Row] = [
        dict(row, sample_id="N01", queried_symbols=["A", "B"]),
        dict(
            row,
            sample_id="N02",
            queried_symbols=["B", "C"],
            url=row["url"].split("?")[0] + "?utm_source=feed",
            title="Other headline",
        ),
        dict(
            row,
            sample_id="N03",
            queried_symbols=["D"],
            url="https://example.org/another",
            title=row["title"] + "!",
        ),
    ]
    groups = judge.group_articles(rows)
    assert len(groups) == 1 and groups[0]["related_symbols"] == ["A", "B", "C", "D"]
    assert not judge.same_title(
        "company will close production sites immediately",
        "company will not close production sites immediately",
    )
    predictions = {r["sample_id"]: "HIGH" for r in rows}
    baseline = ev.score(rows, groups, [True] * 3, predictions, True)
    assert baseline["raw_alert_count"] == 5 and baseline["duplicate_alerts"] == 4
    assert (
        ev.score(rows, groups, [True] * 3, predictions, False)["raw_alert_count"] == 1
    )


def test_matrix_and_agreement(pool):
    m = ev.confusion(
        [True, False, True, False, False], [True, True, False, False, False]
    )
    assert m["matrix"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 2}
    assert m["false_positive_rate"] == pytest.approx(1 / 3, abs=1e-6)
    assert m["false_negative_rate"] == m["precision"] == m["recall"] == 0.5
    assert ev.confusion([True], [False])["precision"] is None
    rows = ev.labels(prep.HERE / "labels_c.json", pool["samples"])[:4]

    def grades(values):
        return [
            dict(row, gold_risk_level=grade)
            for row, grade in zip(rows, values, strict=True)
        ]

    a = grades(["HIGH", "MEDIUM", "NONE", "LOW"])
    b = grades(["MEDIUM", "MEDIUM", "HIGH", "LOW"])
    result = ev.agreement(a, b)
    assert result["exact_agreement"] == 0.5 and result["binary_agreement"] == 0.75
    assert result["cohen_kappa"] == 0.5
    assert len(result["disagreements"]) == 2
    same = grades(["LOW"] * 4)
    assert ev.agreement(same, same)["cohen_kappa"] is None


def test_committed_annotation_agreement(pool):
    items = pool["samples"]
    args = argparse.Namespace(labels=None, labels_b=None, labels_c=None, gold=None)
    ref, stats, mode = ev.references(args, items)
    assert mode == "conservative_union" and stats is not None
    assert stats["exact_agreement"] == 0.85
    assert stats["binary_agreement"] == 0.95
    assert stats["cohen_kappa"] == pytest.approx(0.857143, abs=1e-6)
    assert {d["sample_id"]: d["fields"] for d in stats["disagreements"]} == {
        "N01": ["gold_risk_level"],
        "N07": ["sentiment"],
        "N09": ["sentiment", "gold_risk_level"],
        "N13": ["sentiment"],
        "N16": ["gold_risk_level"],
    }
    assert prep.read(prep.HERE / "gold_20.json") == {
        "pool_sha256": pool["sha256"],
        "mode": mode,
        "samples": ref,
    }
    report = prep.read(ev.REPORT)
    assert report["agreement"] == stats
    assert "disagreements" not in ev.public_view(report)["agreement"]
    args.labels_b = prep.HERE / "labels_b.json"
    assert ev.references(args, items) == (ref, stats, mode)


@pytest.mark.parametrize("override", ["labels", "labels_c"])
def test_explicit_single_sheet(pool, override):
    args = argparse.Namespace(labels=None, labels_b=None, labels_c=None, gold=None)
    path = prep.HERE / "labels_c.json"
    setattr(args, override, path)
    items = pool["samples"]
    assert ev.references(args, items) == (ev.labels(path, items), None, "single_draft")
    args.labels_b = prep.HERE / "labels_b.json"
    assert ev.references(args, items)[2] == "conservative_union"


def test_label_import_and_adjudication(pool, tmp_path):
    items = pool["samples"]
    c = prep.read(prep.HERE / "labels_c.json")
    c[0]["gold_risk_level"] = "HIGH"
    b = tmp_path / "b.csv"
    with b.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=c[0].keys())
        writer.writeheader()
        for row in reversed(c):
            writer.writerow(dict(row, queried_symbols="|".join(row["queried_symbols"])))
    assert prep.normalize(prep.read(b)[::-1])["sha256"] == pool["sha256"]
    args = argparse.Namespace(labels=None, labels_b=b, labels_c=None, gold=None)
    ref, agreement, mode = ev.references(args, items)
    assert ref[0]["gold_risk_level"] == "HIGH" and mode == "conservative_union"
    assert agreement and agreement["exact_agreement"] == 0.95
    args.gold = prep.HERE / "labels_c.json"
    ref, _, mode = ev.references(args, items)
    assert mode == "adjudicated" and ref[0]["gold_risk_level"] == "LOW"
    bad = tmp_path / "bad.json"
    c[0]["title"] = "Replacement"
    bad.write_text(json.dumps(c))
    with pytest.raises(ValueError, match="source"):
        ev.labels(bad, items)
    bad.write_text(json.dumps(c[:-1]))
    with pytest.raises(ValueError, match="IDs"):
        ev.labels(bad, items)


def test_timing_and_feishu_log(tmp_path, pool):
    assert ev.stats([]) is None
    assert ev.stats(list(range(20, 0, -1))) == {
        "n": 20,
        "min": 1,
        "max": 20,
        "p50": 10,
        "p95": 19,
    }
    assert ev.discovery({}) is None
    assert (
        ev.discovery(
            {
                "published_at": "2026-01-01T10:00:00+08:00",
                "fetched_at": "2026-01-01T02:00:20Z",
            }
        )
        == 20
    )
    assert (
        ev.discovery(dict(pool["samples"][0], fetched_at="2020-01-01T00:00:00Z"))
        is None
    )
    path = tmp_path / "delivery.json"
    row = dict(
        sample_id="N01",
        channel="feishu",
        status="sent",
        pushed_at="2026-12-30T16:56:17.500+08:00",
    )
    path.write_text(json.dumps([row, dict(row, status="failed")]))
    assert ev.deliveries(path, pool["samples"]) == [500]


def test_prediction_input_and_offline_integrity(pool, tmp_path):
    groups = judge.group_articles(pool["samples"])
    sent = []

    def respond(req):
        sent.append(json.loads(req.content))
        raw = json.dumps(
            dict(
                relevant=False,
                sentiment="neutral",
                risk_level="NONE",
                reason="Control.",
            )
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": raw}}]})

    with httpx.Client(
        transport=httpx.MockTransport(respond), base_url="https://example.org/v1/"
    ) as client:
        result = judge.predict(client, "test", groups[0])
    assert result["elapsed_ms"] > 0
    assert not set(json.loads(sent[0]["messages"][1]["content"])).intersection(
        prep.ANNOTATIONS
    )
    assert judge.cached(pool, groups, path=tmp_path / "absent.json") is None
    if judge.LOCAL_CACHE.exists():
        value = prep.read(judge.LOCAL_CACHE)
        value["predictions"].pop()
        damaged = tmp_path / "damaged.json"
        damaged.write_text(json.dumps(value))
        with pytest.raises(ValueError, match="incomplete"):
            judge.cached(pool, groups, path=damaged)


def test_private_exports_and_pending(pool):
    items = pool["samples"]
    reference = ev.labels(prep.HERE / "labels_c.json", items)
    report = ev.evaluate(
        pool,
        reference,
        None,
        "single_draft",
        {"llm_judge": None, "local_llm": None},
        [],
    )
    assert report["meta"]["llm_status"] == "pending_live_llm_run"
    assert "llm_judge" not in report["methods"]
    assert report["methods"]["keyword_rule"]["matrix"] == dict(tp=4, fp=7, fn=1, tn=8)
    assert report["historical"]["matrix"] == dict(tp=11, fp=8, fn=3, tn=6)
    assert report["live_discovery_latency"]["stats"]["p50"] == 48999
    public = prep.dump(ev.public_view(report))
    assert all(
        s not in public
        for s in (
            "annotator_note",
            "reason",
            "disagreements",
            "matched_keywords",
            "https://",
        )
    )
    with pytest.raises(ValueError, match="Private"):
        prep.dump({"text": "sk-" + "x" * 20})
    for path in [*prep.HERE.glob("*.json"), ev.PUBLIC, ev.SEED]:
        if path.is_file():
            text = path.read_text(encoding="utf8")
            assert not audit_replay_payload(text)
            prep.audit(text)


def test_offline_recompute(tmp_path, monkeypatch):
    # The sandbox image omits Frontend. Verify the committed scorecard and
    # reconstruct both missing public copies in memory for comparison.
    report = prep.read(ev.REPORT)
    for key in ("PUBLIC", "SEED"):
        if not getattr(ev, key).is_file():
            path = tmp_path / key
            path.write_text(prep.dump(ev.public_view(report)), encoding="utf8")
            monkeypatch.setattr(ev, key, path)
    monkeypatch.setattr(sys, "argv", ["evaluate_news.py", "--verify"])
    monkeypatch.setattr(
        httpx.Client, "post", lambda *a, **kw: pytest.fail("network in verify")
    )
    ev.main()
