"""Release gate tests never create the frontend's real release.json."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import audit_release_replay as gate

FIXTURES = gate.ROOT / "Frontend/tests/fixtures"
STORY = FIXTURES / "replay_20220913.json"
FULL = FIXTURES / "replay_20220913_full.json"
FUTURE = "2030-09-13T22:00:00Z"
EARLY = "2020-09-13T22:00:00Z"


def cli(*args):
    return subprocess.run(
        [sys.executable, gate.__file__, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONUTF8": "1"},
    )


def dump(path: Path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def inject(parent: dict | list, path: str, value):
    parts = path.split(".")
    for part in parts[:-1]:
        parent = parent[int(part)] if isinstance(parent, list) else parent[part]
    assert isinstance(parent, dict)
    parent[parts[-1]] = value


def test_two_strict_fixtures():
    result = cli("--check", "--strict-eval", STORY, FULL)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("PASS (0 violations)") == 2


def test_assemble_real_contract(tmp_path):
    data = gate.read(STORY)
    for key in ("evaluation", "relations", "acts", "timeline"):
        del data[key]
    data["alerts"][0]["stress_tests"] = [{"scenario": "synthetic stress"}]
    data["alerts"][0]["agent_votes"][0]["degraded"] = False
    raw = tmp_path / "raw.json"
    out = tmp_path / "build" / "release.json"
    dump(raw, data)
    result = cli("--assemble", raw, "--output", out, "--strict-eval")
    assert result.returncode == 0, result.stderr
    final = gate.read(out)
    assert final["relations"] == gate.read(STORY)["relations"]
    assert final["evaluation"] == gate.read(gate.REPORT)
    assert final["alerts"] == data["alerts"]
    assert final["events"] == data["events"]
    assert final["timeline"][-1]["kind"] == "evaluation"
    assert gate.read(raw) == data
    gate.audit(final, True)


@pytest.mark.parametrize(
    ("path", "value", "reason"),
    [
        ("meta.extra", "private+test@example.org", "email"),
        ("meta.extra", "13800138000", "phone"),
        ("alerts.0.evidence.0.excerpt", "changed", "event evidence"),
        ("relations.0.source_url", "https://other.example.org/", "relation source"),
        ("meta.customer_name", "Private", "personal field"),
        ("events.0.source_url", "http://example.org/a", "HTTPS"),
        ("alerts.0.evidence.0.url", "https://localhost:8000/", "private host"),
        ("meta.github_url", "https://bad host.com", "invalid url"),
        ("meta.video_url", "https://example.com/…", "invalid url"),
        ("relations.0.source_url", "https://example.com/...", "invalid url"),
        ("meta.extra.url", "https://-wrong.test", "domain"),
        ("meta.extra.url", "https://[::1]/", "private host"),
        ("portfolios.0.portfolio_id", "pf_my_real_account", "portfolio_id"),
        ("portfolios.0.category", "机构客户组合", "样例"),
        ("portfolios.0.holdings.0.weight", 0.91, "weight"),
        ("alerts.0.affected_holdings.0.portfolio_id", "private", "portfolio_id"),
        ("alerts.0.evidence.0.published_at", FUTURE, "published_at"),
        ("alerts.0.created_at", EARLY, "detected_at"),
        ("alerts.0.event_id", "missing", "event_id"),
        ("alerts.0.consultation_steps.0.timestamp", EARLY, "published_at"),
        ("alerts.0.agent_votes.0.evidence_ids", ["unknown"], "evidence_id"),
        ("events.0.occurred_at", FUTURE, "occurred_at"),
        ("push_logs.0.sent_at", EARLY, "sent_at"),
        ("meta.is_historical_replay", False, "is_historical_replay"),
        ("meta.disclaimer", "演示回放", "disclaimer"),
        ("evaluation.metrics.false_positive_rate", 0.55, "false_positive_rate"),
        ("evaluation.metrics.false_negative_rate", 0.25, "false_negative_rate"),
        ("evaluation.sample_size", 29, "sample_size"),
        ("evaluation.error_cases.0.candidate_rule", "edited", "strict-eval"),
        ("evaluation", None, "strict-eval"),
    ],
)
def test_reject_and_preserve_existing_release(path, value, reason, tmp_path, capsys):
    data = gate.read(STORY)
    data["meta"]["extra"] = {}
    inject(data, path, value)
    raw = tmp_path / "bad.json"
    dump(raw, data)
    assert gate.main(["--check", "--strict-eval", str(raw)]) == 1
    error = capsys.readouterr().err
    assert reason in error
    if reason in ("phone", "email"):
        assert value not in error
    if not path.startswith("evaluation"):
        out = tmp_path / "release.json"
        out.write_bytes(b"previous review")
        assert gate.main(["--assemble", str(raw), "--output", str(out)]) == 1
        assert out.read_bytes() == b"previous review"


@pytest.mark.parametrize(
    "text",
    [
        "sk-" + "x" * 25,
        "Bearer " + "T" * 26,
        "https://open.feishu.cn/open-apis/bot/v2/hook/test",
        "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=test",
        r"C:\Users\Example\demo",
        "/Users/Example/demo",
        "/home/example/demo",
        "https://hooks.slack.com/services/TEST",
        "https://discord.com/api/webhooks/test",
        "https://oapi.dingtalk.com/robot/send?access_token=example",
        "https://127.0.0.1",
        "https://0.0.0.0",
        "https://host.docker.internal",
        "https://192.168.1.2",
        "https://10.2.3.4",
        "https://172.16.0.1",
        "0123456789abcdef" * 2,
        "c2VjcmV0/" * 5,
        "private%40example.org",
    ],
)
def test_sensitive_strings(text):
    with pytest.raises(gate.Violation):
        gate.scan({"extra": [{"value": text}]}, {})


@pytest.mark.parametrize(
    "vendor", ["OPENAI", "DEEPSEEK", "DASHSCOPE", "BOCHA", "TIINGO", "FRED", "QIANWEN"]
)
def test_secret_fields_and_assignments(vendor):
    name = vendor + "_API_KEY"
    for value in ({name: "fake"}, f"{name} = 'fake'"):
        with pytest.raises(gate.Violation, match="secret"):
            gate.scan(value, {})


def compact() -> gate.Row:
    data = gate.read(STORY)
    a = data["alerts"][0]
    event = data["events"][0]
    ts = a["created_at"]
    return dict(
        version=1,
        mode="historical",
        title="CPI",
        run_id="test",
        total_portfolios=2,
        github_url=None,
        video_url=None,
        events=[
            dict(
                id="E1",
                type="CPI",
                symbol="US",
                title="CPI",
                source="BLS",
                occurred_at=event["occurred_at"],
                detected_at=event["detected_at"],
                raw_data={},
                source_url=event["source_url"],
            )
        ],
        alerts=[
            dict(
                id="A1",
                event_id="E1",
                at=ts,
                title="CPI",
                risk_level="HIGH",
                impact_analysis="test",
                status="PENDING",
                action_recommendations=[],
                human_confirm_items=[],
                affected_holdings=[],
                evidence=["E1"],
            )
        ],
        steps=[
            dict(
                at=ts,
                alert_id="A1",
                agent="risk",
                opinion="review",
                tool="test",
                vote="",
                evidence=["E1"],
            )
        ],
        paths=[dict(alert_id="A1", nodes=["TSM", "NVDA"], evidence=["E1"])],
        pushes=[
            dict(at=ts, alert_id="A1", channel="test", recipient="demo", message="test")
        ],
        evaluation=None,
    )


def test_compact_projection_and_causality(tmp_path):
    data = compact()
    raw = tmp_path / "raw.json"
    dump(raw, data)
    out = tmp_path / "release.json"
    assert (
        gate.main(
            [
                "--assemble",
                str(raw),
                "--output",
                str(out),
                "--relations",
                str(gate.GRAPH),
                "--evaluation",
                str(gate.REPORT),
                "--strict-eval",
            ]
        )
        == 0
    )
    result = gate.read(out)
    gate.audit(result, True)
    score = result["evaluation"]
    assert [score[k] for k in ("tp", "fp", "fn", "tn")] == [11, 8, 3, 6]
    assert len(score["errors"]) == 4
    assert result["sources"][0]["id"] in result["paths"][0]["evidence"]
    score["tp"] = 10
    with pytest.raises(gate.Violation, match="strict-eval"):
        gate.audit(result, True)
    for field in ("steps", "pushes", "alerts"):
        bad = compact()
        bad[field][0]["at"] = EARLY
        with pytest.raises(gate.Violation):
            gate.audit(bad)
    data["mode"] = "sample"
    with pytest.raises(gate.Violation, match="mode"):
        gate.audit(data)


def test_reject_missing_explicit_safety_fields_and_duplicate_keys(tmp_path):
    for key in ("disclaimer", "is_historical_replay"):
        data = gate.read(STORY)
        del data["meta"][key]
        with pytest.raises(gate.Violation, match=key):
            gate.audit(data)
    bad = tmp_path / "bad.json"
    bad.write_text('{"x":"hidden", "x":""}', encoding="utf-8")
    result = cli("--check", bad, STORY)
    assert result.returncode != 0 and "duplicate JSON key" in result.stderr
    assert "[2] PASS" in result.stdout


def test_news_links_are_not_mistaken_for_api_keys():
    from scripts.audit_release_replay import PATTERNS
    from Sentinel.export_replay import audit_replay_payload

    link = "https://finance.yahoo.com/articles/" + "sk-" + "hynix-stock-gains-7-12.html"
    assert audit_replay_payload(link) == []
    assert not PATTERNS["credential"].search(link)
    for body in (
        "0123456789abcdef" * 2,  # one long run
        "proj-" + "aB3_" * 12,  # broken up by separators
        "ant-api03-" + "xY9-" * 20,
    ):
        assert audit_replay_payload("key=" + "sk-" + body)
        assert PATTERNS["credential"].search("key=" + "sk-" + body)
