"""C2 contract, redaction, and offline CLI checks. No network or real deliveries."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

import httpx
import pytest

from scripts import export_live_monitor as monitor
from scripts import test_feishu_push as feishu
from scripts.probe_sources import SOURCES, HKEX_SEARCH, markdown, probe_sources
from Sentinel.schemas import Event, PushLog

from functools import cache

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "Frontend/src/site/monitor-seed.json"
PUBLIC_MONITOR = ROOT / "Frontend/public/monitor.json"
PACK = ROOT / "Data/cpi_20220913_pack"
MOCK_HOOK = "https://open.feishu.cn/open-apis/bot/v2/hook/"


@cache
def _sandbox_seed_bytes() -> bytes:
    """docker/sandbox.Dockerfile.dockerignore excludes Frontend/src/site and Frontend/public."""
    if SEED.is_file():
        return SEED.read_bytes()
    import argparse
    from datetime import date

    ns = argparse.Namespace(
        offline_pack=PACK,
        date=date(2022, 9, 13),
        sources_file=None,
        allow_real_push=False,
        push_new_high=None,
    )
    data = asyncio.run(monitor.export(ns))
    data["alerts"] = data["alerts"][:1]
    data["summary"]["total_alerts"] = len(data["alerts"])
    data["summary"]["counts_by_level"] = monitor.counts(data["alerts"])
    return json.dumps(data, ensure_ascii=False).encode("utf-8")


def load_seed() -> dict:
    return json.loads(_sandbox_seed_bytes())


def cli(tmp_path, script, *args, **env):
    return subprocess.run(
        [sys.executable, f"scripts/{script}.py", *args],
        cwd=ROOT,
        env={
            **os.environ,
            "PYTHONUTF8": "1",
            "FINGENT_ENV_FILE": str(tmp_path / "none"),
            "FEISHU_WEBHOOK_URL": "",
            "FEISHU_WEBHOOK_SECRET": "",
            "WECOM_WEBHOOK_URL": "",
            **env,
        },
        encoding="utf-8",
        capture_output=True,
        timeout=90,
    )


@pytest.mark.parametrize(
    "symbol,source,kind,region",
    [
        ("AAPL", "", "news_event", "US"),
        ("0700.HK", "", "filing_event", "HK"),
        ("", "金管局", "news_event", "HK"),
        ("", "披露易", "filing_event", "HK"),
        ("", "SFC", "filing_event", "HK"),
        ("600000.SS", "", "news_event", "CN"),
        ("000001.SZ", "", "news_event", "CN"),
        ("832982.BJ", "", "news_event", "CN"),
        ("", "东方财富", "news_event", "CN"),
        ("", "Eastmoney", "news_event", "CN"),
        ("BTC-USD", "", "news_event", "CRYPTO"),
        ("SOL-USDT", "", "news_event", "CRYPTO"),
        ("ETH", "", "news_event", "CRYPTO"),
        ("SOL", "", "crypto_event", "CRYPTO"),
        ("", "BLS", "macro_event", "MACRO"),
        ("HIBOR", "", "macro_event", "HK"),
        ("", "HKMA", "macro_event", "HK"),
        ("HK_CPI", "", "macro_event", "HK"),
        ("CN_CPI", "", "macro_event", "CN"),
        ("LPR", "", "macro_event", "CN"),
    ],
)
def test_region(symbol, source, kind, region):
    event = Event.model_construct(
        symbol=symbol, event_type=kind, event_id="x", source_name=source
    )
    assert monitor.infer_region(event) == region
    event.raw_data["region"] = "override"
    assert monitor.infer_region(event) == "override"


def test_extensions():
    alert = feishu.drill()
    event = Event.model_construct(
        event_id="x",
        event_type="suspicious_transaction",
        occurred_at=alert.created_at,
        detected_at=alert.created_at,
        raw_data={"sentiment": "bearish", "llm_reason": "reason", "private": "omitted"},
    )
    row = monitor.public_alert(event, alert, None)
    assert (
        row["is_simulated"]
        and row["sentiment"] == "bearish"
        and row["llm_reason"] == "reason"
    )
    assert "omitted" not in str(row)
    event.event_type = "news_event"
    assert not monitor.is_simulated(event)
    event.source_name = "模拟来源"
    assert monitor.is_simulated(event)
    event.source_name = ""
    event.raw_data["is_simulated"] = True
    assert monitor.is_simulated(event)


async def test_probes(monkeypatch):
    secret = "mail@example.org"
    monkeypatch.setenv("SEC_USER_AGENT", "Demo " + secret)

    def handle(request: httpx.Request):
        url = str(request.url)
        if url == SOURCES[0].url:
            return httpx.Response(200, json={"chart": {"result": [{"meta": secret}]}})
        if url == SOURCES[1].url:
            return httpx.Response(429, text=secret)
        if url == SOURCES[2].url:
            raise httpx.ReadTimeout("sk-xxxx " + secret)
        if url == SOURCES[3].url:
            assert secret in request.headers["user-agent"]
            return httpx.Response(302, headers={"location": "https://example.org"})
        if url == SOURCES[6].url:
            return httpx.Response(404)
        if url == HKEX_SEARCH:
            return httpx.Response(200, text="<html>HKEX</html>")
        return httpx.Response(200, text="<html>Access denied</html>")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        rows = await probe_sources(client)
    assert len(rows) == 10
    assert [r["status"] for r in rows[:5]] == [
        "ok",
        "degraded",
        "down",
        "degraded",
        "down",
    ]
    assert rows[6]["url"] == HKEX_SEARCH and rows[6]["status"] == "ok"
    for output in (json.dumps(rows), markdown(rows)):
        assert "@" not in output and "sk-xxxx" not in output


def test_offline_cli(tmp_path):
    path = tmp_path / "monitor.json"
    result = cli(
        tmp_path,
        "export_live_monitor",
        "--offline-pack",
        PACK,
        "--date",
        "2022-09-13",
        "--output",
        path,
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(path.read_bytes())
    monitor.audit_monitor(data)
    if PUBLIC_MONITOR.is_file():
        assert data == json.loads(PUBLIC_MONITOR.read_bytes())
    assert data["is_fallback_replay"] and data["summary"]["scanned_portfolios"] == 2
    assert len(data["sources"]) == 10 and all(
        s["latency_ms"] is None for s in data["sources"]
    )
    assert data["alerts"] and all(
        all(a["timestamps"][k] for k in ("occurred_at", "detected_at", "pushed_at"))
        for a in data["alerts"]
    )
    assert {h["relation"] for a in data["alerts"] for h in a["affected_holdings"]} == {
        "direct",
        "indirect",
    }
    monitor.audit_monitor(load_seed())


@pytest.mark.parametrize(
    "bad",
    [
        "sk-xxxx",
        MOCK_HOOK + "example",
        "a@example.org",
        "138" + "0" * 8,
        *(str(PureWindowsPath(drive, "\\", "fixture")) for drive in ("C:", "D:")),
        *(str(PurePosixPath("/", root, "fixture")) for root in ("Users", "home")),
        "192.168.1.1",
        "http://example.org",
        "ftp://example.org",
        "a%40example.org",
        "secret=abc",
    ],
)
def test_nested_privacy_gate(bad):
    data = load_seed()
    data["alerts"][0]["human_confirm_items"][0]["text"] = bad
    with pytest.raises(ValueError):
        monitor.audit_monitor(data)


def test_reject_non_sample():
    data = load_seed()
    data["alerts"][0]["affected_holdings"][0]["portfolio_id"] = "private"
    with pytest.raises(ValueError):
        monitor.audit_monitor(data)


def test_failed_export_does_not_overwrite(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "TSM.csv").write_bytes((PACK / "TSM.csv").read_bytes())
    filings = json.loads((PACK / "filings_8k.json").read_bytes())
    for row in filings["filings"]:
        row["source_url"] = MOCK_HOOK + "private"
    (pack / "filings_8k.json").write_text(json.dumps(filings))
    path = tmp_path / "keep.json"
    path.write_text("original")
    result = cli(
        tmp_path,
        "export_live_monitor",
        "--offline-pack",
        pack,
        "--date",
        "2022-09-13",
        "--output",
        path,
    )
    assert (
        result.returncode != 0
        and "Export blocked" in result.stderr
        and "hook/private" not in result.stderr
    )
    assert path.read_text() == "original"


async def test_scheduled_push(tmp_path, monkeypatch):
    # A cold sandbox cache runs the offline export in its own event loop.
    data = await asyncio.to_thread(load_seed)
    alert = feishu.drill()
    data["alerts"][0]["alert_id"] = alert.alert_id
    sent = []

    async def notify(a, **kwargs):
        sent.append(a.alert_id)
        return [
            PushLog(
                push_id="id",
                alert_id=a.alert_id,
                channel="feishu",
                risk_level="HIGH",
                sent_at=a.created_at,
                status="sent",
                title="test",
            )
        ]

    monkeypatch.setattr(monitor, "notify_alert", notify)
    state = tmp_path / "sent.json"
    data["alerts"][0]["is_simulated"] = True
    await monitor.push_new_high(data, [alert], state)
    assert not sent
    data["alerts"][0]["is_simulated"] = False
    await monitor.push_new_high(data, [alert], state)
    first = data["alerts"][0]["timestamps"].copy()
    data["alerts"][0]["timestamps"]["detected_at"] = "2027-01-01T00:00:00Z"
    await monitor.push_new_high(data, [alert], state)
    assert first == data["alerts"][0]["timestamps"]
    assert sent == [alert.alert_id] and data["alerts"][0]["push_status"] == "sent"


async def test_sandbox_seed_fallback_without_frontend(tmp_path, monkeypatch):
    for name in ("SEED", "PUBLIC_MONITOR"):
        monkeypatch.setattr(sys.modules[__name__], name, tmp_path / "absent.json")
    _sandbox_seed_bytes.cache_clear()
    try:
        fallback = await asyncio.to_thread(load_seed)
        assert len(fallback["alerts"]) == 1
        monitor.audit_monitor(fallback)
        await test_scheduled_push(tmp_path, monkeypatch)
    finally:
        _sandbox_seed_bytes.cache_clear()


def test_feishu_cli(tmp_path):
    result = cli(
        tmp_path,
        "test_feishu_push",
        "--dry-run",
        FEISHU_WEBHOOK_SECRET="test-sign-secret",
    )
    assert result.returncode == 0
    assert (
        "signature=verified" in result.stdout
        and "风险预警" in result.stdout
        and feishu.LINK in result.stdout
    )
    assert (
        "test-sign-secret" not in result.stdout + result.stderr
        and "open.feishu.cn" not in result.stdout
    )
    missing = cli(tmp_path, "test_feishu_push")
    assert missing.returncode == 2 and "FEISHU_WEBHOOK_URL" in missing.stdout
