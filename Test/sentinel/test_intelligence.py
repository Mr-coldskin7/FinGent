"""Offline end-to-end checks for the sentinel's live path, without a webhook or model key."""

import json
import os
import sqlite3
from datetime import datetime
from types import SimpleNamespace
from typing import get_args
from unittest.mock import AsyncMock

import pytest

from Risk.schemas import MarketEvent
from Sentinel import runner
from Sentinel.intelligence import Judgment, build_judge
from Sentinel.news_monitor import fetch_news_events
from Sentinel.regulatory import PRESS
from Sentinel.schemas import Event, EventType
from Sentinel.store import SentinelStore

NOW = datetime.fromisoformat("2026-04-15T15:00:00+08:00")
PUB = "2026-04-15T14:15:00+08:00"
YES = Judgment(
    relevant=True,
    sentiment="bearish",
    risk_level="HIGH",
    llm_reason="供应商停产可能影响交付，需尽快核查。",
)
NO = Judgment(
    relevant=False,
    sentiment="neutral",
    risk_level="LOW",
    llm_reason="未涉及监控标的或行业。",
)


def news(
    key="a", sym="NVDA", title="供应商调整计划", url="https://news.example/a"
) -> Event:
    return Event(
        event_id=key,
        event_type="news_event",
        title=title,
        symbol=sym,
        source_url=url,
        occurred_at=PUB,
        detected_at=NOW.isoformat(),
    )


@pytest.fixture
def setup(tmp_path, monkeypatch):
    config = tmp_path / "portfolios.yaml"
    config.write_text(
        """portfolios:
  - portfolio_id: sample
    name: Sample
    holdings:
      - {symbol: NVDA, name: NVIDIA, weight: 0.1}
      - {symbol: BTC-USD, name: Bitcoin, weight: 0.05}
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("FEISHU_WEBHOOK_URL", "")
    monkeypatch.setenv("WECOM_WEBHOOK_URL", "")
    monkeypatch.setattr(
        runner, "fetch_and_detect", AsyncMock(return_value=([], [], {}))
    )
    return dict(
        portfolios_path=config, now_utc=NOW, store=SentinelStore(tmp_path / "events.db")
    )


async def test_persistent_screening_and_first_observation(setup, monkeypatch):
    judge = AsyncMock(side_effect=[YES, NO])
    brain = AsyncMock(wraps=runner.default_rule_analyzer)
    sender = AsyncMock(return_value=(True, None))
    monkeypatch.setenv("FEISHU_WEBHOOK_URL", "https://hooks.example/test")
    first = news()
    second = news("b", "AMD", "交付时间调整", first.source_url + "?utm_source=rss")
    # A third ticker belongs here only with evidence of a common article.
    third = news("c", "AAPL", "供应商调整计划！", first.source_url + "?utm_medium=feed")
    unrelated = news("d", "MSFT", "活动日程", "https://news.example/d")
    setup.update(judge_fn=judge, brain_fn=brain, sender=sender)
    report = await runner.run_sentinel_cycle(
        **setup, extra_events=[first, second, third, third, unrelated]
    )
    assert (report.detected_events, report.new_alerts, report.pushed_count) == (2, 1, 1)
    db = SentinelStore(setup["store"].path)
    setup["store"] = db
    second.detected_at = "2026-04-15T15:10:00+08:00"
    repeat = await runner.run_sentinel_cycle(**setup, extra_events=[second, unrelated])
    assert repeat.new_events == repeat.new_alerts == repeat.pushed_count == 0
    assert judge.await_count == 2 and brain.await_count == sender.await_count == 1
    event = db.get_event("a")
    assert event and event.raw_data["merged_count"] == 3
    assert event.raw_data["sentiment"] == "bearish"
    assert set(event.related_symbols) == {"NVDA", "AMD", "AAPL"}
    assert event.occurred_at == PUB and event.detected_at == NOW.isoformat()
    (alert,) = db.list_alerts()
    assert alert.risk_level == "HIGH" and YES.llm_reason in alert.impact_analysis
    (log,) = db.list_push_logs(alert.alert_id)
    assert log.status == "sent" and datetime.fromisoformat(log.sent_at).tzinfo
    ignored = db.get_event("d")
    assert ignored and ignored.raw_data["relevant"] is False
    assert not first.raw_data  # injection must not mutate caller-owned objects


async def test_unfiltered_rss_and_partial_failures(setup):
    fetched = []

    async def rss(s):
        fetched.append(s)
        if s != "NVDA":
            return "<rss><channel /></rss>"
        return f"<rss><channel><item><title>Production plan updated</title><pubDate>{PUB}</pubDate></item></channel></rss>"

    async def regulator(url):
        if url == PRESS["sfc"]:
            raise TimeoutError("private diagnostic")
        if url == PRESS["hkma"]:
            return '{"header":{"success":true},"result":{"records":[]}}'
        if url == PRESS["sec_press"]:
            return "<rss><channel /></rss>"
        return '{"newsInfoLst":[]}'

    judge = AsyncMock(return_value=YES)
    report = await runner.run_sentinel_cycle(
        **setup,
        enable_regulatory=True,
        regulatory_fetcher=regulator,
        enable_news=True,
        rss_fetcher=rss,
        judge_fn=judge,
        dry_run_push=True,
    )
    assert "NVDA" in fetched and judge.await_count == 1
    db = setup["store"]
    (alert,) = db.list_alerts()
    (holding,) = alert.affected_holdings
    assert holding.relation == "direct" and holding.symbol == "NVDA"
    assert db.list_runs()[0]["failed_sources"] == report.failed_sources
    assert report.failed_sources[0]["source_id"] == "sfc"
    assert "private diagnostic" not in str(report.failed_sources)


async def test_recovery_reuses_judgment_after_crash(setup):
    judge = AsyncMock(return_value=YES)
    with pytest.raises(RuntimeError):
        await runner.run_sentinel_cycle(
            **setup,
            judge_fn=judge,
            extra_events=[news()],
            brain_fn=AsyncMock(side_effect=RuntimeError("stop")),
        )
    brain = AsyncMock(wraps=runner.default_rule_analyzer)
    report = await runner.run_sentinel_cycle(
        **setup, judge_fn=judge, brain_fn=brain, extra_events=[news()]
    )
    assert report.recovered_runs == 1 and judge.await_count == brain.await_count == 1
    assert len(setup["store"].list_alerts()) == 1


async def test_invalid_llm_response_reports_rules_once(setup):
    judge = AsyncMock(return_value={"relevant": "false"})
    ev = news(title="工厂停产")
    report = await runner.run_sentinel_cycle(**setup, judge_fn=judge, extra_events=[ev])
    db = setup["store"]
    assert report.failed_sources[0]["source_id"] == "llm"
    assert db.list_runs()[0]["failed_sources"] == report.failed_sources
    saved = db.get_event("a")
    assert (
        saved.raw_data["judgment_source"] == "rules"
        and "llm_reason" not in saved.raw_data
    )
    assert db.list_alerts()[0].risk_level == "HIGH"
    await runner.run_sentinel_cycle(**setup, judge_fn=judge, extra_events=[ev])
    assert judge.await_count == 1


async def test_model_adapter_excludes_private_metadata(monkeypatch):
    model = AsyncMock()
    model.ainvoke.return_value = SimpleNamespace(content=YES.model_dump_json())
    monkeypatch.setattr("LLM.llm.create_chat_model", lambda **kwargs: model)
    ev = news()
    ev.raw_data["account"] = "omit-me"
    assert await build_judge()(ev, ["NVDA"]) == YES
    payload = json.loads(model.ainvoke.await_args.args[0][1][1])
    assert payload["watchlist"] == ["NVDA"] and "omit-me" not in str(payload)


async def test_market_snapshots_and_isolation(setup, monkeypatch):
    daily = AsyncMock(return_value=([], ["NVDA"], {}))
    monkeypatch.setattr(runner, "fetch_and_detect", daily)
    sec = AsyncMock(return_value=None)

    async def market(url):
        if "premiumIndex" in url:
            raise ConnectionError("private diagnostic")
        ts = int(NOW.timestamp())
        p = 0.994 if "USDTUSD" in url else 1
        return {"result": {"pair": [[ts - 300, 1, 1, 1, p], [ts, 1, 1, 1, 1]]}}

    report = await runner.run_sentinel_cycle(
        **setup,
        enable_crypto=True,
        market_fetcher=market,
        enable_8k=True,
        sec_fetcher=sec,
        enable_news=True,
        rss_fetcher=AsyncMock(return_value=None),
    )
    assert daily.await_args is not None
    assert sec.await_count == 1 and daily.await_args.args[0] == ["NVDA"]
    assert len(report.market_quotes) == 4
    assert {f["source_id"] for f in report.failed_sources} == {
        "daily:NVDA",
        "sec_8k:NVDA",
        "yahoo_rss:NVDA",
        "yahoo_rss:BTC-USD",
        "binance:BTC-USD",
        "binance:ETH-USD",
    }
    db = setup["store"]
    assert db.list_runs()[0]["market_quotes"] == report.market_quotes
    (ev,) = db.list_events()
    assert ev.event_type == "crypto_event" and ev.raw_data["region"] == "CRYPTO"
    assert db.list_alerts()[0].risk_level == "HIGH"


async def test_rss_no_fake_or_future_observations():
    items = "".join(
        f"<item><title>News {i}</title><pubDate>{stamp}</pubDate></item>"
        for i, stamp in enumerate(
            [PUB, PUB, PUB, "invalid", "2026-04-15T15:01:00+08:00"]
        )
    )
    events, failed = await fetch_news_events(
        ["ABC"],
        fetcher=AsyncMock(return_value=f"<rss><channel>{items}</channel></rss>"),
        target_day=NOW.date(),
        detected_at=NOW.isoformat(),
        include_unmatched=True,
    )
    assert len(events) == 3 and failed == ["ABC"]
    assert all(e.occurred_at == PUB for e in events)


def test_six_event_types_and_simulation_badge():
    assert len(get_args(EventType)) == 6
    for kind in get_args(EventType):
        event = Event.model_validate({**news().model_dump(), "event_type": kind})
        assert MarketEvent.model_validate(event.model_dump()).event_type == kind
        if kind == "suspicious_transaction":
            assert event.raw_data["is_simulated"] is True


def test_cli_preserves_environment_and_opts_into_models_only_explicitly(
    tmp_path, monkeypatch
):
    path = tmp_path / "config.env"
    path.write_text(
        "FEISHU_WEBHOOK_URL=from-file\nSENTINEL_TEST_FLAG=yes", encoding="utf-8"
    )
    monkeypatch.setattr(runner, "ENV_FILE", str(path))
    monkeypatch.setenv("FEISHU_WEBHOOK_URL", "from-shell")
    monkeypatch.setenv("SENTINEL_TEST_FLAG", "")
    monkeypatch.delenv("SENTINEL_TEST_FLAG")
    run = AsyncMock(
        return_value=runner.SentinelCycleReport("test", "live", 0, 0, 0, 0, 0)
    )
    monkeypatch.setattr(runner, "run_sentinel_cycle", run)
    runner.main(["--once", "--enable-all", "--dry-run-push"])
    assert (
        os.environ["FEISHU_WEBHOOK_URL"] == "from-shell"
        and os.environ["SENTINEL_TEST_FLAG"] == "yes"
    )
    assert run.await_args is not None
    kwargs = run.await_args.kwargs
    assert kwargs["judge_fn"] is None and not kwargs["enable_aml_demo"]
    assert all(
        kwargs["enable_" + k] for k in ("crypto", "intraday", "regulatory", "cn")
    )


def test_store_upgrades_prior_runs(tmp_path):
    path = tmp_path / "runs.db"
    db = SentinelStore(path)
    db.start_run("before", mode="live")
    with sqlite3.connect(path) as conn:
        for column in ("failed_sources", "market_quotes"):
            conn.execute(f"ALTER TABLE sentinel_runs DROP COLUMN {column}")
    new = SentinelStore(path)
    assert (
        new.list_runs()[0]["market_quotes"]
        == new.list_runs()[0]["failed_sources"]
        == []
    )


def test_crypto_day_uses_utc():
    event = MarketEvent.model_validate(
        dict(event_id="spot", symbol="BTC-USD", occurred_at="2026-04-15T01:00:00Z")
    )
    assert str(event.day()) == "2026-04-15"


def test_event_and_article_keys_are_owner_scoped(tmp_path):
    path = tmp_path / "private.db"
    private = SentinelStore(path, owner="local-a")
    public = SentinelStore(path)
    private.save_event(news())
    assert public.get_event("a") is None
    assert private.resolve_article(["url:example"], "a") == "a"
    assert public.resolve_article(["url:example"], "b") == "b"


async def test_aml_demo_preserves_review_items_and_does_not_notify(setup, monkeypatch):
    from Sentinel.suspicious_tx import detect_suspicious_events

    monkeypatch.setenv("FEISHU_WEBHOOK_URL", "https://hooks.example/test")
    sender = AsyncMock(return_value=(True, None))
    brain = AsyncMock()
    expected = {e["event_id"]: e for e in detect_suspicious_events()}
    for index in range(2):
        report = await runner.run_sentinel_cycle(
            **setup, enable_aml_demo=True, brain_fn=brain, sender=sender
        )
        assert report.new_alerts == (len(expected) if index == 0 else 0)
    db = setup["store"]
    assert len(expected) >= 3 and len(db.list_events()) == len(expected)
    for alert in db.list_alerts():
        event = db.get_event(alert.event_id)
        assert event.raw_data["is_simulated"] and event.raw_data["region"] == "HK"
        assert alert.risk_level == event.raw_data["risk_level"]
        assert alert.action_recommendations == event.raw_data["action_recommendations"]
        assert [item.id for item in alert.human_confirm_items] == [
            i["id"] for i in event.raw_data["human_confirm_items"]
        ]
        assert not alert.agent_votes
    assert db.list_push_logs() and all(
        log.status == "dry_run" for log in db.list_push_logs()
    )
    brain.assert_not_awaited()
    sender.assert_not_awaited()


def test_upcoming_with_source_id_does_not_collide_with_release():
    ev = news()
    ev.event_type = "macro_event"
    ev.raw_data = {"phase": "upcoming", "source_id": "macro"}
    reminder = runner.deterministic_alert_id(ev)
    ev.raw_data["phase"] = "released"
    assert reminder.endswith("_upcoming") and reminder != runner.deterministic_alert_id(
        ev
    )


@pytest.mark.parametrize(
    "bad", [TimeoutError("private connection data"), {"filings": {}}]
)
async def test_edgar_failure_reported_without_network_details(setup, bad):
    async def fetch(cik):
        if isinstance(bad, Exception):
            raise bad
        return bad

    report = await runner.run_sentinel_cycle(
        **setup, enable_8k=True, sec_fetcher=fetch, dry_run_push=True
    )
    assert report.failed_sources == [
        {
            "source_id": "sec_8k:NVDA",
            "status": "failed",
            "error": "fetch_or_parse_failed",
        }
    ]
