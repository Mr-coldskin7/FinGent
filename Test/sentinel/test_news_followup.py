"""Business regressions for rolling headlines, clarifications and upstream incidents."""

from datetime import date, datetime
from unittest.mock import AsyncMock

import pytest

from Sentinel import runner
from Sentinel.detector import merge_events
from Sentinel.intelligence import Judgment
from Sentinel.news_monitor import (
    NewsItem,
    fetch_news_events,
    match_risk_keywords,
    news_item_to_event,
)
from Sentinel.news_push import PushStore
from Sentinel.newsroom import Headline, NewsStore, SHANGHAI
from Sentinel.schemas import Event
from Sentinel.store import SentinelStore

DAY = date(2026, 4, 15)


def story(key, symbol, text, hour=9, title="关于诉讼进展的公告"):
    at = f"{DAY}T{hour:02}:00:00+08:00"
    return Event(
        event_id=key,
        event_type="news_event",
        symbol=symbol,
        title=title,
        summary=text,
        occurred_at=at,
        detected_at=at,
        source_url=f"https://example.org/{key}",
    )


@pytest.fixture
def args(tmp_path, monkeypatch):
    monkeypatch.setattr(
        runner, "fetch_and_detect", AsyncMock(return_value=([], [], {}))
    )
    monkeypatch.setenv("FINGENT_SENTINEL_DB", str(tmp_path / "trial.db"))
    config = tmp_path / "sample.yaml"
    config.write_text(
        """portfolios:
  - portfolio_id: sample
    name: Sample
    holdings: [{symbol: AAA, name: First, weight: 0.1}, {symbol: BBB, name: Second, weight: 0.2}]
""",
        encoding="utf-8",
    )
    graph = tmp_path / "relations.yaml"
    graph.write_text(
        "\n".join(
            f"- {{edge_id: {a}, source_id: {a}, source_type: company, source_label: {a}, target_id: {b}, target_type: company, target_label: {b}, relation_type: supplier_of, relation_label: supplies}}"
            for a, b in [("UP", "MID"), ("MID", "BBB")]
        ),
        encoding="utf-8",
    )
    return dict(
        portfolios_path=config, relations_path=graph, target_day=DAY, dry_run_push=True
    )


async def test_namesakes_and_reprints_survive_restart(args):
    a = story("a", "AAA", "甲公司和解撤诉")
    b = story("b", "BBB", "乙公司被判赔偿并停产")
    copy = story("c", "AAA", a.summary, title=a.title + "！")
    db = SentinelStore()
    db.resolve_article(["title:2026-04-15:关于诉讼进展的公告"], "a")
    result = await runner.run_sentinel_cycle(**args, extra_events=[a, b, copy])
    assert result.new_alerts == 2
    saved = db.get_event("a")
    assert saved and saved.raw_data["merged_count"] == 2
    first = db.alert_for_event("a")
    assert first
    assert {e.url for e in first.evidence} == {a.source_url, copy.source_url}
    assert [h.symbol for h in first.affected_holdings] == ["AAA"]
    second = db.alert_for_event("b")
    assert second
    assert "AAA" in first.title and "BBB" in second.title
    assert second.risk_level == "HIGH" and b.summary in second.impact_analysis
    assert [h.symbol for h in second.affected_holdings] == ["BBB"]
    repeat = await runner.run_sentinel_cycle(**args, extra_events=[copy, b, a])
    assert repeat.new_alerts == repeat.new_events == repeat.pushed_count == 0
    # Even with no description the issuer alone can distinguish these two.
    assert len(merge_events([story("one", "AAA", ""), story("two", "BBB", "")])) == 2


async def test_legacy_edition_reused_but_changed_text_calls_model_once(args):
    old = story("rolling", "AAA", "原告已撤诉")
    update = story("rolling", "AAA", "工厂已停产", hour=10)
    db = SentinelStore()
    old.raw_data.update(judgment_source="rules", relevant=False)
    db.save_event(old)
    judge = AsyncMock(
        return_value=Judgment(
            relevant=True, risk_level="HIGH", sentiment="bearish", llm_reason="核实产能"
        )
    )
    for batch in ([update, old], [old, update]):
        await runner.run_sentinel_cycle(**args, extra_events=batch, judge_fn=judge)
    judge.assert_awaited_once()
    assert judge.await_args and judge.await_args.args[0].summary == update.summary
    assert [e.summary for e in db.list_events()] == [old.summary, update.summary]
    assert len(db.list_alerts()) == 1


@pytest.mark.parametrize(
    "text",
    [
        "公司回应：生产线没有停产，经营正常",
        "工厂澄清停产传闻，称停产消息不实",
        "公司公告：停产传闻不实",
        "Supplier denies reports of a production halt",
        "供应商已恢复生产",
    ],
)
def test_updates_still_reach_review_without_a_high_keyword_alert(text):
    assert match_risk_keywords(text)[1] == "MEDIUM"
    assert match_risk_keywords(text + "，但一笔债务违约")[1] == "HIGH"
    assert match_risk_keywords(text + "，另一工厂确认停产")[1] == "HIGH"


async def test_rolling_supplier_history_is_as_of_and_does_not_reopen_prior_decision(
    args,
):
    def update(text, hour):
        t = f"{DAY}T{hour}:00:00+08:00"
        return news_item_to_event(
            NewsItem("UP", "生产情况通报", text, "https://example.org/live", t),
            detected_at=t,
        )

    first, second, third = (
        update("工厂已停产", 10),
        update("停产传闻不实", 11),
        update("已恢复生产", 12),
    )
    assert first and second and third
    assert len(merge_events([first, second, third])) == 3
    await runner.run_sentinel_cycle(**args, extra_events=[first])
    db = SentinelStore()
    original = db.list_alerts()[0]
    assert original.risk_level == "HIGH"
    assert db.confirm_alert(original.alert_id, note="已联系采购")
    result = await runner.run_sentinel_cycle(
        **args, extra_events=[third, second, first]
    )
    assert result.new_alerts == 2
    alerts = {a.created_at: a for a in db.list_alerts()}
    denial = alerts[second.detected_at]
    assert denial.risk_level == "MEDIUM" and "待核实" in denial.impact_analysis
    assert "UP → MID → BBB → sample" in denial.impact_analysis
    assert [e.excerpt for e in denial.evidence] == [second.summary, first.summary]
    assert any(i.id == "hc_supply_update" for i in denial.human_confirm_items)
    assert [e.excerpt for e in alerts[third.detected_at].evidence] == [
        third.summary,
        first.summary,
        second.summary,
    ]
    reviewed = db.get_alert(original.alert_id)
    assert reviewed and reviewed.resolution and reviewed.resolution.note == "已联系采购"
    rerun = await runner.run_sentinel_cycle(**args, extra_events=[second, first, third])
    assert rerun.new_events == rerun.new_alerts == rerun.pushed_count == 0


async def test_recent_correction_not_starved_by_old_high_risk_items():
    async def rss(_):
        return (
            "<rss><channel>"
            + "".join(
                f"<item><title>{title}</title><pubDate>{DAY}T{hour}:00:00+08:00</pubDate></item>"
                for hour, title in enumerate(["停产", "违约", "停产传闻不实"], 10)
            )
            + "</channel></rss>"
        )

    events, failed = await fetch_news_events(
        ["UP"], target_day=DAY, fetcher=rss, detected_at=f"{DAY}T14:00:00+08:00"
    )
    assert not failed
    assert any(e.raw_data["news_severity"] == "MEDIUM" for e in events)


def test_history_excludes_private_late_and_old_reports(args):
    scope = SentinelStore()
    for owner, key, day, seen in [
        ("private", "a", 14, 14),
        ("", "b", 2, 2),
        ("", "c", 14, 16),
        ("", "d", 14, 14),
    ]:
        ev = story(key, "UP", "停产")
        ev.occurred_at = f"2026-04-{day:02}T09:00:00+08:00"
        ev.detected_at = f"2026-04-{seen:02}T09:00:00+08:00"
        ev.raw_data["production_signal"] = "disruption"
        SentinelStore(owner=owner).save_event(ev)
    assert [
        e.event_id for e in scope.prior_production_news(story("e", "UP", "复产"))
    ] == ["d"]


def test_newsroom_and_push_do_not_hide_another_issuer_or_update(args):
    store = NewsStore()
    at = datetime.now(SHANGHAI).isoformat(timespec="seconds")
    records = [
        Headline(
            id=key,
            source="Example",
            published_at=at,
            title="经营情况",
            symbols=[sym],
            summary=summary,
        )
        for key, sym, summary in [
            ("a", "AAA", "生产正常"),
            ("b", "BBB", "生产正常"),
            ("c", "BBB", "工厂停产"),
        ]
    ]
    store.save("", records)
    assert len(store.read("")) == 3
    items = [h.model_dump() for h in records]
    pushes = PushStore()
    pushes.finish("test", "sent", None, items[:1])
    assert pushes.unsent(items) == items[1:]
