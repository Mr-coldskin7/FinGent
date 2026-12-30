"""Following feeds: when an alert is raised, who sees it, and the HTTP API."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from routers import rss as api
from Sentinel import rss_watch
from Sentinel.news_monitor import SHANGHAI
from Sentinel.rss import Feed, FeedError, FeedItem
from Sentinel.rss_watch import RssStore, check_all, check_source
from Sentinel.runner import default_rule_analyzer
from Sentinel.store import SentinelStore


def _item(key: str, title: str, days_ago: float = 0) -> FeedItem:
    at = datetime.now(SHANGHAI) - timedelta(days=days_ago)
    return FeedItem(
        key, title, title, f"https://x.example/{key}", at.isoformat(timespec="seconds")
    )


class Site:
    """A feed whose content the test changes."""

    def __init__(self) -> None:
        self.items = [_item("old", "旧的加息新闻")]
        self.error = ""
        self.reads = 0

    async def __call__(self, url: str) -> Feed:
        self.reads += 1
        if self.error:
            raise FeedError(self.error)
        return Feed("示例", self.items)


VALUES = {
    "name": "央行",
    "mode": "keywords",
    "keywords": ["加息"],
    "symbols": ["NVDA"],
    "push": False,
}


@pytest.fixture
def db(tmp_path: Path) -> RssStore:
    return RssStore(tmp_path / "s.db")


@pytest.fixture
def pushes(monkeypatch):
    monkeypatch.setenv("FEISHU_WEBHOOK_URL", "https://feishu.example/hook")
    monkeypatch.setenv("WECOM_WEBHOOK_URL", "")
    sent: list[bool] = []

    async def sender(url, payload):
        ok = sender.ok  # type: ignore[attr-defined]
        sent.append(ok)
        return ok, None if ok else "down"

    sender.ok = True  # type: ignore[attr-defined]
    return sender, sent


async def _check(db: RssStore, site: Site, owner="u1", sender=None) -> int:
    source = db.sources(owner)[0]
    return await check_source(
        db, source, analyzer=default_rule_analyzer, fetch=site, sender=sender
    )


async def test_only_new_matching_items_raise_one_private_alert(db):
    site = Site()
    db.add("u1", "https://x.example/f", VALUES)
    assert await _check(db, site) == 0  # what was there before is only listed
    site.items = [
        _item("a", "美联储加息 25bp"),
        _item("b", "天气晴"),
        _item("c", "去年的加息", days_ago=30),
        *site.items,
    ]
    assert await _check(db, site) == 1
    assert await _check(db, site) == 0
    alerts = SentinelStore(db.db.path, owner="u1").list_alerts()
    assert [(a.symbol, a.risk_level) for a in alerts] == [("NVDA", "MEDIUM")]
    assert "美联储加息" in alerts[0].title
    assert SentinelStore(db.db.path).list_alerts() == []
    assert SentinelStore(db.db.path, owner="u2").list_alerts() == []
    rows = {i.key: alert for i, alert in db.items(db.sources("u1")[0])}
    assert rows == {"a": alerts[0].alert_id, "b": None, "c": None, "old": None}


async def test_two_accounts_with_the_same_feed_both_get_the_alert(db):
    site = Site()
    for user in ("u1", "u2"):
        db.add(user, "https://x.example/f", VALUES)
        await _check(db, site, user)
    site.items = [_item("a", "加息")]
    assert await check_all(db.db.path, analyzer=default_rule_analyzer, fetch=site) == (
        2,
        [],
    )
    for user in ("u1", "u2"):
        assert len(SentinelStore(db.db.path, owner=user).list_alerts()) == 1


async def test_a_flood_is_spread_over_several_rounds(db):
    site = Site()
    db.add("u1", "https://x.example/f", VALUES)
    await _check(db, site)
    site.items = [_item(str(n), f"加息 {n}") for n in range(13)]
    assert [await _check(db, site) for _ in range(3)] == [10, 3, 0]


async def test_levels_follow_the_words(db):
    site = Site()
    db.add("u1", "https://x.example/f", {**VALUES, "mode": "all"})
    await _check(db, site)
    site.items = [
        _item("a", "加息"),
        _item("b", "天气晴"),
        _item("c", "公司破产 bankruptcy"),
    ]
    assert await _check(db, site) == 3
    alerts = SentinelStore(db.db.path, owner="u1").list_alerts()
    assert sorted(a.risk_level for a in alerts) == ["HIGH", "LOW", "MEDIUM"]


async def test_push_only_when_asked_and_a_failed_push_is_tried_again(db, pushes):
    sender, sent = pushes
    site = Site()
    source = db.add("u1", "https://x.example/f", VALUES)
    await _check(db, site, sender=sender)
    site.items = [_item("a", "加息")]
    await _check(db, site, sender=sender)
    assert sent == []
    db.change("u1", source.id, {"push": True})
    sender.ok = False
    site.items = [_item("b", "又加息")]
    await _check(db, site, sender=sender)
    sender.ok = True
    await _check(db, site, sender=sender)
    await _check(db, site, sender=sender)
    assert sent == [False, True]


async def test_alerts_without_accounts_are_not_pushed_by_the_patrol(db):
    site = Site()
    db.add("", "https://x.example/f", VALUES)
    await _check(db, site, owner="")
    site.items = [_item("a", "加息")]
    assert await _check(db, site, owner="") == 1
    store = SentinelStore(db.db.path)
    assert len(store.list_alerts()) == 1
    assert store.list_unpushed_alerts() == []


async def test_one_broken_feed_does_not_stop_the_others(db):
    good = Site()
    for n in ("bad", "good", "paused"):
        db.add("u1", f"https://{n}.example/f", {**VALUES, "name": n})
    by_name = {s.name: s for s in db.sources("u1")}
    db.change("u1", by_name["paused"].id, {"paused": True})

    async def fetch(url: str) -> Feed:
        if "bad" in url:
            raise FeedError("网站返回错误 500")
        return await good(url)

    alerts, failed = await check_all(
        db.db.path, analyzer=default_rule_analyzer, fetch=fetch
    )
    assert (alerts, failed, good.reads) == (0, [by_name["bad"].id], 1)
    now = {s.name: s for s in db.sources("u1")}
    assert now["bad"].last_error == "网站返回错误 500"
    assert now["bad"].last_ok_at is None
    assert now["good"].last_ok_at and now["good"].last_error is None
    assert now["paused"].last_checked_at is None


async def test_a_feed_removed_during_the_check_leaves_nothing(db):
    source = db.add("u1", "https://x.example/f", VALUES)

    async def fetch(url: str) -> Feed:
        db.remove("u1", source.id)
        return Feed("", [_item("a", "加息")])

    await check_source(db, source, analyzer=default_rule_analyzer, fetch=fetch)
    assert db.known(source.id) == set()


# ───────────────────────── HTTP ─────────────────────────
@pytest.fixture
def site(monkeypatch, tmp_path) -> Site:
    monkeypatch.setenv("FINGENT_SENTINEL_DB", str(tmp_path / "s.db"))
    value = Site()
    monkeypatch.setattr(api, "fetch_feed", value)
    real = rss_watch.check_source

    async def check(*args, **kwargs):
        return await real(*args, **{"fetch": value, **kwargs})

    monkeypatch.setattr(api, "check_source", check)
    return value


@pytest.fixture
def client(site) -> TestClient:
    app = FastAPI()
    app.include_router(api.router)
    return TestClient(app)


BODY = {
    "url": "https://x.example/f",
    "mode": "keywords",
    "keywords": ["加息", "加息"],
    "symbols": ["nvda"],
}


def test_add_change_check_and_remove(client, site, monkeypatch):
    seen = client.post("/api/v1/rss/preview", json=BODY).json()
    assert (seen["title"], seen["total"], seen["matched"]) == ("示例", 1, 1)
    source = client.post("/api/v1/rss/sources", json=BODY).json()["source"]
    assert (source["name"], source["keywords"], source["symbols"]) == (
        "示例",
        ["加息"],
        ["NVDA"],
    )
    assert source["last_ok_at"] and "owner" not in source
    path = f"/api/v1/rss/sources/{source['id']}"
    assert client.post("/api/v1/rss/sources", json=BODY).status_code == 400  # twice

    assert client.post(f"{path}/check").status_code == 429  # just checked
    monkeypatch.setattr(api, "CHECK_GAP_S", 0)
    site.items = [_item("a", "再次加息")]
    assert client.post(f"{path}/check").json()["new_alerts"] == 1
    items = client.get(f"{path}/items").json()["items"]
    assert items[0]["alert_id"] and items[0]["event"]["event_type"] == "news_event"
    site.error = "网站响应太慢"
    assert client.post(f"{path}/check").json()["detail"] == "网站响应太慢"

    changed = client.patch(path, json={"paused": True, "mode": "risk"}).json()["source"]
    assert (changed["paused"], changed["mode"], changed["keywords"]) == (
        True,
        "risk",
        ["加息"],
    )
    assert (
        client.patch(path, json={"mode": "keywords", "keywords": []}).status_code == 400
    )
    assert client.delete(path).status_code == 200
    assert client.get(f"{path}/items").status_code == 404


def test_bad_input_is_refused(client, site):
    for change in (
        {"keywords": []},
        {"symbols": ["A B;"]},
        {"mode": "x"},
        {"keywords": ["x" * 41]},
    ):
        assert (
            client.post("/api/v1/rss/sources", json={**BODY, **change}).status_code
            == 422
        )
    assert (
        client.post("/api/v1/rss/sources", json={**BODY, "url": "ftp://x"}).status_code
        == 400
    )
    site.error = "这个链接不是 RSS 或 Atom"
    assert client.post("/api/v1/rss/sources", json=BODY).json()["detail"] == site.error
    assert client.get("/api/v1/rss/sources").json()["sources"] == []


def test_the_number_of_feeds_is_limited(client, monkeypatch):
    monkeypatch.setattr(rss_watch, "MAX_SOURCES", 1)
    assert client.post("/api/v1/rss/sources", json=BODY).status_code == 200
    second = client.post(
        "/api/v1/rss/sources", json={**BODY, "url": "https://y.example/"}
    )
    assert second.status_code == 400 and "最多" in second.json()["detail"]


def test_accounts_cannot_touch_each_others_feeds(client, monkeypatch):
    user = {"id": "u1"}
    monkeypatch.setattr(api, "owner", lambda: user["id"])
    path = f"/api/v1/rss/sources/{client.post('/api/v1/rss/sources', json=BODY).json()['source']['id']}"
    user["id"] = "u2"
    assert client.get("/api/v1/rss/sources").json()["sources"] == []
    assert [
        client.patch(path, json={"paused": True}).status_code,
        client.delete(path).status_code,
        client.post(f"{path}/check").status_code,
        client.get(f"{path}/items").status_code,
    ] == [404] * 4


# The sandbox image has no Frontend; the lint job of CI runs this one.
AML_DEMO = Path(__file__).resolve().parents[2] / "Frontend/src/site/aml-demo.json"


@pytest.mark.skipif(not AML_DEMO.is_file(), reason="Frontend is not here")
def test_the_website_shows_the_same_bank_case_as_the_app(monkeypatch):
    import json

    monkeypatch.syspath_prepend(str(AML_DEMO.parents[3] / "scripts"))
    sys.modules.pop("export_risk_page", None)
    from export_risk_page import aml_demo  # pyright: ignore[reportMissingImports]

    saved = AML_DEMO.read_text(encoding="utf-8")
    assert json.loads(saved) == json.loads(json.dumps(aml_demo()))
