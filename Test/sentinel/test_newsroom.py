"""News in one place: reading, ranking, following, starring and pushing."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from Data import accounts
from routers import mine as mine_api
from routers import news as news_api
from Sentinel import news_push, newsroom
from Sentinel.mine import MineStore, Star
from Sentinel.news_push import NewsPush, PushStore, push_due
from Sentinel.newsroom import Headline, NewsStore, headlines, key_news
from Sentinel.portfolios import followed
from Sentinel.rss import FeedError
from Sentinel.rss_watch import RssStore

SHANGHAI = newsroom.SHANGHAI


@pytest.fixture(autouse=True)
def _own_db(tmp_path, monkeypatch):
    monkeypatch.setenv("FINGENT_SENTINEL_DB", str(tmp_path / "s.db"))
    for key in ("FEISHU_WEBHOOK_URL", "WECOM_WEBHOOK_URL", "FEISHU_WEBHOOK_SECRET"):
        monkeypatch.setenv(key, "")
    monkeypatch.setattr(newsroom, "_names", lambda owner: {"英伟达": "NVDA"})
    monkeypatch.setattr(newsroom, "_covered", "")

    async def no_network(owner: str = "") -> list[str]:
        return []

    monkeypatch.setattr(newsroom, "refresh", no_network)


def put(title: str, hours: float = 0.1, owner: str = "", **more: Any) -> Headline:
    at = datetime.now(SHANGHAI) - timedelta(hours=hours)
    h = Headline(
        id=newsroom._id("t", title),
        source=more.pop("source", newsroom.FLASH),
        title=title,
        url="https://x.example/1",
        published_at=at.isoformat(timespec="seconds"),
        **more,
    )
    NewsStore().save(owner, [h])
    return h


def titles(items: list[dict[str, Any]]) -> list[str]:
    return [i["title"] for i in items]


def test_each_important_item_has_a_reason_and_the_rest_has_none():
    put("英伟达发布新芯片")
    put("美联储暗示加息", marked=True)
    put("金价大涨", marked=True)
    put("某公司锁定退市", marked=True, codes=["0.002269"])
    put("某公司毛利率上升", marked=True, codes=["1.600533"])
    put("普通消息")
    put("A股收评", codes=["105.NVDA", "1.600533"])
    why = {i["title"]: i["why"] for i in headlines("")}
    assert why == {
        "英伟达发布新芯片": "holding",
        "美联储暗示加息": "macro",
        "金价大涨": "marked",
        "某公司锁定退市": "",
        "某公司毛利率上升": "",
        "普通消息": "",
        "A股收评": "",
    }


def test_followed_and_starred_come_first_then_new_before_old():
    put("美联储暗示加息", 12, marked=True)
    put("金价大涨", 0.2, marked=True)
    put("非农就业人数公布", 3)
    old = put("昨晚的普通消息", 20)
    MineStore().follow("非农")
    MineStore().star(Star(kind="news", key=old.id, title=old.title))
    items = headlines("")
    assert titles(key_news(items, 4)) == [
        "昨晚的普通消息",
        "非农就业人数公布",
        "金价大涨",  # newer beats weightier once that is half a day old
        "美联储暗示加息",
    ]
    # A long list of own items still leaves one place for the biggest other story.
    assert titles(key_news(items, 2)) == ["昨晚的普通消息", "金价大涨"]


def test_same_headline_once_and_private_rows_stay_private():
    put("同一条 新闻")
    put("同一条新闻", 1, owner="a", source="我的源")
    put("只有甲能看", owner="a")
    assert titles(headlines("a")).count("只有甲能看") == 1
    assert len(headlines("a")) == 2
    assert titles(headlines("b")) == ["同一条 新闻"]


def test_week_old_news_is_dropped():
    put("旧闻", 24 * 8)
    assert headlines("") == []


def _page(first: int, count: int, hours: float) -> str:
    at = datetime.now(SHANGHAI) - timedelta(hours=hours)
    rows = [
        {
            "code": str(first + n),
            "title": f"快讯 {first + n}",
            "showTime": at.strftime("%Y-%m-%d %H:%M:%S"),
            "realSort": str(first + n),
            "titleColor": 0,
        }
        for n in range(count)
    ]
    return json.dumps({"data": {"fastNewsList": rows}})


def test_pages_that_arrived_are_kept_and_the_gap_is_read_again(monkeypatch):
    calls: list[str] = []
    replies: list[Any] = [_page(1, 2, 1), OSError("slow")]

    async def get(url: str) -> str:
        calls.append(url)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(newsroom, "_get", get)
    with pytest.raises(OSError):
        asyncio.run(newsroom._flashes(NewsStore()))
    assert len(headlines("")) == 2
    replies[:] = [_page(1, 2, 1), _page(3, 2, 30)]
    asyncio.run(newsroom._flashes(NewsStore()))
    assert "sortEnd=2" in calls[-1]
    # Everything is covered now: one page is enough.
    replies[:] = [_page(5, 1, 0.1), _page(1, 2, 2)]
    asyncio.run(newsroom._flashes(NewsStore()))
    assert replies == []


def test_one_failing_source_is_named_and_the_others_are_kept(monkeypatch):
    monkeypatch.undo()

    async def feed(name: str, url: str) -> list[Headline]:
        if name == "坏的":
            raise FeedError("连接失败")
        return [put("好的消息")]

    async def flashes(store: NewsStore) -> None:
        return None

    monkeypatch.setattr(newsroom, "_feed", feed)
    monkeypatch.setattr(newsroom, "_flashes", flashes)
    monkeypatch.setattr(
        newsroom.rss,
        "suggested_feeds",
        lambda: [{"name_zh": "坏的", "url": "x"}, {"name_zh": "好的", "url": "y"}],
    )
    assert asyncio.run(newsroom.refresh("")) == ["坏的"]


# ───────────────────────── push ─────────────────────────
@pytest.fixture
def sent(monkeypatch):
    monkeypatch.setenv("FEISHU_WEBHOOK_URL", "https://feishu.example/hook")
    box = SimpleNamespace(texts=[], ok=True)

    async def sender(url: str, payload: dict[str, Any]) -> tuple[bool, str | None]:
        box.texts.append(payload["content"]["text"])
        return box.ok, None if box.ok else "HTTP 500"

    box.sender = sender
    return box


def _day(hour: int) -> datetime:
    return datetime.now(SHANGHAI).replace(hour=hour, minute=0, second=0, microsecond=0)


def _headline_at(title: str, at: datetime) -> dict[str, Any]:
    return {
        "id": title,
        "source": "东方财富 7×24",
        "title": title,
        "url": "https://x.example/1",
        "published_at": at.isoformat(timespec="seconds"),
        "symbols": [],
        "topics": [],
        "follows": [],
        "why": "marked",
        "starred": False,
    }


def _push(box: Any, now: datetime) -> str:
    return asyncio.run(push_due("", now, box.sender))


def test_push_is_off_until_switched_on_and_never_sends_older_news(sent, monkeypatch):
    noon = _day(12)
    items = [_headline_at("要闻", noon - timedelta(minutes=5))]
    monkeypatch.setattr(
        news_push,
        "headlines",
        lambda owner, since: [i for i in items if i["published_at"] > since],
    )
    assert _push(sent, noon) == ""
    PushStore().save(NewsPush(mode="instant"), noon)
    assert _push(sent, noon) == ""
    items.append(_headline_at("新的要闻", noon + timedelta(minutes=1)))
    assert _push(sent, noon + timedelta(minutes=2)) == "sent"
    assert "新的要闻" in sent.texts[0] and "1. [要闻] 新的要闻" in sent.texts[0]


def test_one_message_per_half_hour_no_repeats_and_quiet_at_night(sent, monkeypatch):
    items = [_headline_at("一", _day(10))]
    monkeypatch.setattr(news_push, "headlines", lambda owner, since: list(items))
    PushStore().save(NewsPush(mode="instant"), _day(9))
    assert _push(sent, _day(10)) == "sent"
    items.append(_headline_at("二", _day(10)))
    assert _push(sent, _day(10) + timedelta(minutes=20)) == ""
    assert _push(sent, _day(23)) == ""
    assert _push(sent, _day(11)) == "sent"
    assert "二" in sent.texts[1] and "] 一" not in sent.texts[1]
    assert _push(sent, _day(12)) == ""


def test_daily_goes_out_once_and_a_failure_is_tried_again(sent, monkeypatch):
    monkeypatch.setattr(
        news_push, "headlines", lambda owner, since: [_headline_at("一", _day(6))]
    )
    PushStore().save(NewsPush(mode="daily", hour=8), _day(5))
    assert _push(sent, _day(7)) == ""
    sent.ok = False
    assert _push(sent, _day(8)) == "failed"
    sent.ok = True
    assert _push(sent, _day(8)) == "sent"
    assert _push(sent, _day(9)) == ""
    assert "hook" not in json.dumps(PushStore().log())


def test_without_a_channel_the_message_is_only_recorded(monkeypatch):
    monkeypatch.setattr(
        news_push, "headlines", lambda owner, since: [_headline_at("一", _day(6))]
    )
    PushStore().save(NewsPush(mode="daily", hour=8), _day(5))
    assert asyncio.run(push_due("", _day(8))) == "dry_run"


# ───────────────────────── API ─────────────────────────
@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(news_api.router)
    app.include_router(mine_api.router)
    with TestClient(app) as c:
        yield c


def test_api_lists_follows_stars_and_makes_an_event(client):
    h = put("非农就业人数公布")
    put("普通消息")
    page = client.get("/api/v1/news").json()
    topics = {i["title"]: i["topics"] for i in page["items"]}
    assert topics == {"非农就业人数公布": ["就业"], "普通消息": []}
    assert client.put("/api/v1/mine/topics?word=非").status_code == 400
    assert client.put("/api/v1/mine/topics?word=非农").json()["topics"] == ["非农"]
    found = client.get("/api/v1/news?followed=true").json()["items"]
    assert [i["follows"] for i in found] == [["非农"]]
    event = client.get(f"/api/v1/news/{h.id}/event").json()["event"]
    assert event["title"] == h.title and event["event_type"] == "news_event"
    assert client.get("/api/v1/news/news_none/event").status_code == 404

    star = {"kind": "news", "key": h.id, "title": h.title}
    assert len(client.put("/api/v1/mine/stars", json=star).json()["stars"]) == 1
    bad = {**star, "url": "javascript:alert(1)"}
    assert client.put("/api/v1/mine/stars", json=bad).status_code == 422
    gone = client.delete("/api/v1/mine/stars", params={"kind": "news", "key": h.id})
    assert gone.json()["stars"] == []
    assert client.delete("/api/v1/mine/topics?word=非农").json()["topics"] == []


def test_api_push_settings_and_manual_send(client):
    assert client.get("/api/v1/news/push").json()["mode"] == "off"
    body = {"mode": "daily", "hour": 9}
    assert client.put("/api/v1/news/push", json=body).json()["hour"] == 9
    assert client.put("/api/v1/news/push", json={"mode": "x"}).status_code == 422
    assert client.post("/api/v1/news/push/send").status_code == 400
    put("美联储暗示加息", marked=True)
    assert client.post("/api/v1/news/push/preview").json()["count"] == 1
    assert client.post("/api/v1/news/push/send").json()["log"][0]["status"] == "dry_run"


def test_own_feed_keywords_count_as_followed(monkeypatch):
    monkeypatch.undo()
    source = RssStore().add(
        "a",
        "https://x.example/feed",
        {
            "name": "我的源",
            "mode": "keywords",
            "keywords": ["稀土"],
            "symbols": [],
            "push": False,
        },
    )

    async def feed(name: str, url: str) -> list[Headline]:
        assert url == source.url
        at = datetime.now(SHANGHAI).isoformat(timespec="seconds")
        return [Headline(id="1", source=name, title="稀土涨价", published_at=at)]

    async def nothing(*args: Any) -> list[Headline]:
        return []

    monkeypatch.setattr(newsroom, "_feed", feed)
    monkeypatch.setattr(newsroom, "_flashes", nothing)
    monkeypatch.setattr(newsroom, "_own_stocks", nothing)
    monkeypatch.setattr(newsroom.rss, "suggested_feeds", lambda: [])
    asyncio.run(newsroom.refresh("a"))
    assert [i["why"] for i in headlines("a") if i["title"] == "稀土涨价"] == ["wanted"]
    assert "稀土涨价" not in titles(headlines("b"))


def test_each_stock_is_chosen_for_the_risk_centre_on_its_own(monkeypatch):
    rows = [
        {"symbol": s, "name": s, "shares": 1.0, "price_usd": 100.0}
        for s in ("NVDA", "AAPL")
    ]
    monkeypatch.setattr(
        accounts,
        "get_accounts",
        lambda: SimpleNamespace(holdings=lambda user: rows if user else []),
    )
    MineStore("a").prefer({"risk_skip": ["AAPL"]})
    [mine] = followed("a")[0]
    # The weight is still the share of everything the person owns.
    assert [(h.symbol, h.weight) for h in mine.holdings] == [("NVDA", 0.5)]
    assert len(followed("a", for_risk=False)[0][0].holdings) == 2
    assert len(followed("b")[0][0].holdings) == 2


def test_sample_portfolios_only_with_demo_data(monkeypatch):
    monkeypatch.setattr(
        accounts, "get_accounts", lambda: SimpleNamespace(holdings=lambda user: [])
    )
    monkeypatch.setenv("FINGENT_DEMO_DATA", "")
    assert followed("a") == ([], False)
    MineStore("a").prefer({"demo_data": True})
    assert followed("a")[0]


def test_only_the_chosen_kinds_are_shown():
    put("美联储暗示加息", marked=True)
    put("金价大涨", marked=True)
    put("英伟达发布新芯片")
    items = headlines("")
    assert titles(key_news(items, 9, show=["利率"])) == ["美联储暗示加息"]
    # Rates are switched off: not shown as a general top story either.
    assert titles(key_news(items, 9, show=["marked"])) == ["金价大涨"]
    assert titles(key_news(items, 9, show=["holding"])) == ["英伟达发布新芯片"]
    assert key_news(items, 9, show=[]) == []


def test_api_keeps_the_choices(client):
    put("美联储暗示加息", marked=True)
    put("金价大涨", marked=True)
    url = "/api/v1/mine/preferences"
    client.put(url, json={"home_news": ["marked"]})
    got = client.put(url, json={"home_alerts": False}).json()["preferences"]
    assert got["home_news"] == ["marked"] and got["home_alerts"] is False
    assert client.put(url, json={"home_news": ["x"]}).status_code == 422
    shown = client.get("/api/v1/news?important=true").json()["items"]
    assert titles(shown) == ["金价大涨"]
    off = client.put("/api/v1/mine/risk-check?symbol=NVDA&on=false").json()
    assert off["preferences"]["risk_skip"] == ["NVDA"]
    on = client.put("/api/v1/mine/risk-check?symbol=NVDA&on=true").json()
    assert on["preferences"]["risk_skip"] == []
