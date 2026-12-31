"""Financial news in one place: market flashes, official statements, own feeds, own stocks.

The patrol keeps only what hits a risk word. A person also wants to know what is going on,
so everything of the last days is kept here and the few items worth a look are marked, each
with a reason that can be checked. No model is involved.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from contextlib import closing
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import urlencode

import httpx
from pydantic import BaseModel

from Sentinel import cn_feeds, rss, stock_news
from Sentinel.intelligence import fingerprint, normalized
from Sentinel.mine import NEWS_KINDS, MineStore, NewsKind
from Sentinel.news_monitor import match_risk_keywords
from Sentinel.portfolios import followed
from Sentinel.rss_watch import RssStore
from Sentinel.schemas import Event
from Sentinel.store import SentinelStore

SHANGHAI = cn_feeds.SHANGHAI
KEEP_DAYS = 7
TTL_S = 300
PAGE, MAX_PAGES = 200, 5  # one day of flashes is a little under 1000
FLASH = "东方财富 7×24"

# Topics share their names with the categories of the macro indicators.
TOPICS: dict[str, str] = {
    "利率": r"美联储|联储|加息|降息|降准|(?<![毛净])利率|LPR|HIBOR|国债收益率|议息|欧洲央行|日本央行|"
    r"\bFOMC\b|Federal Open Market|interest rate|monetary policy|discount rate",
    "通胀": r"\bCPI\b|\bPPI\b|\bPCE\b|通胀|通缩|物价|inflation",
    "就业": r"非农|失业|就业|初请|payroll|unemployment|jobless|employment",
    "流动性": r"逆回购|\bMLF\b|流动性|公开市场|资金面|外汇储备|liquidity|repo\b",
    "贸易": r"关税|出口管制|制裁|贸易战|贸易协议|tariff|sanction|export control",
}
_TOPICS = {name: re.compile(words, re.I) for name, words in TOPICS.items()}
# Shares listed in mainland China; the codes of funds and indices start differently.
_A_SHARE = re.compile(r"^(1\.6[08]|0\.(00|30))\d{4}$")


# Everything between a day ago and this time is stored. Unknown after a restart.
_covered = ""


class Headline(BaseModel):
    id: str
    source: str
    title: str
    summary: str = ""
    url: str = ""
    published_at: str  # ISO, Beijing time
    marked: bool = False  # the editors of the flash service marked it as important
    codes: list[str] = []  # Eastmoney codes such as 105.NVDA
    symbols: list[str] = []
    wanted: bool = False  # matches what the person asked a feed of their own for


def mentioned(text: str, names: dict[str, str]) -> list[str]:
    """Symbols whose name or code appears in the text."""
    hits = []
    for name, symbol in names.items():
        for word in {name, symbol}:
            if word.isascii():  # GE must not match inside "general"
                # One or two letters are ordinary words too often.
                hit = len(word) > 2 and re.search(
                    rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])",
                    text,
                    0 if word == symbol else re.I,
                )
            else:
                hit = word in text
            if hit:
                hits.append(symbol)
    return list(dict.fromkeys(hits))


def topics_of(title: str) -> list[str]:
    return [name for name, words in _TOPICS.items() if words.search(title)]


def _beijing(text: str) -> str:
    at = datetime.fromisoformat(text)
    at = at.astimezone(SHANGHAI) if at.tzinfo else at.replace(tzinfo=SHANGHAI)
    return at.isoformat(timespec="seconds")


def title_key(title: str) -> str:
    return normalized(title)


def story_key(item: dict[str, Any]) -> str:
    """Do not suppress another issuer's story or a correction in the daily digest."""
    subjects = sorted(set(item.get("symbols", [])) | set(item.get("codes", [])))
    return fingerprint(
        item["published_at"][:10],
        subjects,
        title_key(item["title"]),
        normalized(item.get("summary", "")),
        item.get("url", "") if not subjects else "",
    )


def _id(source: str, key: str) -> str:
    return "news_" + hashlib.sha256(f"{source}|{key}".encode()).hexdigest()[:20]


class NewsStore:
    """Rows without an owner are public news. Own feeds and own stocks belong to an account."""

    def __init__(self, path: Any = None) -> None:
        self.db = SentinelStore(path)
        self.db._exec(
            "CREATE TABLE IF NOT EXISTS headlines (owner TEXT NOT NULL, id TEXT NOT NULL, "
            "published_at TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY (owner, id))"
        )

    def save(self, owner: str, items: list[Headline]) -> None:
        oldest = (datetime.now(SHANGHAI) - timedelta(days=KEEP_DAYS)).isoformat()
        rows = [
            (owner, h.id, h.published_at, h.model_dump_json())
            for h in items
            if h.published_at >= oldest
        ]
        with closing(self.db._conn()) as conn, conn:
            conn.executemany(
                "INSERT OR REPLACE INTO headlines VALUES (?, ?, ?, ?)", rows
            )
            conn.execute("DELETE FROM headlines WHERE published_at < ?", (oldest,))

    def read(self, owner: str, since: str = "") -> list[Headline]:
        """Newest first. The same headline from two sources is listed once."""
        now = datetime.now(SHANGHAI).isoformat(timespec="seconds")
        rows = self.db._query(
            "SELECT payload FROM headlines WHERE owner IN ('', ?) AND published_at > ? "
            "AND published_at <= ? ORDER BY published_at DESC, id",
            (owner, since, now),
        )
        seen: dict[str, Headline] = {}
        for r in rows:
            h = Headline.model_validate_json(r["payload"])
            first = seen.setdefault(story_key(h.model_dump()), h)
            if first is not h:
                first.marked |= h.marked
                first.wanted |= h.wanted
                first.symbols = list(dict.fromkeys([*first.symbols, *h.symbols]))
        return list(seen.values())


# ───────────────────────── reading the sources ─────────────────────────
async def _flashes(store: NewsStore) -> None:
    """Pages back to the last complete visit, at most one day. Every page is kept at once:
    the service is slow at times, and the newest news is on the first page."""
    global _covered
    stop = max(_covered, (datetime.now(SHANGHAI) - timedelta(days=1)).isoformat()[:19])
    newest = end = ""
    for _ in range(MAX_PAGES):
        query = {
            "client": "web",
            "biz": "web_724",
            "fastColumn": 102,
            "sortEnd": end,
            "pageSize": PAGE,
            "req_trace": time.time_ns() // 1_000_000,
        }
        text = await _get(f"{cn_feeds.FAST}?{urlencode(query)}")
        rows = json.loads(text)["data"]["fastNewsList"]
        page = [
            Headline(
                id=_id(FLASH, str(r["code"])),
                source=FLASH,
                title=r["title"].strip(),
                summary=(r.get("summary") or "")[:600],
                url=f"https://finance.eastmoney.com/a/{r['code']}.html",
                published_at=_beijing(r["showTime"]),
                marked=r.get("titleColor") == 3,
                codes=r.get("stockList") or [],
            )
            for r in rows
            if str(r["code"]).isalnum() and r["title"].strip()
        ]
        await asyncio.to_thread(store.save, "", page)
        if page:
            newest = newest or page[0].published_at
        if not page or page[-1].published_at < stop:
            break
        end = rows[-1]["realSort"]
    _covered = newest or _covered


async def _get(url: str) -> str:
    async with httpx.AsyncClient(timeout=25.0) as client:
        response = await client.get(url)
        response.raise_for_status()
        return response.text


async def _feed(name: str, url: str) -> list[Headline]:
    feed = await rss.fetch_feed(url)
    return [
        Headline(
            id=_id(name, i.key),
            source=name,
            title=i.title,
            summary=i.summary[:600],
            url=i.url,
            published_at=_beijing(i.published_at),
        )
        for i in feed.items
    ]


async def _own_stocks(owner: str) -> list[Headline]:
    portfolios, own = await asyncio.to_thread(followed, owner, False)
    if not own:
        return []
    symbols = [h.symbol for p in portfolios for h in p.holdings]
    items, failed = await stock_news.stock_news(symbols)
    if failed and not items:
        raise ValueError("no stock news")
    return [
        Headline(
            id=i["id"],
            source="公司公告" if i["kind"] == "filing" else "Yahoo Finance",
            title=i["title"],
            summary=i["event"].get("summary", "")[:600],
            url=i["url"],
            published_at=_beijing(i["published_at"]),
            symbols=i["symbols"],
        )
        for i in items
    ]


async def refresh(owner: str = "") -> list[str]:
    """Read every source once; one that fails does not stop the others. Returns those."""
    store = NewsStore()
    failed: list[str] = []

    async def one(name: str, who: str, job: Any) -> None:
        try:
            await asyncio.to_thread(store.save, who, await job or [])
        except (rss.FeedError, httpx.HTTPError, KeyError, TypeError, ValueError):
            failed.append(name)

    async def own_feed(source: Any) -> list[Headline]:
        found = await _feed(source.name, source.url)
        for h in found:
            text = f"{h.title} {h.summary}"
            words = [w for w in source.keywords if w.casefold() in text.casefold()]
            h.wanted = source.mode == "keywords" and bool(words)
        return found

    jobs = [one(FLASH, "", _flashes(store))]
    jobs += [
        one(f["name_zh"], "", _feed(f["name_zh"], f["url"]))
        for f in rss.suggested_feeds()
    ]
    jobs += [
        one(s.name, owner, own_feed(s))
        for s in RssStore().sources(owner)
        if not s.paused and not s.receives
    ]
    if owner:
        jobs.append(one("持仓股票的新闻", owner, _own_stocks(owner)))
    await asyncio.gather(*jobs)
    return failed


class Newsroom:
    """Refreshes in the background, so that a page never waits for a slow source."""

    def __init__(self) -> None:
        self.tasks: dict[str, asyncio.Task[None]] = {}
        self.checked: dict[str, float] = {}
        self.updated_at: dict[str, str] = {}
        self.failed: dict[str, list[str]] = {}

    async def _run(self, owner: str) -> None:
        try:
            self.failed[owner] = await refresh(owner)
            self.updated_at[owner] = _beijing(datetime.now(SHANGHAI).isoformat())
        finally:
            self.checked[owner] = time.monotonic()

    def updating(self, owner: str) -> bool:
        task = self.tasks.get(owner)
        return bool(task and not task.done())

    def start(self, owner: str, force: bool = False) -> asyncio.Task[None] | None:
        """The running refresh, a new one if the last is too old, or nothing."""
        old = time.monotonic() - self.checked.get(owner, float("-inf")) > TTL_S
        if not self.updating(owner) and (force or old):
            self.tasks[owner] = asyncio.create_task(self._run(owner))
        return self.tasks[owner] if self.updating(owner) else None

    async def close(self) -> None:
        running = [t for t in self.tasks.values() if not t.done()]
        for t in running:
            t.cancel()
        await asyncio.gather(*running, return_exceptions=True)


newsroom = Newsroom()


# ───────────────────────── what matters to this person ─────────────────────────
def _names(owner: str) -> dict[str, str]:
    """Name -> symbol of the followed stocks; empty while only the samples are shown."""
    try:
        portfolios, own = followed(owner, for_risk=False)
    except Exception:  # the account database may be away; news is still worth reading
        return {}
    return {h.name: h.symbol for p in portfolios for h in p.holdings} if own else {}


def _why(h: Headline, topics: list[str]) -> str:
    if h.symbols:
        return "holding"
    if h.wanted:
        return "wanted"
    official = h.source in {f["name_zh"] for f in rss.suggested_feeds()}
    if topics and (h.marked or official):
        return "macro"
    # Marked news about one mainland company matters to its holders only.
    if h.marked and not any(_A_SHARE.match(c) for c in h.codes):
        return "marked"
    return ""


def headlines(owner: str, since: str = "") -> list[dict[str, Any]]:
    """What a page shows. `why` is empty for ordinary news."""
    names = _names(owner)
    watched = cn_feeds._watchlist(list(names.values()))
    kept = MineStore(owner)
    words = kept.topics()
    stars = {s["key"] for s in kept.stars() if s["kind"] == "news"}
    out = []
    for h in NewsStore().read(owner, since):
        # A flash about the whole market names several stocks in passing.
        stocks = [c for c in h.codes if not c.startswith("90.")]
        by_code = (
            cn_feeds._news_symbols({"stockList": stocks}, watched)[1]
            if len(stocks) == 1
            else []
        )
        h.symbols = list(
            dict.fromkeys([*h.symbols, *by_code, *mentioned(h.title, names)])
        )
        topics = topics_of(h.title)
        text = f"{h.title} {h.summary}".casefold()
        follows = [w for w in words if w.casefold() in text]
        h.wanted |= bool(follows)
        out.append(
            {
                **h.model_dump(exclude={"codes", "marked", "wanted"}),
                "topics": topics,
                "follows": follows,
                "starred": h.id in stars,
                # The title only: a risk word somewhere in the text says little.
                "risk": match_risk_keywords(h.title)[1] != "NONE",
                "why": _why(h, topics),
            }
        )
    return out


_WEIGHT = {"holding": 3.0, "wanted": 3.0, "macro": 2.0, "marked": 1.0, "": 0.0}
HALF_LIFE_H = 4


def _score(item: dict[str, Any], now: datetime) -> float:
    """Importance fades with age: after four hours policy news equals a fresh top story."""
    age = now - datetime.fromisoformat(item["published_at"])
    hours = max(age.total_seconds() / 3600, 0)
    return _WEIGHT[item["why"]] * 0.5 ** (hours / HALF_LIFE_H)


def _kinds(item: dict[str, Any]) -> set[str]:
    """Which switches show this item. A story on rates is not shown as a general story to
    somebody who switched rates off."""
    found = {"starred"} if item["starred"] else set()
    if item["why"] in ("holding", "wanted"):
        found |= {"holding"} if item["symbols"] else set()
        found |= {"wanted"} if item["why"] == "wanted" or item["follows"] else set()
    elif item["why"]:
        found |= set(item["topics"]) or {"marked"}
    return found


def key_news(
    items: list[dict[str, Any]],
    limit: int,
    now: datetime | None = None,
    show: list[NewsKind] | None = None,
) -> list[dict[str, Any]]:
    """Starred items, then followed topics and own stocks, then the rest; new ones first.
    `show` = the kinds the person wants.

    One place is kept for the rest, so that the biggest story never goes missing."""
    now = now or datetime.now(SHANGHAI)
    wanted = set(NEWS_KINDS if show is None else show)
    found = sorted(
        (i for i in items if _kinds(i) & wanted),
        key=lambda i: _score(i, now),
        reverse=True,
    )
    mine = [i for i in found if i["starred"] or i["why"] in ("holding", "wanted")]
    mine.sort(key=lambda i: i["published_at"], reverse=True)
    mine.sort(key=lambda i: not i["starred"])
    other = [i for i in found if i not in mine]
    room = limit - 1 if other and limit > 1 else limit
    return [*mine[:room], *other][:limit]


async def public_news(
    words: list[str], *, hours: int, until: str = "", wait_s: float = 0
) -> tuple[list[dict[str, Any]], list[str]]:
    """For agents: news everybody may read, never what one account follows or owns.
    Without words the most important ones. `until` = the last day that may be seen."""
    if wait_s and (task := newsroom.start("")):
        await asyncio.wait([task], timeout=wait_s)  # goes on in the background
    end = datetime.now(SHANGHAI)
    if until:
        end = datetime.fromisoformat(until + "T23:59:59").replace(tzinfo=SHANGHAI)
    since = (end - timedelta(hours=hours)).isoformat(timespec="seconds")
    last = end.isoformat(timespec="seconds")
    low = [w.casefold() for w in words]
    stored = await asyncio.to_thread(NewsStore().read, "", since)
    found = []
    for h in stored:
        text = f"{h.title} {h.summary}".casefold()
        topics = topics_of(h.title)
        if h.published_at > last or (low and not any(w in text for w in low)):
            continue
        if not low and not _why(h, topics):
            continue
        found.append(
            {
                "title": h.title,
                "summary": h.summary[:300],
                "source": h.source,
                "published_at": h.published_at,
                "url": h.url,
                "topics": topics,
            }
        )
    return found, newsroom.failed.get("", [])


def to_event(item: dict[str, Any]) -> Event:
    """Ready for a consultation."""
    words, severity = match_risk_keywords(item["title"])
    day = item["published_at"][:10]
    return Event(
        event_id=f"evt_{day.replace('-', '')}_{item['id']}",
        event_type="news_event",
        symbol=item["symbols"][0] if len(item["symbols"]) == 1 else None,
        related_symbols=item["symbols"],
        title=item["title"],
        summary=item["summary"] or item["title"],
        occurred_at=item["published_at"],
        detected_at=_beijing(datetime.now(SHANGHAI).isoformat()),
        source_name=item["source"],
        source_url=item["url"],
        raw_data={
            "trading_day": day,
            "headline": item["title"],
            "matched_keywords": words,
            "news_severity": severity,
            "triggers": [],
        },
    )
