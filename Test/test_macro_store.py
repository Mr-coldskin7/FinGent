"""Stored macro series: kept when sources fail, asked again only when due. No network."""

from __future__ import annotations

import asyncio
import sqlite3

import pytest

from Data.providers import macro_dashboard as md
from Data.providers import macro_store
from Data.providers.macro_sources import LiveSeries, Source


@pytest.fixture
def source(monkeypatch, tmp_path):
    """One fake source for all indicators, whose answer the test changes."""
    monkeypatch.setenv("FINGENT_MACRO_DB", str(tmp_path / "macro.db"))
    state = {"day": "2026-11-01", "value": 1.0, "fail": False, "wait": 0.0, "calls": []}

    def sources_for(feeds, spec):
        async def fetch():
            state["calls"].append(spec["id"])
            await asyncio.sleep(state["wait"])
            if state["fail"]:
                raise RuntimeError("offline")
            return [{"date": state["day"], "value": state["value"]}]

        return [Source("fake", "https://fake.example", fetch)], 10_000

    monkeypatch.setattr(md, "_sources_for", sources_for)
    md.clear_macro_cache()
    yield state
    md.clear_macro_cache()


def _later(monkeypatch, seconds: float):
    """Restart the process, with this much time gone by."""
    md.clear_macro_cache()
    real = md.time.time
    monkeypatch.setattr(md.time, "time", lambda: real() + seconds)


async def _values() -> dict[str, float | None]:
    overview = await md.get_macro_overview()
    return {i["id"]: i["value"] for i in overview["indicators"]}


async def test_numbers_survive_a_restart_and_an_outage(source, monkeypatch):
    assert (await _values())["us_nfp"] == 1.0
    source["fail"] = True
    _later(monkeypatch, 7200)
    assert set((await _values()).values()) == {1.0}


async def test_sources_are_only_asked_when_due(source, monkeypatch):
    await _values()
    source["calls"].clear()
    _later(monkeypatch, 60)
    await _values()
    assert source["calls"] == []
    _later(monkeypatch, 1200)  # daily series are due, monthly ones are not
    await _values()
    assert "us_10y" in source["calls"]
    assert not {"us_nfp", "us_cpi", "cn_cpi"} & set(source["calls"])
    source["calls"].clear()
    source["value"] = 2.0
    _later(monkeypatch, 7200)
    assert (await _values())["us_nfp"] == 2.0


async def test_a_slow_source_does_not_hold_up_stored_numbers(source, monkeypatch):
    await _values()
    source.update(value=2.0, wait=0.2)
    monkeypatch.setattr(md, "REFRESH_WAIT_SECONDS", 0.01)
    _later(monkeypatch, 7200)
    assert (await _values())["us_nfp"] == 1.0
    await asyncio.gather(*md._refreshing)
    assert (await _values())["us_nfp"] == 2.0


async def test_older_numbers_never_replace_newer_ones(source, monkeypatch):
    await _values()
    source.update(day="2026-10-01", value=9.0)
    _later(monkeypatch, 7200)
    assert (await _values())["us_nfp"] == 1.0
    assert macro_store.load()["us_nfp"].series.points[-1]["date"] == "2026-11-01"


async def test_an_unusable_database_does_not_break_the_page(
    source, monkeypatch, tmp_path
):
    (tmp_path / "bad.db").write_text("not a database" * 100)
    monkeypatch.setenv("FINGENT_MACRO_DB", str(tmp_path / "bad.db"))
    with pytest.raises(sqlite3.Error):
        macro_store.save(
            {"x": LiveSeries([{"date": "2026-11-01", "value": 1}], "", "")}
        )
    assert (await _values())["us_nfp"] == 1.0
