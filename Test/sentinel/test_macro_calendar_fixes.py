"""宏观日历 Bug 修复回归测试：upcoming/released 去重隔离 + FRED units 转换与数值合理性守卫。"""

from __future__ import annotations

import math
from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from Sentinel.macro_calendar import (
    _macro_item_to_event,
    FRED_SANITY_BOUNDS,
    FRED_SERIES_UNITS,
    default_fred_latest_pair,
    default_fred_latest_value,
    detect_macro_events,
    is_sane_fred_value,
    load_macro_calendar,
)
from Sentinel.portfolios import (
    DEFAULT_PORTFOLIOS_PATH,
    DEFAULT_RELATIONS_PATH,
    load_portfolios,
    load_relations,
)
from Sentinel.runner import default_rule_analyzer
from Sentinel.schemas import RiskAlert
from Sentinel.store import SentinelStore


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeAsyncClient:
    """捕获 httpx.AsyncClient.get 请求参数并返回预设 FRED 观测值。"""

    def __init__(
        self,
        *,
        captured: list[dict[str, Any]],
        response: _FakeResponse,
        timeout: float = 10.0,
    ) -> None:
        self._captured = captured
        self._response = response
        self.timeout = timeout

    async def __aenter__(self) -> _FakeAsyncClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    async def get(
        self, url: str, params: dict[str, Any] | None = None
    ) -> _FakeResponse:
        self._captured.append({"url": url, "params": dict(params or {})})
        return self._response


def _make_alert_for_event(
    alert_id: str, event_id: str, title: str, created_at: str
) -> RiskAlert:
    return RiskAlert(
        alert_id=alert_id,
        event_id=event_id,
        symbol=None,
        title=title,
        risk_level="MEDIUM",
        confidence=0.75,
        created_at=created_at,
    )


# ─────────────────── Bug 1：upcoming 不阻塞 released 入库与预警 ───────────────────
@pytest.mark.asyncio
async def test_cpi_upcoming_and_released_have_distinct_ids_and_both_persist(
    tmp_path: Path,
) -> None:
    store = SentinelStore(tmp_path / "macro_cpi.db")

    # 1. 公布前 2 天（2027-01-11）检测到 2027-01-13 CPI 的 upcoming 预告
    upcoming_events = await detect_macro_events(
        target_day=date(2027, 1, 11),
        lookback_days=0,
        upcoming_days=2,
        include_upcoming=True,
        detected_at="2027-01-11T09:00:00+08:00",
    )
    assert len(upcoming_events) == 1
    up_ev = upcoming_events[0]
    assert up_ev.event_id == "evt_20270113_US_CPI_upcoming"
    assert up_ev.raw_data["phase"] == "upcoming"
    assert up_ev.raw_data["actual"] is None
    # upcoming 事件的 detected_at 保持在未来发布时刻之前，不被强行拉齐
    assert datetime.fromisoformat(up_ev.detected_at) < datetime.fromisoformat(
        up_ev.occurred_at
    )

    # 2. 公布当天（2027-01-13）检测到 released 事件并补全实际值
    async def fake_cpi_fred(series_id: str) -> float | None:
        return 3.1 if series_id == "CPIAUCSL" else None

    released_events = await detect_macro_events(
        target_day=date(2027, 1, 13),
        lookback_days=0,
        upcoming_days=2,
        include_upcoming=True,
        detected_at="2027-01-13T21:35:00+08:00",
        fred_fetcher=fake_cpi_fred,
    )
    assert len(released_events) == 1
    rel_ev = released_events[0]
    assert rel_ev.event_id == "evt_20270113_US_CPI"
    assert rel_ev.raw_data["phase"] == "released"
    assert rel_ev.raw_data["actual"] == 3.1
    assert datetime.fromisoformat(rel_ev.detected_at) >= datetime.fromisoformat(
        rel_ev.occurred_at
    )

    # 3. 两者 event_id 互不冲突，顺序写入 SentinelStore 均成功，且互不阻塞
    assert up_ev.event_id != rel_ev.event_id
    assert store.save_event(up_ev) is True
    assert store.save_event(rel_ev) is True
    # 幂等去重仍对各自 phase 生效
    assert store.save_event(up_ev) is False
    assert store.save_event(rel_ev) is False

    stored_up = store.get_event(up_ev.event_id)
    stored_rel = store.get_event(rel_ev.event_id)
    assert stored_up is not None and stored_up.raw_data["phase"] == "upcoming"
    assert stored_rel is not None and stored_rel.raw_data["phase"] == "released"
    assert stored_rel.raw_data["actual"] == 3.1

    # 4. 两个事件分别可以生成并持久化独立预警，各自关联到对应事件
    up_alert = _make_alert_for_event(
        "alt_20270113_CPI_upcoming", up_ev.event_id, up_ev.title, up_ev.detected_at
    )
    rel_alert = _make_alert_for_event(
        "alt_20270113_CPI_001", rel_ev.event_id, rel_ev.title, rel_ev.detected_at
    )
    assert store.save_alert(up_alert) is True
    assert store.save_alert(rel_alert) is True
    assert len(store.list_alerts()) == 2
    detail_up = store.get_alert_detail(up_alert.alert_id)
    detail_rel = store.get_alert_detail(rel_alert.alert_id)
    assert detail_up is not None and detail_up["event"].event_id == up_ev.event_id
    assert detail_rel is not None and detail_rel["event"].event_id == rel_ev.event_id


@pytest.mark.asyncio
async def test_nfp_upcoming_and_released_have_distinct_ids_and_both_persist(
    tmp_path: Path,
) -> None:
    store = SentinelStore(tmp_path / "macro_nfp.db")

    # 2027-01-06 预告 2027-01-08 非农
    upcoming_events = await detect_macro_events(
        target_day=date(2027, 1, 6),
        lookback_days=0,
        upcoming_days=2,
        include_upcoming=True,
        detected_at="2027-01-06T10:00:00+08:00",
    )
    assert len(upcoming_events) == 1
    up_ev = upcoming_events[0]
    assert up_ev.event_id == "evt_20270108_US_NFP_upcoming"
    assert up_ev.raw_data["phase"] == "upcoming"
    assert up_ev.raw_data["actual"] is None

    # 2027-01-08 公布日非农（即便传入早于公布时刻的 detected_at，released 也会保证 detected_at >= occurred_at）
    async def fake_nfp_fred(series_id: str) -> float | None:
        return 227.0 if series_id == "PAYEMS" else None

    released_events = await detect_macro_events(
        target_day=date(2027, 1, 8),
        lookback_days=0,
        upcoming_days=2,
        include_upcoming=True,
        detected_at="2027-01-08T12:00:00+08:00",
        fred_fetcher=fake_nfp_fred,
    )
    assert len(released_events) == 1
    rel_ev = released_events[0]
    assert rel_ev.event_id == "evt_20270108_US_NFP"
    assert rel_ev.raw_data["phase"] == "released"
    assert rel_ev.raw_data["actual"] == 227.0
    assert datetime.fromisoformat(rel_ev.detected_at) >= datetime.fromisoformat(
        rel_ev.occurred_at
    )

    assert up_ev.event_id != rel_ev.event_id
    assert store.save_event(up_ev) is True
    assert store.save_event(rel_ev) is True

    up_alert = _make_alert_for_event(
        "alt_20270108_NFP_upcoming", up_ev.event_id, up_ev.title, up_ev.detected_at
    )
    rel_alert = _make_alert_for_event(
        "alt_20270108_NFP_001", rel_ev.event_id, rel_ev.title, rel_ev.detected_at
    )
    assert store.save_alert(up_alert) is True
    assert store.save_alert(rel_alert) is True
    assert len(store.list_events()) == 2
    assert len(store.list_alerts()) == 2


# ─────────────────── Bug 2：FRED units 映射与 API 参数校验 ───────────────────
def test_fred_units_mapping_constants() -> None:
    assert FRED_SERIES_UNITS["CPIAUCSL"] == "pc1"
    assert FRED_SERIES_UNITS["CPILFESL"] == "pc1"
    assert FRED_SERIES_UNITS["PAYEMS"] == "chg"
    for rate_series in ("FEDFUNDS", "DFEDTARU", "UNRATE", "DGS10", "DGS2"):
        assert FRED_SERIES_UNITS[rate_series] == "lin"
        assert rate_series in FRED_SANITY_BOUNDS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("series_id", "expected_units", "raw_obs", "expected_val"),
    [
        ("CPIAUCSL", "pc1", [{"value": "."}, {"value": "3.146"}], 3.15),
        ("CPILFESL", "pc1", [{"value": "3.784"}], 3.78),
        ("PAYEMS", "chg", [{"value": "227.4"}], 227.4),
        ("DFEDTARU", "lin", [{"value": "4.50"}], 4.5),
        ("UNRATE", "lin", [{"value": "4.10"}], 4.1),
        ("DGS10", "lin", [{"value": "4.285"}], 4.29),
        ("UNKNOWN_SERIES", "lin", [{"value": "12.345"}], 12.35),
    ],
)
async def test_default_fred_latest_value_sends_expected_units_and_parses(
    monkeypatch: pytest.MonkeyPatch,
    series_id: str,
    expected_units: str,
    raw_obs: list[dict[str, str]],
    expected_val: float,
) -> None:
    monkeypatch.setenv("FRED_API_KEY", "test-fred-key")
    captured: list[dict[str, Any]] = []
    resp = _FakeResponse(200, {"observations": raw_obs})

    def client_factory(*, timeout: float = 10.0) -> _FakeAsyncClient:
        return _FakeAsyncClient(captured=captured, response=resp, timeout=timeout)

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)

    value = await default_fred_latest_value(series_id)
    assert value == expected_val
    assert len(captured) == 1
    assert captured[0]["params"]["series_id"] == series_id
    assert captured[0]["params"]["units"] == expected_units
    assert captured[0]["params"]["sort_order"] == "desc"


@pytest.mark.asyncio
async def test_default_fred_latest_pair_returns_actual_and_previous(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FRED_API_KEY", "test-fred-key")
    captured: list[dict[str, Any]] = []
    resp = _FakeResponse(
        200,
        {
            "observations": [
                {"date": "2027-01-01", "value": "."},
                {"date": "2026-12-01", "value": "3.146"},
                {"date": "2026-11-01", "value": "2.954"},
            ]
        },
    )

    def client_factory(*, timeout: float = 10.0) -> _FakeAsyncClient:
        return _FakeAsyncClient(captured=captured, response=resp, timeout=timeout)

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)

    actual, previous = await default_fred_latest_pair("CPIAUCSL")
    assert actual == 3.15
    assert previous == 2.95
    assert captured[0]["params"]["units"] == "pc1"


@pytest.mark.asyncio
async def test_default_fred_latest_pair_without_api_key_returns_none_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    assert await default_fred_latest_pair("CPIAUCSL") == (None, None)
    assert await default_fred_latest_value("CPIAUCSL") is None


# ─────────────────── Bug 2：合理性守卫拦截未转换原始指数/总量 ───────────────────
def test_is_sane_fred_value_bounds() -> None:
    # CPI：拒绝原始指数 315.6，接受合理 YoY 3.1
    assert is_sane_fred_value("CPIAUCSL", 315.6) is False
    assert is_sane_fred_value("CPIAUCSL", 3.1) is True
    assert is_sane_fred_value("CPIAUCSL", -2.5) is True
    assert is_sane_fred_value("CPILFESL", 320.0) is False
    assert is_sane_fred_value("CPILFESL", 3.8) is True

    # NFP：拒绝原始就业总人口 159000，接受合理月变动 227.0（及疫情级极端冲击）
    assert is_sane_fred_value("PAYEMS", 159000.0) is False
    assert is_sane_fred_value("PAYEMS", 227.0) is True
    assert is_sane_fred_value("PAYEMS", -20500.0) is True

    # 利率 / 失业率 / 美债收益率
    assert is_sane_fred_value("DFEDTARU", 4.5) is True
    assert is_sane_fred_value("DFEDTARU", -1.0) is False
    assert is_sane_fred_value("UNRATE", 4.2) is True
    assert is_sane_fred_value("UNRATE", 40.0) is False

    # 非有限浮点值必须被拒绝
    assert is_sane_fred_value("CPIAUCSL", math.nan) is False
    assert is_sane_fred_value("PAYEMS", math.inf) is False


@pytest.mark.asyncio
async def test_default_fred_latest_value_rejects_insane_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FRED_API_KEY", "test-fred-key")

    for series_id, bad_val in [("CPIAUCSL", "315.6"), ("PAYEMS", "159000")]:
        captured: list[dict[str, Any]] = []
        resp = _FakeResponse(200, {"observations": [{"value": bad_val}]})

        def client_factory(
            *,
            timeout: float = 10.0,
            _captured: list[dict[str, Any]] = captured,
            _resp: _FakeResponse = resp,
        ) -> _FakeAsyncClient:
            return _FakeAsyncClient(captured=_captured, response=_resp, timeout=timeout)

        monkeypatch.setattr(httpx, "AsyncClient", client_factory)
        assert await default_fred_latest_value(series_id) is None
        assert await default_fred_latest_pair(series_id) == (None, None)


@pytest.mark.asyncio
async def test_detect_macro_events_rejects_insane_custom_fetcher_and_accepts_sane() -> (
    None
):
    # 模拟未做 units 转换的脏 fetcher（返回原始指数 315.6 与就业总量 159000）
    async def broken_fred(series_id: str) -> float | None:
        if series_id == "CPIAUCSL":
            return 315.6
        if series_id == "PAYEMS":
            return 159000.0
        return None

    cpi_bad = await detect_macro_events(
        target_day=date(2027, 1, 13),
        lookback_days=0,
        include_upcoming=False,
        fred_fetcher=broken_fred,
    )
    assert len(cpi_bad) == 1
    assert cpi_bad[0].raw_data["actual"] is None
    assert "315.6" not in cpi_bad[0].summary

    nfp_bad = await detect_macro_events(
        target_day=date(2027, 1, 8),
        lookback_days=0,
        include_upcoming=False,
        fred_fetcher=broken_fred,
    )
    assert len(nfp_bad) == 1
    assert nfp_bad[0].raw_data["actual"] is None
    assert "159000" not in nfp_bad[0].summary

    # 合理 fetcher 正常回填 actual
    async def sane_fred(series_id: str) -> float | None:
        if series_id == "CPIAUCSL":
            return 3.1
        if series_id == "PAYEMS":
            return 227.0
        return None

    cpi_ok = await detect_macro_events(
        target_day=date(2027, 1, 13),
        lookback_days=0,
        include_upcoming=False,
        fred_fetcher=sane_fred,
    )
    assert len(cpi_ok) == 1
    assert cpi_ok[0].raw_data["actual"] == 3.1
    assert "3.1%" in cpi_ok[0].summary

    nfp_ok = await detect_macro_events(
        target_day=date(2027, 1, 8),
        lookback_days=0,
        include_upcoming=False,
        fred_fetcher=sane_fred,
    )
    assert len(nfp_ok) == 1
    assert nfp_ok[0].raw_data["actual"] == 227.0
    assert "227.0千人" in nfp_ok[0].summary


async def test_release_alert_is_not_dropped_after_the_reminder(tmp_path: Path) -> None:
    """Both phases must reach save_alert, not only save_event."""
    item = load_macro_calendar()[0]
    portfolios = load_portfolios(DEFAULT_PORTFOLIOS_PATH)
    relations = load_relations(DEFAULT_RELATIONS_PATH)
    store = SentinelStore(tmp_path / "sentinel.db")
    for phase in ("upcoming", "released"):
        event = _macro_item_to_event(
            item, phase=phase, detected_at="2030-01-01T09:00:00+08:00"
        )
        alert = await default_rule_analyzer(event, portfolios, relations)
        assert store.save_event(event), phase
        assert store.save_alert(alert), phase
