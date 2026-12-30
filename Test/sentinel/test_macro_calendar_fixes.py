"""宏观日历 Bug 修复回归测试：三阶段去重隔离、防提前抢跑、陈旧 FRED 观测拦截、免 Key CSV 回退与日历事实校验。"""

from __future__ import annotations

import math
from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from Sentinel.macro_calendar import (
    FRED_GRAPH_CSV_URL,
    FRED_OBSERVATIONS_URL,
    FRED_SANITY_BOUNDS,
    FRED_SERIES_UNITS,
    _macro_item_to_event,
    default_fred_for_release,
    default_fred_latest_pair,
    default_fred_latest_value,
    detect_macro_events,
    is_sane_fred_value,
    load_macro_calendar,
    min_fred_obs_date_for_release,
)
from Sentinel.portfolios import (
    DEFAULT_PORTFOLIOS_PATH,
    DEFAULT_RELATIONS_PATH,
    load_portfolios,
    load_relations,
)
from Sentinel.runner import default_rule_analyzer, deterministic_alert_id
from Sentinel.schemas import RiskAlert
from Sentinel.store import SentinelStore


class _FakeResponse:
    def __init__(
        self,
        status_code: int,
        payload: dict[str, Any] | None = None,
        *,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeAsyncClient:
    """捕获 httpx.AsyncClient.get 请求参数并返回预设 FRED JSON 或 CSV 响应。"""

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


# ─────────────── Bug 1：upcoming / pending_actual / released 三阶段互不阻塞 ───────────────
@pytest.mark.asyncio
async def test_cpi_upcoming_pending_and_released_have_distinct_ids_and_all_persist(
    tmp_path: Path,
) -> None:
    store = SentinelStore(tmp_path / "macro_cpi.db")
    portfolios = load_portfolios(DEFAULT_PORTFOLIOS_PATH)
    relations = load_relations(DEFAULT_RELATIONS_PATH)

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
    assert datetime.fromisoformat(up_ev.detected_at) < datetime.fromisoformat(
        up_ev.occurred_at
    )

    # 2. 公布时刻已到（2027-01-13T21:31+08:00）但 FRED 尚未产出实际值：进入 pending_actual
    async def empty_cpi_fred(series_id: str) -> float | None:
        return None

    pending_events = await detect_macro_events(
        target_day=date(2027, 1, 13),
        lookback_days=0,
        upcoming_days=2,
        include_upcoming=True,
        detected_at="2027-01-13T21:31:00+08:00",
        fred_fetcher=empty_cpi_fred,
    )
    assert len(pending_events) == 1
    pend_ev = pending_events[0]
    assert pend_ev.event_id == "evt_20270113_US_CPI_pending"
    assert pend_ev.raw_data["phase"] == "pending_actual"
    assert pend_ev.raw_data["actual"] is None
    assert deterministic_alert_id(pend_ev) == "alt_20270113_CPI_pending"

    # 3. 14 分钟后 FRED 公布实际值 3.1：进入正式 released，ID 不与 pending_actual 冲突
    async def fake_cpi_fred(series_id: str) -> float | None:
        return 3.1 if series_id == "CPIAUCSL" else None

    released_events = await detect_macro_events(
        target_day=date(2027, 1, 13),
        lookback_days=0,
        upcoming_days=2,
        include_upcoming=True,
        detected_at="2027-01-13T21:45:00+08:00",
        fred_fetcher=fake_cpi_fred,
    )
    assert len(released_events) == 1
    rel_ev = released_events[0]
    assert rel_ev.event_id == "evt_20270113_US_CPI"
    assert rel_ev.raw_data["phase"] == "released"
    assert rel_ev.raw_data["actual"] == 3.1
    assert deterministic_alert_id(rel_ev) == "alt_20270113_CPI_001"
    assert datetime.fromisoformat(rel_ev.detected_at) >= datetime.fromisoformat(
        rel_ev.occurred_at
    )

    # 4. 三阶段 event_id 与 alert_id 均互不冲突，顺序写入 SentinelStore 全部成功（延迟公布绝不漏报）
    assert len({up_ev.event_id, pend_ev.event_id, rel_ev.event_id}) == 3
    for ev in (up_ev, pend_ev, rel_ev):
        assert store.save_event(ev) is True
        assert store.save_event(ev) is False
        alert = await default_rule_analyzer(ev, portfolios, relations)
        assert store.save_alert(alert) is True
        assert store.save_alert(alert) is False

    assert len(store.list_events()) == 3
    assert len(store.list_alerts()) == 3
    stored_rel = store.get_event("evt_20270113_US_CPI")
    assert stored_rel is not None and stored_rel.raw_data["actual"] == 3.1


@pytest.mark.asyncio
async def test_nfp_upcoming_before_release_time_and_released_after_release_time(
    tmp_path: Path,
) -> None:
    store = SentinelStore(tmp_path / "macro_nfp.db")
    fetcher_calls: list[str] = []

    async def fake_nfp_fred(series_id: str) -> float | None:
        fetcher_calls.append(series_id)
        return 227.0 if series_id == "PAYEMS" else None

    # 1. 2027-01-06 预告 2027-01-08 非农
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

    # 2. 2027-01-08 12:00（早于 21:30 发布时刻 9.5 小时）：不得提前抢跑 released，也不得伪造未来 detected_at
    noon_events = await detect_macro_events(
        target_day=date(2027, 1, 8),
        lookback_days=0,
        upcoming_days=2,
        include_upcoming=True,
        detected_at="2027-01-08T12:00:00+08:00",
        fred_fetcher=fake_nfp_fred,
    )
    assert len(noon_events) == 1
    assert noon_events[0].event_id == "evt_20270108_US_NFP_upcoming"
    assert noon_events[0].raw_data["phase"] == "upcoming"
    assert noon_events[0].detected_at == "2027-01-08T12:00:00+08:00"
    assert fetcher_calls == []

    noon_no_upcoming = await detect_macro_events(
        target_day=date(2027, 1, 8),
        lookback_days=0,
        include_upcoming=False,
        detected_at="2027-01-08T12:00:00+08:00",
        fred_fetcher=fake_nfp_fred,
    )
    assert noon_no_upcoming == []

    # 3. 2027-01-08 21:35（已过 21:30 发布时刻）：正常输出 released 并回填 actual
    released_events = await detect_macro_events(
        target_day=date(2027, 1, 8),
        lookback_days=0,
        upcoming_days=2,
        include_upcoming=True,
        detected_at="2027-01-08T21:35:00+08:00",
        fred_fetcher=fake_nfp_fred,
    )
    assert len(released_events) == 1
    rel_ev = released_events[0]
    assert rel_ev.event_id == "evt_20270108_US_NFP"
    assert rel_ev.raw_data["phase"] == "released"
    assert rel_ev.raw_data["actual"] == 227.0
    assert fetcher_calls == ["PAYEMS"]
    assert datetime.fromisoformat(rel_ev.detected_at) >= datetime.fromisoformat(
        rel_ev.occurred_at
    )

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


@pytest.mark.asyncio
async def test_fomc_live_mode_does_not_fire_before_beijing_3am_release() -> None:
    # US_FOMC_20270127: release_date=2027-01-27, release_time_bj=2027-01-28T03:00:00+08:00
    # 2027-01-28 凌晨 01:30（距决议公布尚有 1.5 小时）应保持 upcoming，绝不提前报 released
    before_fomc = await detect_macro_events(
        target_day=None,
        lookback_days=1,
        upcoming_days=2,
        include_upcoming=True,
        detected_at="2027-01-28T01:30:00+08:00",
    )
    fomc_before = [
        e for e in before_fomc if e.raw_data["macro_id"] == "US_FOMC_20270127"
    ]
    assert len(fomc_before) == 1
    assert fomc_before[0].raw_data["phase"] == "upcoming"
    assert fomc_before[0].event_id == "evt_20270127_US_FOMC_upcoming"
    assert fomc_before[0].detected_at == "2027-01-28T01:30:00+08:00"

    # 2027-01-28 凌晨 03:05（决议发布 5 分钟后）：无 FRED 值时进入 pending_actual
    after_fomc = await detect_macro_events(
        target_day=None,
        lookback_days=1,
        upcoming_days=2,
        include_upcoming=True,
        detected_at="2027-01-28T03:05:00+08:00",
        fred_fetcher=None,
    )
    fomc_after = [e for e in after_fomc if e.raw_data["macro_id"] == "US_FOMC_20270127"]
    assert len(fomc_after) == 1
    assert fomc_after[0].raw_data["phase"] == "pending_actual"
    assert fomc_after[0].event_id == "evt_20270127_US_FOMC_pending"

    # 离线仅传 target_day（detected_at=None）时仍将该美东交易日 FOMC 视为已公布
    offline_fomc = await detect_macro_events(
        target_day=date(2024, 5, 1),
        lookback_days=0,
        include_upcoming=False,
    )
    assert len(offline_fomc) == 1
    assert offline_fomc[0].event_id == "evt_20240501_US_FOMC"
    assert offline_fomc[0].raw_data["phase"] == "released"
    assert offline_fomc[0].raw_data["actual"] == 5.5


# ─────────────── Bug 2：FRED units 映射、陈旧前值日期拦截与免 Key CSV 回退 ───────────────
def test_fred_units_mapping_and_min_obs_date_rules() -> None:
    assert FRED_SERIES_UNITS["CPIAUCSL"] == "pc1"
    assert FRED_SERIES_UNITS["CPILFESL"] == "pc1"
    assert FRED_SERIES_UNITS["PAYEMS"] == "chg"
    for rate_series in ("FEDFUNDS", "DFEDTARU", "UNRATE", "DGS10", "DGS2"):
        assert FRED_SERIES_UNITS[rate_series] == "lin"
        assert rate_series in FRED_SANITY_BOUNDS

    # 月度序列：1 月发布对应上年 12 月 1 日；2 月发布对应当年 1 月 1 日
    assert min_fred_obs_date_for_release("CPIAUCSL", date(2027, 1, 13)) == date(
        2026, 12, 1
    )
    assert min_fred_obs_date_for_release("PAYEMS", date(2027, 1, 8)) == date(
        2026, 12, 1
    )
    assert min_fred_obs_date_for_release("CPIAUCSL", date(2027, 2, 11)) == date(
        2027, 1, 1
    )
    # 日度政策利率：要求观测日期 >= 发布日
    assert min_fred_obs_date_for_release("DFEDTARU", date(2027, 1, 27)) == date(
        2027, 1, 27
    )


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
    assert captured[0]["url"] == FRED_OBSERVATIONS_URL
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
async def test_default_fred_for_release_rejects_stale_prior_period_observations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FRED_API_KEY", "test-fred-key")

    # 1. 2027-01-13 CPI 发布日，FRED 仍停留在 2026-11-01（陈旧上月数据）：必须拒绝并返回 None
    stale_cpi_resp = _FakeResponse(
        200,
        {
            "observations": [
                {"date": "2026-11-01", "value": "3.73"},
                {"date": "2026-10-01", "value": "3.60"},
            ]
        },
    )
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *, timeout=10.0: _FakeAsyncClient(
            captured=captured, response=stale_cpi_resp, timeout=timeout
        ),
    )
    assert await default_fred_for_release("CPIAUCSL", date(2027, 1, 13)) is None

    # detect_macro_events 使用默认 default_fred_latest_value 时自动按发布日过滤陈旧前值，降级为 pending_actual
    ev_pending = await detect_macro_events(
        target_day=date(2027, 1, 13),
        lookback_days=0,
        include_upcoming=False,
        detected_at="2027-01-13T21:35:00+08:00",
        fred_fetcher=default_fred_latest_value,
    )
    assert len(ev_pending) == 1
    assert ev_pending[0].raw_data["phase"] == "pending_actual"
    assert ev_pending[0].raw_data["actual"] is None
    assert ev_pending[0].event_id == "evt_20270113_US_CPI_pending"

    # 2. FRED 更新出 2026-12-01 观测后：允许作为 2027-01-13 发布值并转为 released
    fresh_cpi_resp = _FakeResponse(
        200,
        {
            "observations": [
                {"date": "2026-12-01", "value": "3.12"},
                {"date": "2026-11-01", "value": "3.73"},
            ]
        },
    )
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *, timeout=10.0: _FakeAsyncClient(
            captured=captured, response=fresh_cpi_resp, timeout=timeout
        ),
    )
    assert await default_fred_for_release("CPIAUCSL", date(2027, 1, 13)) == 3.12
    ev_released = await detect_macro_events(
        target_day=date(2027, 1, 13),
        lookback_days=0,
        include_upcoming=False,
        detected_at="2027-01-13T21:45:00+08:00",
        fred_fetcher=default_fred_latest_value,
    )
    assert len(ev_released) == 1
    assert ev_released[0].raw_data["phase"] == "released"
    assert ev_released[0].raw_data["actual"] == 3.12
    assert ev_released[0].event_id == "evt_20270113_US_CPI"

    # 3. FOMC 日度 DFEDTARU：早于 2027-01-27 的 2027-01-26 观测必须被拒绝，2027-01-27/28 观测被接受
    stale_fomc_resp = _FakeResponse(
        200, {"observations": [{"date": "2027-01-26", "value": "4.25"}]}
    )
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *, timeout=10.0: _FakeAsyncClient(
            captured=captured, response=stale_fomc_resp, timeout=timeout
        ),
    )
    assert await default_fred_for_release("DFEDTARU", date(2027, 1, 27)) is None

    fresh_fomc_resp = _FakeResponse(
        200, {"observations": [{"date": "2027-01-28", "value": "4.00"}]}
    )
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *, timeout=10.0: _FakeAsyncClient(
            captured=captured, response=fresh_fomc_resp, timeout=timeout
        ),
    )
    assert await default_fred_for_release("DFEDTARU", date(2027, 1, 27)) == 4.0


@pytest.mark.asyncio
async def test_default_fred_without_api_key_uses_fredgraph_csv_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FRED_API_KEY", raising=False)

    # 1. CSV 不可达时安全返回 (None, None)（离线无真实网络调用）
    captured_fail: list[dict[str, Any]] = []
    fail_resp = _FakeResponse(503, text="")
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *, timeout=10.0: _FakeAsyncClient(
            captured=captured_fail, response=fail_resp, timeout=timeout
        ),
    )
    assert await default_fred_latest_pair("CPIAUCSL") == (None, None)
    assert await default_fred_latest_value("CPIAUCSL") is None
    assert captured_fail[0]["url"] == FRED_GRAPH_CSV_URL
    assert captured_fail[0]["params"] == {"id": "CPIAUCSL"}

    # 2. CPIAUCSL CSV 回退：正确处理空缺月并计算 pc1 同比百分比
    cpi_csv = "\n".join(
        [
            "observation_date,CPIAUCSL",
            "2025-10-01,",
            "2025-11-01,325.063",
            "2025-12-01,326.031",
            "2026-10-01,337.476",
            "2026-11-01,337.196",
            "2026-12-01,336.138",
        ]
    )
    captured_cpi: list[dict[str, Any]] = []
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *, timeout=10.0: _FakeAsyncClient(
            captured=captured_cpi,
            response=_FakeResponse(200, text=cpi_csv),
            timeout=timeout,
        ),
    )
    actual_cpi, prev_cpi = await default_fred_latest_pair(
        "CPIAUCSL", min_obs_date=date(2026, 12, 1)
    )
    assert actual_cpi == 3.1
    assert prev_cpi == 3.73
    # 若要求 2027-01-01（如 2027-02-11 发布日），则 2026-12-01 仍属陈旧前值
    assert await default_fred_for_release("CPIAUCSL", date(2027, 2, 11)) is None

    # 3. PAYEMS CSV 回退：正确计算 chg 单月就业人数变动（千人）
    nfp_csv = "\n".join(
        [
            "observation_date,PAYEMS",
            "2026-09-01,159071",
            "2026-10-01,159215",
            "2026-11-01,159209",
        ]
    )
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *, timeout=10.0: _FakeAsyncClient(
            captured=[],
            response=_FakeResponse(200, text=nfp_csv),
            timeout=timeout,
        ),
    )
    assert await default_fred_latest_pair("PAYEMS") == (-6.0, 144.0)
    assert await default_fred_for_release("PAYEMS", date(2027, 1, 8)) is None


# ─────────────────── 合理性守卫拦截未转换原始指数/总量 ───────────────────
def test_is_sane_fred_value_bounds() -> None:
    assert is_sane_fred_value("CPIAUCSL", 315.6) is False
    assert is_sane_fred_value("CPIAUCSL", 3.1) is True
    assert is_sane_fred_value("CPIAUCSL", -2.5) is True
    assert is_sane_fred_value("CPILFESL", 320.0) is False
    assert is_sane_fred_value("CPILFESL", 3.8) is True

    assert is_sane_fred_value("PAYEMS", 159000.0) is False
    assert is_sane_fred_value("PAYEMS", 227.0) is True
    assert is_sane_fred_value("PAYEMS", -20500.0) is True

    assert is_sane_fred_value("DFEDTARU", 4.5) is True
    assert is_sane_fred_value("DFEDTARU", -1.0) is False
    assert is_sane_fred_value("UNRATE", 4.2) is True
    assert is_sane_fred_value("UNRATE", 40.0) is False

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
    assert cpi_bad[0].raw_data["phase"] == "pending_actual"
    assert cpi_bad[0].event_id == "evt_20270113_US_CPI_pending"
    assert cpi_bad[0].raw_data["actual"] is None
    assert "315.6" not in cpi_bad[0].summary

    nfp_bad = await detect_macro_events(
        target_day=date(2027, 1, 8),
        lookback_days=0,
        include_upcoming=False,
        fred_fetcher=broken_fred,
    )
    assert len(nfp_bad) == 1
    assert nfp_bad[0].raw_data["phase"] == "pending_actual"
    assert nfp_bad[0].event_id == "evt_20270108_US_NFP_pending"
    assert nfp_bad[0].raw_data["actual"] is None
    assert "159000" not in nfp_bad[0].summary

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
    assert cpi_ok[0].raw_data["phase"] == "released"
    assert cpi_ok[0].event_id == "evt_20270113_US_CPI"
    assert cpi_ok[0].raw_data["actual"] == 3.1
    assert "3.1%" in cpi_ok[0].summary

    nfp_ok = await detect_macro_events(
        target_day=date(2027, 1, 8),
        lookback_days=0,
        include_upcoming=False,
        fred_fetcher=sane_fred,
    )
    assert len(nfp_ok) == 1
    assert nfp_ok[0].raw_data["phase"] == "released"
    assert nfp_ok[0].event_id == "evt_20270108_US_NFP"
    assert nfp_ok[0].raw_data["actual"] == 227.0
    assert "227.0千人" in nfp_ok[0].summary


async def test_release_alert_is_not_dropped_after_upcoming_or_pending(
    tmp_path: Path,
) -> None:
    """All three phases (upcoming, pending_actual, released) must reach save_alert."""
    item = load_macro_calendar()[0]
    portfolios = load_portfolios(DEFAULT_PORTFOLIOS_PATH)
    relations = load_relations(DEFAULT_RELATIONS_PATH)
    store = SentinelStore(tmp_path / "sentinel.db")
    for phase in ("upcoming", "pending_actual", "released"):
        payload = dict(item)
        if phase == "pending_actual":
            payload["actual"] = None
        event = _macro_item_to_event(
            payload, phase=phase, detected_at="2030-01-01T09:00:00+08:00"
        )
        alert = await default_rule_analyzer(event, portfolios, relations)
        assert store.save_event(event), phase
        assert store.save_alert(alert), phase


def test_macro_calendar_yaml_official_schedule_and_series_integrity() -> None:
    by_id = {item["macro_id"]: item for item in load_macro_calendar()}

    # 2027 年 1 月 CPI 官方 BLS 发布日为 2027-02-11（周四 08:30 EST = 21:30+08:00）
    assert "US_CPI_20270210" not in by_id
    feb_cpi = by_id["US_CPI_20270211"]
    assert feb_cpi["release_date"] == "2027-02-11"
    assert feb_cpi["release_time_bj"] == "2027-02-11T21:30:00+08:00"

    # 全部 FOMC 决议统一对齐联邦基金目标区间上限 DFEDTARU（而非月均值 FEDFUNDS）
    for macro_id, item in by_id.items():
        if item["category"] == "FOMC":
            assert item["fred_series"] == "DFEDTARU", macro_id

    # 2027 年 1 月三项日程的前值均已填入经 FRED 核验的 2026 年 11/12 月官方已公布值
    assert by_id["US_NFP_20270108"]["previous"] == -6
    assert by_id["US_CPI_20270113"]["previous"] == 3.7
    assert by_id["US_FOMC_20270127"]["previous"] == 4.25
