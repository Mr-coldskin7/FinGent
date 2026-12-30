"""宏观监测仪表盘后端单测（HKMA 解析、FRED 变换、离线兜底、日历倒计时、组合映射与 3 个 HTTP 路由）。"""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from Data.providers import macro_dashboard as md
from Data.providers.macro_sources import LiveSeries, Source
from routers.macro import router as macro_router

SHANGHAI = ZoneInfo("Asia/Shanghai")


@pytest.fixture(autouse=True)
def _reset_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("FINGENT_MACRO_DB", str(tmp_path / "macro.db"))
    md.clear_macro_cache()
    yield
    md.clear_macro_cache()


# ───────────────────────── 1. HKMA Open API 解析测试 ─────────────────────────
def test_parse_hkma_hibor_handles_both_field_conventions_and_sorts():
    sample_payload = {
        "header": {"success": True},
        "result": {
            "datasize": 4,
            "records": [
                {
                    "end_of_date": "2026-03-20",
                    "hibor_fixing_1m": "3.42",
                    "hibor_fixing_3m": 3.55,
                    "hibor_overnight": 3.10,
                },
                {
                    "end_of_date": "2026-03-18",
                    "ir_1m_hibor": 3.48,
                    "ir_3m_hibor": "3.60",
                    "ir_overnight_hibor": None,
                },
                {
                    "end_of_date": "2026-03-19",
                    "hibor_fixing_1m": None,
                    "hibor_fixing_3m": "-",
                    "ir_overnight_hibor": "3.15",
                },
                {
                    "end_of_date": "2026-03-17",
                    "ir_1m_hibor": "3.50",
                    "ir_3m_hibor": 3.63,
                    "hibor_overnight": 3.20,
                },
            ],
        },
    }

    parsed = md.parse_hkma_hibor(sample_payload)

    assert [p["date"] for p in parsed["hk_hibor_1m"]] == [
        "2026-03-17",
        "2026-03-18",
        "2026-03-20",
    ]
    assert [p["value"] for p in parsed["hk_hibor_1m"]] == [3.5, 3.48, 3.42]
    assert [p["value"] for p in parsed["hk_hibor_3m"]] == [3.63, 3.6, 3.55]
    assert [p["date"] for p in parsed["hk_hibor_overnight"]] == [
        "2026-03-17",
        "2026-03-19",
        "2026-03-20",
    ]
    assert parsed["hk_hibor_overnight"][1]["value"] == 3.15


def test_parse_hkma_hibor_empty_or_malformed_returns_empty_buckets():
    parsed = md.parse_hkma_hibor({"result": {"records": []}})
    assert parsed == {
        "hk_hibor_1m": [],
        "hk_hibor_3m": [],
        "hk_hibor_overnight": [],
    }


# ───────────────────────── 2. FRED 单位变换测试 ─────────────────────────
def test_fred_series_transform_chg_and_missing_dots():
    payload = {
        "observations": [
            {"date": "2026-02-01", "value": "159250"},
            {"date": "2026-01-01", "value": "159100"},
            {"date": "2025-12-01", "value": "."},
            {"date": "2025-11-01", "value": "158950"},
        ]
    }
    changed = md.parse_fred_observations(payload, apply_units="chg")
    # December is missing, so January has no monthly change.
    assert changed == [{"date": "2026-02-01", "value": 150.0}]


def test_fred_series_transform_pc1_yoy_percent():
    raw_points = [
        {"date": "2024-12-01", "value": 300.0},
        {"date": "2025-01-01", "value": 310.0},
        {"date": "2025-12-01", "value": 309.0},
        {"date": "2026-01-01", "value": 317.75},
    ]
    yoy = md.transform_fred_series(raw_points, units="pc1")
    assert yoy == [
        {"date": "2025-12-01", "value": 3.0},
        {"date": "2026-01-01", "value": 2.5},
    ]


# ───────────────────────── 3. 全源失败为空与部分实时测试 ─────────────────────────
@pytest.mark.asyncio
async def test_overview_has_no_values_when_all_live_fetchers_fail(monkeypatch):
    async def offline():
        raise RuntimeError("offline")

    monkeypatch.setattr(
        md, "_sources_for", lambda feeds, spec: ([Source("x", "", offline)] * 2, 10)
    )

    overview = await md.get_macro_overview(force_refresh=True)

    indicators = overview["indicators"]
    ids = {ind["id"] for ind in indicators}
    expected_ids = {
        "us_rate",
        "us_cpi",
        "us_nfp",
        "us_unemployment",
        "us_10y",
        "us_3m",
        "hk_hibor_1m",
        "hk_hibor_3m",
        "cn_cpi",
        "cn_lpr_1y",
        "cn_lpr_5y",
    }
    assert expected_ids.issubset(ids)
    assert overview["live_count"] == 0
    assert overview["total_count"] == len(indicators)

    for ind in indicators:
        assert ind["live"] is False
        assert ind["region"] in {"US", "HK", "CN"}
        assert ind["value"] is None
        assert ind["previous"] is None
        assert ind["change"] is None
        assert ind["as_of"] is None
        assert ind["history"] == []
        assert ind["impact_summary"]
        assert isinstance(ind["affected_holdings"], list)
        assert len(ind["affected_holdings"]) >= 1

    assert overview["yield_spread_10y_3m"] is None
    assert len(overview["rate_timeline"]) >= 10


@pytest.mark.asyncio
async def test_overview_marks_live_when_hkma_succeeds_and_uses_ttl_cache(monkeypatch):
    calls = {"hkma": 0}

    async def nothing():
        return []

    async def hibor():
        calls["hkma"] += 1
        return [{"date": f"2026-03-0{i}", "value": 3.4 + i * 0.01} for i in range(1, 8)]

    def only_hibor(feeds, spec):
        fetch = hibor if spec["id"] == "hk_hibor_1m" else nothing
        return [Source("HKMA", "https://hkma.example", fetch)], 10

    monkeypatch.setattr(md, "_sources_for", only_hibor)

    first = await md.get_macro_overview(force_refresh=False)
    second = await md.get_macro_overview(force_refresh=False)
    assert calls["hkma"] == 1
    assert first is second
    assert first["live_count"] == 1
    by_id = {i["id"]: i for i in first["indicators"]}
    assert by_id["hk_hibor_1m"]["live"] is True
    assert by_id["hk_hibor_1m"]["value"] == 3.47
    assert by_id["hk_hibor_1m"]["source_name"] == "HKMA"
    assert by_id["us_cpi"]["live"] is False

    monkeypatch.setattr(md, "MIN_REFRESH_SECONDS", 0.0)
    await md.get_macro_overview(force_refresh=True)
    assert calls["hkma"] == 2


# ───────────────────────── 4. 固定参考时间倒计时测试 ─────────────────────────
def test_macro_calendar_countdown_with_fixed_reference_date():
    # config/macro_calendar.yaml 中 US_NFP_20270108 发布时间为 2027-01-08T21:30:00+08:00
    fixed_now = datetime(2027, 1, 6, 15, 30, 0, tzinfo=SHANGHAI)
    cal = md.build_macro_calendar(now=fixed_now)

    upcoming = cal["upcoming_releases"]
    assert len(upcoming) >= 3
    nxt = upcoming[0]
    assert nxt["macro_id"] == "US_NFP_20270108"
    assert nxt["category"] == "NFP"
    assert nxt["status"] == "upcoming"
    assert nxt["days_left"] == 2
    assert nxt["hours_left"] == 6
    assert nxt["countdown_label"] == "2 天 6 小时后"
    assert nxt["actual"] is None
    assert "NVDA" in nxt["related_symbols"]

    categories = {item["category"] for item in upcoming}
    assert {"NFP", "CPI", "FOMC"}.issubset(categories)

    recent = cal["recent_releases"]
    assert len(recent) >= 1
    assert recent[0]["status"] == "released"
    assert recent[0]["countdown_label"] == "已公布"


# ───────────────────────── 5. 组合持仓传导映射测试 ─────────────────────────
def test_match_indicator_holdings_reads_config_portfolios_yaml():
    us_cpi_holdings = md.match_indicator_holdings("us_cpi")
    symbols = {h["symbol"] for h in us_cpi_holdings}
    assert {"NVDA", "MSFT", "AAPL", "TSM", "ASML"}.issubset(symbols)

    nvda = next(h for h in us_cpi_holdings if h["symbol"] == "NVDA")
    assert nvda["portfolio_name"] == "北美科技成长组合"
    assert nvda["weight"] == pytest.approx(0.14)
    assert nvda["sensitivity"] == "高"
    assert nvda["note"]

    # 敏感度按 高 -> 中 -> 低 排序
    rank = {"高": 0, "中": 1, "低": 2}
    ranks = [rank[h["sensitivity"]] for h in us_cpi_holdings]
    assert ranks == sorted(ranks)


# ───────────────────────── 6. 三个 HTTP 路由集成测试 ─────────────────────────
def test_macro_router_endpoints(monkeypatch):
    async def nothing():
        return []

    monkeypatch.setattr(
        md, "_sources_for", lambda feeds, spec: ([Source("x", "", nothing)], 10)
    )

    app = FastAPI()
    app.include_router(macro_router)
    client = TestClient(app)

    # 1) GET /api/v1/macro/overview
    r_overview = client.get("/api/v1/macro/overview")
    assert r_overview.status_code == 200
    body = r_overview.json()
    assert body["success"] is True
    assert len(body["indicators"]) == 11
    assert "yield_spread_10y_3m" in body
    assert "upcoming_releases" in body
    assert "rate_timeline" in body

    # refresh=true 参数
    r_refresh = client.get("/api/v1/macro/overview", params={"refresh": "true"})
    assert r_refresh.status_code == 200
    assert r_refresh.json()["success"] is True

    # 2) GET /api/v1/macro/series/{indicator_id}
    r_series = client.get("/api/v1/macro/series/hk_hibor_1m")
    assert r_series.status_code == 200
    series_body = r_series.json()
    assert series_body["success"] is True
    assert series_body["indicator"]["id"] == "hk_hibor_1m"
    assert series_body["indicator"]["history"] == []
    assert len(series_body["indicator"]["affected_holdings"]) >= 1

    # 未知指标返回 404
    r_missing = client.get("/api/v1/macro/series/unknown_metric")
    assert r_missing.status_code == 404

    # 3) GET /api/v1/macro/calendar
    r_cal = client.get("/api/v1/macro/calendar")
    assert r_cal.status_code == 200
    cal_body = r_cal.json()
    assert cal_body["success"] is True
    assert isinstance(cal_body["upcoming_releases"], list)
    assert isinstance(cal_body["recent_releases"], list)


async def test_forced_refresh_is_rate_limited(monkeypatch):
    """The endpoint is public, so refresh=true must not reach the sources every time."""
    calls = 0

    async def fetch_all(specs):
        nonlocal calls
        calls += 1
        return {}

    monkeypatch.setattr(md, "_fetch_live_series", fetch_all)
    md.clear_macro_cache()
    try:
        await md.get_macro_overview(force_refresh=True)
        await md.get_macro_overview(force_refresh=True)
        assert calls == 1
        monkeypatch.setattr(md, "MIN_REFRESH_SECONDS", 0.0)
        await md.get_macro_overview(force_refresh=True)
        assert calls == 2
    finally:
        md.clear_macro_cache()


def test_yield_spread_needs_both_live_yields():
    def rows(ten, three):
        return [{"id": "us_10y", "value": ten}, {"id": "us_3m", "value": three}]

    assert md._compute_yield_spread(rows(4.1, None)) is None
    assert md._compute_yield_spread(rows(None, 4.3)) is None
    spread = md._compute_yield_spread(rows(4.1, 4.35))
    assert spread is not None
    assert spread["spread"] == -0.25
    assert spread["inverted"] is True


def test_short_live_history_is_not_padded():
    spec = md._SPEC_BY_ID["us_cpi"]
    ind = md._build_indicator(
        spec, LiveSeries([{"date": "2026-11-01", "value": 2.5}], "BLS", ""), []
    )
    assert ind["live"] is True
    assert ind["history"] == [{"date": "2026-11-01", "value": 2.5}]
    assert ind["previous"] is None
    assert ind["change"] is None


def test_monthly_indicator_skips_non_adjacent_previous_delta_and_marks_staleness():
    cpi_spec = md._SPEC_BY_ID["us_cpi"]
    gapped = md._build_indicator(
        cpi_spec,
        LiveSeries(
            [
                {"date": "2026-09-01", "value": 3.72},
                {"date": "2026-11-01", "value": 3.73},
            ],
            "FRED CPIAUCSL",
            "",
        ),
        [],
        ref_today=date(2026, 12, 30),
    )
    assert gapped["value"] == 3.73
    assert gapped["previous"] is None
    assert gapped["change"] is None
    assert gapped["stale"] is False

    hibor_3m_spec = md._SPEC_BY_ID["hk_hibor_3m"]
    lagged = md._build_indicator(
        hibor_3m_spec,
        LiveSeries(
            [
                {"date": "2026-11-27", "value": 3.46},
                {"date": "2026-11-30", "value": 3.50},
            ],
            "香港金融管理局月报 (HKMA)",
            "",
        ),
        [],
        ref_today=date(2026, 12, 30),
    )
    assert lagged["live"] is True
    assert lagged["stale"] is True
    assert lagged["previous"] == 3.46
    assert lagged["change"] == pytest.approx(0.04)
