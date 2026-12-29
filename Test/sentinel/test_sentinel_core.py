"""哨兵核心测试：组合配置、供应链间接关联、异动检测规则、防前视、去重合并与离线数据包加载。"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from Sentinel.detector import (
    DetectorConfig,
    detect_symbol_anomaly,
    load_bars_from_dir,
    merge_events,
)
from Sentinel.portfolios import (
    load_portfolios,
    match_affected_holdings,
    universe_symbols,
)
from Sentinel.schemas import Event, RelationEdge


def _make_bars(
    closes: list[float],
    volumes: list[float] | None = None,
    start: date = date(2024, 1, 2),
) -> pd.DataFrame:
    """构造按工作日升序的测试 OHLCV DataFrame。"""
    days: list[date] = []
    cur = start
    while len(days) < len(closes):
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    vols = volumes if volumes is not None else [1_000_000.0] * len(closes)
    rows = [
        {
            "open": c,
            "high": c * 1.01,
            "low": c * 0.99,
            "close": c,
            "volume": v,
        }
        for c, v in zip(closes, vols)
    ]
    return pd.DataFrame(rows, index=days)


def test_load_default_portfolios_and_universe():
    portfolios = load_portfolios(Path("config/portfolios.yaml"))
    assert len(portfolios) == 2
    syms = universe_symbols(portfolios)
    assert "NVDA" in syms
    assert "TSM" in syms
    assert len(syms) == len(set(syms))


def test_match_affected_holdings_direct_and_indirect():
    portfolios = load_portfolios(Path("config/portfolios.yaml"))
    relations = [
        RelationEdge(
            edge_id="rel_tsm_nvda",
            source_id="TSM",
            source_type="company",
            source_label="TSMC",
            target_id="NVDA",
            target_type="company",
            target_label="NVIDIA",
            relation_type="supplier_of",
            relation_label="核心代工",
        ),
        RelationEdge(
            edge_id="rel_asml_tsm",
            source_id="ASML",
            source_type="company",
            source_label="ASML",
            target_id="TSM",
            target_type="company",
            target_label="TSMC",
            relation_type="supplier_of",
            relation_label="光刻机设备",
        ),
    ]
    ev = Event(
        event_id="evt_20240410_NVDA_anomaly",
        event_type="price_volume_anomaly",
        symbol="NVDA",
        occurred_at="2024-04-10T20:35:00+08:00",
        detected_at="2024-04-10T20:36:00+08:00",
    )
    affected = match_affected_holdings(ev, portfolios, relations, max_hops=2)
    by_sym = {h.symbol: h for h in affected}
    assert by_sym["NVDA"].relation == "direct"
    assert by_sym["NVDA"].portfolio_id == "pf_tech_growth"
    assert by_sym["TSM"].relation == "indirect"
    assert by_sym["TSM"].transmission_path == ["NVDA", "TSM", "pf_semi_supply"]
    assert by_sym["ASML"].relation == "indirect"
    assert by_sym["ASML"].transmission_path == ["NVDA", "TSM", "ASML", "pf_semi_supply"]


def test_volatility_2sigma_and_no_false_trigger_on_calm_day():
    # 前 30 天小幅交替波动（约 ±0.5% 日波动），第 31 天平稳变化 +0.4%，第 32 天暴跌 -4.5%
    closes = [100.0]
    for i in range(1, 30):
        step = 1.005 if i % 2 == 0 else 0.995
        closes.append(closes[-1] * step)
    calm_closes = [*closes, closes[-1] * 1.004]
    calm_df = _make_bars(calm_closes)
    assert detect_symbol_anomaly("NVDA", calm_df) is None

    shock_closes = [*calm_closes, calm_closes[-1] * 0.955]
    shock_df = _make_bars(shock_closes)
    ev = detect_symbol_anomaly("NVDA", shock_df)
    assert ev is not None
    assert "volatility_2sigma" in ev.raw_data["triggers"]
    assert ev.raw_data["sigma_multiple"] > 2.0
    # 校验日波动率在合理量级（约 0.5%–1.5%），而非年化波动率
    assert 0.002 < ev.raw_data["daily_vol20_prev"] < 0.03


def test_volume_spike_and_ma20_breakdown_only_fires_on_cross_day():
    # 稳定上涨 25 天（一直站在 MA20 之上）
    closes = [100.0 + i * 0.5 for i in range(25)]
    vols = [1_000_000.0] * 25
    # 第 26 天：跌破 MA20 且放量 2.5 倍
    closes.append(102.0)
    vols.append(2_500_000.0)
    # 第 27 天：继续在 MA20 下方微跌（成交量恢复正常，不应该再次触发 ma20_breakdown）
    closes.append(101.8)
    vols.append(1_000_000.0)

    df = _make_bars(closes, vols)
    cross_day = df.index[-2]
    next_day = df.index[-1]

    ev_cross = detect_symbol_anomaly("AAPL", df, target_day=cross_day)
    assert ev_cross is not None
    assert "volume_spike" in ev_cross.raw_data["triggers"]
    assert "ma20_breakdown" in ev_cross.raw_data["triggers"]

    ev_next = detect_symbol_anomaly(
        "AAPL",
        df,
        target_day=next_day,
        config=DetectorConfig(vol_sigma_threshold=99.0, volume_ratio_threshold=99.0),
    )
    assert ev_next is None


def test_detector_never_looks_ahead():
    closes = [100.0 + (i % 2) * 0.6 for i in range(30)]
    closes.append(94.0)  # target day shock
    full_closes = [*closes, 130.0, 140.0, 60.0]  # future wild moves

    df_full = _make_bars(full_closes)
    target_day = df_full.index[30]
    df_cut = df_full.iloc[:31]

    ev_full = detect_symbol_anomaly(
        "NVDA", df_full, target_day=target_day, detected_at="2024-04-10T20:36:00+08:00"
    )
    ev_cut = detect_symbol_anomaly(
        "NVDA", df_cut, target_day=target_day, detected_at="2024-04-10T20:36:00+08:00"
    )
    assert ev_full is not None and ev_cut is not None
    assert ev_full.model_dump() == ev_cut.model_dump()


def test_merge_events_deduplicates_idempotently():
    e1 = Event(
        event_id="evt_20240410_NVDA_anomaly",
        event_type="price_volume_anomaly",
        symbol="NVDA",
        related_symbols=["NVDA"],
        occurred_at="2024-04-10T20:35:00+08:00",
        detected_at="2024-04-10T20:36:00+08:00",
        raw_data={"trading_day": "2024-04-10", "triggers": ["volatility_2sigma"]},
    )
    e2 = Event(
        event_id="evt_20240410_NVDA_anomaly",
        event_type="price_volume_anomaly",
        symbol="NVDA",
        related_symbols=["NVDA", "TSM"],
        occurred_at="2024-04-10T20:35:30+08:00",
        detected_at="2024-04-10T20:36:10+08:00",
        raw_data={"trading_day": "2024-04-10", "triggers": ["volume_spike"]},
    )
    merged = merge_events([e1, e2])
    assert len(merged) == 1
    assert merged[0].raw_data["triggers"] == ["volatility_2sigma", "volume_spike"]
    assert merged[0].related_symbols == ["NVDA", "TSM"]
    assert merged[0].occurred_at == "2024-04-10T20:35:00+08:00"


def test_load_bars_from_dir_csv_and_json(tmp_path: Path):
    csv_path = tmp_path / "NVDA.csv"
    csv_path.write_text(
        "date,open,high,low,close,volume\n"
        "2024-04-08,87.0,88.0,86.0,87.1,1000000\n"
        "2024-04-09,87.2,87.5,85.0,85.3,1200000\n",
        encoding="utf-8",
    )
    json_path = tmp_path / "TSM.json"
    json_path.write_text(
        json.dumps(
            {
                "bars": [
                    {
                        "date": "2024-04-08",
                        "open": 140.0,
                        "high": 142.0,
                        "low": 139.0,
                        "close": 141.0,
                        "volume": 500000,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    frames = load_bars_from_dir(tmp_path)
    assert set(frames.keys()) == {"NVDA", "TSM"}
    assert len(frames["NVDA"]) == 2
    assert frames["NVDA"].index[-1] == date(2024, 4, 9)

    with pytest.raises(FileNotFoundError):
        load_bars_from_dir(tmp_path / "nonexistent")
