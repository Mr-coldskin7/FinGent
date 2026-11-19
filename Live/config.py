"""读取 config/live.yaml（股票池、路径，无个人信息）与 memory/profile.yaml（持仓，不入库）。"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from Quant.params import QuantParams

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Holding:
    symbol: str
    shares: float
    cost: float


@dataclass
class LiveConfig:
    universe: list[str]
    holdings: list[Holding] = field(default_factory=list)
    market_ref: str = "SPY"
    sector_ref: str = "SMH"
    score_benchmark: str = "^GSPC"
    journal_db: Path = PROJECT_ROOT / "memory/journal.db"
    snapshot_dir: Path = PROJECT_ROOT / "memory/snapshots"
    reports_dir: Path = PROJECT_ROOT / "Reports"
    lookback_days: int = 420
    late_hours: float = 3.0
    backfill_max_days: int = 10
    params: QuantParams = field(default_factory=QuantParams)


def _resolve(p: str | Path) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _params(raw: dict[str, Any] | None) -> QuantParams:
    raw = dict(raw or {})
    known = {f.name for f in dataclasses.fields(QuantParams)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"未知策略参数: {sorted(unknown)}")
    if "horizons" in raw:
        raw["horizons"] = tuple(int(h) for h in raw["horizons"])
    return dataclasses.replace(QuantParams(), **raw)


def load_config(
    path: Path = Path("config/live.yaml"),
    profile_path: Path = Path("memory/profile.yaml"),
) -> LiveConfig:
    raw = _read_yaml(_resolve(path))
    profile = _read_yaml(_resolve(profile_path))

    holdings = [
        Holding(
            str(h["symbol"]).strip().upper(),
            float(h.get("shares") or 0),
            float(h.get("cost") or 0),
        )
        for h in (profile.get("holdings") or [])
        if h and h.get("symbol")
    ]
    universe: list[str] = []
    for s in [*(raw.get("universe") or []), *(h.symbol for h in holdings)]:
        s = str(s).strip().upper()
        if s and s not in universe:
            universe.append(s)

    defaults = LiveConfig(universe=[])
    paths = raw.get("paths") or {}
    return LiveConfig(
        universe=universe,
        holdings=holdings,
        market_ref=str(raw.get("market_ref", defaults.market_ref)),
        sector_ref=str(raw.get("sector_ref", defaults.sector_ref)),
        score_benchmark=str(raw.get("score_benchmark", defaults.score_benchmark)),
        journal_db=_resolve(paths.get("journal_db", defaults.journal_db)),
        snapshot_dir=_resolve(paths.get("snapshot_dir", defaults.snapshot_dir)),
        reports_dir=_resolve(paths.get("reports_dir", defaults.reports_dir)),
        lookback_days=int(raw.get("lookback_days", defaults.lookback_days)),
        late_hours=float(raw.get("late_hours", defaults.late_hours)),
        backfill_max_days=int(raw.get("backfill_max_days", defaults.backfill_max_days)),
        params=_params(raw.get("params")),
    )
