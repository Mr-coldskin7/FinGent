from pathlib import Path

from Live.config import load_config
from Quant.params import QuantParams


def _write(p: Path, text: str) -> Path:
    p.write_text(text, encoding="utf-8")
    return p


def test_loads_defaults_without_profile(tmp_path):
    cfg = load_config(
        _write(tmp_path / "live.yaml", "universe: [NVDA]\n"), tmp_path / "missing.yaml"
    )
    assert cfg.holdings == [] and cfg.params == QuantParams()
    assert cfg.market_ref == "SPY" and cfg.score_benchmark == "^GSPC"
    assert cfg.journal_db.is_absolute()


def test_holdings_are_merged_into_universe(tmp_path):
    live = _write(tmp_path / "live.yaml", "universe: [AMD]\n")
    prof = _write(
        tmp_path / "p.yaml",
        "holdings:\n  - {symbol: nvda, shares: 3, cost: 100}\n  - {symbol: AMD, shares: 1, cost: 2}\n",
    )
    cfg = load_config(live, prof)
    assert cfg.universe == ["AMD", "NVDA"]
    assert cfg.holdings[0].symbol == "NVDA" and cfg.holdings[0].shares == 3


def test_params_override(tmp_path):
    cfg = load_config(
        _write(tmp_path / "live.yaml", "universe: [AMD]\nparams: {target_vol: 0.3}\n"),
        tmp_path / "none.yaml",
    )
    assert cfg.params.target_vol == 0.3


def test_repo_config_loads():
    cfg = load_config(Path("config/live.yaml"), Path("memory/profile.example.yaml"))
    assert (
        "NVDA" in cfg.universe and "SKHY" in cfg.universe and cfg.lookback_days == 420
    )
