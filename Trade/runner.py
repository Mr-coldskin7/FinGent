"""Backtest entry point for the API and the CLI: one config, two modes, one engine."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Callable, Optional, Sequence


from Data.providers.sec_facts import fetch_company_facts
from Trade.agent_mode import (
    CLEAN,
    CONTAMINATED,
    PERIOD_LABELS,
    AgentPanel,
    DecisionCache,
    ModelCallMeter,
    ModelFactory,
    estimate_calls,
    period_label,
    resolve_roles,
    vote_agreement,
)
from Trade.engine import (
    MIN_RELIABLE_DAYS,
    Cancelled,
    Context,
    DecideResult,
    EngineConfig,
    RunResult,
    buy_and_hold,
    daily_returns,
    deflated_sharpe,
    run_engine,
    sharpe_per_period,
    summarize,
)
from Trade.market_data import (
    ChartFetcher,
    PriceHistory,
    SymbolInfo,
    load_history,
    resolve_symbol,
)
from Trade.pit_guard import FactsLoader, bars_fingerprint
from Trade.strategies import Strategy, create_strategy, parameter_grid

MODES = ("strategy", "agent")
SPLITS = ("none", "holdout", "walk_forward")
CADENCE_DAYS = {"daily": 1, "weekly": 5, "monthly": 21, "annually": 252}
MAX_REPEATS = 5
MIN_TRADES = 20
AUDIT_DIR = Path(__file__).resolve().parent

Emit = Callable[[str, dict[str, Any]], None]


@dataclass
class BacktestConfig:
    symbol: str
    start: date
    end: Optional[date] = None
    mode: str = "strategy"
    engine: EngineConfig = field(default_factory=EngineConfig)
    # strategy mode
    strategy: str = "ma_cross"
    own_strategy: Optional[type[Strategy]] = (
        None  # a user's strategy, instead of a name
    )
    params: dict[str, float] = field(default_factory=dict)
    split: str = "none"
    oos_start: Optional[date] = None
    folds: int = 4
    # agent mode
    roles: Optional[list[str]] = None
    repeats: int = 1
    anonymize: bool = False
    min_confidence: float = 0.0
    temperature: float = 0.0
    max_model_calls: int = 800
    model_name: str = ""
    model_cutoff: Optional[date] = None
    cache_dir: str = ".cache/backtest"

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"未知回测模式: {self.mode}（可选: {', '.join(MODES)}）")
        if self.split not in SPLITS:
            raise ValueError(f"未知样本切分: {self.split}（可选: {', '.join(SPLITS)}）")
        if self.end is not None and self.end <= self.start:
            raise ValueError("结束日期必须晚于开始日期")
        if not 1 <= self.repeats <= MAX_REPEATS:
            raise ValueError(f"重复次数必须在 1 ~ {MAX_REPEATS} 之间")
        if not 2 <= self.folds <= 10:
            raise ValueError("滚动窗口数必须在 2 ~ 10 之间")
        if self.min_confidence > 1:  # older clients send 0..100
            self.min_confidence /= 100


@dataclass
class Sources:
    """Everything that touches the outside world; tests replace it."""

    fetch_chart: Optional[ChartFetcher] = None
    fetch_facts: FactsLoader = fetch_company_facts
    make_model: Optional[ModelFactory] = None


@dataclass
class _Run:
    """Loaded data and callbacks shared by the steps of one backtest."""

    config: BacktestConfig
    info: SymbolInfo
    history: PriceHistory
    benchmark: PriceHistory
    end: date
    emit: Emit
    cancelled: Callable[[], bool]
    notices: list[dict[str, str]] = field(default_factory=list)

    @property
    def days(self) -> list[date]:
        index = self.history.bars.index
        return [d for d in index if self.config.start <= d <= self.end]

    def notice(self, level: str, text: str) -> None:
        self.notices.append({"level": level, "text": text})

    async def simulate(
        self,
        decide: Callable[[Context], Any],
        start: Optional[date] = None,
        end: Optional[date] = None,
        stream: bool = False,
    ) -> RunResult:
        on_day = (lambda d: self.emit("daily_update", d)) if stream else None
        return await run_engine(
            self.history,
            self.benchmark,
            decide,
            start or self.config.start,
            end or self.end,
            self.config.engine,
            self.info.market,
            on_day,
            self.cancelled,
        )


def _ignore(event: str, data: dict[str, Any]) -> None:
    return None


async def run_backtest(
    config: BacktestConfig,
    emit: Emit = _ignore,
    cancelled: Callable[[], bool] = lambda: False,
    sources: Optional[Sources] = None,
) -> dict[str, Any]:
    """Run one backtest. Emits `start`, `daily_update` and `progress`; returns the full result."""
    sources = sources or Sources()
    info = resolve_symbol(config.symbol)
    history = await load_history(info.symbol, config.start, sources.fetch_chart)
    benchmark = await load_history(
        info.market.benchmark, config.start, sources.fetch_chart
    )
    last_bar = history.bars.index[-1]
    end = min(config.end, last_bar) if config.end else last_bar
    run = _Run(config, info, history, benchmark, end, emit, cancelled)
    if len(run.days) < 2:
        raise ValueError(f"{info.symbol} 在 {config.start} ~ {end} 内不足 2 个交易日")
    if run.days[0] - config.start > timedelta(days=10):
        run.notice("warning", f"行情从 {run.days[0]} 开始，晚于所选的开始日期。")

    body = (
        await _strategy_mode(run)
        if config.mode == "strategy"
        else await _agent_mode(run, sources)
    )
    return {**body, "notices": _common_notices(run) + run.notices}


# ───────────────────────── strategy mode ─────────────────────────
async def _strategy_mode(run: _Run) -> dict[str, Any]:
    cfg = run.config
    strategy = create_strategy(cfg.own_strategy or cfg.strategy, cfg.params)
    run.emit("start", _start_payload(run, None))
    if cfg.split == "walk_forward":
        return await _walk_forward(run)

    result = await run.simulate(strategy.decide, stream=True)
    segments = []
    if cfg.split == "holdout":
        days = run.days
        cut = cfg.oos_start or days[int(len(days) * 0.7)]
        if not days[1] < cut <= days[-1]:
            raise ValueError("样本外起始日必须落在回测区间内")
        segments = [
            ("in_sample", "样本内", None, cut - timedelta(days=1)),
            ("out_of_sample", "样本外", cut, None),
        ]
        run.notice(
            "info",
            f"样本外从 {cut} 开始。只有在看结果之前就定好参数，样本外表现才有意义。",
        )
    out = await _report(run, result, segments)
    out["strategy"] = {
        "name": strategy.name,
        "label": strategy.label,
        "params": strategy.values,
    }
    return out


async def _walk_forward(run: _Run) -> dict[str, Any]:
    """Pick parameters on the past, trade the next window with them, repeat.

    The dates are cut into folds+1 blocks. Fold k trains on blocks 0..k and trades block k+1, so
    every reported day was traded with parameters chosen before it.
    """
    cfg = run.config
    grid = parameter_grid(cfg.own_strategy or cfg.strategy)
    if len(grid) < 2:
        raise ValueError(
            f"策略 {cfg.own_strategy.label if cfg.own_strategy else cfg.strategy} 没有可选参数，不适用滚动窗口检验"
        )
    days = run.days
    size = len(days) // (cfg.folds + 1)
    if size < 21:
        raise ValueError("区间太短：滚动窗口每段至少需要 21 个交易日")
    run.notice("info", "滚动窗口检验会自动选参数，不使用手动填写的参数。")

    schedule: list[tuple[date, Strategy]] = []
    folds: list[dict[str, Any]] = []
    deflated: Optional[float] = None
    for k in range(cfg.folds):
        train_end = days[size * (k + 1) - 1]
        test_start = days[size * (k + 1)]
        test_end = days[-1] if k == cfg.folds - 1 else days[size * (k + 2) - 1]
        scored: list[tuple[float, Strategy, Any]] = []
        for candidate in grid:
            trial = await run.simulate(candidate.decide, end=train_end)
            returns = daily_returns(trial.equity)
            sharpe = sharpe_per_period(returns)
            # Never traded: no Sharpe. Ranks as zero skill, not as an error.
            scored.append((sharpe or 0.0, candidate, returns))
        best_sharpe, best, best_returns = max(scored, key=lambda s: s[0])
        deflated = deflated_sharpe(best_returns, [s[0] for s in scored])
        schedule.append((test_start, best))
        folds.append(
            {
                "train": {"start": days[0].isoformat(), "end": train_end.isoformat()},
                "test": {"start": test_start.isoformat(), "end": test_end.isoformat()},
                "params": best.values,
                "train_sharpe": best_sharpe * math.sqrt(252),
            }
        )
        run.emit("progress", {"message": f"已完成第 {k + 1}/{cfg.folds} 段选参"})

    def decide(ctx: Context) -> DecideResult:
        current = [s for begin, s in schedule if begin <= ctx.day][-1]
        return current.decide(ctx)

    result = await run.simulate(decide, start=schedule[0][0], stream=True)
    out = await _report(run, result, [])
    for fold in folds:
        part = summarize(
            result,
            result.equity,
            date.fromisoformat(fold["test"]["start"]),
            date.fromisoformat(fold["test"]["end"]),
        )
        fold["test_sharpe"] = part["sharpe"]
        fold["test_return"] = part["total_return"]
    out["strategy"] = {"name": cfg.strategy, "label": grid[0].label, "params": None}
    out["walk_forward"] = {
        "folds": folds,
        "trials": len(grid),
        "deflated_sharpe_in_sample": deflated,
    }
    if deflated is not None and deflated < 0.95:
        run.notice(
            "warning",
            f"最后一段训练里最优参数的 Deflated Sharpe 为 {deflated:.2f}（低于 0.95）："
            f"在 {len(grid)} 组参数里挑出的好成绩，可能只是运气。",
        )
    return out


# ───────────────────────── agent mode ─────────────────────────
def _default_model(config: BacktestConfig) -> ModelFactory:
    def make(meter: ModelCallMeter) -> Any:
        from config import get_model_config
        from LLM.llm import create_chat_model

        mc = get_model_config()
        return create_chat_model(
            api_key=mc.api_key,
            base_url=mc.base_url,
            model_name=mc.model_name,
            temperature=config.temperature,
            callbacks=[meter],
        )

    return make


async def _agent_mode(run: _Run, sources: Sources) -> dict[str, Any]:
    cfg = run.config
    if cfg.split != "none":
        raise ValueError("样本切分只用于代码策略；Agent 回测按模型知识截止日分段")
    roles = resolve_roles(cfg.roles)
    loaded = {run.info.symbol: run.history, run.benchmark.symbol: run.benchmark}

    async def history_of(symbol: str) -> PriceHistory:
        if symbol not in loaded:
            loaded[symbol] = await load_history(symbol, cfg.start, sources.fetch_chart)
        return loaded[symbol]

    meter = ModelCallMeter(cfg.max_model_calls)
    panel = AgentPanel(
        symbol=run.info.symbol,
        roles=roles,
        model_name=cfg.model_name,
        temperature=cfg.temperature,
        make_model=sources.make_model or _default_model(cfg),
        meter=meter,
        cache=DecisionCache(cfg.cache_dir),
        load_history=history_of,
        load_facts=sources.fetch_facts,
        anonymize=cfg.anonymize,
        min_confidence=cfg.min_confidence,
    )

    # The last day never decides (nothing could fill), same rule as the engine.
    dates = run.days[:-1][:: cfg.engine.decide_every]
    cached = sum(
        panel.cache.get(
            panel.cache_key(d, bars_fingerprint(run.history.view(d)), repeat)
        )
        is not None
        for d in dates
        for repeat in range(cfg.repeats)
    )
    estimate = estimate_calls(dates, len(roles), cfg.repeats, cached)
    estimate["limit"] = cfg.max_model_calls
    run.emit("start", _start_payload(run, estimate))
    if estimate["minimum_calls"] > cfg.max_model_calls:
        raise ValueError(
            f"预计至少需要 {estimate['minimum_calls']} 次模型调用"
            f"（{len(dates)} 个决策日 × {len(roles)} 个角色 × {cfg.repeats} 次），"
            f"超过上限 {cfg.max_model_calls}。请缩短区间、降低决策频率，或提高上限。"
        )

    results: list[RunResult] = []
    for repeat in range(cfg.repeats):
        if repeat:
            run.emit("progress", {"message": f"重复运行 {repeat + 1}/{cfg.repeats}"})

        async def decide(ctx: Context, repeat: int = repeat):
            return await panel.decide(ctx, repeat)

        results.append(await run.simulate(decide, stream=repeat == 0))

    segments = _contamination_segments(run)
    out = await _report(run, results[0], segments)
    out["agent"] = {
        "roles": [r.name for r in roles],
        "model": cfg.model_name,
        "model_cutoff": cfg.model_cutoff.isoformat() if cfg.model_cutoff else None,
        "prompt_version": panel.version,
        "anonymized": cfg.anonymize,
        "estimate": estimate,
        "model_calls": meter.calls,
        "cache_hits": panel.cache_hits,
        "role_failures": panel.failures,
    }
    out["tool_audit"] = _tool_audit(panel.tool_log)
    out["variance"] = _variance(results)
    out["decisions"] = results[0].decisions
    _agent_notices(run, out, panel)
    return out


def _contamination_segments(run: _Run) -> list[tuple]:
    cutoff = run.config.model_cutoff
    if cutoff is None or cutoff >= run.days[-1]:
        return [(CONTAMINATED, PERIOD_LABELS[CONTAMINATED], None, None)]
    if period_label(run.days[0], cutoff) == CLEAN:
        return [(CLEAN, PERIOD_LABELS[CLEAN], None, None)]
    return [
        (CONTAMINATED, PERIOD_LABELS[CONTAMINATED], None, cutoff),
        (CLEAN, PERIOD_LABELS[CLEAN], cutoff + timedelta(days=1), None),
    ]


def _tool_audit(log: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_tool: dict[str, dict[str, Any]] = {}
    for call in log:
        row = by_tool.setdefault(
            call["tool"], {"ok": 0, "empty": 0, "blocked": 0, "min_lag_days": None}
        )
        row[call["status"]] += 1
        if call["latest_data_date"]:
            lag = (
                date.fromisoformat(call["simulated_date"])
                - date.fromisoformat(call["latest_data_date"])
            ).days
            known = row["min_lag_days"]
            row["min_lag_days"] = lag if known is None else min(known, lag)
    return {"total_calls": len(log), "violations": 0, "by_tool": by_tool}


def _variance(results: Sequence[RunResult]) -> Optional[dict[str, Any]]:
    if len(results) < 2:
        return None
    returns = [float(r.equity.iloc[-1] / r.equity.iloc[0] - 1) for r in results]
    return {
        "runs": len(results),
        "total_returns": returns,
        "mean": mean(returns),
        "stdev": stdev(returns),
        "min": min(returns),
        "max": max(returns),
        "vote_agreement": vote_agreement([r.decisions for r in results]),
    }


def _agent_notices(run: _Run, out: dict[str, Any], panel: AgentPanel) -> None:
    cfg = run.config
    keys = {s["key"] for s in out["segments"]}
    if CONTAMINATED in keys:
        why = (
            f"模型 {cfg.model_name or '（未命名）'} 的知识截止日未配置，按已污染处理"
            if cfg.model_cutoff is None
            else f"模型知识截止日为 {cfg.model_cutoff}"
        )
        run.notice(
            "danger",
            f"{why}。「模型可能已见过」的区间不能作为预测能力的证据：模型训练时可能读过这段行情。",
        )
    if CLEAN in keys:
        clean = next(s for s in out["segments"] if s["key"] == CLEAN)
        if clean["metrics"].get("short_sample", True):
            run.notice(
                "warning",
                f"「截止日之后」只有 {clean['metrics'].get('n_returns', 0)} 个交易日，"
                "样本太少，结论不可靠。",
            )
    if cfg.repeats == 1:
        run.notice(
            "info", "只运行了 1 次，看不出模型输出的随机波动；建议重复 3 次以上。"
        )
    if cfg.anonymize:
        run.notice(
            "info",
            "匿名模式：代码、日期和价格水平已隐藏，年报与财务工具停用。"
            "这能减少但不能消除模型认出标的的可能。",
        )
    if panel.failures:
        run.notice(
            "warning",
            f"{len(panel.failures)} 次角色判断失败，已从当次投票中剔除。",
        )


# ───────────────────────── shared reporting ─────────────────────────
def _start_payload(run: _Run, estimate: Optional[dict[str, int]]) -> dict[str, Any]:
    market = run.info.market
    return {
        "mode": run.config.mode,
        "symbol": run.info.symbol,
        "message": "回测开始",
        "market": market.code,
        "currency": market.currency,
        "period": {"start": run.config.start.isoformat(), "end": run.end.isoformat()},
        "total_days": len(run.days),
        "estimate": estimate,
    }


async def _report(
    run: _Run, result: RunResult, segments: Sequence[tuple]
) -> dict[str, Any]:
    cfg, market = run.config, run.info.market
    first, last = result.equity.index[0], result.equity.index[-1]
    held = await buy_and_hold(run.history, first, last, cfg.engine, market)
    index = await buy_and_hold(
        run.benchmark, first, last, cfg.engine, market, free=True
    )
    index_equity = index.equity.reindex(result.equity.index).ffill().bfill()
    index_result = RunResult(
        index_equity,
        index.position.reindex(result.equity.index).ffill().bfill(),
        index.fills,
        [],
        [],
    )
    sides = {
        "buy_and_hold": ("买入持有同一标的（含成本）", held),
        "market": (f"{market.benchmark_label}（不含成本）", index_result),
    }

    def compare(since: Optional[date], until: Optional[date]) -> dict[str, Any]:
        return {
            "metrics": summarize(result, held.equity, since, until),
            "benchmarks": {
                key: {
                    "label": label,
                    "metrics": summarize(side, held.equity, since, until),
                }
                for key, (label, side) in sides.items()
            },
        }

    whole = compare(None, None)
    start_value = float(result.equity.iloc[0])
    end_value = float(result.equity.iloc[-1])
    metrics = whole["metrics"]

    def pct(value: Optional[float]) -> Optional[float]:
        return None if value is None else round(value * 100, 4)

    wins, closed = metrics["winning_trades"], metrics["closed_trades"]
    last_signal = next(
        (d["signal"] for d in reversed(result.days) if d.get("signal")), None
    )
    if not result.fills and any(d["target"] for d in result.decisions):
        run.notice(
            "warning",
            "有买入决定但没有成交：资金可能不足一手（A 股 100 股），或标的停牌。",
        )
    if cfg.strategy != "buy_and_hold" and 0 < metrics["trade_count"] < MIN_TRADES:
        run.notice(
            "warning",
            f"全区间只有 {metrics['trade_count']} 笔成交，结果主要由少数几次进出决定，不足以说明策略有效。",
        )
    return {
        "mode": cfg.mode,
        "symbol": run.info.symbol,
        "market": market.code,
        "currency": market.currency,
        "period": {"start": first.isoformat(), "end": last.isoformat()},
        "total_days": len(result.equity),
        **whole,
        "segments": [
            {"key": key, "label": label, **compare(since, until)}
            for key, label, since, until in segments
        ],
        "trades": [asdict(f) for f in result.fills],
        "equity_curve": [
            {
                "date": day.isoformat(),
                "value": round(float(result.equity[day]), 2),
                "buy_and_hold": round(float(held.equity[day]), 2),
                "market": round(float(index_equity[day]), 2),
            }
            for day in result.equity.index
        ],
        "costs": {
            "commission": cfg.engine.commission,
            "slippage": cfg.engine.slippage,
            "buy_tax": market.buy_tax,
            "sell_tax": market.sell_tax,
        },
        "last_signal": last_signal,
        "daily": result.days,
        # Flat names used by the existing result cards.
        "start_value": start_value,
        "end_value": end_value,
        "pnl": end_value - start_value,
        "return_pct": pct(metrics["total_return"]),
        "total_return_pct": pct(metrics["total_return"]),
        "annual_return_pct": pct(metrics["ann_return"]),
        "max_drawdown_pct": pct(metrics["max_drawdown"]),
        "volatility_ann_pct": pct(metrics["ann_vol"]),
        "sharpe_ratio": metrics["sharpe"],
        "total_trades": metrics["trade_count"],
        "win_trades": wins,
        "loss_trades": closed - wins,
        "win_rate_pct": pct(metrics["hit_rate"]),
    }


def _common_notices(run: _Run) -> list[dict[str, str]]:
    out = [
        {
            "level": "info",
            "text": "收盘后决策、次日开盘成交；收益不含分红；行情源不含已退市股票，"
            "只挑今天还活着的公司回测会偏乐观。",
        }
    ]
    if len(run.days) - 1 < MIN_RELIABLE_DAYS:
        out.append(
            {
                "level": "warning",
                "text": f"区间只有 {len(run.days)} 个交易日，年化收益和夏普比率波动很大，仅供参考。",
            }
        )
    return out


# ───────────────────────── audit file ─────────────────────────
def audit_file(requested: str) -> Path:
    """Resolve a client-supplied audit path; only .jsonl files directly in Trade/ are allowed."""
    path = AUDIT_DIR / Path(requested).name
    if path.suffix != ".jsonl" or Path(requested).parent not in (
        Path("."),
        Path("Trade"),
    ):
        raise ValueError("审计文件必须是 Trade/ 目录下的 .jsonl 文件")
    return path


def write_audit(path: Path, result: dict[str, Any]) -> None:
    """One line per day, in the format Trade/visualizer.py reads. Replaces the previous run."""
    decisions = {d["date"]: d for d in result.get("decisions", [])}
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for day in result["daily"]:
            state = {k: v for k, v in day.items() if k not in ("signal", "date")}
            line = {
                "date": day["date"],
                "symbol": result["symbol"],
                "state": state,
                "signal": day.get("signal"),
                "decision": decisions.get(day["date"]),
            }
            f.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
    tmp.replace(path)


__all__ = [
    "BacktestConfig",
    "Cancelled",
    "Sources",
    "audit_file",
    "run_backtest",
    "write_audit",
]
