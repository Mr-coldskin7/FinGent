#!/usr/bin/env python3
"""
FinGent 回测命令行工具（说明见 docs/BACKTEST.md）

用法:
    # 代码策略（默认，不调用模型）
    python backtest_cli.py --symbol NVDA --start 2021-01-01 --strategy ma_cross
    python backtest_cli.py --symbol 0700.HK --strategy momentum --param lookback=63
    python backtest_cli.py --symbol NVDA --strategy ma_cross --split walk_forward

    # Agent（调用模型，先看预估）
    python backtest_cli.py --mode agent --symbol AAPL --start 2026-09-01 --interval weekly --repeats 3

    # 只看上一次结果的图
    python backtest_cli.py --visualize-only
"""

import argparse
import asyncio
import os
import sys
from datetime import date

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from dotenv import load_dotenv

load_dotenv()

from config import get_backtest_settings, get_model_config
from Trade.engine import EngineConfig
from Trade.runner import (
    CADENCE_DAYS,
    MODES,
    SPLITS,
    BacktestConfig,
    audit_file,
    run_backtest,
    write_audit,
)
from Trade.strategies import STRATEGIES

METRIC_ROWS = (
    ("total_return", "总收益", "pct"),
    ("ann_return", "年化收益", "pct"),
    ("ann_vol", "年化波动", "pct"),
    ("sharpe", "夏普比率", "num"),
    ("max_drawdown", "最大回撤", "pct"),
    ("exposure", "平均仓位", "pct"),
    ("annual_turnover", "年换手(倍)", "num"),
    ("trade_count", "成交次数", "int"),
    ("hit_rate", "卖出盈利占比", "pct"),
)


def _format(value, kind: str) -> str:
    if value is None:
        return "-"
    if kind == "pct":
        return f"{value * 100:+.2f}%"
    return str(value) if kind == "int" else f"{value:.2f}"


def print_table(title: str, block: dict) -> None:
    columns = [("策略", block["metrics"])]
    columns += [(b["label"], b["metrics"]) for b in block["benchmarks"].values()]
    period = f"{block['metrics']['start']} ~ {block['metrics']['end']}"
    print(f"\n【{title}】{period}")
    for i, (label, _) in enumerate(columns):
        print(f"  [{i + 1}] {label}")
    print("  " + "".join(f"{f'[{i + 1}]':>14}" for i in range(len(columns))))
    for key, label, kind in METRIC_ROWS:
        cells = "".join(f"{_format(m.get(key), kind):>14}" for _, m in columns)
        print(f"  {cells}  {label}")


def print_result(result: dict) -> None:
    print_table("全区间", result)
    for segment in result["segments"]:
        print_table(segment["label"], segment)
    if walk := result.get("walk_forward"):
        print("\n【滚动窗口】")
        for fold in walk["folds"]:
            print(
                f"  {fold['test']['start']} ~ {fold['test']['end']} 参数 {fold['params']} "
                f"训练夏普 {fold['train_sharpe']:.2f} → 测试收益 {fold['test_return']:+.1%}"
            )
    if agent := result.get("agent"):
        print(
            f"\n模型调用 {agent['model_calls']} 次，缓存命中 {agent['cache_hits']} 次"
        )
        print(f"工具审计: {result['tool_audit']}")
    if variance := result.get("variance"):
        print(
            f"重复 {variance['runs']} 次: 平均收益 {variance['mean']:+.2%}，"
            f"标准差 {variance['stdev']:.2%}，投票一致率 {variance['vote_agreement']:.0%}"
        )
    print()
    for notice in result["notices"]:
        print(f"  [{notice['level']}] {notice['text']}")


def _params(pairs: list[str]) -> dict[str, float]:
    out = {}
    for pair in pairs:
        name, _, value = pair.partition("=")
        out[name.strip()] = float(value)
    return out


def build_config(args: argparse.Namespace) -> BacktestConfig:
    limits = get_backtest_settings()
    model_name = get_model_config().model_name
    interval = args.interval or ("daily" if args.mode == "strategy" else "weekly")
    return BacktestConfig(
        symbol=args.symbol,
        start=date.fromisoformat(args.start),
        end=date.fromisoformat(args.end) if args.end else None,
        mode=args.mode,
        engine=EngineConfig(
            initial_cash=args.initial_cash,
            commission=args.commission,
            slippage=args.slippage,
            position_cap=args.position_cap,
            rebalance_threshold=args.rebalance_threshold,
            decide_every=CADENCE_DAYS[interval],
        ),
        strategy=args.strategy,
        params=_params(args.param),
        split=args.split,
        oos_start=date.fromisoformat(args.oos_start) if args.oos_start else None,
        folds=args.folds,
        roles=args.agents.split(",") if args.agents else None,
        repeats=args.repeats,
        anonymize=args.anonymize,
        min_confidence=args.min_confidence,
        temperature=args.temperature,
        max_model_calls=args.max_model_calls or limits.max_model_calls,
        model_name=model_name,
        model_cutoff=limits.model_cutoffs.get(model_name),
        cache_dir=limits.cache_dir,
    )


def _progress(event: str, data: dict) -> None:
    if event == "start":
        print(f"{data['symbol']}（{data['market']}）共 {data['total_days']} 个交易日")
        if data["estimate"]:
            print(f"模型调用预估: {data['estimate']}")
    elif event == "progress":
        print(data["message"])
    elif event == "daily_update" and data.get("signal"):
        signal = data["signal"]
        print(
            f"  {data['date']} {signal['vote']} → 目标 {signal['target_position_pct']:.0%}"
        )


def visualize(audit_path: str, symbol: str, save_path) -> None:
    from Trade.visualizer import visualize_backtest_cli

    try:
        visualize_backtest_cli(audit_path, symbol, save_path)
    except ImportError:
        print("请先安装 matplotlib")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    add("--mode", choices=MODES, default="strategy", help="回测模式")
    add("--symbol", default="AAPL", help="股票代码，如 AAPL / 0700.HK / 600519")
    add("--start", default="2024-01-01", help="开始日期")
    add("--end", default=None, help="结束日期（默认至今）")
    add(
        "--interval",
        choices=CADENCE_DAYS,
        help="决策频率（代码策略默认每日，Agent 默认每周）",
    )
    add("--initial-cash", type=float, default=10000, help="初始资金")
    add("--commission", type=float, default=0.001, help="手续费率")
    add("--slippage", type=float, default=0.0005, help="滑点")
    add("--position-cap", type=float, default=1.0, help="仓位上限 0~1")
    add("--rebalance-threshold", type=float, default=0.02, help="再平衡阈值")
    add("--strategy", choices=STRATEGIES, default="ma_cross", help="代码策略")
    add("--param", action="append", default=[], help="策略参数 name=value，可重复")
    add("--split", choices=SPLITS, default="none", help="样本切分")
    add("--oos-start", default=None, help="样本外起始日（holdout）")
    add("--folds", type=int, default=4, help="滚动窗口段数")
    add("--agents", default=None, help="Agent 角色，逗号分隔")
    add("--repeats", type=int, default=1, help="Agent 重复运行次数")
    add("--anonymize", action="store_true", help="隐藏代码、日期与价格水平")
    add("--min-confidence", type=float, default=0.0, help="最小置信度 0~1")
    add("--temperature", type=float, default=0.0, help="模型温度")
    add("--max-model-calls", type=int, default=None, help="模型调用上限")
    add("--audit-path", default="Trade/backtest_audit.jsonl", help="审计日志路径")
    add("-v", "--visualize", action="store_true", help="运行后生成图表")
    add("--visualize-only", action="store_true", help="只显示上一次结果的图表")
    add("--save-chart", default=None, help="保存图表路径")
    args = parser.parse_args()

    try:
        path = audit_file(args.audit_path)
        if not args.visualize_only:
            result = asyncio.run(run_backtest(build_config(args), emit=_progress))
            print_result(result)
            write_audit(path, result)
        if args.visualize or args.visualize_only:
            visualize(str(path), args.symbol, args.save_chart)
    except (ValueError, RuntimeError) as e:
        print(f"❌ 回测失败: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
