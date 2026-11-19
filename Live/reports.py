"""每日 / 每周简报（Markdown）。数据全部来自决策日志 + 本次运行的行情 frame。"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pandas as pd

from Journal.store import Decision, JournalStore
from Live.config import LiveConfig
from Live.daily import sleeve_targets
from Quant.params import strategy_version
from Quant.simulator import metrics, simulate

if TYPE_CHECKING:
    from Live.daily import RunReport

MODE = "live"
DD_LIMIT = -0.20
MIN_INDEPENDENT_SAMPLES = 30
INDEPENDENT_HORIZON = 20
SMALL_SAMPLE_BANNER = "【样本不足，仅供观察】"


def _pct(v: float | None, digits: int = 1) -> str:
    return "—" if v is None else f"{v * 100:+.{digits}f}%"


def _num(v: float | None, digits: int = 2) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def _ordered(cfg: LiveConfig) -> list[str]:
    held = [h.symbol for h in cfg.holdings]
    return [*held, *(s for s in cfg.universe if s not in held)]


def _sleeve(
    frame: pd.DataFrame, decisions: list[Decision], cfg: LiveConfig
) -> pd.Series | None:
    if not decisions:
        return None
    start = date.fromisoformat(decisions[0].trading_day)
    res = simulate(frame, sleeve_targets(decisions), cfg.params)
    eq = res.equity.loc[start:]
    return eq if len(eq) else None


def sleeve_table(
    store: JournalStore, cfg: LiveConfig, frames: dict[str, pd.DataFrame]
) -> list[dict]:
    """每股一行：纯量化 vs 一直持有（同一起点）的收益、信息比率与回撤。"""
    version = strategy_version(cfg.params)
    rows = []
    for sym in _ordered(cfg):
        frame = frames.get(sym)
        if frame is None:
            continue
        q = _sleeve(
            frame,
            store.decisions(MODE, symbol=sym, strategy="quant", version=version),
            cfg,
        )
        b = _sleeve(
            frame,
            store.decisions(MODE, symbol=sym, strategy="buy_hold", version=version),
            cfg,
        )
        if q is None or b is None:
            continue
        b = b.reindex(q.index).ffill()
        mq, mb = metrics(q, b), metrics(b, b)
        mdd = mq["max_drawdown"]
        rows.append(
            {
                "symbol": sym,
                "quant_return": mq["total_return"],
                "buy_hold_return": mb["total_return"],
                "information_ratio": mq["information_ratio"],
                "quant_max_drawdown": mdd,
                "dd_breach": mdd is not None and mdd < DD_LIMIT,
                "n_days": mq["n_days"],
            }
        )
    return rows


def _sleeve_markdown(rows: list[dict]) -> list[str]:
    if not rows:
        return ["（暂无袖子数据）"]
    out = [
        "| 股票 | 纯量化 | 一直持有 | 信息比率 | 量化最大回撤 | 天数 |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        dd = _pct(r["quant_max_drawdown"]) + (" ⚠ 超过 20%" if r["dd_breach"] else "")
        out.append(
            f"| {r['symbol']} | {_pct(r['quant_return'])} | {_pct(r['buy_hold_return'])} | "
            f"{_num(r['information_ratio'])} | {dd} | {r['n_days']} |"
        )
    return out


def daily_brief(
    store: JournalStore,
    cfg: LiveConfig,
    frames: dict[str, pd.DataFrame],
    trading_day: str | None,
    report: "RunReport",
) -> str:
    lines = [f"# 每日简报 {trading_day or '—'}", ""]
    lines.append(
        f"运行状态：**{report.status}**"
        + (f"（{report.reason}）" if report.reason else "")
    )
    if report.missing:
        lines.append(f"行情缺失：{', '.join(report.missing)}")
    if report.backfilled:
        lines.append(f"补算交易日：{', '.join(report.backfilled)}")
    if report.scored:
        lines.append(f"本次到期打分：{report.scored} 条")
    lines.append("")
    if report.status == "aborted":
        lines.append("本次运行中止，未产生决策；下次运行会自动重试。")
        return "\n".join(lines) + "\n"
    if report.status == "noop":
        lines.append("没有新的交易日，未产生新决策。以下为最近一次决策。")
        lines.append("")

    version = strategy_version(cfg.params)
    holdings = {h.symbol: h for h in cfg.holdings}
    latest: dict[str, Decision] = {}
    lines += [
        "## 量化目标仓位",
        "",
        "| 股票 | 目标仓位 | 较上次 | 满足条件 | 不可用条件 | 风控 |",
        "|---|---|---|---|---|---|",
    ]
    for sym in _ordered(cfg):
        ds = store.decisions(MODE, symbol=sym, strategy="quant", version=version)
        if not ds:
            lines.append(f"| {sym} | — | — | — | — | 无决策 |")
            continue
        d = ds[-1]
        latest[sym] = d
        prev = ds[-2].target_position if len(ds) > 1 else None
        change = "新" if prev is None else _pct(d.target_position - prev, 0)
        sig, risk = d.payload.get("signal") or {}, d.payload.get("risk") or {}
        caps = ", ".join(risk.get("caps") or []) or "—"
        if risk.get("rebalance") is False:
            caps += "（不调仓）"
        stale = "" if d.trading_day == trading_day else f" ({d.trading_day})"
        lines.append(
            f"| {sym}{' ★' if sym in holdings else ''}{stale} | {d.target_position:.0%} | {change} | "
            f"{', '.join(sig.get('met') or []) or '—'} | {', '.join(sig.get('unavailable') or []) or '—'} | "
            f"{caps} |"
        )

    if holdings:
        lines += [
            "",
            "## 我的持仓",
            "",
            "| 股票 | 股数 | 成本 | 最新收盘 | 浮盈亏 | 量化建议仓位 |",
            "|---|---|---|---|---|---|",
        ]
        for sym, h in holdings.items():
            frame = frames.get(sym)
            close = (
                float(frame["close"].iloc[-1])
                if frame is not None and len(frame)
                else None
            )
            pnl = (close - h.cost) * h.shares if close is not None else None
            pnl_pct = (close / h.cost - 1) if close is not None and h.cost > 0 else None
            pnl_s = "—" if pnl is None else f"{pnl:+,.2f}（{_pct(pnl_pct)}）"
            d = latest.get(sym)
            lines.append(
                f"| {sym} | {h.shares:g} | {h.cost:,.2f} | {_num(close)} | {pnl_s} | "
                f"{'—' if d is None else f'{d.target_position:.0%}'} |"
            )

    lines += [
        "",
        "## 模拟袖子",
        "",
        *_sleeve_markdown(sleeve_table(store, cfg, frames)),
        "",
        "> 纯量化模拟，不构成投资建议；只写决策日志，不下单。",
    ]
    return "\n".join(lines) + "\n"


def independent_samples(store: JournalStore, cfg: LiveConfig) -> int:
    version = strategy_version(cfg.params)
    counts: dict[str, int] = {}
    for d in store.decisions(MODE, strategy="quant", version=version):
        counts[d.symbol] = counts.get(d.symbol, 0) + 1
    return sum(n // INDEPENDENT_HORIZON for n in counts.values())


def weekly_brief(
    store: JournalStore, cfg: LiveConfig, frames: dict[str, pd.DataFrame], week_end: str
) -> str:
    end = date.fromisoformat(week_end)
    start = end - timedelta(days=6)
    in_week = lambda s: s is not None and start.isoformat() <= s[:10] <= end.isoformat()  # noqa: E731

    samples = independent_samples(store, cfg)
    lines = []
    if samples < MIN_INDEPENDENT_SAMPLES:
        lines.append(
            f"{SMALL_SAMPLE_BANNER}独立样本 {samples} < {MIN_INDEPENDENT_SAMPLES}"
        )
        lines.append("")
    lines += [
        f"# 每周简报 {start.isoformat()} ~ {week_end}",
        "",
        f"独立样本数（{INDEPENDENT_HORIZON} 日）：{samples}",
        "",
    ]

    lines += [
        "## 模拟袖子（自首次实时运行起）",
        "",
        *_sleeve_markdown(sleeve_table(store, cfg, frames)),
        "",
    ]

    outs = [o for o in store.outcomes(MODE) if in_week(o["exit_date"])]
    lines += ["## 本周到期结果", ""]
    if outs:
        lines += [
            "| 股票 | 决策日 | 期限 | 个股 | 基准 | 超额 | 波动率标准化超额 |",
            "|---|---|---|---|---|---|---|",
        ]
        for o in outs:
            lines.append(
                f"| {o['symbol']} | {o['trading_day']} | {o['horizon']} 日 | {_pct(o['stock_return'])} | "
                f"{_pct(o['bench_return'])} | {_pct(o['excess_return'])} | {_num(o['vol_norm_excess'])} |"
            )
    else:
        lines.append("（本周无到期结果）")

    runs = [r for r in store.runs() if in_week(r["started_at"])]
    missing = sum(len((r["detail"] or {}).get("missing") or []) for r in runs)
    aborted = sum(1 for r in runs if r["status"] == "aborted")
    version = strategy_version(cfg.params)
    late = sum(
        1
        for d in store.decisions(MODE, strategy="quant", version=version)
        if d.late and in_week(d.trading_day)
    )
    lines += [
        "",
        "## 运行健康",
        "",
        f"- 运行次数：{len(runs)}",
        f"- 行情缺失（股票·次）：{missing}",
        f"- 中止：{aborted}",
        f"- 晚到决策：{late}",
        "",
        f"> 主指标：相对一直持有的信息比率；约束：最大回撤 ≤ {abs(DD_LIMIT):.0%}。",
    ]
    return "\n".join(lines) + "\n"


def write_report(
    text: str, cfg: LiveConfig, kind: Literal["daily", "weekly"], day: str
) -> Path:
    path = cfg.reports_dir / kind / f"{day}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
