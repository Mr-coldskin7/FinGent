"""引擎对比评测：同一批用例，LangGraph 版 vs agentic（Pydantic AI）版各跑 K 次，并排出报告。

    uv run python -m Eval.engine_compare --k 3
    uv run python -m Eval.engine_compare --k 1 --only chat,single_morefit
    uv run python -m Eval.engine_compare --from-reports <langgraph/report.json> <agentic/report.json>

对比维度：
- 两边共有：能跑通 / 跑得对（Wilson 95% 区间）、p50 / p95 延迟、降级率、路由分布、最终投票分布；
- 仅 agentic：任务图形状（任务数 / 层数 / 用到的角色 / 自创角色）、LLM 请求数与 token、
  以及 "主 agent 的结论与确定性加权投票（LangGraph 版的决策方式）是否一致"。

注意：这衡量的是可靠性与编排行为，不衡量决策准确率；会真实调用 LLM，消耗配额。
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from Eval.reliability import (
    DEFAULT_CASES,
    PROJECT_ROOT,
    build_graph,
    load_cases,
    run_suite,
)

DEFAULT_OUT = PROJECT_ROOT / "Eval" / "compare"
ENGINES = ("langgraph", "agentic")


def _mean(values: List[Optional[float]]) -> Optional[float]:
    xs = [v for v in values if v is not None]
    return round(sum(xs) / len(xs), 2) if xs else None


def _count(items: List[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for i in items:
        out[i] = out.get(i, 0) + 1
    return out


def agentic_stats(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """某个用例下 agentic 版各次运行的编排统计（纯函数）。"""
    extras = [r.get("engine_extra") or {} for r in runs]
    judged = [e for e in extras if e.get("agrees_with_reference") is not None]
    agree = sum(1 for e in judged if e["agrees_with_reference"])
    return {
        "reference_judged": len(judged),
        "reference_agree": agree,
        "reference_agree_rate": round(agree / len(judged), 3) if judged else None,
        "decision_sources": _count(
            [e["decision_source"] for e in extras if e.get("decision_source")]
        ),
        "dag_tasks_mean": _mean([e.get("dag_tasks") for e in extras]),
        "dag_layers_mean": _mean([e.get("dag_layers") for e in extras]),
        "dag_graphs_mean": _mean([e.get("dag_graphs") for e in extras]),
        "roles": _count([role for e in extras for role in e.get("dag_roles") or []]),
        "created_agents": _count(
            [a for e in extras for a in e.get("created_agents") or []]
        ),
        "llm_requests_mean": _mean([e.get("llm_requests") for e in extras]),
        "input_tokens_mean": _mean([e.get("input_tokens") for e in extras]),
        "output_tokens_mean": _mean([e.get("output_tokens") for e in extras]),
    }


def compare(reports: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """把各引擎的可靠性报告并成一份对比（纯函数，可单测）。"""
    case_ids: List[str] = []
    for rep in reports.values():
        for c in rep["cases"]:
            if c["case_id"] not in case_ids:
                case_ids.append(c["case_id"])

    cases = []
    for cid in case_ids:
        row: Dict[str, Any] = {"case_id": cid, "engines": {}}
        for engine, rep in reports.items():
            summary = next((c for c in rep["cases"] if c["case_id"] == cid), None)
            if summary is None:
                continue
            entry = dict(summary)
            if engine == "agentic":
                entry["agentic"] = agentic_stats(
                    [r for r in rep["runs"] if r["case_id"] == cid]
                )
            row["engines"][engine] = entry
        cases.append(row)

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "k": {engine: rep.get("k") for engine, rep in reports.items()},
        "engines": list(reports),
        "cases": cases,
    }


def _ci(c: Dict[str, Any], key: str) -> str:
    lo, hi = c[f"{key}_ci95"]
    return f"{c[f'{key}_ok']}/{c['runs']} [{lo:.2f}, {hi:.2f}]"


def _dist(d: Dict[str, int]) -> str:
    return (
        ", ".join(f"{k}×{v}" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))
        or "—"
    )


def _fmt(v: Any, suffix: str = "") -> str:
    return "—" if v is None else f"{v}{suffix}"


def render_markdown(cmp: Dict[str, Any]) -> str:
    lines = [
        f"# FinGent 引擎对比报告 · {cmp['generated_at']}",
        "",
        "K = " + "，".join(f"{e}: {k}" for e, k in cmp["k"].items()),
        "",
        "> 「能跑通」= 无异常 + 状态合法 + 有结果。「跑得对」= 能跑通 + 路由符合预期 + 无降级 agent + 投票合法。",
        "> 本报告对比可靠性与编排行为，不衡量决策准确率。样本量小的时候看区间，不要看点估计。",
        "",
        "## 可靠性与延迟",
        "",
        "| 用例 | 引擎 | 能跑通 [95% CI] | 跑得对 [95% CI] | p50 | p95 | 降级率 | 路由 | 最终投票 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in cmp["cases"]:
        for engine, c in row["engines"].items():
            deg = (
                "—"
                if c["degraded_run_rate"] is None
                else f"{c['degraded_run_rate']:.0%}"
            )
            lines.append(
                f"| {row['case_id']} | {engine} | {_ci(c, 'pipeline')} | {_ci(c, 'strict')} "
                f"| {_fmt(c['latency_p50_s'], 's')} | {_fmt(c['latency_p95_s'], 's')} | {deg} "
                f"| {_dist(c['routes'])} | {_dist(c['final_votes'])} |"
            )

    lines += [
        "",
        "## agentic 版的编排行为",
        "",
        "| 用例 | 任务数(均) | 层数(均) | 任务图数(均) | 用到的角色 | 自创角色 | LLM 请求(均) | 输入/输出 token(均) | 与加权投票一致 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    any_agentic = False
    for row in cmp["cases"]:
        a = (row["engines"].get("agentic") or {}).get("agentic")
        if not a:
            continue
        any_agentic = True
        agree = (
            f"{a['reference_agree']}/{a['reference_judged']}"
            if a["reference_judged"]
            else "—"
        )
        lines.append(
            f"| {row['case_id']} | {_fmt(a['dag_tasks_mean'])} | {_fmt(a['dag_layers_mean'])} "
            f"| {_fmt(a['dag_graphs_mean'])} | {_dist(a['roles'])} | {_dist(a['created_agents'])} "
            f"| {_fmt(a['llm_requests_mean'])} "
            f"| {_fmt(a['input_tokens_mean'])} / {_fmt(a['output_tokens_mean'])} | {agree} |"
        )
    if not any_agentic:
        lines.append("| — | 本次没有 agentic 运行 | | | | | | | |")
    lines += [
        "",
        "「与加权投票一致」= 主 agent 的最终结论与对同一批子 agent 报告做确定性加权投票"
        "（LangGraph 版的决策方式）的结果相同的次数 / 有投票可比的次数。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="FinGent 引擎对比评测（LangGraph vs agentic）"
    )
    parser.add_argument("--k", type=int, default=3, help="每个用例每个引擎的运行次数")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--only", type=str, default="", help="逗号分隔的用例 id")
    parser.add_argument(
        "--engines", type=str, default=",".join(ENGINES), help="要跑的引擎，逗号分隔"
    )
    parser.add_argument(
        "--from-reports",
        nargs=2,
        type=Path,
        metavar=("LANGGRAPH_REPORT", "AGENTIC_REPORT"),
        help="不运行，直接用两份已有的 reliability report.json 生成对比",
    )
    args = parser.parse_args(argv)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out / stamp
    reports: Dict[str, Dict[str, Any]] = {}

    if args.from_reports:
        for engine, path in zip(ENGINES, args.from_reports):
            reports[engine] = json.loads(path.read_text(encoding="utf-8"))
    else:
        engines = [e.strip() for e in args.engines.split(",") if e.strip()]
        unknown = [e for e in engines if e not in ENGINES]
        if unknown:
            raise SystemExit(f"未知引擎: {unknown}（可选: {list(ENGINES)}）")
        only = [s.strip() for s in args.only.split(",") if s.strip()] or None
        cases = load_cases(args.cases, only)
        total = len(cases) * args.k * len(engines)
        print(
            f"用例 {len(cases)} 个 × K={args.k} × 引擎 {len(engines)} = {total} 次运行（会消耗 LLM 配额）"
        )
        for engine in engines:
            print(f"\n===== engine: {engine} =====")
            engine_dir = out_dir / engine
            engine_dir.mkdir(parents=True, exist_ok=True)
            report = asyncio.run(
                run_suite(
                    build_graph(engine),
                    cases,
                    args.k,
                    engine_dir / "trace.jsonl",
                    engine_dir / "run_log.jsonl",
                )
            )
            report["engine"] = engine
            (engine_dir / "report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
            reports[engine] = report

    out_dir.mkdir(parents=True, exist_ok=True)
    cmp = compare(reports)
    (out_dir / "compare.json").write_text(
        json.dumps(cmp, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    md = render_markdown(cmp)
    (out_dir / "compare.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"产物目录: {out_dir}")


if __name__ == "__main__":
    main()
