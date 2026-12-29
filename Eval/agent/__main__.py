"""Agent evaluation.

    python -m Eval.agent run                                  # offline, both engines, compared with the baseline
    python -m Eval.agent run --layer live --engine langgraph --k 5 --yes    # real model, costs money
    python -m Eval.agent compare Eval/runs/agent/<time>/report.json
    python -m Eval.agent update-baseline Eval/runs/agent/<time>/report.json

Exit codes: 0 pass; 1 worse than the baseline or below the floor; 2 not comparable or bad usage.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Before any project import: no user database, no trace files, no saved roles.
_TMP = tempfile.mkdtemp(prefix="fingent_eval_")
os.environ["FINGENT_MEMORY_DB"] = str(Path(_TMP) / "memory.db")
os.environ["FINGENT_AGENTIC_DB"] = str(Path(_TMP) / "agentic.db")
os.environ["FINGENT_DATABASE_URL"] = f"sqlite:///{_TMP}/history.db"
os.environ["FINGENT_OTEL"] = "0"

from Eval.agent import baseline as bl  # noqa: E402  # the environment above must be set first
from Eval.agent.runner import ENGINES, run_live, run_offline, save, select  # noqa: E402
from Eval.agent.world import load_json  # noqa: E402

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "runs" / "agent"


def _read(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _compare(
    report: Dict[str, Any], base_path: Optional[Path], partial: bool
) -> tuple[int, str]:
    base = _read(base_path or bl.baseline_path(report))
    result = bl.compare(base, report, bl.load_gate(report["layer"]), partial)
    return result["exit_code"], bl.render(base, report, result)


def estimate_calls(engine: str, only: Optional[List[str]], k: int) -> int:
    """Lower bound: calls the scripted model needed for the same tasks, times k."""
    known = _read(bl.BASELINES / "offline.json").get("tasks") or {}
    tasks = select(load_json("tasks.json")["tasks"], only)
    # A task without an offline record yet counts as the usual single-role run: 4 calls.
    per_task = (
        known.get(f"{engine}/{t['id']}", {}).get("model_calls_mean", 4) for t in tasks
    )
    return math.ceil(k * sum(per_task))


def _run(args: argparse.Namespace) -> int:
    only = [s.strip() for s in args.only.split(",") if s.strip()] or None
    if args.k < 1:
        raise ValueError("--k must be at least 1")
    if args.layer == "offline":
        engines = [args.engine] if args.engine else list(ENGINES)
        report, details = asyncio.run(run_offline(engines, only, args.k, args.verbose))
    else:
        from config import get_settings

        engine = args.engine or "langgraph"
        settings = get_settings()
        low = estimate_calls(engine, only, args.k)
        print(
            f"真实模型：{settings.model_name}，引擎 {engine}，每题 {args.k} 次，"
            f"至少约 {low} 次模型调用（真实模型常会多查几次，按 1.5–3 倍估算）。"
        )
        if not args.yes:
            print("会产生费用；确认后加 --yes 运行。", file=sys.stderr)
            return bl.NOT_COMPARABLE
        if not settings.qianwen_api_key:
            print("没有 QIANWEN_API_KEY。", file=sys.stderr)
            return bl.NOT_COMPARABLE
        report, details = asyncio.run(
            run_live(engine, args.k, only, args.max_calls, args.verbose)
        )
    out = args.out / datetime.now().strftime("%Y%m%d_%H%M%S")
    path = save(out, report, details)
    code, text = _compare(report, None, partial=bool(only or args.engine))
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"报告：{path}")
    return code


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m Eval.agent",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="运行任务并与基准比较")
    run.add_argument("--layer", choices=["offline", "live"], default="offline")
    run.add_argument(
        "--engine", choices=ENGINES, help="离线层默认两个都跑，真实模型层默认 langgraph"
    )
    run.add_argument(
        "--k", type=int, default=1, help="每题重复次数；真实模型层至少 5 次才能比较"
    )
    run.add_argument("--only", default="", help="只跑这些任务，逗号分隔")
    run.add_argument("--max-calls", type=int, help="真实模型调用达到这个数就停")
    run.add_argument("--yes", action="store_true", help="确认真实模型的费用")
    run.add_argument("--out", type=Path, default=DEFAULT_OUT)
    run.add_argument("-v", "--verbose", action="store_true", help="显示引擎自己的日志")
    cmp = sub.add_parser("compare", help="把已有报告与基准比较")
    cmp.add_argument("report", type=Path)
    cmp.add_argument("--baseline", type=Path, help="默认按报告的层和引擎选择")
    cmp.add_argument("--partial", action="store_true", help="允许只包含一部分任务")
    upd = sub.add_parser("update-baseline", help="用这份报告替换基准")
    upd.add_argument("report", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return _run(args)
        report = _read(args.report)
        if args.command == "compare":
            code, text = _compare(report, args.baseline, args.partial)
            print(text)
            return code
        print(f"已更新：{bl.update(report, bl.load_gate(report['layer']))}")
        return 0
    except (OSError, ValueError) as e:
        print(f"错误：{e}", file=sys.stderr)
        return bl.NOT_COMPARABLE


if __name__ == "__main__":
    sys.exit(main())
