"""Compare a report with the baseline under version control, allowing for sampling noise."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from Eval.reliability import wilson_interval

HERE = Path(__file__).resolve().parent
BASELINES = HERE / "baselines"

PASS, GATE_FAILED, NOT_COMPARABLE = 0, 1, 2
_TIMING = ("latency_p50_s", "latency_p95_s")


def baseline_path(report: Dict[str, Any], root: Path = BASELINES) -> Path:
    name = "offline" if report["layer"] == "offline" else f"live-{report['engine']}"
    return root / f"{name}.json"


def load_gate(layer: str) -> Dict[str, Any]:
    return json.loads((HERE / "gates.json").read_text(encoding="utf-8"))[layer]


def diff_interval(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """95% interval of (rate 2 - rate 1), Newcombe's method on two Wilson intervals."""
    p1, p2 = k1 / n1, k2 / n2
    lo1, hi1 = wilson_interval(k1, n1)
    lo2, hi2 = wilson_interval(k2, n2)
    d = p2 - p1
    return (
        d - math.sqrt((p2 - lo2) ** 2 + (hi1 - p1) ** 2),
        d + math.sqrt((hi2 - p2) ** 2 + (p1 - lo1) ** 2),
    )


def verdict(old: Dict[str, Any], new: Dict[str, Any], exact: bool) -> Dict[str, Any]:
    k1, n1, k2, n2 = old["passed"], old["runs"], new["passed"], new["runs"]
    lo, hi = diff_interval(k1, n1, k2, n2)
    delta = k2 / n2 - k1 / n1
    if delta == 0:
        kind = "same"
    elif exact or lo > 0 or hi < 0:
        kind = "better" if delta > 0 else "worse"
    else:
        kind = "maybe_better" if delta > 0 else "maybe_worse"
    return {
        "verdict": kind,
        "old": f"{k1}/{n1}",
        "new": f"{k2}/{n2}",
        "delta": round(delta, 3),
        "ci95": [round(lo, 3), round(hi, 3)],
    }


def _totals(tasks: List[Dict[str, Any]]) -> Dict[str, int]:
    return {k: sum(t[k] for t in tasks) for k in ("passed", "runs", "errored")}


def compare(
    base: Dict[str, Any],
    report: Dict[str, Any],
    gate: Dict[str, Any],
    partial: bool = False,
) -> Dict[str, Any]:
    """Exit code: 0 pass, 1 worse than the baseline or below the floor, 2 not comparable."""
    blocked: List[str] = []
    failures: List[str] = []
    notes: List[str] = []
    rows: Dict[str, Dict[str, Any]] = {}
    old_tasks, new_tasks = base.get("tasks") or {}, report["tasks"]

    if base.get("status") != "ok":
        blocked.append("基准尚未建立")
    if report.get("stopped_early"):
        blocked.append(f"运行提前停止：{report['stopped_early']}")
    for key in ("model", "engine"):
        if base.get(key) and base[key] != report[key]:
            notes.append(f"{key} 不同：基准 {base[key]}，本次 {report[key]}")

    for name in sorted(set(old_tasks) | set(new_tasks)):
        old, new = old_tasks.get(name), new_tasks.get(name)
        if new is None or not new["runs"]:
            rows[name] = {"verdict": "missing"}
            if not partial:
                blocked.append(f"{name} 没有运行")
        elif new["runs"] < gate["min_runs"]:
            rows[name] = {
                "verdict": "too_few_runs",
                "new": f"{new['passed']}/{new['runs']}",
            }
            blocked.append(
                f"{name} 只运行了 {new['runs']} 次，至少要 {gate['min_runs']} 次"
            )
        elif old is None:
            rows[name] = {"verdict": "new", "new": f"{new['passed']}/{new['runs']}"}
            if base.get("status") == "ok":
                blocked.append(f"{name} 不在基准里")
        elif old["digest"] != new["digest"]:
            rows[name] = {"verdict": "task_changed"}
            blocked.append(f"{name} 的题目或固定数据改过，不能和旧基准比")
        else:
            rows[name] = verdict(old, new, gate["exact"])
            if rows[name]["verdict"] == "worse":
                failures.append(
                    f"{name} 变差：{rows[name]['old']} → {rows[name]['new']}"
                )

    totals = _totals(list(new_tasks.values()))
    overall: Dict[str, Any] = dict(totals)
    if totals["runs"]:
        if totals["errored"] / totals["runs"] > gate["max_error_rate"]:
            blocked.append(
                f"{totals['errored']}/{totals['runs']} 次运行因接口报错或超时没有结果"
            )
        # The floor fails only when even the upper end of the interval is below it.
        rate = totals["passed"] / totals["runs"]
        ceiling = (
            rate
            if gate["exact"]
            else wilson_interval(totals["passed"], totals["runs"])[1]
        )
        if ceiling < gate["min_pass_rate"]:
            failures.append(f"总通过率 {rate:.0%} 低于门槛 {gate['min_pass_rate']:.0%}")
        shared = [n for n in rows if "delta" in rows[n]]
        if shared:
            overall |= verdict(
                _totals([old_tasks[n] for n in shared]),
                _totals([new_tasks[n] for n in shared]),
                gate["exact"],
            )
            if overall["verdict"] == "worse":
                failures.append(f"总体变差：{overall['old']} → {overall['new']}")

    code = GATE_FAILED if failures else NOT_COMPARABLE if blocked else PASS
    return {
        "exit_code": code,
        "failures": failures,
        "blocked": blocked,
        "notes": notes,
        "overall": overall,
        "tasks": rows,
    }


_LABEL = {
    "better": "变好",
    "worse": "变差",
    "maybe_better": "可能变好（在波动范围内）",
    "maybe_worse": "可能变差（在波动范围内）",
    "same": "不变",
    "new": "新题",
    "missing": "未运行",
    "too_few_runs": "次数不足",
    "task_changed": "题目已改",
}


def _agree(task: Optional[Dict[str, Any]]) -> str:
    c = (task or {}).get("consistency")
    if not c:
        return "—"
    return " / ".join(
        "—" if c[k] is None else f"{c[k]:.0%}" for k in ("route", "roles", "final_vote")
    )


def render(base: Dict[str, Any], report: Dict[str, Any], result: Dict[str, Any]) -> str:
    lines = [
        f"# Agent 评测：{report['layer']} · {report['engine']} · {report['model']}",
        "",
        f"本次：{report['date']}，commit {report['commit']}{'（有未提交改动）' if report['dirty'] else ''}，每题 {report['k']} 次",
    ]
    if base.get("status") == "ok":
        lines.append(
            f"基准：{base['date']}，commit {base['commit']}，模型 {base['model']}，每题 {base['k']} 次"
        )
    else:
        lines.append("基准：尚未建立")
    lines += [
        "",
        "| 任务 | 基准 | 本次 | 结论 | 差值 95% 区间 | 一致率 路由/角色/投票（基准 → 本次） | 耗时 p50 / p95 | 模型调用 | 未通过的检查 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, row in result["tasks"].items():
        old, new = (base.get("tasks") or {}).get(name), report["tasks"].get(name)
        failed = [
            f"{c} {ok}/{n}"
            for c, (ok, n) in ((new or {}).get("checks") or {}).items()
            if ok < n
        ]
        ci = "[{:+.2f}, {:+.2f}]".format(*row["ci95"]) if "ci95" in row else "—"
        timing = (
            f"{new['latency_p50_s']}s / {new['latency_p95_s']}s"
            if new and new.get("latency_p50_s") is not None
            else "—"
        )
        calls = new.get("model_calls_mean", "—") if new else "—"
        lines.append(
            f"| {name} | {row.get('old', '—')} | {row.get('new', '—')} | {_LABEL[row['verdict']]} "
            f"| {ci} | {_agree(old)} → {_agree(new)} | {timing} | {calls} | {'，'.join(failed) or '—'} |"
        )
    o = result["overall"]
    lines += ["", f"合计：{o['passed']}/{o['runs']} 通过，{o['errored']} 次没有结果"]
    for title, items in (
        ("门槛未过", result["failures"]),
        ("无法比较", result["blocked"]),
        ("注意", result["notes"]),
    ):
        if items:
            lines += ["", f"{title}：", *(f"- {x}" for x in items)]
    lines += [
        "",
        ["结果：通过", "结果：未通过门槛", "结果：不能与基准比较"][result["exit_code"]],
    ]
    return "\n".join(lines) + "\n"


def update(
    report: Dict[str, Any], gate: Dict[str, Any], root: Path = BASELINES
) -> Path:
    """Replace the baseline; refuses reports that would make a misleading one."""
    problems = []
    if report["dirty"]:
        problems.append("运行时有未提交改动，commit 对不上代码；先提交再重跑")
    if report.get("stopped_early"):
        problems.append("运行提前停止")
    thin = [n for n, t in report["tasks"].items() if t["runs"] < gate["min_runs"]]
    if thin:
        problems.append(f"每题至少 {gate['min_runs']} 次，次数不足：{'、'.join(thin)}")
    totals = _totals(list(report["tasks"].values()))
    if totals["errored"] > gate["max_error_rate"] * totals["runs"]:
        problems.append(f"{totals['errored']}/{totals['runs']} 次运行没有结果")
    if gate["exact"] and totals["passed"] < totals["runs"]:
        problems.append("离线层必须全部通过")
    path = baseline_path(report, root)
    old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    dropped = sorted(set(old.get("tasks") or {}) - set(report["tasks"]))
    if dropped or not covers_all_tasks(report):
        problems.append(
            f"没有跑完整套任务{'，缺少：' + '、'.join(dropped) if dropped else ''}"
        )
    if problems:
        raise ValueError("；".join(problems))
    kept = dict(report)
    if (
        report["layer"] == "offline"
    ):  # wall time of a scripted model is noise in the diff
        kept["tasks"] = {
            n: {k: v for k, v in t.items() if k not in _TIMING}
            for n, t in report["tasks"].items()
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(kept, ensure_ascii=False, indent=2) + "\n", "utf-8")
    return path


def covers_all_tasks(report: Dict[str, Any]) -> bool:
    from Eval.agent.world import load_json

    ids = [t["id"] for t in load_json("tasks.json")["tasks"]]
    engines = report["engine"].split("+")
    return all(f"{e}/{i}" in report["tasks"] for e in engines for i in ids)
