"""Run the task set and summarise it. Nothing here decides pass or fail across runs; see baseline.py."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import io
import json
import os
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from langchain_core.callbacks import BaseCallbackHandler

from Eval.agent.grading import grade, observe
from Eval.agent.world import World, installed, load_json
from Eval.reliability import PROJECT_ROOT, percentile, wilson_interval

ENGINES = ("langgraph", "agentic")
SCHEMA = 1
EVAL_USER = "eval_agent"


class Meter(BaseCallbackHandler):
    """Counts model calls and tokens of the LangGraph engine."""

    def __init__(self) -> None:
        self.calls = self.input_tokens = self.output_tokens = 0
        self.errors: List[str] = []

    def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
        self.calls += 1

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        for generation in (g for row in response.generations for g in row):
            usage = getattr(generation.message, "usage_metadata", None) or {}
            self.input_tokens += usage.get("input_tokens", 0)
            self.output_tokens += usage.get("output_tokens", 0)

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        self.errors.append(f"{type(error).__name__}: {str(error)[:200]}")


def digest(*parts: Any) -> str:
    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def git_commit() -> tuple[str, bool]:
    """(commit, dirty). The sandbox image has no .git, so the launcher passes the values in."""
    given = os.getenv("FINGENT_EVAL_COMMIT")
    if given:
        return given.removesuffix("-dirty"), given.endswith("-dirty")

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return git("rev-parse", "--short=12", "HEAD"), bool(
            git("status", "--porcelain")
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


# ───────────────────────── engines ─────────────────────────
def build_engine(
    engine: str, meter: Meter, script: Any = None, *, memory_manager: Any = None
) -> Any:
    """`script` set = offline; otherwise the model configured in the environment."""
    if engine == "agentic":
        from LLM.agentic import assemble_agentic_runner
        from LLM.agentic.store import InMemoryMessageStore

        models: Dict[str, Any] = {}
        if script is not None:
            from Eval.agent.scripted import orchestrator, subagent

            models = {
                "model": orchestrator(script),
                "subagent_model": subagent(script),
            }
        return assemble_agentic_runner(
            store=InMemoryMessageStore(),
            memory_manager=memory_manager,
            persist_skills=False,
            **models,
        )
    if engine != "langgraph":
        raise ValueError(f"unknown engine: {engine}")
    from langgraph.checkpoint.memory import MemorySaver

    from LLM.graph import assemble_fin_graph

    if script is not None:
        from Eval.agent.scripted import ScriptedChatModel

        model: Any = ScriptedChatModel(script=script, callbacks=[meter])
    else:
        from LLM.llm import create_chat_model

        model = create_chat_model(callbacks=[meter])
    return assemble_fin_graph(model, MemorySaver(), memory_manager)


async def run_once(
    engine: Any, world: World, meter: Meter, task: Dict[str, Any], thread_id: str
) -> Dict[str, Any]:
    world.begin(task.get("tools"))
    before, errors_before = meter.calls, len(meter.errors)
    tokens_before = (meter.input_tokens, meter.output_tokens)
    events: List[Dict[str, Any]] = []
    result: Dict[str, Any] = {}
    error: Optional[str] = None
    start = time.perf_counter()
    try:
        result = await asyncio.wait_for(
            engine.run(
                task["query"],
                thread_id,
                user_id=EVAL_USER,
                agents=task.get("agents"),
                progress_cb=lambda e: events.append(e),
            ),
            timeout=task.get("timeout_s", 300),
        )
    except asyncio.TimeoutError:
        error = "timeout"
    except Exception as e:  # recorded as an errored run, the rest of the plan continues
        error = f"{type(e).__name__}: {str(e)[:200]}"
    latency = time.perf_counter() - start
    if error is None and len(meter.errors) > errors_before:
        # LangGraph turns a failed model call into a HOLD; that is an outage, not an opinion.
        error = f"model call failed: {meter.errors[errors_before]}"
    obs = observe(result, events, world.calls, error)
    checks = grade(task["expect"], obs)
    usage = result.get("usage") or {}
    return {
        "observation": obs,
        "checks": checks,
        "errored": obs["error"] is not None,
        "passed": obs["error"] is None and all(checks.values()),
        "latency_s": round(latency, 2),
        "model_calls": usage.get("requests", meter.calls - before),
        "tool_calls": len(world.calls),
        "input_tokens": usage.get(
            "input_tokens", meter.input_tokens - tokens_before[0]
        ),
        "output_tokens": usage.get(
            "output_tokens", meter.output_tokens - tokens_before[1]
        ),
    }


# ───────────────────────── summary ─────────────────────────
def agreement(values: List[Any]) -> Optional[float]:
    """Share of runs that gave the most common value; 1.0 = every run agreed."""
    if not values:
        return None
    keys = [json.dumps(v, ensure_ascii=False, sort_keys=True) for v in values]
    return round(Counter(keys).most_common(1)[0][1] / len(keys), 3)


def _mean(values: List[float]) -> float:
    return round(sum(values) / len(values), 2) if values else 0.0


def summarise(
    task_digest: str, category: str, runs: List[Dict[str, Any]]
) -> Dict[str, Any]:
    n, passed = len(runs), sum(r["passed"] for r in runs)
    # An errored run gave no answer, so it says nothing about whether answers agree.
    seen = [r["observation"] for r in runs if not r["errored"]]
    checks: Dict[str, List[int]] = {}
    for r in runs:
        for name, ok in r["checks"].items():
            row = checks.setdefault(name, [0, 0])
            row[0] += bool(ok and not r["errored"])
            row[1] += 1
    return {
        "digest": task_digest,
        "category": category,
        "runs": n,
        "passed": passed,
        "errored": sum(r["errored"] for r in runs),
        "pass_rate": round(passed / n, 3) if n else 0.0,
        "ci95": [round(x, 3) for x in wilson_interval(passed, n)],
        "consistency": {
            "route": agreement([o["route"] for o in seen]),
            "roles": agreement([o["roles"] for o in seen]),
            "final_vote": agreement([o["final_vote"] for o in seen]),
            "tools": agreement([sorted({c["name"] for c in o["calls"]}) for o in seen]),
        },
        "checks": checks,
        "latency_p50_s": percentile([r["latency_s"] for r in runs], 50),
        "latency_p95_s": percentile([r["latency_s"] for r in runs], 95),
        "model_calls_mean": _mean([r["model_calls"] for r in runs]),
        "tool_calls_mean": _mean([r["tool_calls"] for r in runs]),
        "input_tokens_mean": _mean([r["input_tokens"] for r in runs]),
        "output_tokens_mean": _mean([r["output_tokens"] for r in runs]),
    }


def _report(layer: str, engine: str, model: str, k: int) -> Dict[str, Any]:
    commit, dirty = git_commit()
    return {
        "schema": SCHEMA,
        "status": "ok",
        "layer": layer,
        "engine": engine,
        "model": model,
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": commit,
        "dirty": dirty,
        "k": k,
        "stopped_early": None,
        "tasks": {},
    }


def select(
    tasks: List[Dict[str, Any]], only: Optional[List[str]]
) -> List[Dict[str, Any]]:
    unknown = set(only or []) - {t["id"] for t in tasks}
    if unknown:
        raise ValueError(f"unknown tasks: {sorted(unknown)}")
    return [t for t in tasks if not only or t["id"] in only]


@contextlib.contextmanager
def _quiet(verbose: bool):
    """The engines print their progress; keep it out of the way."""
    with (
        contextlib.redirect_stdout(io.StringIO())
        if not verbose
        else contextlib.nullcontext()
    ):
        yield


# ───────────────────────── layers ─────────────────────────
async def run_offline(
    engines: Sequence[str],
    only: Optional[List[str]] = None,
    k: int = 1,
    verbose: bool = False,
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Scripted tasks, negative probes, memory sessions and retrieval cases."""
    from Eval.agent.scripted import Script

    spec, offline, fixtures = (
        load_json("tasks.json"),
        load_json("offline.json"),
        load_json("fixtures.json"),
    )
    # Memory is a sequence of sessions, available only with scripted models.
    include_memory = not only or "memory" in only
    requested = [name for name in only or [] if name != "memory"]
    tasks = [] if only and not requested else select(spec["tasks"], requested)
    report = _report("offline", "+".join(engines), "scripted", k)
    details: List[Dict[str, Any]] = []
    for engine in engines:
        world, script, meter = World(fixtures), Script(), Meter()
        with installed(world):
            runner = build_engine(engine, meter, script) if tasks else None
            for task in tasks:
                base = offline["scripts"][task["id"]]
                jobs = [(task["id"], base, None)] + [
                    (f"probe:{p['id']}", {**base, **p["patch"]}, p["fails"])
                    for p in offline["probes"]
                    if p["task"] == task["id"]
                ]
                for name, data, must_fail in jobs:
                    runs = []
                    for i in range(k):
                        script.data = copy.deepcopy(data)
                        with _quiet(verbose):
                            run = await run_once(
                                runner, world, meter, task, f"{name}-{i}"
                            )
                        if must_fail:
                            caught = run["checks"][must_fail] is False
                            run["checks"] = {f"caught_by_{must_fail}": caught}
                            run["passed"] = caught and not run["errored"]
                        runs.append(run)
                    key = f"{engine}/{name}"
                    report["tasks"][key] = summarise(
                        digest(task, data, must_fail, fixtures), task["category"], runs
                    )
                    details += [
                        {"task": key, "run": i, **r} for i, r in enumerate(runs)
                    ]
            if include_memory:
                from Eval.agent.memory import run_sessions

                case = offline["memory"]
                task = select(spec["tasks"], [case["task"]])[0]
                data = offline["scripts"][task["id"]]
                grouped: Dict[str, List[Dict[str, Any]]] = {}
                for i in range(k):
                    with _quiet(verbose):
                        sessions = await run_sessions(engine, world, task, data, case)
                    for phase, run in sessions.items():
                        key = f"{engine}/memory_{phase}"
                        grouped.setdefault(key, []).append(run)
                        details.append({"task": key, "run": i, **run})
                for key, runs in grouped.items():
                    report["tasks"][key] = summarise(
                        digest(key, case, task, data, fixtures), "memory", runs
                    )
    if not only:
        from Eval.agent.retrieval import run_cases

        source = load_json("retrieval.json")["sections"]
        with _quiet(verbose):
            cases = run_cases()
        for item in cases:
            case, checks = item["case"], item["checks"]
            ok = all(checks.values())
            key = f"retrieval/{case['id']}"
            report["tasks"][key] = {
                "digest": digest(case, source),
                "category": "retrieval",
                "runs": 1,
                "passed": int(ok),
                "errored": 0,
                "pass_rate": float(ok),
                "ci95": [round(x, 3) for x in wilson_interval(int(ok), 1)],
                "checks": {name: [int(v), 1] for name, v in checks.items()},
            }
            details.append({"task": key, "run": 0, "passed": ok, "text": item["text"]})
    return report, details


async def run_live(
    engine: str,
    k: int,
    only: Optional[List[str]] = None,
    max_calls: Optional[int] = None,
    verbose: bool = False,
    log: Callable[[str], None] = print,
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """The configured model, fixed tools. Rounds go task by task so that drift hits all tasks alike."""
    from config import get_settings

    spec, fixtures = load_json("tasks.json"), load_json("fixtures.json")
    tasks = select(spec["tasks"], only)
    report = _report("live", engine, get_settings().model_name, k)
    details: List[Dict[str, Any]] = []
    grouped: Dict[str, List[Dict[str, Any]]] = {t["id"]: [] for t in tasks}
    world, meter, spent = World(fixtures), Meter(), 0
    with installed(world):
        runner = build_engine(engine, meter)
        for i in range(k):
            for task in tasks:
                if max_calls is not None and spent >= max_calls:
                    report["stopped_early"] = f"reached --max-calls {max_calls}"
                    break
                with _quiet(verbose):
                    run = await run_once(
                        runner, world, meter, task, f"live-{task['id']}-{i}"
                    )
                spent += run["model_calls"]
                grouped[task["id"]].append(run)
                details.append({"task": f"{engine}/{task['id']}", "run": i, **run})
                failed = [n for n, ok in run["checks"].items() if not ok]
                mark = "ERROR" if run["errored"] else "ok" if run["passed"] else "FAIL"
                log(
                    f"[{i + 1}/{k}] {task['id']}: {mark} {run['latency_s']}s "
                    f"{run['model_calls']} calls {failed or ''}"
                )
    for task in tasks:
        report["tasks"][f"{engine}/{task['id']}"] = summarise(
            digest(task, fixtures), task["category"], grouped[task["id"]]
        )
    return report, details


def save(out: Path, report: Dict[str, Any], details: List[Dict[str, Any]]) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "runs.jsonl").open("w", encoding="utf-8") as fp:
        for row in details:
            fp.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    path = out / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")
    return path
