"""Real engine output against the types the frontend declares, so a renamed field fails here."""

import dataclasses
import re
from pathlib import Path

import pytest

import api_server
from Data.memory import UserRule
from Eval.agent.runner import Meter, build_engine
from Eval.agent.scripted import Script
from Eval.agent.world import World, installed, load_json

TYPES = Path(api_server.__file__).parent / "Frontend" / "src" / "types" / "index.ts"
pytestmark = pytest.mark.skipif(not TYPES.is_file(), reason="Frontend is not here")


def interface(name: str) -> dict[str, str]:
    """Top-level fields of a TypeScript interface: name -> type text."""
    source = re.sub(r"/\*.*?\*/", "", TYPES.read_text(encoding="utf-8"), flags=re.S)
    match = re.search(rf"export interface {name} \{{\n(.*?)\n\}}", source, re.S)
    assert match, f"interface {name} not found"
    return {
        m[1]: m[3].strip()
        for m in re.finditer(r"^  (\w+)(\??): ([^\n]*?);?$", match[1], re.M)
    }


def union(text: str) -> set[str]:
    return set(re.findall(r"'([^']+)'", text))


@pytest.mark.parametrize("engine", ["langgraph", "agentic"])
@pytest.mark.parametrize(
    "task_id",
    ["rag_cite", "format_multi_vote", "route_chat", "route_clarify", "route_sector"],
)
async def test_chat_response_matches_frontend_types(engine, task_id):
    task = next(t for t in load_json("tasks.json")["tasks"] if t["id"] == task_id)
    script = Script()
    script.data = load_json("offline.json")["scripts"][task_id]
    with installed(World()):
        result = await build_engine(engine, Meter(), script).run(
            task["query"], f"contract-{task_id}", agents=task.get("agents")
        )
    response = api_server._build_chat_response(result, "t1")

    assert set(response) <= set(interface("ChatResponse"))
    route, declared = response["route_info"], interface("RouteInfo")
    assert set(declared) <= set(route)
    assert route["mode"] in union(declared["mode"])
    assert route["source"] in union(declared["source"])
    votes = [response[k] for k in ("decision",) if k in response]
    votes += (response.get("detailed_analysis") or {}).get("decisions") or []
    for vote in votes:
        assert {"symbol", "vote", "reason"} <= set(vote)
        assert set(vote) <= set(interface("Decision"))
    if "final_decision" in response:
        required = set(interface("FinalDecision")) - {"details"}
        assert required <= set(response["final_decision"])


def test_memory_rule_matches_frontend_type():
    sent = {f.name for f in dataclasses.fields(UserRule)}
    assert set(interface("MemoryRule")) <= sent
