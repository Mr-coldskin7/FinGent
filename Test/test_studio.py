"""Agent studio: user-made roles, profiles and workflows survive a restart."""

import base64
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from LLM import registry, studio
from LLM.studio_api import build_router

PNG = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n....").decode()
SPEC = {
    "display_name": "估值怀疑者",
    "description": '专挑高估值的毛病: "太贵了"',
    "instructions": "# 身份\n你只相信现金流。\n---\n不要追高。",
    "tools": ["get_stock_price"],
    "color": "#a3e635",
    "avatar": "bot:3-1",
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "SKILLS_DIR", tmp_path / "skills")
    monkeypatch.setattr(registry, "_REGISTRY", {})
    monkeypatch.setattr(studio, "STUDIO_DIR", tmp_path / "studio")
    old = tmp_path / "skills" / "morefit" / "SKILL.md"
    old.parent.mkdir(parents=True)
    old.write_text(
        "---\nname: morefit\ndescription: 基本面\n---\n正文", encoding="utf-8"
    )
    registry.discover_skills()
    calls = []

    async def rebuild():
        calls.append(1)

    app = FastAPI()
    app.include_router(build_router(rebuild))
    c = TestClient(app)
    c.rebuilds = calls  # type: ignore[attr-defined]
    return c


def create(c, **over):
    r = c.post("/api/v1/studio/agents", json={**SPEC, **over})
    assert r.status_code == 200, r.text
    return r.json()["name"]


def test_new_role_is_registered_and_round_trips(client):
    name = create(client)
    assert client.rebuilds == [1]
    registry._REGISTRY.clear()
    registry.discover_skills()  # as after a restart
    info = registry.all_agents()[name]
    assert info.allowed_tools == ["get_stock_price"] and info.default_vote is False
    got = client.get(f"/api/v1/studio/agents/{name}").json()["agent"]
    assert {k: got[k] for k in SPEC} == SPEC and got["custom"] is True
    text = (registry.SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")
    assert text.count(studio.OUTPUT_HEADING) == 1 and '"decisions"' in text

    client.put(f"/api/v1/studio/agents/{name}", json={**SPEC, **got, "tools": []})
    again = client.get(f"/api/v1/studio/agents/{name}").json()["agent"]
    assert again["instructions"] == SPEC["instructions"] and again["tools"] == []


@pytest.mark.parametrize(
    "bad",
    [
        {"display_name": ""},
        {"instructions": "  "},
        {"tools": ["rm_rf"]},
        {"color": "red;}"},
        {"avatar": "<img src=x>"},
        {"avatar": "data:image/svg+xml;base64,PHN2Zz4="},
        {"avatar": PNG.replace("png", "jpeg")},
        {
            "avatar": "data:image/png;base64,"
            + base64.b64encode(b"\x89PNG" + b"0" * 300_000).decode()
        },
    ],
)
def test_bad_role_is_rejected(client, bad):
    r = client.post("/api/v1/studio/agents", json={**SPEC, **bad})
    assert r.status_code == 422 and not client.rebuilds


def test_built_in_role_only_takes_a_profile(client):
    from Risk.labels import agent_label

    url = "/api/v1/studio/agents/morefit"
    assert client.put(url, json=SPEC).status_code == 400
    assert client.delete(url).status_code == 400
    r = client.put(f"{url}/profile", json={"display_name": "老价值", "avatar": PNG})
    assert r.status_code == 200 and agent_label("morefit") == "老价值"
    assert client.get(url).json()["agent"]["instructions"] == "正文"


def flow(name="早会", **over):
    nodes = [{"agent": "morefit", "x": 1.5, "y": 2}]
    return {"name": name, "nodes": nodes, "edges": [], **over}


def test_workflow_crud_and_role_in_use(client):
    role = create(client)
    nodes = [{"agent": "morefit"}, {"agent": role, "x": 200}]
    body = flow(nodes=nodes, edges=[["morefit", role]])
    wf = client.post("/api/v1/studio/workflows", json=body).json()["workflow"]
    url = f"/api/v1/studio/workflows/{wf['id']}"

    r = client.delete(f"/api/v1/studio/agents/{role}")
    assert r.status_code == 400 and "早会" in r.json()["detail"]
    assert client.post("/api/v1/studio/workflows", json=body).status_code == 400
    assert client.put(url, json=flow("晚会")).status_code == 200
    listed = client.get("/api/v1/studio/workflows").json()["workflows"]
    assert [w["name"] for w in listed] == ["晚会"]
    assert client.delete(f"/api/v1/studio/agents/{role}").status_code == 200
    assert role not in registry.all_agents()
    assert client.delete(url).status_code == 200
    assert client.delete(url).status_code == 400


def test_workflow_rejects_cycles_and_unknown_roles(client):
    def post(body):
        return client.post("/api/v1/studio/workflows", json=body).status_code

    assert post(flow(nodes=[{"agent": "ghost"}])) == 400
    assert post(flow(edges=[["morefit", "morefit"]])) == 422


def test_damaged_file_is_never_overwritten(client):
    path = studio.STUDIO_DIR / "workflows.json"
    path.parent.mkdir(parents=True)
    path.write_text("{oops", encoding="utf-8")
    assert client.post("/api/v1/studio/workflows", json=flow()).status_code == 400
    assert path.read_text(encoding="utf-8") == "{oops"


@pytest.mark.parametrize("name", ["../x", "A", "a/b", ""])
def test_role_ids_cannot_leave_the_skill_folder(client, name):
    with pytest.raises(studio.StudioError):
        studio.delete_agent(name)
    assert json.dumps(studio.profiles()) == "{}"
