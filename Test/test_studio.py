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


# ── importing skills from the user's computer ────────────────────

SKILL = """---
name: value-hunter
description: Finds cheap stocks. Use when: the user asks about value
allowed-tools: Read, Bash(git:*), get_stock_price
---
# Value hunter
Read references/checklist.md first.
"""


def upload(c, files):
    body = [
        {
            "path": p,
            "data": base64.b64encode(
                d if isinstance(d, bytes) else d.encode()
            ).decode(),
        }
        for p, d in files.items()
    ]
    return c.post("/api/v1/studio/import", json={"files": body})


def zipped(files):
    import io
    import zipfile

    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(name, text)
    return out.getvalue()


FOLDER = {
    "value-hunter/SKILL.md": SKILL,
    "value-hunter/references/checklist.md": "先看自由现金流",
    "value-hunter/scripts/run.py": "import os",
    "value-hunter/.git/config.txt": "secret",
}


@pytest.mark.parametrize("pack", [dict, lambda f: {"v.zip": zipped(f)}])
def test_import_then_save_then_both_engines_can_read_the_files(client, pack):
    found = upload(client, pack(FOLDER)).json()["skills"]
    assert client.rebuilds == [] and list(registry.all_agents()) == ["morefit"]
    [skill] = found
    notes = skill.pop("notes")
    assert skill["display_name"] == "value-hunter"
    assert skill["description"].endswith("Use when: the user asks about value")
    assert skill["tools"] == ["get_stock_price"]
    assert skill["files"] == {"references/checklist.md": "先看自由现金流"}
    assert notes == [
        "这里没有这些工具，已去掉：Read、Bash",
        "没有导入这些文件：scripts/run.py",
    ]

    name = create(client, **skill)
    got = client.get(f"/api/v1/studio/agents/{name}").json()["agent"]
    assert {k: got[k] for k in skill} == skill
    text = (registry.SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")
    listed = f"/skills/fingent/{name}/references/checklist.md"
    assert listed in text

    from LLM import base
    from LLM.agentic.subagents import subagent_from_skill
    from pydantic_ai.models.test import TestModel

    model = TestModel(call_tools=["read_file"])
    sub = subagent_from_skill(registry.all_agents()[name], model, registry.SKILLS_DIR)
    seen = []
    agent = sub.agent
    result = agent.run_sync("x")  # type: ignore[union-attr]
    for m in result.all_messages():
        seen += [str(getattr(p, "content", "")) for p in m.parts]
    assert any("可用的文件：references/checklist.md" in s for s in seen)

    from LLM.skill_files import find_file

    assert find_file(skill["files"], listed) == "先看自由现金流"

    old, base.SKILLS_DIR = base.SKILLS_DIR, str(registry.SKILLS_DIR)
    try:
        files = base.Agent._load_skill(object.__new__(base.Agent), name)
    finally:
        base.SKILLS_DIR = old
    assert set(files) == {listed, f"/skills/fingent/{name}/SKILL.md"}

    # Removing a file in the form removes it from the disk.
    body = {**SPEC, **skill, "files": {}}
    assert client.put(f"/api/v1/studio/agents/{name}", json=body).status_code == 200
    assert not (registry.SKILLS_DIR / name / "references/checklist.md").exists()
    client.delete(f"/api/v1/studio/agents/{name}")
    assert not (registry.SKILLS_DIR / name).exists()


def test_import_a_folder_of_skills_and_a_single_file(client):
    many = {
        "all/a/SKILL.md": SKILL,
        "all/a/notes.md": "a",
        "all/b/SKILL.md": "---\nname: b\n---\n只看现金流",
        "all/README.md": "not part of a skill",
        "all/c/SKILL.md": "---\nname: c\n---\n",
    }
    found = upload(client, many).json()["skills"]
    assert [(s["display_name"], list(s["files"])) for s in found] == [
        ("value-hunter", ["notes.md"]),
        ("b", []),
    ]
    [one] = upload(client, {"我的方法.md": "只看现金流"}).json()["skills"]
    assert (one["display_name"], one["description"]) == ("我的方法", "")


def test_an_exported_role_comes_back_without_the_generated_part(client):
    name = create(client, files={"a.md": "x"})
    text = (registry.SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")
    [skill] = upload(client, {"SKILL.md": text}).json()["skills"]
    assert skill["instructions"] == SPEC["instructions"]


@pytest.mark.parametrize(
    "files,why",
    [
        ({"a/readme.txt": "x"}, "没有找到 SKILL.md"),
        ({"a.zip": b"PK\x03\x04broken"}, "打不开"),
        ({"SKILL.md": b"\xff\xfe\x00"}, "UTF-8"),
        ({"a.zip": zipped({"SKILL.md": "x" * 6_100_000})}, "太大"),
    ],
)
def test_files_that_cannot_be_imported(client, files, why):
    r = upload(client, files)
    assert r.status_code == 400 and why in r.json()["detail"]


@pytest.mark.parametrize(
    "path",
    [
        "../x.md",
        "/etc/x.md",
        "a/../../x.md",
        "SKILL.md",
        "run.py",
        ".env.md",
        "a//b.md",
        "a\\b.md",
    ],
)
def test_files_stay_inside_the_skill_folder(client, path):
    r = client.post("/api/v1/studio/agents", json={**SPEC, "files": {path: "x"}})
    assert r.status_code == 422
    found = upload(client, {"a.zip": zipped({"SKILL.md": SKILL, path: "x"})})
    assert path not in found.json()["skills"][0]["files"]


def test_file_names_that_clash_are_refused(client):
    for files in ({"a.md": "1", "A.md": "2"}, {"a.md": "1", "a.md/b.md": "2"}):
        r = client.post("/api/v1/studio/agents", json={**SPEC, "files": files})
        assert r.status_code == 422, files


def test_a_risk_workflow_keeps_its_sources_and_its_mode(client):
    nodes = [{"agent": a, "x": 0, "y": 0} for a in ("source:payment", "morefit")]
    spec = {"name": "风控", "nodes": nodes, "edges": [["source:payment", "morefit"]]}
    saved = client.post("/api/v1/studio/workflows", json={**spec, "mode": "risk"})
    assert saved.status_code == 200, saved.text
    plain = client.post("/api/v1/studio/workflows", json={**spec, "name": "问答"})
    assert plain.status_code == 200, plain.text
    listed = client.get("/api/v1/studio/workflows").json()["workflows"]
    assert sorted(w["mode"] for w in listed) == ["chat", "risk"]
    assert all(w["edges"] == [["source:payment", "morefit"]] for w in listed)
    bad = client.post("/api/v1/studio/workflows", json={**spec, "mode": "other"})
    assert bad.status_code == 422
