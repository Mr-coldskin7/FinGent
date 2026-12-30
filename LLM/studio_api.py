"""HTTP endpoints of the agent studio. Access control is the global /api/v1 rule."""

from __future__ import annotations

from typing import Any, Awaitable, Callable

from fastapi import APIRouter, HTTPException
from pydantic import Base64Bytes, BaseModel, Field

from LLM import registry, skill_import, studio


class Upload(BaseModel):
    path: str = Field(min_length=1, max_length=400)
    data: Base64Bytes = Field(max_length=skill_import.MAX_BYTES)


class ImportIn(BaseModel):
    files: list[Upload] = Field(min_length=1, max_length=skill_import.MAX_ENTRIES)


def build_router(rebuild: Callable[[], Awaitable[None]]) -> APIRouter:
    """`rebuild` reloads the running graph so a changed role takes effect at once."""
    router = APIRouter(prefix="/api/v1/studio")

    def call(fn: Callable[..., Any], *args: Any) -> Any:
        try:
            return fn(*args)
        except studio.StudioError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    async def apply() -> None:
        try:
            await rebuild()
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"已保存，但重新加载失败，重启服务后生效：{e}"
            ) from e

    @router.get("/tools")
    async def tools():
        return {
            "success": True,
            "tools": [
                {
                    "name": name,
                    "description": (getattr(t, "description", "") or "")
                    .strip()
                    .split("\n")[0][:120],
                }
                for name, t in sorted(registry.TOOL_CATALOG.items())
            ],
        }

    @router.post("/import")
    def import_skills(req: ImportIn):
        """Drafts for the form. Saves nothing."""
        if sum(len(f.data) for f in req.files) > skill_import.MAX_BYTES:
            raise HTTPException(413, "文件太大，最多 6 MB")
        found = call(skill_import.read_skills, {f.path: f.data for f in req.files})
        return {"success": True, "skills": found}

    @router.get("/agents/{agent}")
    async def get_agent(agent: str):
        return {"success": True, "agent": call(studio.agent_spec, agent)}

    @router.post("/agents")
    async def create_agent(spec: studio.AgentSpec):
        agent = call(studio.save_agent, spec)
        await apply()
        return {"success": True, "name": agent}

    @router.put("/agents/{agent}")
    async def update_agent(agent: str, spec: studio.AgentSpec):
        call(studio.save_agent, spec, agent)
        await apply()
        return {"success": True, "name": agent}

    @router.put("/agents/{agent}/profile")
    async def update_profile(agent: str, profile: studio.Profile):
        call(studio.save_profile, agent, profile)
        return {"success": True, "name": agent}

    @router.delete("/agents/{agent}")
    async def delete_agent(agent: str):
        call(studio.delete_agent, agent)
        await apply()
        return {"success": True}

    @router.get("/workflows")
    async def list_workflows():
        return {"success": True, "workflows": call(studio.list_workflows)}

    @router.post("/workflows")
    async def create_workflow(spec: studio.WorkflowSpec):
        return {"success": True, "workflow": call(studio.save_workflow, spec)}

    @router.put("/workflows/{workflow_id}")
    async def update_workflow(workflow_id: str, spec: studio.WorkflowSpec):
        return {
            "success": True,
            "workflow": call(studio.save_workflow, spec, workflow_id),
        }

    @router.delete("/workflows/{workflow_id}")
    async def delete_workflow(workflow_id: str):
        call(studio.delete_workflow, workflow_id)
        return {"success": True}

    return router
