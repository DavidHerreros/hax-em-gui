"""Custom scripts: the user's switches (Settings → Assistant → Scripts), the approval card's decisions, a
project's custom programs and a custom job's output checks. Only these routes change the scripts settings or
approve a script; no assistant tool can."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from .. import assistant_scripts, custom_programs, projects, settings_store
from ..jobs import manager
from .shared import auth, project_or_404

router = APIRouter()

NETWORK_WARNING = ("A script with the network can send out anything it can read (the project and its inputs), and "
                   "it also reaches services running on this machine, such as a local model server or this GUI.")


def _status() -> dict[str, Any]:
    return {**settings_store.scripts(), "sandbox": custom_programs.sandbox_status(), "network_warning": NETWORK_WARNING,
            "max_revisions": assistant_scripts.MAX_REVISIONS}


class ScriptsSettings(BaseModel):
    enabled: bool | None = None
    network: bool | None = None
    approval: str | None = None
    acknowledge_missing: bool = False


@router.get("/api/assistant/scripts", dependencies=[Depends(auth)])
def scripts_status() -> dict[str, Any]:
    return _status()


@router.put("/api/assistant/scripts", dependencies=[Depends(auth)])
def scripts_update(body: ScriptsSettings) -> dict[str, Any]:
    """Switch scripts on or off, their network, and the approval mode. Switching on needs the sandbox's file
    protection here (otherwise refused), and the user's acknowledgement of any protection this machine lacks."""
    change: dict[str, Any] = {}
    if body.approval is not None:
        if body.approval not in settings_store.SCRIPTS_APPROVAL:
            raise HTTPException(422, f"approval is one of {', '.join(settings_store.SCRIPTS_APPROVAL)}")
        change["scripts_approval"] = body.approval
    if body.enabled is True:
        sb = custom_programs.sandbox_status()
        if not sb["available"]:
            raise HTTPException(409, f"scripts cannot be switched on here: {sb['reason']}")
        if sb["missing"] and not body.acknowledge_missing:
            raise HTTPException(409, {"error": "this machine lacks some protections; tick that you accept them to "
                                               "switch scripts on", "missing": sb["missing"]})
        change.update(scripts_enabled=True, scripts_allow_degraded=bool(sb["missing"]))
    elif body.enabled is False:
        change.update(scripts_enabled=False, scripts_network=False, scripts_allow_degraded=False)
    if body.network is not None:
        if body.network and not (change.get("scripts_enabled") or settings_store.scripts()["scripts_enabled"]):
            raise HTTPException(409, "switch scripts on first")
        change["scripts_network"] = bool(body.network)
    if change:
        settings_store.update(change)
    return _status()


@router.get("/api/assistant/scripts/tasks/{task_id}", dependencies=[Depends(auth)])
def script_task(task_id: str) -> dict[str, Any]:
    task = assistant_scripts.get(task_id)
    if task is None:
        raise HTTPException(404, "no such script task")
    return assistant_scripts.public(task)


class Decision(BaseModel):
    choice: str
    gpu: str | None = None          # for a script that asks for a GPU: the index picked, or "cpu"


@router.post("/api/assistant/scripts/tasks/{task_id}/decide", dependencies=[Depends(auth)])
async def script_decide(task_id: str, body: Decision) -> dict[str, Any]:
    """The user's click on the approval card: approve_run, save, reject or stop."""
    try:
        return await assistant_scripts.decide(task_id, body.choice, body.gpu)
    except assistant_scripts.ScriptError as e:
        raise HTTPException(409, str(e)) from None


@router.get("/api/projects/{project_id}/custom-programs", dependencies=[Depends(auth)])
def project_custom_programs(project_id: str, include_hidden: bool = False) -> list[dict[str, Any]]:
    project_or_404(project_id)
    folder = projects.dir_for(project_id)
    pkg = custom_programs._pkg()
    if pkg is None:
        return []
    return [{"name": p.name, "slug": p.slug, "version": p.version, "title": p.decl["title"],
             "description": p.decl["description"], "kind": p.decl["kind"], "hidden": pkg.store.hidden(folder, p.slug),
             "inputs": p.decl["inputs"], "params": p.decl["params"], "outputs": p.decl["outputs"],
             "needs": p.decl["needs"], "approval": p.approval, "code": p.code}
            for p in pkg.listing(folder, include_hidden=include_hidden)]


class Hidden(BaseModel):
    hidden: bool


@router.post("/api/projects/{project_id}/custom-programs/{slug}/hidden", dependencies=[Depends(auth)])
def hide_custom_program(project_id: str, slug: str, body: Hidden) -> dict[str, Any]:
    """Hide a custom program from the lists (nothing is removed; its jobs keep working), or show it again."""
    project_or_404(project_id)
    folder = projects.dir_for(project_id)
    pkg = custom_programs._pkg()
    try:
        pkg.store.set_hidden(folder, slug, body.hidden)
    except (AttributeError, ValueError) as e:
        raise HTTPException(404, str(e)) from None
    return {"slug": slug, "hidden": body.hidden}


@router.get("/api/jobs/{job_id}/custom-outputs", dependencies=[Depends(auth)])
def custom_outputs(job_id: str) -> dict[str, Any]:
    """A custom job's output checks (custom_outputs.json), for its page: which outputs may be wired, and why not."""
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    if not custom_programs.is_custom(job["program"]):
        return {"custom": False}
    pkg = custom_programs._pkg()
    rec = pkg.read_results(job["workdir"]) if pkg and job.get("workdir") else None
    prog = custom_programs.program(job["program"])
    return {"custom": True, "results": rec, "title": prog.decl["title"] if prog else None,
            "description": prog.decl["description"] if prog else None}
