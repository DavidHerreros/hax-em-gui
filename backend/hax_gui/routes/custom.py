"""Custom scripts: the user's switches (Settings → Assistant → Scripts), the approval card's decisions, a
project's custom programs, the saved tools and a custom job's output checks. Only these routes change the scripts
settings, approve a script, or save or hide a tool; no assistant tool can."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from .. import assistant_scripts, custom_programs, projects, settings_store
from ..config import settings
from ..jobs import manager
from .shared import auth, project_or_404

router = APIRouter()

NETWORK_WARNING = ("A script with the network can send out anything it can read (the project and its inputs), and "
                   "it also reaches services running on this machine, such as a local model server or this GUI.")


def _status() -> dict[str, Any]:
    from .. import assistant_script_tidy
    return {**settings_store.scripts(), "sandbox": custom_programs.sandbox_status(), "network_warning": NETWORK_WARNING,
            "budget_range": settings_store.BUDGET_RANGE, "scratch": assistant_script_tidy.scratch_usage()}


class ScriptsSettings(BaseModel):
    enabled: bool | None = None
    network: bool | None = None
    approval: str | None = None
    acknowledge_missing: bool = False
    tidy_failed: bool | None = None
    scratch_cleanup: bool | None = None     # a script task's scratch files go when it ends
    budget_minutes: int | None = None       # a task's run time per approval, all attempts together
    budget_turns: int | None = None         # the model's revision turns per approval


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
    if body.tidy_failed is not None:
        change["scripts_tidy_failed"] = bool(body.tidy_failed)
    if body.scratch_cleanup is not None:
        change["scripts_scratch_cleanup"] = bool(body.scratch_cleanup)
    for key, value in (("scripts_budget_minutes", body.budget_minutes), ("scripts_budget_turns", body.budget_turns)):
        if value is not None:
            lo, hi = settings_store.BUDGET_RANGE[key]
            if not lo <= value <= hi:
                raise HTTPException(422, f"{key.removeprefix('scripts_')} is between {lo} and {hi}")
            change[key] = value
    if body.network is not None:
        if body.network and not (change.get("scripts_enabled") or settings_store.scripts()["scripts_enabled"]):
            raise HTTPException(409, "switch scripts on first")
        change["scripts_network"] = bool(body.network)
    if change:
        settings_store.update(change)
    return _status()


@router.post("/api/assistant/scripts/scratch/clear", dependencies=[Depends(auth)])
async def scripts_scratch_clear() -> dict[str, Any]:
    """The user's "Clear scratch of finished tasks": the scratch of every ended task (never one whose job runs)."""
    from .. import assistant_script_loop as loop
    from .. import assistant_script_tidy
    done = {"tasks": 0, "files": 0, "bytes": 0, "left": []}
    for task in assistant_scripts._load().values():
        if task.get("status") in ("running", "paused", "awaiting") or loop.alive(task) or \
                not loop.scratch_root(task["id"]).exists():
            continue
        out = await asyncio.to_thread(assistant_script_tidy.remove_scratch, task["id"], "user")
        if out["refused"]:
            done["left"].append(f"{task['id']}: {out['refused']}")
        else:
            done.update(tasks=done["tasks"] + 1, files=done["files"] + out["removed"], bytes=done["bytes"] + out["bytes"])
    return {**done, "scratch": assistant_script_tidy.scratch_usage()}


class DataFolder(BaseModel):
    path: str


@router.post("/api/assistant/scripts/data-folders", dependencies=[Depends(auth)])
def add_data_folder(body: DataFolder) -> dict[str, Any]:
    """Add a folder whose data scripts, built-ins and saved tools may be given by the chat (stored resolved)."""
    try:
        real = custom_programs.data_folder(body.path)
    except custom_programs.CustomError as e:
        raise HTTPException(422, str(e)) from None
    folders = settings_store.scripts()["scripts_data_folders"]
    settings_store.update({"scripts_data_folders": sorted(set(folders) | {real})})
    return _status()


@router.post("/api/assistant/scripts/data-folders/remove", dependencies=[Depends(auth)])
def remove_data_folder(body: DataFolder) -> dict[str, Any]:
    """Take a folder off that list (an entry of the list only: nothing on disk is touched)."""
    folders = settings_store.scripts()["scripts_data_folders"]
    settings_store.update({"scripts_data_folders": [f for f in folders if f != body.path]})
    return _status()


@router.get("/api/assistant/scripts/tasks/{task_id}", dependencies=[Depends(auth)])
def script_task(task_id: str) -> dict[str, Any]:
    task = assistant_scripts.get(task_id)
    if task is None:
        raise HTTPException(404, "no such script task")
    return assistant_scripts.public(task)


@router.post("/api/assistant/scripts/tasks/{task_id}/tidy", dependencies=[Depends(auth)])
async def script_tidy(task_id: str) -> dict[str, Any]:
    """The user's click: remove this task's failed attempts that pass every check (assistant_script_tidy)."""
    if assistant_scripts.get(task_id) is None:
        raise HTTPException(404, "no such script task")
    result = await assistant_scripts.tidy_attempts(task_id, "user")
    if result["refused"]:
        raise HTTPException(409, result["refused"])
    return {**assistant_scripts.public(assistant_scripts.get(task_id)), "tidy_result": result}


class Decision(BaseModel):
    choice: str
    gpu: str | None = None          # for a script that asks for a GPU: the index picked, or "cpu"
    rev: int | None = None          # the revision the card showed: a decision applies to that code only


@router.post("/api/assistant/scripts/tasks/{task_id}/decide", dependencies=[Depends(auth)])
async def script_decide(task_id: str, body: Decision) -> dict[str, Any]:
    """The user's click on the approval card: approve_run, save, reject, resume, accept (a result that met every
    expectation, kept on a paused task) or stop. Every choice but stop names the revision the card showed; a click
    on code the user did not see is refused."""
    if body.choice in ("approve_run", "save", "reject", "accept") and body.rev is None:
        raise HTTPException(409, "This card is from an older page: reload the chat to see the current card.")
    try:
        return await assistant_scripts.decide(task_id, body.choice, body.gpu, body.rev)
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


# ── saved tools: the user's library of approved programs, for every project ──
class SaveTool(BaseModel):
    program: str


def _tool(t, pkg) -> dict[str, Any]:
    rec = pkg.tool_record(t)
    return {"name": t.name, "slug": t.slug, "version": t.version, "title": t.decl["title"],
            "description": t.decl["description"], "kind": t.decl["kind"],
            "hidden": pkg.tool_hidden(settings.data_dir, t.slug), "source": rec.get("source"),
            "saved": rec.get("saved"), "sha256": rec.get("sha256"), "inputs": t.decl["inputs"],
            "params": t.decl["params"], "outputs": t.decl["outputs"], "needs": t.decl["needs"],
            "network": bool(t.approval.get("network")), "gpu": bool(t.approval.get("gpu")), "code": t.code}


@router.post("/api/assistant/custom-tools", dependencies=[Depends(auth)])
def save_custom_tool(body: SaveTool) -> dict[str, Any]:
    """The user's click (“Save as tool”): copy an approved version of a project's custom program, as it is stored
    and with its approval, to the tool library as the next version of that tool."""
    pkg = custom_programs._pkg()
    prog = custom_programs.program(body.program)
    if pkg is None or prog is None or prog.origin != "project":
        raise HTTPException(404, "not an approved custom program of a project")
    try:
        return _tool(pkg.save_tool(settings.data_dir, prog), pkg)
    except (ValueError, OSError) as e:
        raise HTTPException(409, str(e)) from None


@router.get("/api/assistant/custom-tools", dependencies=[Depends(auth)])
def custom_tools() -> list[dict[str, Any]]:
    pkg = custom_programs._pkg()
    return [_tool(t, pkg) for t in pkg.tool_listing(settings.data_dir, include_hidden=True)] if pkg else []


@router.post("/api/assistant/custom-tools/{slug}/hidden", dependencies=[Depends(auth)])
def hide_custom_tool(slug: str, body: Hidden) -> dict[str, Any]:
    """Hide a saved tool from every project's lists (nothing is removed; jobs that used it keep working), or show
    it again."""
    pkg = custom_programs._pkg()
    try:
        pkg.store.set_tool_hidden(settings.data_dir, slug, body.hidden)
    except (AttributeError, ValueError) as e:
        raise HTTPException(404, str(e)) from None
    return {"slug": slug, "hidden": body.hidden}
