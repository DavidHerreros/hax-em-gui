"""Assistant routes: status, docs reindex, action previews, prepare-motion,
run reports, the chat WebSocket, and chat history CRUD."""

from __future__ import annotations

import asyncio
import os
import threading
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from .. import assistant as assistant_bridge
from .. import assistant_actions, assistant_continue, assistant_monitor, assistant_scripts, assistant_tools
from .. import assistant_attachments, assistant_job_session
from .. import assistant_script_loop as script_loop
from .. import assistant_workflows
from .. import gpus as gpus_mod
from .. import chats as chat_store
from .. import ollama as ollama_manager_mod
from ..config import is_loopback_host, settings
from ..jobs import manager
from .. import projects
from ..projects import ProjectsRootUnset
from .artifacts import _resolve_run_artifacts
from .shared import auth, ws_authorized as _ws_authorized

router = APIRouter()
MAX_ATTACHED, FACTS_RUNS = 8, 3          # runs a chat turn reads; how many get measured facts

# -- optional AI assistant -------------------------------------------------
@router.get("/api/assistant/status", dependencies=[Depends(auth)])
def assistant_status() -> dict[str, Any]:
    """Availability + config of the optional hax-em-assistant. Always present so
    the SPA can decide whether to show the chat panel; reports available=False
    (never errors) when the package is not installed."""
    st = assistant_bridge.status()
    st["actions_enabled"] = assistant_actions.actions_enabled()
    return st


@router.post("/api/assistant/reindex-docs", dependencies=[Depends(auth)])
def assistant_reindex_docs(force: bool = True) -> dict[str, Any]:
    """Rebuild the assistant's docs vector index from the current hax-em-docs
    checkout, so edits to the docs are picked up without restarting the GUI.
    With ``force=false`` it only rebuilds when the docs content hash changed."""
    if not assistant_bridge.available():
        raise HTTPException(status_code=400, detail="assistant not installed")
    return assistant_bridge.reindex_docs(force=force)


class AutonomyBody(BaseModel):
    level: str


@router.get("/api/assistant/autonomy", dependencies=[Depends(auth)])
def assistant_get_autonomy() -> dict[str, Any]:
    """May the assistant launch, stop or relaunch jobs: advisory | ask | auto."""
    if not assistant_bridge.available():
        raise HTTPException(status_code=400, detail="assistant not installed")
    return assistant_bridge.get_autonomy()


@router.put("/api/assistant/autonomy", dependencies=[Depends(auth)])
def assistant_set_autonomy(body: AutonomyBody) -> dict[str, Any]:
    if not assistant_bridge.available():
        raise HTTPException(status_code=400, detail="assistant not installed")
    try:
        return assistant_bridge.set_autonomy(body.level)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


class ConfigBody(BaseModel):
    model_config = ConfigDict(extra="forbid")   # a key never travels with the settings
    backend: Optional[str] = None
    base_url: Optional[str] = None
    model: Optional[str] = None
    embed_model: Optional[str] = None
    embed_base_url: Optional[str] = None
    docs: Optional[str] = None
    vision: Optional[str] = None            # does the chat model see images: auto | on | off (for that model)


class KeyBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_url: str
    key: str = Field(max_length=4096)


class ModelsBody(BaseModel):
    backend: str
    base_url: str
    embed_base_url: str = ""


def _need_assistant() -> None:
    if not assistant_bridge.available():
        raise HTTPException(status_code=400, detail="assistant not installed")


def _secure_channel(request: Request) -> bool:
    """A key may arrive over https, or from this machine with no proxy in between (an SSH tunnel counts)."""
    if request.url.scheme == "https":
        return True
    proxied = any(h in request.headers for h in ("x-forwarded-for", "x-forwarded-proto", "forwarded"))
    host = request.client.host if request.client else ""
    return bool(host) and is_loopback_host(host) and not proxied


def _rewarm() -> None:
    """Start a local Ollama if the new settings need one, then build the session in the background."""
    if os.environ.get("HAX_GUI_ASSISTANT_WARMUP", "1") in ("0", "false", "no"):
        return

    def run() -> None:
        if settings.manage_ollama:
            for url in assistant_bridge.ollama_urls():
                try:
                    ollama_manager_mod.manager.ensure_started(url)
                except Exception:  # noqa: BLE001 - the chat reports an unreachable model itself
                    pass
        try:
            assistant_bridge.status()
        except Exception:  # noqa: BLE001
            pass
    threading.Thread(target=run, daemon=True, name="hax-gui-assistant-rewarm").start()


def _config(request: Request) -> dict[str, Any]:
    try:
        out = assistant_bridge.get_config()
    except ValueError as exc:   # a bad HAX_ASSISTANT_* value in the server environment
        raise HTTPException(status_code=422, detail=str(exc))
    out["key"]["can_send"] = _secure_channel(request)
    return out


@router.get("/api/assistant/config", dependencies=[Depends(auth)])
def assistant_get_config(request: Request) -> dict[str, Any]:
    """Provider, endpoint, models and docs, and where each comes from (env / saved / default)."""
    _need_assistant()
    return _config(request)


@router.put("/api/assistant/config", dependencies=[Depends(auth)])
def assistant_put_config(body: ConfigBody, request: Request) -> dict[str, Any]:
    _need_assistant()
    try:
        assistant_bridge.save_config(body.model_dump(exclude_unset=True))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    _rewarm()
    return _config(request)


@router.put("/api/assistant/config/key", dependencies=[Depends(auth)])
def assistant_put_key(body: KeyBody, request: Request) -> dict[str, Any]:
    """Save an API key for one endpoint. Write-only: no response ever contains it."""
    _need_assistant()
    if not _secure_channel(request):
        raise HTTPException(status_code=403, detail=(
            "This page reached the GUI over plain http from another computer, so the key would travel "
            "unencrypted. Open the GUI on this machine, through an SSH tunnel or over https, or run "
            "`hax-assistant key set` on the server."))
    try:
        origin = assistant_bridge.set_key(body.base_url, body.key)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    _rewarm()
    return {"origin": origin, **_config(request)}


@router.delete("/api/assistant/config/key", dependencies=[Depends(auth)])
def assistant_delete_key(base_url: str, request: Request) -> dict[str, Any]:
    _need_assistant()
    removed = assistant_bridge.delete_key(base_url)
    _rewarm()
    return {"removed": removed, **_config(request)}


@router.post("/api/assistant/models", dependencies=[Depends(auth)])
def assistant_models(body: ModelsBody) -> dict[str, Any]:
    """The chat and embedding models the endpoints offer, listed by this server (keys stay here)."""
    _need_assistant()
    from hax_assistant.credentials import origin
    if body.backend not in ("ollama", "openai"):
        raise HTTPException(status_code=422, detail=f"unknown provider {body.backend!r}")
    for url in filter(None, (body.base_url, body.embed_base_url)):
        if origin(url) is None:
            raise HTTPException(status_code=422, detail=f"{url!r} is not an http(s) URL")
    return assistant_bridge.list_models(body.backend, body.base_url, body.embed_base_url)


@router.post("/api/assistant/continue/{chat_id}/{mid}", dependencies=[Depends(auth)])
def assistant_continue_used(chat_id: str, mid: str) -> dict[str, Any]:
    """A posted next step's Continue was clicked (the chat sends its note): it is not offered again."""
    done = assistant_continue.mark_used(chat_id, mid)
    if done is None:
        raise HTTPException(status_code=404, detail="no next step to continue with")
    return {"ok": True}


@router.post("/api/assistant/docs/check", dependencies=[Depends(auth)])
def assistant_check_docs() -> dict[str, Any]:
    """Download the online docs now (or re-read the docs folder); re-embeds only on a change."""
    _need_assistant()
    return assistant_bridge.check_docs()


class WatchApply(BaseModel):
    model_config = ConfigDict(extra="forbid")   # the client never sends the changes
    kind: str


@router.post("/api/assistant/watch/{job_id}/apply", dependencies=[Depends(auth)])
async def assistant_watch_apply(job_id: str, body: WatchApply) -> dict[str, Any]:
    """Accept the restart the assistant proposed for a watch alert of kind ``kind``.
    The remedy is re-derived server-side; a restart from scratch is a new job in a new
    folder (the old run is kept), a resume continues the run in place."""
    from .. import watch
    try:
        return await watch.apply_proposal(job_id, body.kind)
    except watch.ApplyError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail)


class JobProposal(BaseModel):
    program: str
    path: str | None = None


@router.post("/api/assistant/actions/preview-job", dependencies=[Depends(auth)])
def assistant_preview_job(body: JobProposal) -> dict[str, Any]:
    """Deterministically expand an assistant job proposal (program + data path)
    into a draft spec (registry defaults + path→input arg) plus facts about the
    path, so the confirmation card can show exactly what will be created. Builds
    nothing and launches nothing."""
    if not assistant_actions.actions_enabled():
        raise HTTPException(status_code=403, detail="assistant actions are disabled")
    spec = assistant_actions.build_draft_spec(body.program, body.path)
    if spec.get("error"):
        raise HTTPException(status_code=422, detail=spec["error"])
    inspect = assistant_actions.inspect_path(body.path) if body.path else None
    return {"spec": spec, "inspect": inspect}


class WorkflowRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")   # the client never sends args or a graph
    request: str = Field(min_length=1, max_length=4000)
    project_id: str | None = None
    name: str | None = Field(default=None, max_length=120)
    gpu: str | None = Field(default=None, pattern=r"^\d+(,\d+)*$")


class WorkflowCreate(WorkflowRequest):
    run: bool = False
    auto: bool = False      # the card acting on its own: refused unless autonomy is still auto
    fingerprint: str | None = Field(default=None, max_length=64)   # the previewed graph
    chat_id: str | None = Field(default=None, max_length=64)       # where its jobs' findings are posted


def _workflow_actions_allowed() -> None:
    if not assistant_bridge.available():
        raise HTTPException(status_code=400, detail="assistant not installed")
    if not assistant_actions.actions_enabled():
        raise HTTPException(status_code=403, detail="assistant actions are disabled")


@router.post("/api/assistant/actions/preview-workflow", dependencies=[Depends(auth)])
async def assistant_preview_workflow(body: WorkflowRequest) -> dict[str, Any]:
    """Re-plan a workflow request server-side and build the graph the workflow builder would
    run, with the pre-flight checks and the autonomy decision. Creates nothing."""
    _workflow_actions_allowed()
    try:
        return await asyncio.to_thread(assistant_workflows.preview, body.request, body.project_id,
                                       body.name, body.gpu)
    except assistant_workflows.CreateError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail)


@router.post("/api/assistant/actions/create-workflow", dependencies=[Depends(auth)])
async def assistant_create_workflow(body: WorkflowCreate) -> dict[str, Any]:
    """Re-plan, then save the workflow in the project (a new project when none is given) and,
    with ``run``, start it unless autonomy is advisory. Refused on any failed check."""
    _workflow_actions_allowed()
    try:
        return await assistant_workflows.create(body.request, body.project_id, body.name, body.gpu,
                                                run=body.run, auto=body.auto, fingerprint=body.fingerprint,
                                                chat_id=body.chat_id)
    except assistant_workflows.CreateError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail)


class StopJob(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_id: str = Field(min_length=1, max_length=64)
    auto: bool = False      # the card acting on its own: refused unless the decision is still proceed


@router.post("/api/assistant/watch/{job_id}/apply-review", dependencies=[Depends(auth)])
async def assistant_watch_apply_review(job_id: str, body: WatchApply) -> dict[str, Any]:
    """Accept the change the assistant's review of finding ``kind`` proposed (read from the server's
    record), with the same checks as the rule's Apply; one decision per finding."""
    from .. import watch
    try:
        return await assistant_monitor.apply_review(job_id, body.kind)
    except watch.ApplyError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail)


@router.post("/api/assistant/actions/stop-job", dependencies=[Depends(auth)])
async def assistant_stop_job(body: StopJob) -> dict[str, Any]:
    """Stop a job from the chat's stop card, through the job manager (its run folder and checkpoint
    are kept). Everything is checked again here."""
    _workflow_actions_allowed()
    try:
        return await assistant_tools.stop_job(body.job_id, auto=body.auto)
    except assistant_tools.StopError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail)


@router.get("/api/assistant/actions/prepare-motion/{job_id}", dependencies=[Depends(auth)])
def assistant_prepare_motion_plan(job_id: str) -> dict[str, Any]:
    """Read-only plan for preparing a run's deformation field (per-domain motion),
    plus the visible GPUs — shown in the confirmation before any GPU run."""
    if not assistant_bridge.available():
        raise HTTPException(status_code=400, detail="assistant not installed")
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    art = _resolve_run_artifacts(job)
    if not art["run_dir"]:
        raise HTTPException(status_code=422, detail="run has no folder to analyse")
    return {"plan": assistant_bridge.plan_prepare_motion(art["run_dir"]),
            "gpus": assistant_bridge.list_gpus()}


@router.websocket("/ws/assistant/prepare-motion")
async def assistant_prepare_motion_ws(websocket: WebSocket) -> None:
    """Run the (confirmed) prepare-motion pipeline for a job, streaming progress
    lines. Client sends ``{job_id, gpu}``; server streams ``{status}`` then a final
    ``{done, deformation_dir}`` or ``{error}``."""
    if not _ws_authorized(websocket):
        await websocket.close(code=4401)
        return
    await websocket.accept()
    if not assistant_bridge.available():
        await websocket.send_json({"error": "assistant not installed"})
        await websocket.close()
        return
    loop = asyncio.get_running_loop()
    try:
        req = await websocket.receive_json()
        job = manager.get(req.get("job_id"))
        if job is None:
            await websocket.send_json({"error": "job not found"})
            return
        art = _resolve_run_artifacts(job)
        if not art["run_dir"]:
            await websocket.send_json({"error": "run has no folder to analyse"})
            return
        gpu = req.get("gpu", 0)

        out: asyncio.Queue = asyncio.Queue()

        def _progress(line: str) -> None:
            loop.call_soon_threadsafe(out.put_nowait, ("status", line))

        def _worker() -> None:
            try:
                d = assistant_bridge.run_prepare_motion(art["run_dir"], gpu, on_progress=_progress)
                loop.call_soon_threadsafe(out.put_nowait, ("done", d))
            except Exception as exc:  # noqa: BLE001
                loop.call_soon_threadsafe(out.put_nowait, ("error", str(exc)))

        loop.run_in_executor(None, _worker)
        while True:
            kind, val = await out.get()
            if kind == "status":
                await websocket.send_json({"status": val})
            elif kind == "done":
                await websocket.send_json({"done": True, "deformation_dir": val})
                break
            else:
                await websocket.send_json({"error": val})
                break
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001
        try:
            await websocket.send_json({"error": str(exc)})
        except Exception:  # noqa: BLE001
            pass
    finally:
        try:
            await websocket.close()
        except Exception:  # noqa: BLE001
            pass


@router.get("/api/assistant/run-preview/{job_id}", dependencies=[Depends(auth)])
def assistant_run_preview(job_id: str) -> dict[str, Any]:
    """Which artifacts a job exposes to the assistant (metrics/latents/volumes),
    so the chat's attach-run picker can show what a summary will be able to cover."""
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    art = _resolve_run_artifacts(job)
    return {
        "job_id": job_id,
        "label": art["label"],
        "has_metrics": art["has_metrics"],
        "has_latents": art["latents"] is not None,
        "has_volumes": art["volumes"] is not None,
        "latents_from": art["latents_from"],  # sibling run name, if borrowed
    }


def _report_name(job: dict[str, Any]) -> str:
    return f"{job.get('program') or 'run'}_{job['id']}_report.pdf"


def _write_report(job: dict[str, Any], narrate: bool = True):
    """Build a job's PDF run report in the GUI's data folder (rewritten each time) and return its path."""
    art = _resolve_run_artifacts(job)
    if not (art["run_dir"] or art["latents"] or art["volumes"]):
        raise HTTPException(status_code=422, detail="run has no readable artifacts to report on")
    reports_dir = settings.data_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out = reports_dir / f"{job['id']}.pdf"
    program = job.get("program") or "run"
    subtitle = " · ".join(x for x in (job.get("project_id"), program, job.get("name")) if x)
    try:
        assistant_bridge.generate_report(
            str(out), run_dir=art["run_dir"], latents=art["latents"], volumes=art["volumes"],
            title=f"{program} run report", subtitle=subtitle, narrate=narrate)
    except Exception as exc:  # noqa: BLE001 - surface a clean error to the client
        raise HTTPException(status_code=500, detail=f"report generation failed: {exc}")
    return out


@router.post("/api/assistant/run-report/{job_id}", dependencies=[Depends(auth)])
def assistant_run_report(job_id: str, narrate: bool = True) -> FileResponse:
    """Generate a PDF run report (deterministic figures + measured values, plus an
    optional AI-generated discussion) for a job's run and return it for download.
    Blocking (figures + optional narration); FastAPI runs it in a threadpool."""
    if not assistant_bridge.available():
        raise HTTPException(status_code=400, detail="assistant not installed")
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return FileResponse(str(_write_report(job, narrate)), media_type="application/pdf", filename=_report_name(job))


@router.get("/api/assistant/run-report/{job_id}", dependencies=[Depends(auth)])
def assistant_get_run_report(job_id: str) -> FileResponse:
    """The report last generated for a job (the chat's write_report tool builds it, then the page fetches it)."""
    job = manager.get(job_id)
    out = settings.data_dir / "reports" / f"{job_id}.pdf"
    if job is None or not out.is_file():
        raise HTTPException(status_code=404, detail="no report has been generated for this job")
    return FileResponse(str(out), media_type="application/pdf", filename=_report_name(job))


@router.get("/api/ollama/status", dependencies=[Depends(auth)])
def ollama_status(request: Request) -> dict[str, Any]:
    """Whether a local Ollama is running and whether the GUI is managing it."""
    base_url = ""
    if assistant_bridge.available():
        try:
            base_url = assistant_bridge.status().get("base_url", "")
        except Exception:  # noqa: BLE001
            base_url = ""
    out: dict[str, Any] = {"manage_enabled": settings.manage_ollama,
                           "startup": getattr(request.app.state, "ollama", {})}
    if base_url:
        out.update(ollama_manager_mod.manager.status(base_url))
    return out


@router.websocket("/ws/assistant/chat")
async def assistant_chat_ws(websocket: WebSocket) -> None:
    if not _ws_authorized(websocket):
        await websocket.close(code=4401)
        return
    await websocket.accept()
    if not assistant_bridge.available():
        await websocket.send_json({"error": "assistant not installed"})
        await websocket.close()
        return

    loop = asyncio.get_running_loop()

    # A single long-lived receiver owns websocket.receive_json(); every client
    # message lands in `inbox`. This matters because real uvicorn/websockets does
    # not tolerate a receive() being cancelled and then re-issued (which a
    # per-turn stop-watcher would do) — the second turn's message would be lost.
    # Here the only thing ever cancelled is inbox.get(), which is always safe.
    # A None sentinel in the inbox signals disconnect.
    inbox: asyncio.Queue = asyncio.Queue()

    async def receiver() -> None:
        try:
            while True:
                inbox.put_nowait(await websocket.receive_json())
        except Exception:  # noqa: BLE001 - disconnect or malformed frame
            inbox.put_nowait(None)

    recv = asyncio.ensure_future(receiver())
    carry: dict | None = None
    try:
        while True:
            req = carry if carry is not None else await inbox.get()   # a turn sent mid-turn runs next
            carry = None
            if req is None:  # client disconnected
                break
            if not isinstance(req, dict) or "messages" not in req:
                continue  # stray message with no active turn (e.g. a late stop)
            messages = req.get("messages", [])
            grounded = bool(req.get("grounded", True))
            # Client-generated turn id, echoed on the final done so the client
            # can tell a cancelled turn's done from the live turn's (a stop
            # followed immediately by a new question overlaps the two).
            turn_id = req.get("turn")
            # Attached runs (run_job_ids; older clients send run_job_id + extra_run_job_ids): resolved to
            # artifact paths server-side (the client never handles filesystem paths). The first is the primary
            # (the guided tier analyses it); the free tier gets a short summary of each.
            ids = req.get("run_job_ids")
            if not isinstance(ids, list):
                ids = [req.get("run_job_id"), *(req.get("extra_run_job_ids") or [])]
            attached: list[dict[str, Any]] = []
            for i in ids:
                j = manager.get(i) if isinstance(i, str) and i else None
                if j is not None and all(j["id"] != a["id"] for a in attached):
                    attached.append(j)
            attached = attached[:MAX_ATTACHED]
            runs = [{**_resolve_run_artifacts(j), "job_id": j["id"], "program": j["program"], "status": j["status"]}
                    for j in attached]
            run = runs[0] if runs else None
            job = attached[0] if attached else None
            # the first FACTS_RUNS get measured facts (the others' parameter diff vs the primary): reading
            # them streams each run's metadata, so they are bounded
            extra_jobs = attached[1:FACTS_RUNS]
            allow_actions = assistant_actions.actions_enabled()
            route_job_id = req.get("route_job_id") or None  # the job of the page the chat is on
            chat_id = req.get("chat_id") or None            # what this turn launches or watches is linked to it
            last_user = next((m.get("content") or "" for m in reversed(messages)
                              if isinstance(m, dict) and m.get("role") == "user"), "")
            # where this turn's new jobs and workflows go: the project the message or its runs point to,
            # else the chat's
            project_id = assistant_tools.turn_project(
                last_user if isinstance(last_user, str) else "", req.get("project_id") or None, attached,
                manager.get(route_job_id) if isinstance(route_job_id, str) and route_job_id else None)

            # Run the blocking LLM stream off the event loop, funnel events back.
            # A cancel Event lets a client "stop" actually halt generation (the
            # worker closes the generator, which tears down the model request).
            out: asyncio.Queue = asyncio.Queue()
            cancel = threading.Event()

            def post(item, out=out) -> None:
                try:
                    loop.call_soon_threadsafe(out.put_nowait, item)
                except RuntimeError:  # the loop is gone (shutdown): nobody listens
                    pass
            # Lets the session ask the user mid-turn; the worker blocks until the
            # answer frame arrives or the turn is cancelled.
            interaction = assistant_bridge.ChatInteraction(lambda kind, val, post=post: post((kind, val)), cancel)
            if project_id and req.get("project_id") and project_id != req["project_id"]:   # never moved silently
                post(("status", f"Working in the project “{(projects.get(project_id) or {}).get('name') or project_id}”"
                                " (named in your message or by the runs it uses)"))

            started: list = []                              # sandboxed jobs this turn's tools started
            said: list = []                                 # the reply's text, as streamed

            def _worker(messages=messages, grounded=grounded, run=run, runs=runs, job=job, started=started,
                        extra_jobs=extra_jobs, allow_actions=allow_actions, cancel=cancel, post=post,
                        interaction=interaction, project_id=project_id, last_user=last_user,
                        route_job_id=route_job_id, chat_id=chat_id, said=said) -> None:
                # EVERYTHING inside the try, including building the generator:
                # session construction (docs index load, embedder init) can
                # raise, and with it outside the try neither ("error") nor the
                # ("done") sentinel was ever queued — the socket then hung
                # forever on out.get(), with the client stuck on "Stop".
                gen = None
                try:
                    if run is not None and job is not None:
                        # Off the loop (metadata heads + nvidia-smi): measured data
                        # facts + free VRAM the model can ground advice in.
                        try:
                            run["facts"] = _run_facts(job)
                        except Exception:  # noqa: BLE001 - facts are optional
                            pass
                        # Cross-run grounding: each other run gets its own measured
                        # facts and a deterministic parameter diff vs the primary,
                        # so "why did run B beat run A" is answered from data.
                        for k, ej in enumerate(extra_jobs, 1):
                            try:
                                runs[k]["facts"] = _extra_run_facts(job, ej)
                            except Exception:  # noqa: BLE001
                                pass
                    def report(target):
                        if target is None and len(runs) > 1:
                            return {"status": "not_written", "reason": "several runs are attached ("
                                    + ", ".join(r["job_id"] for r in runs) + "): say which job"}
                        target = target or job or (manager.get(route_job_id) if route_job_id else None)
                        if target is None:
                            return {"status": "not_written", "reason": "say which job (list_jobs shows them)"}
                        try:
                            _write_report(target)
                        except HTTPException as exc:
                            return {"status": "not_written", "reason": exc.detail}
                        post(("report", {"job_id": target["id"]}))
                        return {"status": "written", "job": target.get("name") or target["program"],
                                "delivery": f"downloaded by the user's browser as {_report_name(target)}; "
                                            "it is not in the run folder, so give no path for it"}

                    task = assistant_scripts.alive_task(chat_id)   # a turn on a working task: more rounds, its steps
                    steps = None if task else assistant_job_session.TurnSteps(loop)   # else a run it launches takes them
                    tools = assistant_tools.chat_tools(loop, interaction, cancel, project_id, chat_id, report=report,
                                                       started=started, steps=steps)
                    known = assistant_bridge.project_notes(project_id)     # the project's notes, as background
                    files = assistant_attachments.resolve(chat_store.manager.get(chat_id) if chat_id else None,
                                                          messages)           # stored names -> the chat's files
                    gen = assistant_bridge.stream_events(messages, grounded=grounded, run=run,
                                                         **({"runs": runs} if len(runs) > 1 else {}),
                                                         **({"project_notes": known} if known else {}),
                                                         **({"attachments": files} if files else {}),
                                                         **({"max_steps": script_loop.TASK_ROUNDS} if task else {}),
                                                         allow_actions=allow_actions,
                                                         interaction=interaction, tools=tools, chat_id=chat_id,
                                                         aloop=loop, on_step=(lambda text, task=task:
                                                                              loop.call_soon_threadsafe(
                                                                                  script_loop.work, task, text))
                                                         if task else None)
                    for ev in gen:
                        if cancel.is_set():
                            break
                        etype = ev.get("type")
                        if etype in ("tool", "note") and task:              # in the task's working block too
                            loop.call_soon_threadsafe(*((script_loop.tool_step, task, ev.get("name"), ev.get("args") or {})
                                                        if etype == "tool" else
                                                        (script_loop.work, task, f"The assistant: {ev.get('text')}",
                                                         "model")))
                        elif etype == "tool":                               # or in a launched run's block
                            steps.tool(ev.get("name"), ev.get("args") or {})
                        elif etype == "note":
                            steps.note(ev.get("text") or "")
                        if etype == "tool":
                            continue
                        if etype in ("status", "note"):
                            payload = ("status", script_loop.shorten(ev.get("text"), 300))
                        elif etype == "action" and (ev.get("action") or {}).get("kind") == "watch_run":
                            payload = ("token", assistant_tools.watch_reply(ev["action"], last_user, route_job_id,
                                                                            project_id, chat_id, loop))
                        elif etype == "action":
                            payload = ("action", assistant_tools.place(ev.get("action"), last_user,
                                                                       interaction, project_id, route_job_id))
                        else:
                            payload = ("token", ev.get("delta"))
                            said.append(ev.get("delta") or "")
                        post(payload)
                except Exception as exc:  # noqa: BLE001 - report, keep socket alive
                    post(("error", str(exc)))
                finally:
                    if gen is not None:
                        try:
                            gen.close()  # stop the model stream promptly on cancel
                        except Exception:  # noqa: BLE001 - the sentinel must go out
                            pass
                    try:            # the server states what the runs this turn started really did
                        loop.call_soon_threadsafe(assistant_scripts.after_turn, chat_id, list(started), None,
                                                  "".join(said))
                    except RuntimeError:  # the loop is gone (shutdown)
                        pass
                    post(("done", None))

            # Its own thread, not the shared executor: abandoned workers must not hold up new turns.
            threading.Thread(target=_worker, daemon=True).start()
            assistant_monitor.turn_started(chat_id)          # the assistant's reviews wait for it

            # Forward events while watching the inbox. An {"answer":…} frame answers the
            # question the worker waits on; any other frame ({"stop":…}, or a new turn,
            # which runs next) or a disconnect ends the turn at once. Its worker is not
            # waited for (it may be deep in a run's inspection): once cancelled it acts on
            # nothing, and what it still emits stays in its own queue.
            get_task = asyncio.ensure_future(out.get())
            inbox_task = asyncio.ensure_future(inbox.get())
            disconnected = False
            try:
                while True:
                    done, _ = await asyncio.wait({get_task, inbox_task}, return_when=asyncio.FIRST_COMPLETED)
                    if inbox_task in done:
                        msg = inbox_task.result()
                        if isinstance(msg, dict) and "answer" in msg:
                            interaction.answer(msg["answer"])
                            inbox_task = asyncio.ensure_future(inbox.get())
                        else:
                            disconnected = msg is None
                            if isinstance(msg, dict) and "messages" in msg:
                                carry = msg
                            break
                    if get_task in done:
                        kind, value = get_task.result()
                        if kind == "done":
                            break
                        await websocket.send_json({kind: value})
                        get_task = asyncio.ensure_future(out.get())
            finally:
                cancel.set()          # an ended turn ignores it; an interrupted one stops acting
                interaction.release()
                assistant_monitor.turn_ended(chat_id)
                get_task.cancel()
                inbox_task.cancel()
            if disconnected:
                break
            await websocket.send_json({"done": True, "turn": turn_id})
    except WebSocketDisconnect:
        pass
    finally:
        recv.cancel()


# -- assistant chat history (plain data; exists even without the assistant) --
class ChatCreate(BaseModel):
    project_id: str | None = None
    title: str | None = None


class ChatUpdate(BaseModel):
    title: str | None = None
    project_id: str | None = None
    messages: list | None = None


@router.get("/api/chats", dependencies=[Depends(auth)])
def list_chats(project_id: str | None = None) -> list[dict[str, Any]]:
    return chat_store.manager.list(project_id)


@router.post("/api/chats", dependencies=[Depends(auth)])
def create_chat(body: ChatCreate) -> dict[str, Any]:
    return chat_store.manager.create(body.project_id, body.title)


@router.get("/api/chats/{cid}", dependencies=[Depends(auth)])
def get_chat(cid: str) -> dict[str, Any]:
    chat = chat_store.manager.get(cid)
    if chat is None:
        raise HTTPException(status_code=404, detail="chat not found")
    return chat


@router.put("/api/chats/{cid}", dependencies=[Depends(auth)])
def update_chat(cid: str, body: ChatUpdate) -> dict[str, Any]:
    chat = chat_store.manager.update(
        cid,
        title=body.title,
        project_id=body.project_id,
        project_id_set="project_id" in body.model_fields_set,
        messages=body.messages,
    )
    if chat is None:
        raise HTTPException(status_code=404, detail="chat not found")
    return chat


@router.delete("/api/chats/{cid}", dependencies=[Depends(auth)])
def delete_chat(cid: str) -> dict[str, Any]:
    if not chat_store.manager.delete(cid):
        raise HTTPException(status_code=404, detail="chat not found")
    if assistant_bridge.available():
        from .. import assistant_context
        assistant_context.forget(cid)                # its transcript files are emptied
    return {"ok": True}


# -- the model's context in a chat: its meter, its compaction (the user's click), its transcript to read --
def _context_session():
    if not assistant_bridge.available():
        raise HTTPException(status_code=404, detail="assistant not installed")
    try:
        return assistant_bridge._get()
    except Exception as e:  # noqa: BLE001 - a bad config is said, not raised
        raise HTTPException(status_code=503, detail=f"assistant unavailable: {e}") from None


@router.get("/api/assistant/chats/{cid}/context", dependencies=[Depends(auth)])
async def chat_context(cid: str) -> dict[str, Any]:
    if chat_store.manager.get(cid) is None:
        raise HTTPException(status_code=404, detail="chat not found")
    from .. import assistant_context
    session = await asyncio.to_thread(_context_session)
    return {**await asyncio.to_thread(assistant_context.status, cid, session), "tier": session.tier,
            "busy": bool(assistant_monitor._busy.get(cid))}


_compactions: set = set()


@router.post("/api/assistant/chats/{cid}/compact", dependencies=[Depends(auth)])
async def chat_compact(cid: str) -> dict[str, Any]:
    """The user's compaction of the conversation the model sees (the chat on screen keeps everything); while a
    turn of the chat runs it waits for its end."""
    if chat_store.manager.get(cid) is None:
        raise HTTPException(status_code=404, detail="chat not found")
    from .. import assistant_context
    session = await asyncio.to_thread(_context_session)
    if session.tier != "free":
        raise HTTPException(status_code=409, detail="this model has no continuous context to compact (guided tier)")
    loop, queued = asyncio.get_running_loop(), bool(assistant_monitor._busy.get(cid))
    if queued:
        assistant_context.queued.add(cid)          # the popover says so until it starts

    def start() -> None:
        task = loop.create_task(asyncio.to_thread(assistant_context.compact_chat, cid, session, loop))
        _compactions.add(task)
        task.add_done_callback(_compactions.discard)
    assistant_monitor.when_free(cid, start)
    return {"queued": queued}


@router.get("/api/assistant/chats/{cid}/transcript", dependencies=[Depends(auth)])
def chat_transcript(cid: str, before: bool = False) -> dict[str, Any]:
    """What the model sees in this chat (``before``: as it was before the last compaction), to read."""
    if chat_store.manager.get(cid) is None or not assistant_bridge.available():
        raise HTTPException(status_code=404, detail="chat not found")
    from .. import assistant_context
    return assistant_context.debug_view(cid, before)


class ContextSettings(BaseModel):
    size: int | None = Field(default=None, ge=0, le=10_000_000)   # the current model's size; 0 clears it
    auto: bool | None = None
    auto_at: float | None = Field(default=None, ge=0.3, le=0.95)


def _context_settings(session) -> dict[str, Any]:
    from .. import assistant_context, settings_store
    ctx = settings_store.context()
    info = assistant_context.size_info(session)
    return {**ctx, "model": info["model"], "key": info["key"], "size": ctx["context_sizes"].get(info["key"]),
            "detected": info["detected"]}


@router.get("/api/assistant/context-settings", dependencies=[Depends(auth)])
async def context_settings_get() -> dict[str, Any]:
    session = await asyncio.to_thread(_context_session)
    return await asyncio.to_thread(_context_settings, session)


@router.put("/api/assistant/context-settings", dependencies=[Depends(auth)])
async def context_settings_put(body: ContextSettings) -> dict[str, Any]:
    """The user's context settings: the current model's size (in tokens), and when chats compact by themselves."""
    from .. import assistant_context, settings_store
    session = await asyncio.to_thread(_context_session)
    change: dict[str, Any] = {}
    if body.size is not None:
        if body.size and body.size < 1024:
            raise HTTPException(status_code=422, detail="a context size is at least 1024 tokens")
        sizes = dict(settings_store.context()["context_sizes"])
        key = assistant_context.model_key(session)
        sizes.pop(key, None)
        if body.size:
            sizes[key] = body.size
        change["context_sizes"] = sizes
    if body.auto is not None:
        change["context_auto"] = body.auto
    if body.auto_at is not None:
        change["context_auto_at"] = body.auto_at
    if change:
        settings_store.update(change)
    return await asyncio.to_thread(_context_settings, session)


# -- files attached to chat messages (the user's uploads; stored server-side, referred to by name) --
@router.post("/api/chats/{cid}/attachments", dependencies=[Depends(auth)])
async def upload_attachment(cid: str, request: Request, name: str = "") -> dict[str, Any]:
    """The request body is the raw file (no multipart), at most MAX_FILE_BYTES, counted while it streams; ``name``
    is what the user's file is called (sanitised here)."""
    chat = chat_store.manager.get(cid)
    if chat is None:
        raise HTTPException(status_code=404, detail="chat not found")
    cap = assistant_attachments.MAX_FILE_BYTES
    too_big = HTTPException(status_code=413, detail=f"the file is larger than {cap // 2**20} MB")
    if (request.headers.get("content-length") or "0").isdigit() and int(request.headers["content-length"]) > cap:
        raise too_big
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > cap:
            raise too_big
    try:
        return await asyncio.to_thread(assistant_attachments.store, chat, name, bytes(data))
    except assistant_attachments.AttachmentError as e:
        raise HTTPException(status_code=e.status, detail=str(e))
    except ProjectsRootUnset as e:
        raise HTTPException(status_code=409, detail=str(e))


@router.get("/api/chats/{cid}/attachments/{stored}", dependencies=[Depends(auth)])
def attachment_image(cid: str, stored: str) -> Response:
    """An attached image, for its thumbnail in the chat (images only)."""
    chat = chat_store.manager.get(cid)
    if chat is None:
        raise HTTPException(status_code=404, detail="chat not found")
    try:
        data, media = assistant_attachments.read_image(chat, stored)
    except (assistant_attachments.AttachmentError, OSError):
        raise HTTPException(status_code=404, detail="no such attached image")
    return Response(content=data, media_type=media, headers={"X-Content-Type-Options": "nosniff",
                                                             "Cache-Control": "private, max-age=3600"})



def _run_facts(job: dict[str, Any], include_gpus: bool = True) -> str:
    """Measured facts about the attached run's data and this machine's GPUs,
    for the model to ground parameter advice in (P6.2). Deterministic and
    cheap: metadata heads and MRC headers only, plus one nvidia-smi query.
    `include_gpus=False` for extra attached runs — the GPUs are machine-global
    and repeating them per run is noise."""
    lines: list[str] = []
    args = job.get("args") or {}
    for field in ("md", "vol", "mask"):
        val = args.get(field)
        if not isinstance(val, str) or not val:
            continue
        facts = assistant_actions.inspect_path(val)
        if not facts.get("exists"):
            lines.append(f"--{field}: {val} (MISSING on disk)")
            continue
        # The assistant's inspector counts particles (a full streaming read).
        extra = assistant_bridge.data_facts(val)
        for src, dst in (("n_particles", "particles"), ("image_box", "box"),
                         ("sampling_rate", "pixel_size"), ("voxel_size", "voxel_size"),
                         ("has_ctf", "has_ctf"), ("has_poses", "has_poses"),
                         ("has_shifts", "has_shifts"), ("has_latents", "has_latents")):
            if extra.get(src) is None:
                continue
            if isinstance(extra[src], bool):
                facts[dst] = bool(facts.get(dst)) or extra[src]   # either inspector seeing it counts
            else:
                facts.setdefault(dst, extra[src])
        bits = [f"--{field}: {val}"]
        for key in ("kind", "particles", "box", "pixel_size", "voxel_size", "columns_count",
                    "has_ctf", "has_poses", "has_shifts", "has_latents", "volumes", "size"):
            if key in facts:
                bits.append(f"{key}={facts[key]}")
        if "columns" in facts:
            bits.append(f"columns={','.join(facts['columns'][:12])}")
        lines.append("  ".join(bits))
    if include_gpus:
        for g in gpus_mod.list_gpus():
            used, total = g.get("memory_used_mb"), g.get("memory_total_mb")
            free = (total - used) if (used is not None and total is not None) else None
            lines.append(f"GPU {g.get('index')}: {g.get('name')}"
                         + (f", {free} MB free of {total} MB" if free is not None else ""))
    if job.get("gpu"):
        lines.append(f"This run is pinned to GPU {job['gpu']}.")
    return "\n".join(lines)


def _extra_run_facts(primary: dict[str, Any], other: dict[str, Any]) -> str:
    """Cross-run grounding block for an additionally attached run: its identity
    and outcome, the flags on which it differs from the primary run (the
    question multi-attach exists to answer), and its own measured data facts."""
    label = other.get("name") or other["program"]
    lines = [f"=== ALSO ATTACHED RUN: {label} ({other['program']}, status {other['status']}"
             + (f", exit {other['return_code']}" if other.get("return_code") is not None else "") + ") ==="]
    pa, pb = primary.get("args") or {}, other.get("args") or {}
    diffs = [f"--{k}: {pa.get(k, '(unset)')} vs {pb.get(k, '(unset)')}"
             for k in sorted(set(pa) | set(pb)) if str(pa.get(k)) != str(pb.get(k))]
    lines.append("Parameter differences vs the primary run: "
                 + ("; ".join(diffs[:25]) if diffs else "none — identical arguments."))
    pkgs = (other.get("provenance") or {}).get("packages")
    if pkgs:
        lines.append("Recorded versions: " + ", ".join(f"{k} {v}" for k, v in pkgs.items()))
    facts = _run_facts(other, include_gpus=False)
    if facts:
        lines.append(facts)
    return "\n".join(lines)


@router.post("/api/jobs/{job_id}/diagnose", dependencies=[Depends(auth)])
async def diagnose_job(job_id: str) -> dict[str, Any]:
    """Diagnose a failed run from its log (assistant's classifier + LLM).

    The classifier findings are deterministic and come back even when the model
    is unreachable; the narrative can take tens of seconds (one LLM call), so
    the whole thing runs off the event loop."""
    if not assistant_bridge.available():
        raise HTTPException(status_code=404, detail="assistant not installed")
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")

    def _run() -> dict[str, Any]:
        # stderr usually holds the traceback; stdout the run context. Feed both.
        err = "\n".join(manager.tail(job_id, max_lines=200, stream="err"))
        out = "\n".join(manager.tail(job_id, max_lines=200, stream="out"))
        log_text = (out + "\n" + err).strip()
        config = " ".join(job.get("command") or [])
        return assistant_bridge.diagnose_job_log(log_text, config)

    result = await asyncio.to_thread(_run)
    return {**result, "job_id": job_id, "status": job["status"]}
