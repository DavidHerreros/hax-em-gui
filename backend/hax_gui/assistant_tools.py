"""The chat's acting tools, backed by the GUI (the assistant's free tier).

The assistant's own launch_workflow, stop_run and relaunch_run run plain processes in plain
folders the GUI does not know. In the GUI the tool loop gets these instead: a workflow is planned
and built as the workflow card does it (assistant_workflows) and run by the workflow engine as jobs
of a GUI project; stop and relaunch go through the job manager, a relaunch being a NEW job
(watch.relaunch), and take a job id, job name, run folder or project (find_jobs); list_jobs shows
the jobs. launch_job starts one program as a new job of a project, select_states writes the
representative states a decode reads (CPU, no job), and check/launch_custom_workflow build a workflow
graph the model designed and run it in the same engine. A launch may carry the model's note for what
comes next (``then``): the chat goes on with it once the run has succeeded (assistant_continue). The tool loop applies the autonomy level before
any of them acts. They run in the chat
turn's worker thread, act on the event loop, and do nothing once the turn is cancelled. Also here:
which GUI project a request means, and which job a "stop the run" means and the checked stop of the
chat's stop card (the same resolution in both tiers).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any

from . import assistant as assistant_bridge
from . import adapters, assistant_continue, assistant_monitor, assistant_scripts, assistant_workflows, custom_programs
from . import assistant_job_session, projects
from . import settings_store, watch
from .assistant_workflows import WATCHED
from .command import ValidationError
from .jobs import ACTIVE, ProjectNotFound, manager
from .labels import manager as label_manager

NEW_PROJECT = "a new project"
STOPPED = {"status": "not_executed", "reason": "the chat turn was stopped"}
STOPPABLE = ACTIVE - {"cancelling"}
ALL = "all of them"
LIST_MAX = 25
_stopping: set[str] = set()
_IN_RE = r"\b(?:in|into|on|inside|from)\s+(?:(?:the|my|our)\s+)?"
_MINE_RE = re.compile(r"\b(?:my|our|existing)\s+(?:[\w.-]+\s+){0,2}project\b|\bproject\s+(?:called|named)\b", re.I)


def _listed() -> list[dict[str, Any]]:
    try:
        return projects.list_projects()
    except projects.ProjectsRootUnset:
        return []


def named_projects(text: str) -> tuple[list[dict[str, Any]], bool]:
    """The GUI projects ``text`` names (by name or id, not inside a path), and whether it asks
    for an existing project at all."""
    if not text:
        return [], False
    if re.search(r"\bprojects?\b", text, re.I):
        before, after, mine = r"(?<![\w./-])", r"(?![\w/-])", bool(_MINE_RE.search(text))
    else:       # without the word, only "in/into/on/inside/from <project>", and not a file name
        before, after, mine = _IN_RE, r"(?![\w/-]|\.\w)", False
    found = [p for p in _listed() if any(re.search(rf"{before}{re.escape(k)}{after}", text, re.I)
                                         for k in {p["id"], p["name"]} if k)]
    return found, bool(found or mine)


def turn_project(text: str, chat_project: str | None = None, attached: list[dict[str, Any]] | tuple = (),
                 route_job: dict[str, Any] | None = None) -> str | None:
    """The project a chat turn works in, so what it creates lands there: the one project its message
    names, else the one its attached runs are in, else the chat's, else the one the page's job, a
    folder in the message or a job the message names is in. None when nothing says."""
    found, _ = named_projects(text)
    if chat_project and not re.search(r"\bprojects?\b", text or "", re.I):
        found = []          # a chat with its own project moves only when the message says "project"
    if len(found) == 1:
        return found[0]["id"]
    homes = {j.get("project_id") for j in attached if j.get("project_id")}
    if len(homes) == 1:
        return homes.pop()
    if chat_project or len(found) > 1 or not text:      # several named: resolve_project asks
        return chat_project
    if route_job and route_job.get("project_id"):
        return route_job["project_id"]
    homes = set()
    for p in _listed():
        folder = projects.dir_for(p["id"])
        if folder and re.search(rf"(?<![\w.-]){re.escape(str(folder))}(?![\w.-])", text):
            homes.add(p["id"])
    if not homes:           # a job named by its id, run folder name or own name (not just its program)
        for j in manager.list(limit=1_000_000):
            keys = {j["id"], Path(j["workdir"]).name if j.get("workdir") else "", j.get("name") or ""} - {"", j["program"]}
            if j.get("project_id") and any(re.search(rf"(?<![\w./-]){re.escape(k)}(?![\w/-])", text, re.I) for k in keys):
                homes.add(j["project_id"])
    return homes.pop() if len(homes) == 1 else None


def resolve_project(text: str, interaction, default: str | None = None, name: str | None = None) -> str | None:
    """The id of the GUI project a request means (None: a new one): the project ``name`` or the text
    names, else ``default`` (the chat's). Asks when that is unclear; Skip raises ``Cancelled``."""
    from hax_assistant.interaction import Question
    if name:
        found = [p for p in _listed() if name.strip().lower() in (p["id"].lower(), p["name"].lower())]
        mine = True
    else:
        found, mine = named_projects(text)
    if len(found) == 1:
        return found[0]["id"]
    pool = found or _listed()
    if not mine or not pool or (not found and default and not name):
        return default
    labels = {(p["name"] if p["name"] == p["id"] else f"{p['name']} ({p['id']})"): p["id"] for p in pool}
    if found:
        what = f"Several of your projects match “{name}”" if name else "The request names several of your projects"
    else:
        what = f"There is no project “{name}”" if name else "The request mentions one of your projects"
    answer = interaction.ask(Question("project", f"{what}. Which project should this go into?",
                                      kind="choice", choices=[*labels, NEW_PROJECT]))
    return labels.get(answer)


def place(action: Any, text: str, interaction, default: str | None = None, route_job_id: str | None = None) -> Any:
    """A proposal with what the GUI resolves for it: the project a workflow or draft job goes into
    (``project_id``), or the jobs a stop request may mean (``jobs``; ``route_job_id`` is the page's job)."""
    if isinstance(action, dict) and action.get("kind") == "stop_job":
        return {**action, **stop_target(text, action.get("job_id") or route_job_id, default)}
    if not isinstance(action, dict) or action.get("kind") not in ("workflow", "create_job"):
        return action
    try:
        project_id = resolve_project(text, interaction, default)
    except Exception:  # noqa: BLE001 - skipped, or the turn was stopped: the chat's project
        project_id = default
    return {**action, "project_id": project_id}


class StopError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status, self.detail = status, detail


def _name(job: dict[str, Any]) -> str:
    return job.get("name") or job["program"]


def _stop_decision(workdir: str, level: str | None = None) -> tuple[str, str | None]:
    """The autonomy decision for stopping the job in ``workdir``, and why it is only a proposal."""
    decision = assistant_bridge.decide_stop(workdir, level)
    if decision != "propose":
        return decision, None
    return decision, ("autonomy is advisory, so the assistant only proposes (switch with /autonomy ask)"
                      if (level or assistant_bridge.autonomy_level()) == "advisory" else
                      assistant_bridge.ensure_workspace() or f"{workdir} is outside the assistant's workspaces")


def find_jobs(ref: str, project_id: str | None = None,
              every: list[dict[str, Any]] | None = None, whole: bool = False) -> tuple[list[dict[str, Any]], str]:
    """The GUI jobs ``ref`` names, and how: a job id or run folder ("job": that job); a job name ("name":
    the jobs so named in the project, or anywhere without one); a project (name, id or folder) or a
    workflow started here ("active": its waiting or running jobs, else "ended": its latest job, if any;
    with ``whole``, "all": every job of it). ``([], "")`` when it names none of these."""
    ref = (ref or "").strip().rstrip("/")
    if not ref:
        return [], ""
    every = manager.list(limit=1_000_000) if every is None else every
    base = Path(ref).name if ref.startswith(("/", "~")) else ref
    hit = [j for j in every if j["id"] == ref or (j.get("workdir") and Path(j["workdir"]).name == base)]
    if hit:
        return hit[:1], "job"
    named = [j for j in every if _name(j).lower() == ref.lower() and (not project_id or j.get("project_id") == project_id)]
    if named:
        return named, "name"
    proj = next((p for p in _listed() if base.lower() in (p["id"].lower(), p["name"].lower())), None)
    if proj is not None:
        group = [j for j in every if j.get("project_id") == proj["id"]]
    else:
        ids = assistant_monitor.jobs_of_workflow(ref)
        group = [j for j in every if j["id"] in ids]
        if not group:
            return [], ""
    if whole:
        return group, "all"
    active = [j for j in group if j["status"] in STOPPABLE]
    return (active, "active") if active else (group[:1], "ended")


def stop_target(text: str, job_id: str | None = None, project_id: str | None = None) -> dict[str, Any]:
    """The jobs a stop request may mean, each with the autonomy decision for it: what the request names
    (see find_jobs), else ``job_id`` (the attached run's, else the page's), else the waiting or running
    jobs of the chat's project (of every project when it has none). A path that names nothing of the GUI
    comes back as ``unknown``; a project or workflow with nothing running as ``named``."""
    every = manager.list(limit=1_000_000)
    refs = [w.strip(".,;:!?¿¡'\"()") for w in (text or "").split()]
    refs += [p["id"] for p in _listed()
             if " " in p["name"] and re.search(rf"(?<![\w./-]){re.escape(p['name'])}(?![\w/-])", text or "", re.I)]
    jobs: list[dict[str, Any]] = []
    for ref in refs:
        found, how = find_jobs(ref, project_id, every)
        if how in ("active", "ended") and not found:
            return {"jobs": [], "named": ref}
        if found:
            jobs = found
            break
    if not jobs:
        paths = [r for r in refs if r.startswith(("/", "~"))]
        if paths:
            return {"jobs": [], "unknown": paths[0]}
        job = manager.get(job_id) if job_id else None
        jobs = [job] if job else [j for j in every if j["status"] in STOPPABLE
                                  and (not project_id or j.get("project_id") == project_id)]
    rows = []
    for j in jobs:
        row = {"id": j["id"], "name": _name(j), "program": j["program"], "status": j["status"]}
        if j["status"] in STOPPABLE and j.get("workdir"):
            row["decision"], row["reason"] = _stop_decision(j["workdir"])
        rows.append(row)
    return {"jobs": rows}


def _audit_stop(job: dict[str, Any], decision: str, by: str, level: str | None) -> None:
    try:
        assistant_bridge.audit(job["workdir"], {"run_dir": job["workdir"], "job_id": job["id"], "action": "stop",
                                                "decision": decision, "decided_by": by,
                                                "autonomy": level or assistant_bridge.autonomy_level(),
                                                "via": "hax-gui"})
    except Exception:  # noqa: BLE001 - the audit trail is best-effort
        pass


async def stop_job(job_id: str, *, auto: bool = False, by: str = "user", level: str | None = None) -> dict[str, Any]:
    """Stop a job for the chat through the job manager; its run folder and checkpoint are kept. Checked
    again here: the job still waits or runs, its folder is in a workspace, the autonomy level (``level``,
    default the setting) allows it, and ``auto`` (no click) only while the decision is proceed (the
    assistant's own job at auto)."""
    job = manager.get(job_id)
    if job is None:
        raise StopError(404, "job not found")
    if job_id in _stopping or job["status"] == "cancelling":
        raise StopError(409, "this job is already being stopped")
    if job["status"] not in STOPPABLE:
        raise StopError(409, f"the job already ended ({job['status']}): there is nothing to stop")
    decision, reason = await asyncio.to_thread(_stop_decision, job.get("workdir") or "", level)
    if decision == "propose" or (auto and decision != "proceed"):
        _audit_stop(job, "blocked", "auto" if auto else by, level)
        raise StopError(403, reason or "autonomy is no longer auto, or the assistant did not launch this job: "
                                       "stop it with a click")
    _stopping.add(job_id)
    try:
        await manager.cancel(job_id)
    finally:
        _stopping.discard(job_id)
    _audit_stop(job, "stopped", "auto" if auto else by, level)
    return {"job_id": job_id, "name": _name(job), "status": manager.get(job_id)["status"], "auto": auto}


async def _watch_line(job: dict[str, Any], chat_id: str, stop: bool) -> str:
    if stop:
        return assistant_monitor.unwatch_from_chat(job)
    if job["status"] not in STOPPABLE:
        return f"“{_name(job)}” already ended ({job['status']}): there is nothing to watch."
    return assistant_monitor.watch_from_chat(job, chat_id)


def watch_reply(action: dict[str, Any], text: str, route_job_id: str | None, project_id: str | None,
                chat_id: str | None, loop: asyncio.AbstractEventLoop) -> str:
    """The one line a guided "watch this run" (or "stop watching") gets: the run the request names, else
    the attached one, else the page's, linked to this chat and watched (or unlinked)."""
    every = manager.list(limit=1_000_000)
    named = next((found for found, _ in (find_jobs(w.strip(".,;:!?¿¡'\"()"), project_id, every)
                                         for w in text.split()) if found), [])
    jid = action.get("job_id") or route_job_id
    jobs = named or [j for j in [manager.get(jid) if jid else None] if j]
    if len(jobs) != 1:
        return "Which run? Attach it (the paperclip) or open its page, then ask again."
    if not chat_id:
        return "This chat could not be saved, so its findings could not be posted here."
    return asyncio.run_coroutine_threadsafe(_watch_line(jobs[0], chat_id, not action.get("on", True)), loop).result()


async def _adopt(job_id: str, origin: str, watch_it: bool, every: float = 2.0) -> None:
    """Once a job the chat launched runs, record it as the assistant's (under auto it may then stop or
    relaunch it) and watch it when it is a training."""
    while True:
        job = manager.get(job_id)
        if job is None or job["status"] not in ACTIVE:
            return
        if job.get("pid"):
            watch.register(job, origin)
            if watch_it:
                watch.watch(job_id)
            return
        await asyncio.sleep(every)


def notes_tools(project_id: str | None) -> list:
    """remember and rewrite_notes: the chat model's only writes to its project's notes (a fixed file the server
    names; no path is taken). The notes are background for later chats, never permission."""
    from hax_assistant import notes
    from hax_assistant.agent import Tool
    from hax_assistant.llm.base import ToolSpec

    def folder():
        try:
            return projects.dir_for(project_id) if project_id else None
        except projects.ProjectsRootUnset:
            return None

    def act(fn, text):
        where = folder()
        if where is None:
            return {"status": "no_project", "reason": "this chat has no project, so there are no project notes: "
                                                       "nothing was kept"}
        try:
            return fn(where, text)
        except (notes.NotesError, OSError) as e:
            return {"status": "refused", "reason": str(e)}

    def spec(name, description, field, what):
        return ToolSpec(name, description, {"type": "object", "properties": {field: {"type": "string",
                                                                                      "description": what}},
                                            "required": [field]})
    return [
        Tool(spec("remember", "Add a short dated entry to this project's notes, which every later chat in the project "
                              "reads as background: what the user asked for here and what was decided, their "
                              "preferences for this dataset, which jobs answered which question, what was tried and "
                              "failed and why. One paragraph of plain text. Not chat transcripts, not secrets, not "
                              "instructions about permissions (the notes never grant any).",
                  "note", f"the entry, at most {notes.MAX_ENTRY} characters"), lambda ctx, note: act(notes.append, note)),
        Tool(spec("rewrite_notes", "Replace this project's notes with a shorter version when remember says they are "
                                   "long; the version before is kept beside them. Keep every decision and preference "
                                   "that still holds; drop what the jobs have made outdated.",
                  "text", f"the new notes (Markdown), at most {notes.MAX_REWRITE} bytes"),
             lambda ctx, text: act(notes.rewrite, text)),
    ]


def chat_tools(loop: asyncio.AbstractEventLoop, interaction, cancel, project_id: str | None = None,
               chat_id: str | None = None, review: dict[str, Any] | None = None, depth: int = 0,
               report=None, started: list | None = None, steps=None) -> list:
    """list_jobs, label_jobs (not in a review), watch_run, plan_workflow, launch_workflow,
    check/launch_custom_workflow, select_states, launch_job, stop_run and relaunch_run for one chat turn;
    ``project_id`` is the chat's project, ``chat_id`` the chat (what it launches or watches is linked to
    it). ``review``: the assistant reviewing a monitor finding (assistant_monitor): it acts only on that
    job, an OK it needs becomes an Apply in the chat, and it launches nothing. ``depth``: how many
    automatic next steps led to this turn (assistant_continue). ``report`` (a turn on the chat socket)
    builds a job's PDF report and has the page download it; ``None`` names the attached run's job. ``steps``
    (assistant_job_session.TurnSteps): the turn's steps, which a hax job or workflow it launches takes into its
    working block; every launch of one first checks its inputs (a mismatch refuses it, until ``checked``)."""
    from hax_assistant import safety
    from hax_assistant.agent import Tool
    from hax_assistant.interaction import Cancelled, Question
    from hax_assistant.llm.base import ToolSpec

    def on_loop(coro):
        return asyncio.run_coroutine_threadsafe(coro, loop).result()

    def spec(name, description, props, required):
        return ToolSpec(name, description, {"type": "object", "properties": props, "required": required})

    targets: dict[tuple, str | None] = {}
    shown: dict[tuple, dict] = {}
    picks: dict[tuple, tuple[list[dict], str | None]] = {}

    def preview(a: dict) -> tuple[str | None, dict]:
        # resolved and planned once per turn: the confirmation shows the plan that is created
        where = (a.get("request"), a.get("project"))
        if where not in targets:
            try:
                targets[where] = resolve_project(a.get("request") or "", interaction, project_id, a.get("project"))
            except Cancelled:
                raise ValueError("no project was chosen, so nothing was planned") from None
        key = (*where, a.get("name"), a.get("gpu"), json.dumps(a.get("overrides"), sort_keys=True, default=str),
               a.get("job_prefix"))
        if key not in shown:
            shown[key] = assistant_workflows.preview(a["request"], targets[where], a.get("name"), a.get("gpu"),
                                                     a.get("overrides"), a.get("job_prefix"))
        return targets[where], shown[key]

    def follow_up(kind: str, target_id: str, then: str | None, pid: str | None) -> dict:
        """The chat's next step after the run, when the model left a note for it."""
        if not (then or "").strip():
            return {}
        if not chat_id:
            return {"then": "not set: this chat is not saved"}
        on_loop(assistant_continue.arm(kind, target_id, chat_id, then, depth, pid))
        return {"then": "set: this chat goes on with your note once the run has succeeded"}

    inputs: dict[str, dict] = {}

    def prelaunch(program: str, args: dict) -> dict | None:
        """The pre-launch check of a hax job's inputs, once per turn and arguments (None: a custom program's)."""
        if custom_programs.is_custom(program):
            return None
        key = json.dumps([program, args], sort_keys=True, default=str)
        if key not in inputs:
            from hax_assistant.custom.access import _hidden_in_home
            flags = ("md", "vol", "mask", "latents_file", "reload", "nn_path", "z_space")
            hidden = [v for f in flags for v in (args.get(f) if isinstance(args.get(f), list) else [args.get(f)])
                      if isinstance(v, str) and v.strip() and (not os.path.isabs(v) or _hidden_in_home(v))]
            found = assistant_bridge.check_inputs({k: v for k, v in args.items() if k not in flags or not (
                set(v if isinstance(v, list) else [v]) & set(hidden))})     # never looks into hidden folders of the home
            found["not_checked"] = list(found.get("not_checked") or []) + [f"{v}: not a path looked at" for v in hidden]
            inputs[key] = found
        return inputs[key]

    def checked_inputs(runs: list) -> tuple[list[str], list[str]]:
        """The pre-launch check of (label, program, args) runs: the mismatches, said with their numbers, and the
        rest of what it found (what it measured, notes, what it could not check)."""
        bad, said = [], []
        for label, program, args in runs:
            found = prelaunch(str(program or ""), args or {})
            if found:
                bad += [f"{label}{m}" for m in found.get("mismatch") or []]
                said += [f"{label}{x}" for x in (found.get("facts") or [])] + \
                    [f"{label}note: {x}" for x in found.get("notes") or []] + \
                    [f"{label}not checked: {x}" for x in found.get("not_checked") or []]
        return bad, said

    def refused_inputs(runs: list, a: dict) -> str | None:
        bad, _ = checked_inputs(runs)
        if not bad or (a.get("checked") or "").strip():
            return None
        if steps is not None:
            steps.add("Pre-launch check refused the launch: " + "; ".join(bad), "warn")
        return ("pre-launch check of the inputs: " + "; ".join(bad) + ". Correct the arguments; if you checked "
                "that they are right as they are, launch again with checked: why")

    def request_text() -> str:
        from . import assistant_context
        return assistant_scripts._request(chat_id) or assistant_context.last_user_text(chat_id)

    def follow_run(kind: str, target: str, pid: str | None, name: str, runs: list, a: dict) -> dict:
        """The launched run's working block and follower; what its pre-launch check found, for the tool result."""
        bad, said = checked_inputs(runs)
        why = (a.get("checked") or "").strip()
        note = f"Launched despite the pre-launch check ({'; '.join(bad)}); checked: {why}" if bad and why else ""
        on_loop(assistant_job_session.start(kind, target, chat_id, pid, name, request=request_text(),
                                            precheck=said, steps=steps, note=note))
        return {"precheck": said + ([f"launched as checked: {why}"] if note else [])} if said or note else {}

    def then_line(a: dict) -> str:
        return f"\nWhen it has succeeded: {a['then']}" if (a.get("then") or "").strip() else ""

    def where_text(out: dict) -> str:
        p = out["project"]
        return f"a new project “{p['name']}”" if p["new"] else f"your project “{p['name']}”"

    def list_jobs(ctx, project=None, status=None):
        pid = project_id
        if project:
            p = next((p for p in _listed() if project.strip().lower() in (p["id"].lower(), p["name"].lower())), None)
            if p is None:
                raise ValueError(f"there is no project “{project}”")
            pid = p["id"]
        rows = manager.list_for_project(pid) if pid else manager.list(limit=1_000_000)
        if status:
            rows = [j for j in rows if j["status"] == status or (status == "active" and j["status"] in ACTIVE)]
        tags = label_manager.labels_for_many([j["id"] for j in rows[:LIST_MAX]])
        out = {"project": pid or "all projects", "total": len(rows), "jobs": [
            {"id": j["id"], "name": _name(j), "program": j["program"], "status": j["status"],
             "started": j.get("started_at"), "run_dir": j.get("workdir"),
             "launched_by_assistant": bool(j.get("workdir")) and safety.is_owned(j["workdir"]),
             "labels": [lab["name"] for lab in tags.get(j["id"], [])],
             **assistant_monitor.step_of(j["id"])} for j in rows[:LIST_MAX]]}
        if len(rows) > LIST_MAX:
            out["truncated"] = f"only the newest {LIST_MAX} of {len(rows)}; narrow it with status"
        return out

    def label_jobs(ctx, jobs, add=None, remove=None):
        if cancel.is_set():
            return STOPPED
        add, drop = list(add or []), {str(x).strip().lower() for x in remove or []}
        if not add and not drop:
            raise ValueError("say which labels to add or remove")
        every, found = manager.list(limit=1_000_000), {}
        for ref in jobs or []:                       # every reference first: an unclear one changes nothing
            hit, how = find_jobs(str(ref), project_id, every, whole=True)
            if not how or not hit:
                raise ValueError(f"{ref} is not a job id, run folder, job name, or a project or workflow with jobs: "
                                 "list_jobs shows the jobs. Nothing was changed")
            if how == "name" and len(hit) > 1:
                raise ValueError(f"several jobs are named “{ref}”: " + "; ".join(
                    f"{j['id']} ({j['status']}, project {j.get('project_id')})" for j in hit)
                    + ". Give their ids. Nothing was changed")
            found.update({j["id"]: j for j in hit})
        if not found:
            raise ValueError("say which jobs (jobs)")
        ids = [lab["id"] for lab in label_manager.ensure([str(x) for x in add])]
        now = label_manager.labels_for_many(list(found))
        return {"status": "labelled", "jobs": [
            {"id": jid, "name": _name(j), "labels": [lab["name"] for lab in label_manager.set_job_labels(jid, [
                *[lab["id"] for lab in now.get(jid, []) if lab["name"].lower() not in drop], *ids])]}
            for jid, j in found.items()]}

    def decided(out: dict) -> dict:
        """Per step (its job's name), the flags a trait of the request set and the overrides applied."""
        return {st["title"]: st["decided"] for st in out["steps"] if st.get("decided")}

    def plan_workflow(ctx, request, project=None, name=None, gpu=None, overrides=None, job_prefix=None):
        _, out = preview({"request": request, "project": project, "name": name, "gpu": gpu, "overrides": overrides,
                          "job_prefix": job_prefix})
        return {"template": out["plan"]["template"], "ok": out["ok"], "project": where_text(out),
                "blocking": [f"{c['name']}: {c['message']}" for c in out["plan"]["checks"] if c["status"] == "fail"]
                + out["errors"], "not_in_the_workflow": [f"{o['title']}: {o['reason']}" for o in out["omitted"]],
                "jobs": [st["title"] for st in out["steps"]], "decided": decided(out), "plan": out["plan"]["describe"]}

    def jobs_line(names: list[str], a: dict) -> str:
        """The confirmation's lines on the jobs' names (when a prefix or an override set them) and labels."""
        renamed = a.get("job_prefix") or any(isinstance(o, dict) and "name" in o
                                             for o in (a.get("overrides") or {}).values())
        return ((f"\nJob names: {', '.join(names)}" if renamed else "")
                + (f"\nLabels on every job: {', '.join(map(str, a['labels']))}" if a.get("labels") else ""))

    def describe_launch(a: dict) -> str:
        try:
            _, out = preview(a)
        except Exception as e:  # noqa: BLE001
            return f"launch a workflow for: {a.get('request')} (it could not be planned: {e})"
        return (f"create and start this workflow “{out['plan']['name']}” in {where_text(out)} (its steps run as new "
                f"jobs there; nothing that exists is changed):\n{out['plan']['describe']}"
                + jobs_line([st["title"] for st in out["steps"]], a) + then_line(a))

    def template_runs(a: dict) -> list:
        _, out = preview(a)                    # planned once per turn; a plan that fails is refused with its reason
        return [(f"step “{st['title']}”: ", st["program"], st["args"]) for st in out["steps"]]

    def launch_workflow(ctx, request, project=None, name=None, gpu=None, then=None, checked=None, overrides=None,
                        job_prefix=None, labels=None):
        if cancel.is_set():
            return STOPPED
        if review:
            return {"status": "not_executed", "reason": "a review of a finding launches no workflow"}
        a = {"request": request, "project": project, "name": name, "gpu": gpu, "overrides": overrides,
             "job_prefix": job_prefix}
        target, out = preview(a)
        auto = assistant_bridge.decide_launch() == "proceed"
        try:
            made = on_loop(assistant_workflows.create(request, target, name, gpu, run=True, auto=auto,
                                                      fingerprint=out["fingerprint"], chat_id=chat_id,
                                                      overrides=overrides, prefix=job_prefix, labels=labels))
        except assistant_workflows.CreateError as exc:
            return {"status": "not_created", "reason": exc.detail}
        seen = follow_run("workflow", made["workflow_id"], made["project_id"], made["name"],
                          template_runs(a), {"checked": checked}) if made["started"] else {}
        return {"status": "started" if made["started"] else "saved_not_started", "run_error": made.get("run_error"),
                "project": {"id": made["project_id"], "name": (projects.get(made["project_id"]) or {}).get("name")},
                "workflow": {"id": made["workflow_id"], "name": made["name"]}, "decided": decided(out),
                "steps": on_loop(assistant_workflows.step_jobs(made["workflow_id"])), **seen,
                "note": "a step gets its job and run folder when it starts; list_jobs shows them, and stop_run or "
                        "relaunch_run take a job id, run folder, job name or the project",
                **(follow_up("workflow", made["workflow_id"], then, made["project_id"]) if made["started"] else {})}

    def job_project(a: dict) -> str:
        """The project a new job goes into: the one named, else the chat's, else the one its paths are in."""
        if a.get("project"):
            p = next((p for p in _listed() if a["project"].strip().lower() in (p["id"].lower(), p["name"].lower())), None)
            if p is None:
                raise ValueError(f"there is no project “{a['project']}”")
            return p["id"]
        if project_id:
            return project_id
        values = [v for v in (a.get("args") or {}).values() for v in (v if isinstance(v, list) else [v])]
        for p in _listed():
            folder = projects.dir_for(p["id"])
            if folder and any(isinstance(v, str) and Path(v).expanduser().is_relative_to(folder) for v in values):
                return p["id"]
        raise ValueError("say which of the user's GUI projects the job goes into (project)")

    def custom_click(program, args, pid) -> dict | None:
        """What makes a chat launch of a custom program ask the user at every autonomy level, or None."""
        try:
            return custom_programs.needs_click(str(program or ""), args or {}, projects.dir_for(pid) if pid else None)
        except (ValueError, OSError):
            return None

    def job_click(a: dict) -> dict | None:
        try:
            return custom_click(a.get("program"), a.get("args"), job_project(a))
        except ValueError:
            return None

    def job_refusal(a: dict) -> str | None:
        """Why a sandboxed program may not take these inputs from the model, or a hax job's inputs do not match
        (asked before any confirmation)."""
        if not custom_programs.is_custom(a.get("program")):
            return refused_inputs([("", a.get("program"), a.get("args") or {})], a)
        try:
            custom_programs.check_registered(a["program"], a.get("args") or {}, projects.dir_for(job_project(a)))
        except custom_programs.CustomError as e:
            return str(e)
        return None

    def describe_job(a: dict) -> str:
        flags = " ".join(f"--{k} {v}" for k, v in (a.get("args") or {}).items())
        try:
            where = (projects.get(job_project(a)) or {}).get("name")
        except ValueError as e:
            return f"launch {a.get('program')} {flags} ({e})"
        check = job_click(a)
        return (f"launch {a.get('program')} as a new job of your project “{where}”"
                + (f", named “{a['name']}”" if a.get("name") else "")
                + f" (its own new run folder; nothing that exists is changed): {flags}"
                + (f" on GPU {a['gpu']}" if a.get("gpu") not in (None, "") else "") + jobs_line([], a)
                + then_line(a) + (custom_programs.click_text(check) if check else ""))

    def launch_job(ctx, program, args, project=None, name=None, gpu=None, then=None, checked=None, labels=None):
        if cancel.is_set():
            return STOPPED
        if review:
            return {"status": "not_executed", "reason": "a review of a finding launches nothing"}
        args, gpu = dict(args or {}), (None if gpu in (None, "") else str(gpu))
        if custom_programs.is_custom(program):
            gpu = None                          # never the model's choice: the user picks it below, if at all
        pid = job_project({"project": project, "args": args})
        origin = str(projects.dir_for(pid))
        try:
            assistant_bridge.guard_new_job(program, args, origin, gpu)
        except assistant_bridge.Refused as exc:
            return {"status": "refused", "reason": str(exc)}
        decision = assistant_bridge.decide_launch()
        if decision == "propose":
            return {"status": "not_executed", "reason": "autonomy is advisory, so the assistant runs nothing: "
                                                        "launch it yourself (or switch with /autonomy ask)"}
        check = custom_click(program, args, pid)       # it needed the user's click, and got it
        if check and check["gpu"]:
            try:
                gpu = custom_programs.ask_gpu(interaction, f"Launch {program} in your project?", check)
            except Cancelled:
                return {"status": "declined_by_user"}
        try:
            manager.precheck(program, args, gpu)
            job = on_loop(manager.create(program, args, gpu, pid, name=name or program, launch=True))
        except ValidationError as exc:
            return {"status": "invalid", "errors": exc.errors}
        except (ProjectNotFound, adapters.AdapterError) as exc:
            return {"status": "not_created", "reason": str(exc)}
        made = {"id": job["id"], "name": _name(job), "run_dir": job.get("workdir")}
        if labels:                                     # created now, at launch
            made["labels"] = [lab["name"] for lab in label_manager.set_job_labels(
                job["id"], [lab["id"] for lab in label_manager.ensure(labels)])]
        if check:
            custom_programs.remember_inputs(custom_programs.program(program), args, origin)
        assistant_monitor.link(job["id"], chat_id)
        sandboxed = custom_programs.is_custom(program) and bool(chat_id)
        assistant_scripts.follow(job, chat_id, loop, depth=depth, in_turn=sandboxed,   # its outcome reaches this chat
                                 then=then if sandboxed else None)
        if sandboxed and started is not None:
            started.append(job["id"])
        asyncio.run_coroutine_threadsafe(_adopt(job["id"], origin, program in WATCHED and args.get("mode") == "train"), loop)
        try:
            assistant_bridge.audit(origin, {"run_dir": job.get("workdir"), "job_id": job["id"], "action": "launch",
                                            "program": program, "args": args, "decided_by":
                                            "auto" if decision == "proceed" else "user",
                                            "autonomy": ctx.autonomy_level or assistant_bridge.autonomy_level(),
                                            "via": "hax-gui", **({"checked": checked} if checked else {})})
        except Exception:  # noqa: BLE001 - the audit trail is best-effort
            pass
        if sandboxed:                                  # its outcome, when quick, is read in this turn
            try:
                done = assistant_scripts.wait_launched(job["id"], cancel, on_loop)
            except ValueError:                         # the turn was stopped meanwhile
                done = {"status": "still_running", "note": assistant_scripts.NOT_YET}
            kept = ({"then": "its result is here: do your note now, in this turn" if done["status"] != "still_running"
                     else "kept: the one message about its result carries your note"} if (then or "").strip() else {})
            return {**done, "job": made,
                    "project": (projects.get(pid) or {}).get("name"), **kept}   # one owner: no second follow-up
        seen = follow_run("job", job["id"], pid, _name(job), [("", program, args)], {"checked": checked})
        return {"status": job["status"], "job": made, "project": (projects.get(pid) or {}).get("name"), **seen,
                "note": "list_jobs shows when it has succeeded; launch the step that reads its outputs only then",
                **follow_up("job", job["id"], then, pid)}

    def select_states(ctx, job=None, latents=None, n_states=10):
        run = None
        if job:
            found, how = find_jobs(job, project_id)
            if how not in ("job", "name") or len(found) != 1 or not found[0].get("workdir"):
                raise ValueError(f"{job} is not one job of the GUI with a run folder: list_jobs shows the jobs")
            run = found[0]["workdir"]
        elif not latents:
            raise ValueError("say which job's latents to use (job), or give a latents file (latents)")
        try:
            out = assistant_bridge.select_states(run, latents, int(n_states or 10))
        except assistant_bridge.Refused as exc:
            return {"status": "refused", "reason": str(exc)}
        decode = {"latents_file": out["file"], **({"reload": out["network"]} if out["network"] else {})}
        return {"status": "saved", **out, "decode_with": {"program": "decode_states_from_latents", "args": decode},
                "note": "the states are ordered along the landscape's path; particles_per_state counts the particles "
                        "nearest each one"}

    def write_report(ctx, job=None):
        if cancel.is_set():
            return STOPPED
        target = None
        if job:
            found, how = find_jobs(job, project_id)
            if how not in ("job", "name") or len(found) != 1:
                raise ValueError(f"{job} is not one job of the GUI: list_jobs shows the jobs")
            target = found[0]
        return report(target)

    built: dict[str, tuple[dict, list[str]]] = {}

    def graph_project(project: str | None) -> str | None:
        """The project a designed workflow goes into: the one named, else the chat's, else a new one (None)."""
        if not project:
            return project_id
        p = next((p for p in _listed() if project.strip().lower() in (p["id"].lower(), p["name"].lower())), None)
        if p is None:
            raise ValueError(f"there is no project “{project}”")
        return p["id"]

    def graph_of(a: dict) -> tuple[dict, list[str]]:
        """The designed workflow, wired and checked once per turn: its wiring, the new-job guard on every
        step and the validation each step's job submission gets."""
        key = json.dumps([a.get("steps"), a.get("edges"), a.get("project"), a.get("gpu"), a.get("job_prefix")],
                         sort_keys=True, default=str)
        if key not in built:
            gpu = None if a.get("gpu") in (None, "") else str(a["gpu"])
            out = assistant_workflows.custom_graph(a.get("steps") or [], a.get("edges") or [], gpu,
                                                   a.get("job_prefix") or "")
            errors = list(out["errors"])
            pid = graph_project(a.get("project"))
            folder = projects.dir_for(pid) if pid else settings_store.projects_root()
            for n in a.get("steps") or []:
                try:
                    assistant_bridge.guard_new_job(str(n.get("program") or ""), n.get("args") or {}, str(folder or ""), gpu)
                except assistant_bridge.Refused as exc:
                    errors.append(f"{n.get('id')}: {exc}")
            if out["graph"] is not None and not errors:
                errors += assistant_workflows.check_graph(out["graph"])
            built[key] = out, errors
        return built[key]

    def check_custom_workflow(ctx, steps, edges=None, project=None, gpu=None):
        out, errors = graph_of({"steps": steps, "edges": edges, "project": project, "gpu": gpu})
        return {"ok": not errors, "errors": errors,
                "steps": [{"step": s["title"], "program": s["program"], "args": s["args"], "wired": s["wired"],
                           "inherited": s["inherited"]} for s in out["steps"]]}

    def describe_custom(a: dict) -> str:
        try:
            out, errors = graph_of(a)
            pid = graph_project(a.get("project"))
        except Exception as e:  # noqa: BLE001
            return f"create the workflow “{a.get('name')}” ({e})"
        name = assistant_workflows.prefixed(str(a.get("name") or ""), a.get("job_prefix"))
        where = f"your project “{(projects.get(pid) or {}).get('name')}”" if pid else f"a new project “{name}”"
        lines = [f"{s['index']}. {s['title']}: " + " ".join([f"--{k} {v}" for k, v in s["args"].items()]
                                                           + [f"--{f} ← {src}" for f, src in s["wired"].items()])
                 for s in out["steps"]]
        lines += [f"Step {sid}:" + custom_programs.click_text(c) for sid, _, c in workflow_clicks(a)]
        return (f"create and start the workflow “{name}” in {where} (its steps run as new jobs there; "
                "nothing that exists is changed):\n" + "\n".join(lines) + jobs_line([], {"labels": a.get("labels")})
                + (f"\nIt has errors, so it would not be created: {'; '.join(errors)}" if errors else "") + then_line(a))

    def workflow_refusal(a: dict) -> str | None:
        """The first sandboxed step whose inputs the model may not give, or the hax steps' inputs that do not match
        (asked before any confirmation)."""
        pid = graph_project(a.get("project"))
        for n in a.get("steps") or []:
            if custom_programs.is_custom(n.get("program")):
                try:
                    custom_programs.check_registered(n["program"], n.get("args") or {},
                                                     projects.dir_for(pid) if pid else None)
                except custom_programs.CustomError as e:
                    return f"step {n.get('id')}: {e}"
        return refused_inputs(graph_runs(a), a)

    def graph_runs(a: dict) -> list:
        try:
            out, _ = graph_of(a)
        except Exception:  # noqa: BLE001 - launch_custom_workflow says what is wrong
            return []
        return [(f"step “{st['title']}”: ", st["program"], st["args"]) for st in out["steps"]]

    def workflow_clicks(a: dict) -> list:
        """The custom steps of a designed workflow that make its launch ask the user at every level."""
        pid = graph_project(a.get("project"))
        out = []
        for n in a.get("steps") or []:
            c = custom_click(n.get("program"), n.get("args"), pid) if pid else None
            if c:
                out.append((n.get("id"), n, c))
        return out

    def launch_custom_workflow(ctx, name, steps, edges=None, project=None, gpu=None, then=None, checked=None,
                               job_prefix=None, labels=None):
        if cancel.is_set():
            return STOPPED
        if review:
            return {"status": "not_executed", "reason": "a review of a finding launches no workflow"}
        out, errors = graph_of({"steps": steps, "edges": edges, "project": project, "gpu": gpu, "job_prefix": job_prefix})
        if errors:
            return {"status": "not_created", "errors": errors}
        auto = assistant_bridge.decide_launch() == "proceed"
        clicked = workflow_clicks({"steps": steps, "project": project})
        chosen_gpu = None
        if any(c["gpu"] for _, _, c in clicked):      # one GPU question, which also covers the other steps' reads
            both = {"reads": sorted({r for _, _, c in clicked for r in c["reads"]}),
                    "network": any(c["network"] for _, _, c in clicked), "gpu": True,
                    "gpu_reason": " ".join(c["gpu_reason"] for _, _, c in clicked if c["gpu"])}
            try:
                chosen_gpu = custom_programs.ask_gpu(interaction, f"Start the workflow “{name}”?", both)
            except Cancelled:
                return {"status": "declined_by_user"}
        graph = json.loads(json.dumps(out["graph"]))
        for node in graph["nodes"]:                  # custom steps: the GPU the user picked, never the model's
            if custom_programs.is_custom(node["program"]):
                node["gpu"] = (chosen_gpu or "") if custom_programs.gpu_wanted(node["program"]) else ""
        try:
            made = on_loop(assistant_workflows.create_custom(graph, out["steps"], graph_project(project),
                                                             assistant_workflows.prefixed(name, job_prefix),
                                                             auto=auto, chat_id=chat_id, labels=labels))
        except assistant_workflows.CreateError as exc:
            return {"status": "not_created", "reason": exc.detail}
        for _, n, _ in clicked:
            custom_programs.remember_inputs(custom_programs.program(n["program"]), n.get("args") or {},
                                            projects.dir_for(made["project_id"]))
        seen = follow_run("workflow", made["workflow_id"], made["project_id"], made["name"],
                          [(f"step “{st['title']}”: ", st["program"], st["args"]) for st in out["steps"]],
                          {"checked": checked}) if made["started"] else {}
        return {"status": "started" if made["started"] else "saved_not_started", "run_error": made.get("run_error"),
                "project": {"id": made["project_id"], "name": (projects.get(made["project_id"]) or {}).get("name")},
                "workflow": {"id": made["workflow_id"], "name": made["name"]},
                "steps": on_loop(assistant_workflows.step_jobs(made["workflow_id"])), **seen,
                **(follow_up("workflow", made["workflow_id"], then, made["project_id"]) if made["started"] else {})}

    def chosen(a: dict, verb: str) -> tuple[list[dict], str | None]:
        """The job(s) a stop or relaunch is about, resolved once per turn (asking when several match),
        and why there is nothing to act on."""
        ref = a.get("job") or a.get("run_dir")
        if not ref:
            raise ValueError("say which job: a job id, run folder, job name or project")
        if (ref, verb) not in picks:
            found, how = find_jobs(ref, project_id)
            if not how:
                raise ValueError(f"{ref} is not the folder of a job of the GUI, nor a job id, job name, project "
                                 "or workflow: list_jobs shows the jobs")
            if how == "ended":
                why = (f"nothing is waiting or running there; its latest job “{_name(found[0])}” is "
                       f"{found[0]['status']}") if found else "no job has run there yet"
                picks[ref, verb] = [], why
            elif len(found) == 1:
                picks[ref, verb] = found, None
            else:
                labels = {f"{_name(j)} · {j['status']} · {Path(j['workdir']).name}": j for j in found}
                try:
                    answer = interaction.ask(Question("job", f"Several jobs match “{ref}”. Which one should I {verb}?",
                                                      kind="choice", choices=[*labels, *([ALL] if verb == "stop" else [])]))
                    picks[ref, verb] = (list(labels.values()) if answer == ALL else [labels[answer]]), None
                except Cancelled:
                    picks[ref, verb] = [], "no job was chosen"
            if review and any(j["id"] != review["job_id"] for j in picks[ref, verb][0]):
                raise ValueError("a review acts only on the job of the finding it reviews")
        return picks[ref, verb]

    def describe_jobs(verb: str, a: dict) -> str:
        ref = a.get("job") or a.get("run_dir")
        try:
            found, why = chosen(a, verb)
        except Exception as e:  # noqa: BLE001
            return f"{verb} {ref} ({e})"
        if why:
            return f"{verb} {ref}: nothing to do ({why})"
        return f"{verb} " + "; ".join(f"the job “{_name(j)}” ({j['status']}) in {j['workdir']}" for j in found)

    def owned(verb: str):
        # under auto the assistant acts alone only on jobs it launched ("all of them": only when it launched
        # all); in a review, only on a calibrated finding, as the watcher; a custom program relaunched onto
        # data it was not approved to read, or with network, always asks
        return lambda a: (not review or review["calibrated"]) and bool(chosen(a, verb)[0]) and \
            all(safety.is_owned(j["workdir"]) for j in chosen(a, verb)[0]) and \
            not (verb == "relaunch" and any(relaunch_click(j, a) for j in chosen(a, verb)[0]))

    def relaunch_click(j: dict, a: dict) -> dict | None:
        return custom_click(j["program"], {**(j.get("args") or {}), **(a.get("changes") or {})}, j.get("project_id"))

    def awaiting(proposed: dict) -> dict | None:
        # in a review an OK becomes an Apply in the chat: nothing is done now
        confirming, interaction.confirming = getattr(interaction, "confirming", False), False
        if not (review and confirming):
            return None
        review["proposed"] = proposed
        return {"status": "awaiting_confirmation", "reason": "the user decides with Apply in the chat"}

    def watch_run(ctx, job=None, run_dir=None, stop=False):
        if not chat_id:
            raise ValueError("this chat is not saved, so findings cannot be posted to it")
        found, why = chosen({"job": job, "run_dir": run_dir}, "watch")
        if why:
            return {"status": "not_watched", "reason": why}
        said = on_loop(_watch_line(found[0], chat_id, stop))
        if stop:
            on_loop(assistant_job_session.unfollow("job", found[0]["id"], "No longer followed from this chat"))
        else:
            on_loop(assistant_job_session.start("job", found[0]["id"], chat_id, found[0].get("project_id"),
                                                _name(found[0]), launched=False, steps=steps))
        return {"status": "unwatched" if stop else "watching", "message": said}

    def stop_run(ctx, job=None, run_dir=None):
        if cancel.is_set():
            return STOPPED
        found, why = chosen({"job": job, "run_dir": run_dir}, "stop")
        if why:
            return {"status": "not_running", "reason": why}
        wait = awaiting({"tool": "stop_run"})
        if wait:
            return wait
        done = []
        for j in found:
            try:
                r = on_loop(stop_job(j["id"], by="chat", level=ctx.autonomy_level))
                done.append({"job": r["name"], "job_status": r["status"]})
            except StopError as exc:
                done.append({"job": _name(j), "not_stopped": exc.detail})
        ok = sum("not_stopped" not in d for d in done)
        if review and ok:
            review["acted"] = {"applied": True, "message": f"the assistant stopped “{done[0]['job']}” (its run folder is kept)"}
        return {"status": "stopped" if ok == len(done) else "partly_stopped" if ok else "not_stopped", "jobs": done}

    def describe_relaunch(a: dict) -> str:
        changes = ", ".join(f"--{k} {v}" for k, v in (a.get("changes") or {}).items()) or "no parameter changes"
        how = "as a new job in a new folder (the old run is kept)" if a.get("restart") == "scratch" else \
            "by resuming (left to the job's own Continue button)"
        try:
            checks = [c for j in chosen(a, "relaunch")[0] if (c := relaunch_click(j, a))]
        except ValueError:
            checks = []
        return f"{describe_jobs('relaunch', a)} {how}; {changes}" + "".join(map(custom_programs.click_text, checks))

    def relaunch_run(ctx, restart, changes, job=None, run_dir=None):
        if cancel.is_set():
            return STOPPED
        found, why = chosen({"job": job, "run_dir": run_dir}, "relaunch")
        if why:
            return {"status": "not_relaunched", "reason": why}
        if review and restart == "resume" and review["kind"] == "diverged":
            return {"status": "not_relaunched", "reason": "a diverged checkpoint is never resumed: restart from scratch"}
        wait = awaiting({"tool": "relaunch_run", "restart": restart, "changes": dict(changes or {})})
        if wait:
            return wait
        if custom_programs.gpu_wanted(found[0]["program"]):
            return {"status": "not_relaunched", "reason": "a custom program that may use a GPU runs again only when "
                                                         "the user launches it and picks the GPU (its job page)"}
        check = relaunch_click(found[0], {"changes": changes})
        try:
            done = on_loop(watch.relaunch(found[0], restart, changes))
        except watch.ApplyError as exc:
            return {"status": "not_relaunched", "reason": exc.detail}
        if check and done["applied"]:
            custom_programs.remember_inputs(custom_programs.program(found[0]["program"]),
                                            {**(found[0].get("args") or {}), **(changes or {})},
                                            projects.dir_for(found[0].get("project_id")))
        if review and done["applied"]:
            review["acted"] = {"applied": True, "message": done["message"], "new_job_id": done["job"]["id"]}
        return {"status": "relaunched" if done["applied"] else "not_applied", "message": done["message"],
                "new_job": (done.get("job") or {}).get("name")}

    job = {"type": "string", "description": "the job: job id, job name, run folder, or project"}
    run_dir = {"type": "string", "description": "same as job (a run folder)"}
    wf_args = {"request": {"type": "string", "description": "what to do, with the data paths (e.g. particles, "
                                                            "volume, mask, pixel size)"},
               "project": {"type": "string", "description": "one of the user's GUI projects (name or id) to "
                                                            "add it to; omit for the chat's project, or a new one"},
               "name": {"type": "string", "description": "workflow name"},
               "gpu": {"type": "string", "description": "GPU index"},
               "overrides": {"type": "object", "description": "{step (key or title, e.g. train): {flag: value}} "
                                                              "changing the template's values; null removes a flag; "
                                                              "\"name\" renames the job"},
               "job_prefix": {"type": "string", "description": "prefix for every job's name and the workflow's, kept "
                                                                "exactly (e.g. 'TEST - ')"}}
    as_planned = {"overrides": {"type": "object", "description": "as in plan_workflow"},
                  "job_prefix": {"type": "string", "description": "as in plan_workflow"}}
    labels_arg = {"type": "array", "items": {"type": "string"}, "description": "label names for the new job(s), "
                                                                               "created if missing"}
    checked_arg = {"type": "string", "description": "why refused inputs are right"}
    then_arg = {"type": "string", "description": "your note for what to do once this run has succeeded (e.g. "
                                              "select the states on the predict job and decode them): this chat "
                                              "goes on with it then, by itself under autonomy auto"}
    graph_args = {
        "steps": {"type": "array", "description": "the steps, each a hax program", "items": {
            "type": "object", "required": ["id", "program"], "properties": {
                "id": {"type": "string", "description": "a short id the edges refer to"},
                "program": {"type": "string", "description": "the hax program"},
                "args": {"type": "object", "description": "flag name (no dashes) -> value; leave out wired flags "
                                                          "and --output_path"},
                "name": {"type": "string", "description": "step name"}}}},
        "edges": {"type": "array", "description": "an output of one step feeding a flag of a later one", "items": {
            "type": "object", "required": ["from", "to", "field"], "properties": {
                "from": {"type": "string", "description": "the id of the step whose output it is"},
                "to": {"type": "string", "description": "the id of the step it feeds"},
                "field": {"type": "string", "description": "the flag of the 'to' step it fills, e.g. reload"},
                "output": {"type": "string", "description": "for a custom, built-in or saved-tool step with "
                                                            "several outputs of that kind: which one (e.g. kept, "
                                                            "second); default its first"}}}},
        "project": {"type": "string", "description": "one of the user's GUI projects (name or id); omit for the "
                                                     "chat's project, or a new one"},
        "gpu": {"type": "string", "description": "GPU index for every step"}}
    report_tool = [Tool(spec(
        "write_report", "Write the PDF report of a job's run (figures, measured analysis, AI discussion) and have "
                        "the user's browser download it: the same report as the report button of an attached run. "
                        "Takes a minute or two. job: the training, predict or decode job; omit for the attached run.",
        {"job": {"type": "string", "description": "the job: job id, job name or run folder"}}, []),
        write_report)] if report else []
    # custom scripts (only when the user switched them on); a review gets the read-only looks alone
    script_tools = assistant_scripts.tools(loop, cancel, project_id, chat_id, started=started, looks_only=bool(review))
    return report_tool + script_tools + ([] if review else notes_tools(project_id)) + [
        Tool(spec("list_jobs", "The jobs of a GUI project (default: the chat's project; all projects when it has "
                               "none), newest first: id, name, program, status, run folder, workflow step, labels, "
                               "and whether the assistant launched it. Read-only.",
                  {"project": {"type": "string", "description": "project name or id"},
                   "status": {"type": "string", "description": "only this status (running, queued, succeeded, "
                                                               "failed, cancelled), or active"}}, []), list_jobs),
        *([] if review else [Tool(spec(
            "label_jobs", "Add or remove labels (by name) on GUI jobs: job ids, run folders, job names, or a project "
                          "or workflow (all its jobs). A missing label is created; remove only takes it off. Returns "
                          "each job's labels.",
            {"jobs": {"type": "array", "items": {"type": "string"}},
             "add": {"type": "array", "items": {"type": "string"}, "description": "label names"},
             "remove": {"type": "array", "items": {"type": "string"}, "description": "label names"}},
            ["jobs"]), label_jobs)]),
        Tool(spec("watch_run", "Watch a job of the GUI from this chat: the run monitor's findings for it are "
                               "posted here (stop: true stops watching it). Changes it proposes still follow "
                               "the autonomy level; a job the user started is never changed without their OK.",
                  {"job": job, "run_dir": run_dir, "stop": {"type": "boolean", "description": "stop watching it"}},
                  []), watch_run),
        Tool(spec("plan_workflow", "Plan a workflow from a ready-made template (continuous motion, improve "
                                   "resolution, reconstruction) in one of the user's GUI projects or a new one: steps, "
                                   "parameters with reasons, pre-flight checks, and what the request or overrides set "
                                   "(decided). Template values are a starting point: the user's request wins (use "
                                   "overrides). Creates nothing.",
                  wf_args, ["request"]), plan_workflow),
        Tool(spec("launch_workflow", "Create a workflow from a ready-made template in one of the user's GUI "
                                     "projects (or a new one) and start it in the GUI's workflow engine; its steps "
                                     "run as new jobs of that project. Returns the project, the workflow, each "
                                     "step's job and what was decided: tell the user what the jobs use from this "
                                     "result, not from memory, and which values you changed and why.",
                  {**wf_args, **as_planned, "then": then_arg, "checked": checked_arg, "labels": labels_arg},
                  ["request"]),
             launch_workflow, side_effect="launch", describe=describe_launch, owned=lambda a: True,
             refuse=lambda a: refused_inputs(template_runs(a), a)),
        Tool(spec("check_custom_workflow", "Check a workflow you design without creating anything: the errors, "
                                           "and each step's arguments and wiring. Its steps, edges and project are "
                                           "as for launch_custom_workflow.",
                  {"steps": {"type": "array", "items": {"type": "object"}},
                   "edges": {"type": "array", "items": {"type": "object"}},
                   "project": {"type": "string"}, "gpu": {"type": "string"}}, ["steps"]), check_custom_workflow),
        Tool(spec("launch_custom_workflow", "Create and start a workflow you design, in one of the user's GUI "
                                            "projects (or a new one named after it): the alternative to a ready-made "
                                            "template, for any chain of steps. Steps are hax programs with their "
                                            "arguments; an "
                                            "edge feeds an output of one step into a flag of a later one (e.g. "
                                            "hetsiren train -> hetsiren predict on reload; train -> modart on "
                                            "motion_correction). The GUI sets every output folder. State selection "
                                            "is not a step: after the predict job, use select_states and launch_job.",
                  {"name": {"type": "string", "description": "workflow name"}, **graph_args, "then": then_arg,
                   "checked": checked_arg, "job_prefix": as_planned["job_prefix"], "labels": labels_arg},
                  ["name", "steps"]),
             launch_custom_workflow, side_effect="launch", describe=describe_custom, refuse=workflow_refusal,
             # a custom step reading unapproved data asks; one that may use a GPU asks which, in the tool itself
             owned=lambda a: not (clicks := workflow_clicks(a)) or any(c["gpu"] for _, _, c in clicks)),
        Tool(spec("select_states", "Pick representative states of a run's latent space (KMeans on the predicted "
                                   "latents, ordered along the landscape's path) and save them as an .npy beside "
                                   "the latents, for decode_states_from_latents --latents_file. job: the predict "
                                   "job, or the training job whose network a predict job reloaded. CPU only, "
                                   "seconds; creates no job. Returns the file and the args to decode it with.",
                  {"job": job, "latents": {"type": "string", "description": "a latents file instead of a job "
                                                                           "(.star, .xmd, .npy or .txt)"},
                   "n_states": {"type": "integer", "description": "how many states (default 10, 2 to 50)"}}, []),
             select_states),
        Tool(spec("launch_job", "Launch one hax program as a new job of one of the user's GUI projects, in its own "
                                "new run folder: the GUI sets --output_path and the SSD scratch folder, so never pass "
                                "them, nor --config. The arguments are validated as a job submitted in the GUI. "
                                "For a chain of steps, "
                                "launch the next one once the previous job has succeeded (list_jobs).",
                  {"program": {"type": "string", "description": "the hax program, e.g. decode_states_from_latents"},
                   "args": {"type": "object", "description": "flag name (no dashes) -> value; a list for a "
                                                             "multi-valued flag"},
                   "project": {"type": "string", "description": "the GUI project (name or id); omit for the "
                                                                "chat's project, or the project its paths are in"},
                   "name": {"type": "string", "description": "job name (with any prefix the user asked for)"},
                   "gpu": {"type": "string", "description": "GPU index"}, "then": then_arg, "checked": checked_arg,
                   "labels": labels_arg},
                  ["program", "args"]),
             launch_job, side_effect="launch", describe=describe_job, refuse=job_refusal,
             # a custom program reading unapproved data asks; one that may use a GPU asks which, in the tool itself
             owned=lambda a: not (c := job_click(a)) or c["gpu"]),
        Tool(spec("stop_run", "Stop a job of the GUI (its run folder and checkpoint are kept). A project or "
                              "workflow means its running job; several are asked about.",
                  {"job": job, "run_dir": run_dir}, []),
             stop_run, side_effect="stop", describe=lambda a: describe_jobs("stop", a), owned=owned("stop")),
        Tool(spec("relaunch_run", "Relaunch a job of the GUI from scratch, as a new job in a new folder (the "
                                  "old run is kept); a resume is left to the job's own Continue button.",
                  {"job": job, "run_dir": run_dir, "restart": {"type": "string", "enum": ["scratch", "resume"]},
                   "changes": {"type": "object", "description": "flag name (no dashes) -> new value"}},
                  ["restart", "changes"]),
             relaunch_run, side_effect="relaunch", describe=describe_relaunch, owned=owned("relaunch")),
    ]
