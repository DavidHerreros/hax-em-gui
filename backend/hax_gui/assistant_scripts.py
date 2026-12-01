"""Scripts the chat model proposes, and the user's approval of them.

A task starts when the model proposes a script or a command (the propose_script / propose_command tools): it is
checked, nothing is stored or run, and a card is posted in the chat. Only the user decides, on that card, through
the routes (never a tool): approve and run, save without running, reject, stop. Approving stores an immutable
version in the project (hax_assistant.custom) and starts it as a job of the job manager, through the sandboxed
launcher. Under the "per task" approval mode, a revision submitted after a failed run that keeps the approved
permissions (inputs and their paths, outputs, needs, network) runs without a new click, at most MAX_REVISIONS
times; any other revision, and every run under "per execution", waits for a click. Tasks are kept in
``<data_dir>/assistant_scripts.json``; a waiter per running job is re-armed at startup.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from . import chats as chat_store
from . import custom_programs, events, jsonfile, projects, settings_store
from .command import ValidationError
from .config import settings
from .jobs import ACTIVE, manager

FILE = "assistant_scripts.json"
MAX_REVISIONS = 3
LOG_LINES, LOG_BYTES = 200, 20_000
POLL_S = 2.0
_lock = threading.Lock()
_tasks: set[asyncio.Task] = set()


class ScriptError(ValueError):
    """The proposal or the decision cannot be used; the message is for the user or the model."""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _path() -> Path:
    return settings.data_dir / FILE


def _load() -> dict[str, Any]:
    data = jsonfile.read(_path(), {})
    return data if isinstance(data, dict) else {}


def get(task_id: str) -> dict[str, Any] | None:
    return _load().get(task_id)


def _save(task: dict[str, Any]) -> None:
    settings.ensure_dirs()
    with _lock:
        data = _load()
        data[task["id"]] = task
        jsonfile.write(_path(), data)


def _pkg():
    from hax_assistant import custom, sandbox
    return custom, sandbox


# ── checking a proposal ──────────────────────────────────────────────────────
def check(project_id: str, decl: dict, code: str, values: dict, params: dict) -> dict[str, Any]:
    """A proposal as the card shows it, checked; ScriptError with every problem otherwise. Nothing is stored."""
    custom, sandbox = _pkg()
    s = settings_store.scripts()
    if not s["scripts_enabled"]:
        raise ScriptError("scripts are switched off: the user can switch them on in Settings → Assistant → Scripts")
    folder = projects.dir_for(project_id) if project_id else None
    if folder is None:
        raise ScriptError("no project: name one of the user's projects (or open the chat in one)")
    try:
        decl = custom.validate(decl)
        code = custom.check_code(decl, code)
    except custom.DeclarationError as e:
        raise ScriptError("; ".join(e.problems)) from None
    values = {k: v for k, v in (values or {}).items() if v not in (None, "", [])}
    unknown = set(values) - {i["name"] for i in decl["inputs"]}
    if unknown:
        raise ScriptError(f"values for undeclared inputs: {', '.join(sorted(unknown))}")
    given = dict(params or {})
    unknown = set(given) - {p["name"] for p in decl["params"]}
    if unknown:
        raise ScriptError(f"values for undeclared params: {', '.join(sorted(unknown))}")
    chosen = {}
    for p in decl["params"]:
        v = given.get(p["name"], p.get("default"))
        if v is None:
            if p["type"] != "boolean":
                raise ScriptError(f"the param {p['name']} needs a value (it has no default)")
            v = False
        try:
            chosen[p["name"]] = custom.coerce_param(p, v)
        except ValueError as e:
            raise ScriptError(f"param {p['name']}: {e}") from None
    try:
        custom.check_inputs(decl, values)
        reads = custom.read_paths(folder, decl, values)
    except custom.AccessError as e:
        raise ScriptError(str(e)) from None
    given = [p for v in values.values() for p in (v if isinstance(v, list) else [v])]
    bad = custom_programs.unregistered(folder, given)
    if bad:
        raise ScriptError(custom_programs.NOT_REGISTERED.format(path=bad[0]))
    network = bool(decl["needs"]["network"] and s["scripts_network"])
    limits = {k: decl["needs"][k] for k in ("timeout_s", "memory_mb", "max_output_mb", "max_files")}
    policy = sandbox.Policy(read=[], write="/nonexistent", network=network, memory_mb=limits["memory_mb"])
    notes = []
    if decl["needs"]["network"] and not network:
        notes.append("it asks for the network, which is off in Settings: it would run without it")
    return {"decl": decl, "code": code, "values": values, "params": chosen, "reads": reads,
            "writes": "the output folder of its own new job folder", "network": network, "limits": limits,
            "missing": sandbox.missing(policy), "notes": notes, "gpu_needed": decl["needs"]["gpu"],
            "gpu_reason": decl["needs"]["gpu_reason"], "network_reason": decl["needs"]["network_reason"],
            "permissions": custom.permissions(decl, values, network)}


# ── the task and its card ────────────────────────────────────────────────────
def _summary(task: dict[str, Any]) -> str:
    p = task["proposals"][-1]
    d = p["decl"]
    head = {"awaiting": "needs your approval", "running": "running", "succeeded": "finished",
            "failed": "failed", "saved": "saved as a program, not run", "rejected": "rejected",
            "stopped": "stopped"}.get(task["status"], task["status"])
    return (f"**Custom {d['kind']} “{d['title']}”** (revision {p['n']}) — {head}.\n\n{d['description']}"
            + (f"\n\n{task['message']}" if task.get("message") else ""))


def _post(task: dict[str, Any]) -> None:
    if not task.get("chat_id"):
        _save(task)
        return
    msg = {"content": _summary(task), "script": {"task_id": task["id"], "status": task["status"],
                                                   "rev": len(task["proposals"])}}
    if not task.get("mid") or chat_store.manager.patch_posted(task["chat_id"], task["mid"], **msg) is None:
        task["mid"] = uuid.uuid4().hex[:12]
        chat_store.manager.post(task["chat_id"], {"role": "assistant", "posted": "script", "id": task["mid"], **msg})
    _save(task)                                     # with its card's id
    events.publish({"kind": "chat", "chat_id": task["chat_id"]})


def public(task: dict[str, Any]) -> dict[str, Any]:
    """The task as the card shows it; the user's settings now, for the buttons."""
    s = settings_store.scripts()
    return {**task, "mode": s["scripts_approval"], "enabled": s["scripts_enabled"], "max_revisions": MAX_REVISIONS,
            "gpus": [{**g, "label": custom_programs.gpu_label(g)} for g in custom_programs.gpu_options()]
            if any(p.get("gpu_needed") for p in task["proposals"]) else []}


async def propose(chat_id: str | None, project_id: str, decl: dict, code: str, values: dict, params: dict,
                  task_id: str | None = None, model: str | None = None) -> dict[str, Any]:
    """The model's proposal (a new task, or a revision of ``task_id``): a card for the user, or, for a revision
    the task's approval still covers, a run at once. What the model is told back."""
    prop = check(project_id, decl, code, values, params)
    task = get(task_id) if task_id else None
    if task_id and (task is None or task.get("chat_id") != chat_id):
        raise ScriptError(f"there is no script task {task_id} in this chat")
    if task is None:
        task = {"id": uuid.uuid4().hex[:12], "chat_id": chat_id, "project_id": project_id, "status": "awaiting",
                "created": _now(), "approved_permissions": None, "approved_mode": None, "auto_revisions": 0,
                "model": model, "proposals": []}
    elif task["status"] in ("rejected", "stopped"):
        raise ScriptError(f"the user {task['status']} this task; propose a new one (without task_id) if they ask")
    elif task["status"] == "running":
        raise ScriptError("its previous run is still going; wait for it to end")
    for old in task["proposals"]:
        if old["state"] == "awaiting":
            old["state"] = "superseded"
    prop.update(n=len(task["proposals"]) + 1, state="awaiting", created=_now(), program=None, job_id=None)
    task["proposals"].append(prop)
    covered = (settings_store.scripts()["scripts_approval"] == "task" and task["approved_mode"] == "task"
               and task["status"] == "failed" and task["approved_permissions"] == prop["permissions"]
               and task["auto_revisions"] < MAX_REVISIONS)
    task["message"] = None
    if not covered:
        task["status"] = "awaiting"
        why = ("" if not task["approved_permissions"] else
               " (it changes what was approved)" if task["approved_permissions"] != prop["permissions"] else
               f" (the {MAX_REVISIONS} revisions the approval covers are used)" if task["auto_revisions"] >= MAX_REVISIONS
               else " (approval is asked for every run)")
        _post(task)
        return {"status": "awaiting_approval", "task_id": task["id"], "revision": prop["n"],
                "said_to_user": f"a card in the chat asks the user to approve it{why}; nothing has run",
                "notes": prop["notes"]}
    task["auto_revisions"] += 1
    await _start(task, prop, how=f"revision {task['auto_revisions']} of {MAX_REVISIONS} under the task's approval")
    return {"status": task["status"], "task_id": task["id"], "revision": prop["n"], "job_id": prop["job_id"],
            "message": task.get("message")}


async def _start(task: dict[str, Any], prop: dict[str, Any], how: str, run: bool = True) -> None:
    custom, _ = _pkg()
    folder = projects.dir_for(task["project_id"])
    try:
        prog = custom.save_version(folder, prop["decl"], prop["code"],
                                   {"chat_id": task["chat_id"], "model": task.get("model"), "task_id": task["id"]})
        prog = custom.approve(prog, how, network_allowed=prop["network"], gpu_allowed=prop.get("gpu_needed", False))
    except (custom.DeclarationError, custom.StoreError, OSError) as e:
        task.update(status="failed", message=f"It could not be stored: {e}")
        _post(task)
        return
    prop.update(state="approved", program=prog.name, version=prog.version, approved_how=how)
    if not run:
        task.update(status="saved", message=f"Saved as the program “{prop['decl']['title']}” (version "
                                            f"{prog.version}); run it from the job form or the workflow builder.")
        _post(task)
        return
    try:
        job = await manager.create(prog.name, {**prop["values"], **prop["params"]}, task.get("gpu"),
                                   task["project_id"], name=f"{prop['decl']['title']} (v{prog.version})")
    except ValidationError as e:
        task.update(status="failed", message=f"It was saved but could not start: {e}")
        _post(task)
        return
    prop["job_id"] = job["id"]
    custom_programs.remember_inputs(prog, prop["values"])           # these runs were approved on the card
    where = f"on GPU {job['gpu']}" if job.get("gpu") else "on the CPU"
    task.update(status="running", message=f"Running {where} as the job “{job.get('name')}” in {job.get('workdir')}.")
    _post(task)
    _spawn(_wait(task["id"], job["id"]))


async def decide(task_id: str, choice: str, gpu: str | None = None) -> dict[str, Any]:
    """The user's click on the card: approve_run, save, reject or stop. For a proposal that asks for a GPU,
    approve_run needs ``gpu``: the index the user picked, or "cpu"; it is kept for the revisions the approval
    covers."""
    task = get(task_id)
    if task is None:
        raise ScriptError("no such script task")
    if choice == "stop":
        if task["status"] in ("rejected", "stopped"):
            return public(task)
        running = [p["job_id"] for p in task["proposals"] if p.get("job_id")]
        task.update(status="stopped", message="Stopped by you: no further revision runs.")
        _save(task)
        for jid in running:
            job = manager.get(jid)
            if job and job["status"] in ACTIVE:
                await manager.cancel(jid)
        _post(task)
        return public(task)
    prop = next((p for p in reversed(task["proposals"]) if p["state"] == "awaiting"), None)
    if prop is None or task["status"] != "awaiting":
        raise ScriptError("nothing in this task waits for a decision")
    if choice == "reject":
        prop["state"] = "rejected"
        task.update(status="rejected", message="Rejected by you: nothing was stored or run.")
        _post(task)
        return public(task)
    if choice not in ("approve_run", "save"):
        raise ScriptError(f"unknown choice {choice!r}")
    if not settings_store.scripts()["scripts_enabled"]:
        raise ScriptError("scripts are switched off in Settings → Assistant")
    if choice == "approve_run" and prop.get("gpu_needed"):
        indexes = {g["index"] for g in custom_programs.gpu_options()}
        if gpu not in indexes | {"cpu"}:
            raise ScriptError("it asks for a GPU: choose which GPU it may use, or no GPU (it runs on the CPU)")
        task["gpu"] = None if gpu == "cpu" else gpu
    elif choice == "approve_run":
        task["gpu"] = None
    task["approved_permissions"] = prop["permissions"]
    task["approved_mode"] = settings_store.scripts()["scripts_approval"]
    await _start(task, prop, how="approved by you in the chat" if choice == "approve_run" else "saved by you",
                 run=choice == "approve_run")
    return public(task)


# ── after a run ──────────────────────────────────────────────────────────────
def _spawn(coro) -> None:
    t = asyncio.get_running_loop().create_task(coro)
    _tasks.add(t)
    t.add_done_callback(_tasks.discard)


async def restore() -> None:
    """After a restart: wait again for every task's running job."""
    for task in _load().values():
        if task.get("status") == "running":
            job_id = next((p["job_id"] for p in reversed(task["proposals"]) if p.get("job_id")), None)
            if job_id:
                _spawn(_wait(task["id"], job_id))


def log_tail(job: dict[str, Any]) -> str:
    text = "\n".join(manager.tail(job["id"], LOG_LINES))
    return text[-LOG_BYTES:]


async def _wait(task_id: str, job_id: str) -> None:
    while True:
        job = manager.get(job_id)
        if job is None or job["status"] not in ACTIVE:
            break
        await asyncio.sleep(POLL_S)
    task = get(task_id)
    if task is None or task["status"] != "running":
        return
    ok = job is not None and job["status"] == "succeeded"
    results = custom_programs._pkg().read_results(job["workdir"]) if ok and custom_programs._pkg() else None
    if ok:
        outs = (results or {}).get("outputs") or {}
        bad = [n for n, r in outs.items() if not r.get("ok")]
        task.update(status="succeeded", message=f"It finished; {len(outs) - len(bad)} of {len(outs)} outputs passed "
                                                f"the checks and can be wired" + (f" ({', '.join(bad)} did not)"
                                                                                   if bad else "") + ".")
    else:
        task.update(status="failed", message=f"The run ended as {job['status'] if job else 'missing'}.")
    _post(task)
    if ok or job is None:
        return
    left = MAX_REVISIONS - task["auto_revisions"]
    if task["approved_mode"] == "task" and settings_store.scripts()["scripts_approval"] == "task" and left > 0:
        _revise(task, job, left)


def _revise(task: dict[str, Any], job: dict[str, Any], left: int) -> None:
    """Ask the model, in the task's chat, for a revision the task's approval covers."""
    from . import assistant as bridge
    from . import assistant_continue, assistant_monitor
    try:
        if bridge.tier() != "free":
            return
    except Exception:  # noqa: BLE001 - no model: the user goes on by hand
        return
    prompt = (f"[automatic: your custom script failed] The job {job['id']} of script task {task['id']} ended as "
              f"{job['status']}. The end of its log:\n```\n{log_tail(job)}\n```\nFix the script and submit it again "
              f"with propose_script and task_id \"{task['id']}\", keeping the same inputs, outputs and needs, so it "
              f"runs under the user's approval ({left} such revision(s) left); or say why it cannot work.")
    rec = {"chat_id": task["chat_id"], "project_id": task["project_id"], "depth": 0, "note": "revise the script"}
    assistant_monitor.when_free(task["chat_id"], lambda: _spawn(assistant_continue._turn(rec, prompt)))


# ── the chat's tools ─────────────────────────────────────────────────────────
ORIGINS = {"builtin": "built-in operation", "tool": "saved tool", "project": "project script"}


def tools(loop: asyncio.AbstractEventLoop, cancel, project_id: str | None, chat_id: str | None,
          model: str | None = None) -> list:
    """propose_script, propose_command, list_custom_programs and read_custom_job; only the last two when scripts
    are off (built-in operations still run). None of them runs code: only the user's click does (or a revision
    that click covers)."""
    enabled = settings_store.scripts()["scripts_enabled"]
    from hax_assistant.agent import Tool
    from hax_assistant.custom import CONTRACT, INPUT_TYPES, OUTPUT_TYPES
    from hax_assistant.llm.base import ToolSpec

    def spec(name, description, props, required):
        return ToolSpec(name, description, {"type": "object", "properties": props, "required": required})

    def where(project):
        if project:
            for p in projects.list_projects():
                if project.strip().lower() in (p["id"].lower(), p["name"].lower()):
                    return p["id"]
            raise ValueError(f"there is no project “{project}”")
        if not project_id:
            raise ValueError("this chat has no project: name one of the user's projects")
        return project_id

    def on_loop(coro):
        if cancel.is_set():
            raise ValueError("the chat turn was stopped")
        return asyncio.run_coroutine_threadsafe(coro, loop).result()

    def propose_script(ctx, declaration, code, inputs=None, params=None, task_id=None, project=None):
        return on_loop(propose(chat_id, where(project), declaration, code, inputs or {}, params or {}, task_id,
                               model))

    def propose_command(ctx, name, title, purpose, command, inputs=None, outputs=None, params=None, needs=None,
                        task_id=None, project=None):
        decl = {"name": name, "title": title, "description": purpose, "kind": "command",
                "inputs": [{k: v for k, v in i.items() if k != "path"} for i in inputs or []],
                "params": [{k: v for k, v in p.items() if k != "value"} for p in params or []],
                "outputs": outputs or [], "needs": needs}
        values = {i.get("name"): i.get("path") for i in inputs or [] if isinstance(i, dict)}
        chosen = {p.get("name"): p.get("value") for p in params or [] if isinstance(p, dict) and "value" in p}
        return on_loop(propose(chat_id, where(project), decl, command, values, chosen, task_id, model))

    def list_custom_programs(ctx, project=None):
        out = []
        for entry in custom_programs.catalog(where(project)):
            prog = custom_programs.program(entry["name"])
            if prog is None or (not enabled and prog.origin != "builtin"):
                continue
            out.append({"program": entry["name"], "title": entry["title"], "version": entry["version"],
                        "kind": ORIGINS[prog.origin], **({"description": prog.decl["description"]}
                                                         if prog.origin != "project" else {}),
                        "inputs": [[i["name"], i["type"]] for i in prog.decl["inputs"]],
                        "params": [[p["name"], p["type"], p.get("default")] for p in prog.decl["params"]],
                        "outputs": [[o["name"], o["type"]] for o in prog.decl["outputs"]]})
        return {"programs": out, "how_to_run": "launch_job with the program name and its inputs/params as args",
                "prefer": "a built-in operation, then a saved tool, then a new script"}

    def read_custom_job(ctx, job):
        j = manager.get(job)
        if j is None and project_id:
            j = next((x for x in manager.list_for_project(project_id) if x.get("name") == job), None)
        if j is None or not custom_programs.is_custom(j.get("program")):
            raise ValueError("not a job of a custom program (list_jobs shows the jobs)")
        pkg = custom_programs._pkg()
        return {"job": j["id"], "status": j["status"], "gpu": f"GPU {j['gpu']}" if j.get("gpu") else "none (CPU)",
                "outputs": (pkg.read_results(j["workdir"]) or {}).get("outputs"), "log_tail": log_tail(j)}

    kinds = ", ".join(INPUT_TYPES)
    decl_schema = {"type": "object", "description": (
        "name (lower_case slug), title, description (what it does and its METHOD, in plain words), kind 'script', "
        f"inputs [{{name, type, required, help}}] with type one of {kinds}, params [{{name, type (integer, number, "
        "string, boolean, enum), default, choices, help}], outputs [{name, type (" + ", ".join(OUTPUT_TYPES)
        + " or null), path (relative to the output folder; half_maps: a list of two), help}], needs {network, gpu, "
        "timeout_s, memory_mb, max_output_mb, max_files}")}
    task_arg = {"type": "string", "description": "the task id of a script you revise after a failed run; omit for a "
                                                 "new script"}
    proj = {"type": "string", "description": "the GUI project (name or id); omit for the chat's project"}
    listing = [
        Tool(spec("list_custom_programs", "The built-in metadata operations (split, filter, sample, merge particle "
                                          "sets), the saved tools and the project's approved custom programs: name, "
                                          "inputs, params, outputs. Prefer a built-in, then a saved tool, then a new "
                                          "script. Read-only.", {"project": proj}, []), list_custom_programs),
        Tool(spec("read_custom_job", "A custom program's job: status, the output checks and the end of its log "
                                     "(bounded). Read-only.",
                  {"job": {"type": "string", "description": "job id or name"}}, ["job"]), read_custom_job),
    ]
    if not enabled:
        return listing
    return [
        Tool(spec("propose_script", "Propose a Python script for something hax cannot do, as a custom program of the "
                                    "project. Nothing runs: the user sees a card with the method, inputs, outputs, "
                                    "what it may read and write, and the code, and approves or rejects it. " + CONTRACT,
                  {"declaration": decl_schema, "code": {"type": "string", "description": "the whole script.py"},
                   "inputs": {"type": "object", "description": "input name -> absolute path (two for half_maps)"},
                   "params": {"type": "object", "description": "param name -> value"},
                   "task_id": task_arg, "project": proj}, ["declaration", "code"]), propose_script),
        Tool(spec("propose_command", "Propose one shell command line as a custom program (same approval card as "
                                     "propose_script). Use {input}, {param} and {output_path} placeholders.",
                  {"name": {"type": "string"}, "title": {"type": "string"},
                   "purpose": {"type": "string", "description": "what it does and how, in plain words"},
                   "command": {"type": "string"},
                   "inputs": {"type": "array", "items": {"type": "object"},
                              "description": "[{name, type, path, help}]: what it reads"},
                   "outputs": {"type": "array", "items": {"type": "object"},
                               "description": "[{name, type or null, path, help}]"},
                   "params": {"type": "array", "items": {"type": "object"},
                              "description": "[{name, type, value, help}]"},
                   "needs": {"type": "object"}, "task_id": task_arg, "project": proj},
                  ["name", "title", "purpose", "command"]), propose_command),
    ] + listing
