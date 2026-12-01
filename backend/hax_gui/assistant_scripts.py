"""Scripts the chat model proposes, and the user's approval of them.

A task starts when the model proposes a script or a command (the propose_script / propose_command tools): it is
checked, nothing is stored or run, and a card is posted in the chat. Only the user decides, on that card, through
the routes (never a tool): approve and run, save without running, reject, stop. Approving stores an immutable
version in the project (hax_assistant.custom) and starts it as a job of the job manager, through the sandboxed
launcher. Under the "per task" approval mode, a revision submitted after a failed run that keeps the approved
permissions (inputs and their paths, outputs, needs, network) runs without a new click, at most MAX_REVISIONS
times; any other revision, and every run under "per execution", waits for a click. A card the user must act on or
would want to see moves to the end of the chat when the chat has gone on (its old place keeps a one-line stub), so
there is one live card per task, where the user looks. Tasks are kept in ``<data_dir>/assistant_scripts.json``; a
waiter per running job is re-armed at startup.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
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
MAX_REVISIONS = 5                   # automatic revisions per approval: a new click starts the count again
LOG_LINES, LOG_BYTES = 200, 20_000
SOURCE_BYTES, LIST_ENTRIES, LIST_LIMIT = 30_000, 30, 10_000
POLL_S = 2.0
OUTCOME_WAIT_S, OUTCOME_POLL_S = 30.0, 0.5    # a run a tool started is waited for this long inside the turn
LINES_FILE = "assistant_script_lines.json"    # job id -> the chat lines that state its outcome
# a card moves to the end of the chat (its old place keeps a one-line stub) when its task reaches one of these
ATTENTION = ("awaiting", "failed", "succeeded", "saved")
STUB = "This task continues in the card below — revision {rev}."
NOT_YET = ("It has not finished. Its result will arrive as a later message in this chat: do not describe it as a "
           "success or say it works; only a result with status succeeded is a success.")
log = logging.getLogger(__name__)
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


def _end_after(msgs: list) -> int:
    """The ``after`` that puts a posted message after everything in the chat, a reply the browser has not saved yet
    included (it saves a user's turn's reply when the turn ends)."""
    own = [m for m in msgs if isinstance(m, dict) and not m.get("posted")]
    return len(own) + (1 if own and own[-1].get("role") == "user" else 0)


def _at_end(msgs: list, mid: str) -> bool:
    """The posted message ``mid`` is the last thing the chat shows, and stays so when the reply in progress is saved."""
    shown = chat_store._merge([m for m in msgs if isinstance(m, dict) and not m.get("posted")], msgs)
    last = shown[-1] if shown else {}
    return (isinstance(last, dict) and last.get("posted") and last.get("id") == mid
            and int(last.get("after") or 0) >= _end_after(msgs))


def _post(task: dict[str, Any], move: bool | None = None) -> None:
    """Show the task's state on its card: in place, or, for a state the user acts on or wants to see (``move``:
    default by status) when the card is no longer the last thing in the chat, as a new card at the end with a
    one-line stub at the old place. One live card per task: ``task["mid"]``."""
    if not task.get("chat_id"):
        _save(task)
        return
    cid, rev = task["chat_id"], len(task["proposals"])
    msg = {"content": _summary(task), "script": {"task_id": task["id"], "status": task["status"], "rev": rev}}
    msgs = (chat_store.manager.get(cid) or {}).get("messages") or []
    old = task.get("mid")
    there = bool(old) and any(isinstance(m, dict) and m.get("posted") and m.get("id") == old for m in msgs)
    if there and not ((task["status"] in ATTENTION if move is None else move) and not _at_end(msgs, old)):
        chat_store.manager.patch_posted(cid, old, **msg)
    else:
        task["mid"] = uuid.uuid4().hex[:12]
        chat_store.manager.post(cid, {"role": "assistant", "posted": "script", "id": task["mid"],
                                      "after": _end_after(msgs), **msg})
        if there:                                   # the old card becomes a pointer: no second live card
            chat_store.manager.patch_posted(cid, old, content=STUB.format(rev=rev), script=None,
                                            stub={"task_id": task["id"], "rev": rev})
    _save(task)                                     # with its card's id
    events.publish({"kind": "chat", "chat_id": cid})


def public(task: dict[str, Any]) -> dict[str, Any]:
    """The task as the card shows it; the user's settings now, for the buttons."""
    s = settings_store.scripts()
    tidy = task.get("tidy") or {}
    attempts = [{"attempt": p.get("attempt"), "revision": p["n"], "job_id": p["job_id"],
                 "status": (manager.get(p["job_id"]) or {}).get("status") or p.get("run"),
                 "removed": bool((tidy.get(p["job_id"]) or {}).get("removed")),
                 "kept": (tidy.get(p["job_id"]) or {}).get("kept"), "log": (tidy.get(p["job_id"]) or {}).get("log")}
                for p in task["proposals"] if p.get("job_id")]
    return {**task, "attempts": attempts, "mode": s["scripts_approval"], "enabled": s["scripts_enabled"],
            "max_revisions": MAX_REVISIONS, "tidy_failed": s["scripts_tidy_failed"],
            "gpus": [{**g, "label": custom_programs.gpu_label(g)} for g in custom_programs.gpu_options()]
            if any(p.get("gpu_needed") for p in task["proposals"]) else []}


async def propose(chat_id: str | None, project_id: str, decl: dict, code: str, values: dict, params: dict,
                  task_id: str | None = None, model: str | None = None, cancel=None,
                  started: list | None = None) -> dict[str, Any]:
    """The model's proposal (a new task, or a revision of ``task_id``): a card for the user, or, for a revision
    the task's approval still covers, a run at once. What the model is told back: for a run it started, its
    outcome when it ends within OUTCOME_WAIT_S (``cancel``: the turn's), else that it is still running."""
    prop = check(project_id, decl, code, values, params)
    task = get(task_id) if task_id else None
    if task_id and (task is None or task.get("chat_id") != chat_id):
        raise ScriptError(f"there is no script task {task_id} in this chat")
    why_new = _not_a_revision(task, prop["decl"]) if task is not None else None
    if why_new:                                      # a new request is a new task, with its own card
        origin, task = task, None
    if task is None:
        task = {"id": uuid.uuid4().hex[:12], "chat_id": chat_id, "project_id": project_id, "status": "awaiting",
                "created": _now(), "approved_permissions": None, "approved_mode": None, "auto_revisions": 0,
                "model": model, "proposals": [], **({"from_task": origin["id"]} if why_new else {})}
        if why_new:
            origin["replaced_by"] = task["id"]
            _save(origin)
    elif task["status"] in ("rejected", "stopped"):
        raise ScriptError(f"the user {task['status']} this task; propose a new one (without task_id) if they ask")
    elif task["status"] == "running":
        raise ScriptError("its previous run is still going; wait for it to end")
    for old in task["proposals"]:
        if old["state"] == "awaiting":
            old["state"] = "superseded"
    prop.update(n=len(task["proposals"]) + 1, state="awaiting", created=_now(), program=None, job_id=None)
    task["proposals"].append(prop)
    task.pop("revise", None)                         # the revision the chat was asked for has come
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
                "said_to_user": f"a card at the end of the chat asks the user to approve revision {prop['n']}{why}; "
                                "nothing has run",
                "notes": prop["notes"], **({"new_task": True, "note": why_new} if why_new else {})}
    task["auto_revisions"] += 1
    in_turn = cancel is not None                     # a chat turn's tool call reads the outcome itself
    if in_turn:
        prop["in_turn"] = "waiting"                  # _wait leaves the follow-up to that turn
    await _start(task, prop, how=f"revision {task['auto_revisions']} of {MAX_REVISIONS} under the task's approval")
    if not prop.get("job_id") or not in_turn:
        return {"status": task["status"], "task_id": task["id"], "revision": prop["n"], "job_id": prop.get("job_id"),
                "message": task.get("message"), **({"note": NOT_YET} if prop.get("job_id") else {})}
    if started is not None:
        started.append(prop["job_id"])
    return await outcome(task["id"], prop["job_id"], cancel)


def _not_a_revision(task: dict[str, Any], decl: dict[str, Any]) -> str | None:
    """Why a proposal naming ``task`` is a new task, or None for a revision: a task_id revises the same program (its
    declaration name) after a failed run or before the user approved one, never a task that already worked."""
    if any(p.get("run") == "succeeded" for p in task["proposals"]) or task["status"] == "succeeded":
        why = f"task {task['id']} already has a run that succeeded"
    elif task["proposals"] and task["proposals"][-1]["decl"]["name"] != decl["name"]:
        why = f"task {task['id']} is the program {task['proposals'][-1]['decl']['name']}, not {decl['name']}"
    else:
        return None
    return (f"This is a NEW task with its own card at the end of the chat: {why}. Use task_id only to revise the "
            "same program after a failed run or before the user approved it; a new request (even a follow-up of a "
            "script that worked) is a new script, proposed without task_id.")


async def outcome(task_id: str, job_id: str, cancel=None) -> dict[str, Any]:
    """The run ``job_id`` of a task as the model should report it: its result when it ends within OUTCOME_WAIT_S
    (then this turn owns what follows), else still_running (then its result comes later, as a message)."""
    deadline = time.monotonic() + OUTCOME_WAIT_S
    while time.monotonic() < deadline and not (cancel is not None and cancel.is_set()):
        task = get(task_id)
        if task is None or task["status"] != "running":
            break                                    # _wait has recorded how it ended
        await asyncio.sleep(min(OUTCOME_POLL_S, max(0.0, deadline - time.monotonic())))
    task = get(task_id)
    prop = _proposal_of(task, job_id)
    head = {"task_id": task_id, "job_id": job_id, "revision": prop["n"], "attempt": prop.get("attempt")}
    if task["status"] == "running":
        prop["in_turn"] = None                       # not ended in time: _wait follows it up
        _save(task)
        return {**head, "status": "still_running", "note": NOT_YET}
    prop["in_turn"] = "seen"
    _save(task)
    job = manager.get(job_id) or {"id": job_id, "status": prop.get("run") or task["status"]}
    if task["status"] == "succeeded":
        return {**head, "status": "succeeded", "outputs": _checks(job), "note": "It worked: say what it produced "
                "(the output checks above), then go on with the user's request."}
    if task["status"] == "stopped":
        return {**head, "status": "stopped", "note": "The user stopped this task: do not run it again."}
    left = MAX_REVISIONS - task["auto_revisions"]
    covered = left > 0 and task.get("approved_mode") == "task" and settings_store.scripts()["scripts_approval"] == "task"
    return {**head, "status": task["status"], "log_tail": log_tail(job)[-4000:] if manager.get(job_id) else "",
            "revisions_left": left if covered else 0,
            "note": (f"It FAILED: never say it works. Fix the script and submit it again with propose_script, task_id "
                     f"\"{task_id}\" and the same declaration, inputs and params: it then runs at once under the user's "
                     f"approval ({left} automatic revision(s) left)." if covered else
                     "It FAILED: never say it works. No more automatic revisions are covered: tell the user what failed "
                     "and propose a fix, which they approve on its card.")}


def _checks(job: dict[str, Any]) -> dict[str, Any]:
    """The output checks of a finished custom job, short."""
    pkg = custom_programs._pkg()
    rec = pkg.read_results(job["workdir"]) if pkg and job.get("workdir") else None
    outs = (rec or {}).get("outputs") or {}
    return {n: ("wirable" if r.get("ok") else
                f"a folder of {r.get('files')} file(s), listed (not wirable; a folder input can take it)"
                if r.get("listed") else "not wirable: " + "; ".join(r.get("problems") or [])[:300])
            for n, r in outs.items()}


def _outputs_text(checks: dict[str, str]) -> str:
    """'2 of 2 outputs wirable', with each folder output listed: what a finished run produced, short."""
    wired = {n: v for n, v in checks.items() if not v.startswith("a folder of ")}
    folders = [f"{n}: {v.split(', listed')[0]}" for n, v in checks.items() if n not in wired]
    parts = ([f"{sum(1 for v in wired.values() if v == 'wirable')} of {len(wired)} outputs wirable"
              + (f" ({', '.join(n for n, v in wired.items() if v != 'wirable')} not)"
                 if any(v != 'wirable' for v in wired.values()) else "")] if wired else []) + folders
    return "; ".join(parts)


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
    prop["attempt"] = 1 + sum(1 for p in task["proposals"] if p.get("job_id"))
    try:
        job = await manager.create(prog.name, {**prop["values"], **prop["params"]}, task.get("gpu"),
                                   task["project_id"], name=f"{prop['decl']['title']} (v{prog.version}, attempt "
                                                            f"{prop['attempt']})")
    except ValidationError as e:
        task.update(status="failed", message=f"It was saved but could not start: {e}")
        _post(task)
        return
    prop["job_id"] = job["id"]
    custom_programs.remember_inputs(prog, prop["values"])           # these runs were approved on the card
    where = f"on GPU {job['gpu']}" if job.get("gpu") else "on the CPU"
    task.update(status="running", message=f"Running {where} as the job “{job.get('name')}” in {job.get('workdir')}.")
    _post(task)
    _spawn(_wait(task["id"], job["id"]), task["chat_id"])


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
    if task.get("replaced_by"):
        raise ScriptError("this proposal was replaced by a newer one: use its card, further down in the chat")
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
    task["auto_revisions"] = 0                       # the automatic revisions count per approval
    await _start(task, prop, how="approved by you in the chat" if choice == "approve_run" else "saved by you",
                 run=choice == "approve_run")
    return public(task)


# ── after a run ──────────────────────────────────────────────────────────────
# A failed run of a task the user approved never ends in silence: under "per task" approval, in the free tier,
# with revisions left, the chat goes on by itself (a revision turn whose propose_script runs at once when it keeps
# the approved permissions); otherwise a line in the chat says why it stopped and what the user can do. A custom
# job the chat started another way (launch_job, a workflow step) is followed too: its failure is told to the chat
# and the model proposes a fix as a new task (new code: the user's click). Pending revisions and followed jobs
# are on disk and re-armed at startup.
def _spawn(coro, chat_id: str | None = None, what: str = "following a script's run") -> None:
    """Run ``coro`` in the background; when it dies, the log and the chat say so."""
    t = asyncio.get_running_loop().create_task(coro)
    _tasks.add(t)

    def done(t: asyncio.Task) -> None:
        _tasks.discard(t)
        if t.cancelled() or t.exception() is None:
            return
        log.error("assistant scripts: %s failed", what, exc_info=t.exception())
        if chat_id:
            _say(chat_id, f"The assistant stopped {what} because of an error ({t.exception()}). The job and its log "
                          "are on the job page; ask the assistant in the chat to go on.")
    t.add_done_callback(done)


def _say(chat_id: str | None, text: str, **card: Any) -> None:
    """A line in the chat (with ``next``: a Continue button that sends its prompt as the user's message)."""
    if chat_id:
        from . import assistant_continue
        assistant_continue._post(chat_id, text, **card)


async def restore() -> None:
    """After a restart: wait again for every task's running job, start the revisions that were pending, and
    follow again the custom jobs the chat started."""
    for task in _load().values():
        if task.get("status") == "running":
            job_id = next((p["job_id"] for p in reversed(task["proposals"]) if p.get("job_id")), None)
            if job_id:
                _spawn(_wait(task["id"], job_id), task.get("chat_id"))
        elif task.get("status") == "failed" and task.get("revise"):
            _queue_revision(task)
    for job_id, rec in _followed().items():
        _spawn(_follow_job(job_id), rec.get("chat_id"), "following a custom job")


def log_tail(job: dict[str, Any]) -> str:
    text = "\n".join(manager.tail(job["id"], LOG_LINES))
    return text[-LOG_BYTES:]


def _proposal_of(task: dict[str, Any], job_id: str) -> dict[str, Any]:
    return next((p for p in task["proposals"] if p.get("job_id") == job_id), task["proposals"][-1])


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
    prop = _proposal_of(task, job_id)
    prop["run"] = job["status"] if job else "missing"
    in_turn = prop.get("in_turn") == "waiting"      # a turn is reading this outcome: it decides what follows
    if ok:
        made = _outputs_text(_checks(job))
        task.update(status="succeeded", message=f"It finished: {made}." if made else "It finished.")
        _post(task)
        refresh_lines(job_id)
        if settings_store.scripts()["scripts_tidy_failed"]:      # the earlier failed attempts are not needed now
            await tidy_attempts(task_id, "auto")
        if not in_turn:
            _success_turn(task["chat_id"], task["project_id"], job, depth=0)
        return
    attempt = prop.get("attempt") or 1
    if job is not None and job.get("name") and not job["name"].endswith(", failed)"):
        manager.rename(job_id, job["name"][:-1] + ", failed)" if job["name"].endswith(")") else job["name"] + " (failed)")
    task.update(status="failed", message=f"The run failed (attempt {attempt}): it ended as "
                                         f"{job['status'] if job else 'missing'}.")
    _post(task)
    refresh_lines(job_id)
    if job is not None and not in_turn:
        _after_failure(task, job, attempt)


async def tidy_attempts(task_id: str, by: str) -> dict[str, Any]:
    """Remove the task's failed attempts that pass every check (assistant_script_tidy), then say so."""
    from . import assistant_script_tidy
    result = await asyncio.to_thread(assistant_script_tidy.tidy, task_id, by)
    task = get(task_id)
    if task is not None and not result["refused"]:
        _post(task)
        n, kept = len(result["removed"]), len(result["kept"])
        if n or (kept and by == "user"):
            _say(task["chat_id"], (f"Removed {n} failed attempt{'s' if n != 1 else ''} of this task (their error logs "
                                   "are kept on the card)." if n else "No failed attempt was removed.")
                 + (f" {kept} kept: the card says why." if kept else ""))
    return result


def _after_failure(task: dict[str, Any], job: dict[str, Any], attempt: int, seen: bool = False) -> None:
    """Start a revision turn, or say in the chat why none starts and what the user can do. ``seen``: the model
    read this failure inside its turn and did not resubmit, so no new turn starts (never both)."""
    s, left = settings_store.scripts(), MAX_REVISIONS - task["auto_revisions"]
    try:
        from . import assistant as bridge
        tier = bridge.tier()
    except Exception:  # noqa: BLE001 - no model reachable
        tier = None
    head = f"**The run failed (attempt {attempt}).** "
    by_hand = {"prompt": _revise_prompt(task, job, covered=False), "shown": "Continue: fix the script",
               "used": False}
    if job["status"] == "cancelled":
        _say(task["chat_id"], f"**The run was stopped (attempt {attempt}),** so the assistant does not revise it by "
                              "itself. Continue to have it propose a fix, which you approve on its card.", next=by_hand)
    elif not s["scripts_enabled"]:
        _say(task["chat_id"], head + "Scripts are switched off in Settings → Assistant → Scripts, so nothing is "
                                     "revised or run.")
    elif tier != "free":
        _say(task["chat_id"], head + "The assistant's model does not drive tools here (it is not in the free tier"
                                     + ("" if tier else ", or it cannot be reached") + "), so it cannot revise the "
                                     "script by itself: the error is in the job's log; tell the assistant what to "
                                     "change, or switch to a larger model.")
    elif task.get("approved_mode") != "task" or s["scripts_approval"] != "task":
        _say(task["chat_id"], head + "Approval is asked for every run (Settings → Assistant → Scripts), so the "
                                     "assistant does not revise and rerun it by itself. Continue to have it read the "
                                     "error and propose a fix, which you approve on its card.", next=by_hand)
    elif left <= 0:
        _say(task["chat_id"], head + f"The {MAX_REVISIONS} automatic revisions your approval covers are used, so "
                                     "nothing more runs by itself. Continue to have the assistant propose a fix, "
                                     "which you approve on its card, or stop the task.", next=by_hand)
    elif seen:
        _say(task["chat_id"], head + "The assistant read the error in that turn but did not submit a revision. "
                                     f"Continue to have it try again ({left} automatic revision"
                                     f"{'s' if left != 1 else ''} left under your approval).",
             next={"prompt": _revise_prompt(task, job, covered=True), "shown": "Continue: fix the script",
                   "used": False})
    else:
        _say(task["chat_id"], head + f"Reading the error and revising — {left} automatic revision"
                                     f"{'s' if left != 1 else ''} left.")
        task["revise"] = {"job_id": job["id"], "attempt": attempt, "queued": _now()}
        _save(task)
        _queue_revision(task)


def _queue_revision(task: dict[str, Any]) -> None:
    from . import assistant_monitor
    chat_id = task["chat_id"]
    assistant_monitor.when_free(chat_id, lambda: _spawn(_revision_turn(task["id"]), chat_id, "revising the script"))


async def _revision_turn(task_id: str) -> None:
    """The model's turn to revise a failed run of ``task_id`` (posted in its chat), and what to say after it."""
    from . import assistant_continue
    task = get(task_id)
    if task is None or not task.get("revise") or task["status"] != "failed":
        return
    job = manager.get(task["revise"]["job_id"])
    before, replaced = len(task["proposals"]), task.get("replaced_by")
    rec = {"chat_id": task["chat_id"], "project_id": task["project_id"], "depth": 0, "note": "revise the script",
           "followed": [task["revise"]["job_id"]]}
    prompt = _revise_prompt(task, job or {"id": task["revise"]["job_id"], "status": "missing"}, covered=True)
    try:
        await assistant_continue._turn(rec, prompt)
    finally:
        task = get(task_id)
        if task is not None and task.pop("revise", None) is not None:
            _save(task)
    if task is None:
        return
    if task.get("replaced_by") != replaced:
        _say(task["chat_id"], "The assistant proposed a different program instead of revising this one: it is a new "
                              "task, waiting for your approval on its card below.")
    elif len(task["proposals"]) == before and task["status"] == "failed":
        _say(task["chat_id"], "The assistant did not submit a revision of the script (its answer is above). "
                              "Continue to ask it again, or tell it what to change.",
             next={"prompt": _revise_prompt(task, job or {"id": "?", "status": "failed"}, covered=False),
                   "shown": "Continue: fix the script", "used": False})
    elif task["status"] == "awaiting":
        _say(task["chat_id"], "The revision changes what you approved (its inputs, outputs, needs or network), so it "
                              "waits for your click on its card below.")


def _listing(path: str) -> str:
    """The first entries of a folder input: names and sizes, links not followed."""
    out, total = [], 0
    try:
        with os.scandir(path) as it:
            for e in it:
                total += 1
                if len(out) < LIST_ENTRIES:
                    try:
                        size = e.stat(follow_symlinks=False).st_size
                    except OSError:
                        size = None
                    out.append(f"  {e.name}{'/' if e.is_dir(follow_symlinks=False) else ''}"
                               + (f"  {size} bytes" if size is not None else ""))
                if total >= LIST_LIMIT:
                    break
    except OSError as e:
        return f"  (cannot list it: {e.strerror or e})"
    more = f"  … {total - len(out)}{'+' if total >= LIST_LIMIT else ''} more" if total > len(out) else ""
    return "\n".join(sorted(out) + ([more] if more else []))


def _inputs_text(decl: dict[str, Any], values: dict[str, Any], params: dict[str, Any]) -> str:
    lines = []
    for i in decl["inputs"]:
        v = values.get(i["name"])
        lines.append(f"- {i['name']} ({i['type']}): {v if v not in (None, '', []) else '(not given)'}")
        if isinstance(v, str) and (i["type"] == "folder" or i["type"].endswith("_model")) and os.path.isdir(v):
            lines.append(_listing(v))
    if params:
        lines.append("Params: " + ", ".join(f"{k}={v!r}" for k, v in params.items()))
    return "\n".join(lines)


def _source(program_name: str | None, fallback: str) -> str:
    prog = custom_programs.program(program_name) if program_name else None
    code = prog.code if prog is not None else fallback
    return code if len(code) <= SOURCE_BYTES else code[:SOURCE_BYTES] + "\n# … (truncated)"


def _revise_prompt(task: dict[str, Any], job: dict[str, Any], covered: bool) -> str:
    """What the model needs to fix a failed run in one go: the log, the code that ran, its declaration, inputs."""
    prop = _proposal_of(task, job.get("id", ""))
    decl = {k: v for k, v in prop["decl"].items() if k != "provenance"}
    left = MAX_REVISIONS - task["auto_revisions"]
    how = (f"Fix the script and submit it with propose_script, task_id \"{task['id']}\", this same declaration, "
           f"inputs and params: then it runs at once under the user's approval ({left} automatic revision(s) left). "
           "A change to the inputs, outputs or needs waits for the user's click on a card." if covered else
           f"Fix the script and submit it with propose_script and task_id \"{task['id']}\"; the user approves it "
           "on its card before it runs.")
    return (f"[automatic: your custom script failed] Attempt {prop.get('attempt') or 1} of script task {task['id']} "
            f"(program {prop.get('program')}, job {job.get('id')}) ended as {job.get('status')}.\n"
            f"The end of its log:\n```\n{log_tail(job) if manager.get(job.get('id') or '') else '(no log)'}\n```\n"
            f"The script that ran:\n```python\n{_source(prop.get('program'), prop['code'])}\n```\n"
            f"Its declaration:\n```json\n{json.dumps(decl, indent=1)}\n```\n"
            f"Its inputs, as given:\n{_inputs_text(decl, prop['values'], prop['params'])}\n"
            f"{how} If it cannot work, say why in one or two sentences.")


# ── custom jobs the chat started without a task card ─────────────────────────
JOBS_FILE = "assistant_script_jobs.json"


def _followed() -> dict[str, Any]:
    data = jsonfile.read(settings.data_dir / JOBS_FILE, {})
    return data if isinstance(data, dict) else {}


def _set_followed(job_id: str, rec: dict[str, Any] | None) -> None:
    settings.ensure_dirs()
    with _lock:
        data = _followed()
        if rec is None:
            data.pop(job_id, None)
        else:
            data[job_id] = rec
        jsonfile.write(settings.data_dir / JOBS_FILE, data)


def follow(job: dict[str, Any], chat_id: str | None, loop: asyncio.AbstractEventLoop | None = None,
           depth: int = 0, in_turn: bool = False) -> None:
    """Tell ``chat_id`` how the custom job ``job`` (launched by the chat, not from a task card) ends: a failure
    lets the model propose a fix, a success lets it go on (``depth``: the launching turn's, bounded). With
    ``in_turn`` the launching tool reads the outcome itself first (wait_launched). Callable from the event loop
    or, with ``loop``, from a tool's thread."""
    if not chat_id or not custom_programs.is_custom(job.get("program")):
        return
    _set_followed(job["id"], {"chat_id": chat_id, "project_id": job.get("project_id"), "armed": _now(),
                              "depth": depth, "in_turn": "waiting" if in_turn else None})
    start = lambda: _spawn(_follow_job(job["id"]), chat_id, "following a custom job")   # noqa: E731
    if loop is not None:
        loop.call_soon_threadsafe(start)
    else:
        start()


async def _follow_job(job_id: str) -> None:
    while True:
        job = manager.get(job_id)
        if job is None or job["status"] not in ACTIVE:
            break
        await asyncio.sleep(POLL_S)
    rec = _followed().get(job_id)
    _set_followed(job_id, None)
    refresh_lines(job_id)
    if rec is None or job is None or rec.get("in_turn") == "waiting" or rec.get("in_turn") == "seen":
        return                                       # gone, or the launching turn read the outcome itself
    if job["status"] == "succeeded" and not job["program"].startswith(custom_programs.BUILTIN_PREFIX):
        _success_turn(rec["chat_id"], rec.get("project_id"), job, depth=int(rec.get("depth") or 0))
        return
    if job["status"] not in ("failed", "interrupted"):
        return                                       # a built-in that worked, stopped by someone, or only saved
    chat_id, what = rec["chat_id"], f"“{job.get('name') or job['program']}”"
    builtin = job["program"].startswith(custom_programs.BUILTIN_PREFIX)
    try:
        from . import assistant as bridge
        free = bridge.tier() == "free"
    except Exception:  # noqa: BLE001
        free = False
    if not free or (not builtin and not settings_store.scripts()["scripts_enabled"]):
        _say(chat_id, f"**The custom job {what} failed** (it ended as {job['status']}). Its log is on the job page; "
                      "tell the assistant what to change.")
        return
    _say(chat_id, f"**The custom job {what} failed** (it ended as {job['status']}). The assistant is reading the "
                  "error" + (" to launch it again with corrected inputs or params." if builtin else
                             "; a fixed script is new code, so it waits for your approval on its card."))
    prog = custom_programs.program(job["program"])
    args = job.get("args") or {}
    values = {i["name"]: args.get(i["name"]) for i in prog.decl["inputs"]} if prog else {}
    params = {q["name"]: args.get(q["name"]) for q in prog.decl["params"]} if prog else {}
    prompt = (f"[automatic: a custom job you launched failed] The job {job['id']} of {job['program']} ended as "
              f"{job['status']}.\nThe end of its log:\n```\n{log_tail(job)}\n```\n"
              + (f"The script that ran:\n```python\n{_source(job['program'], '')}\n```\nIts declaration:\n```json\n"
                 f"{json.dumps({k: v for k, v in prog.decl.items() if k != 'provenance'}, indent=1)}\n```\n"
                 f"Its inputs, as given:\n{_inputs_text(prog.decl, values, params)}\n" if prog and not builtin else
                 f"Its inputs and params: {json.dumps(args)}\n")
              + ("It is a built-in operation (its code is not changed): launch it again with corrected inputs or "
                 "params, or say why it cannot work." if builtin else
                 "Propose a fixed version with propose_script as a new script (no task_id): the user approves new code "
                 "on its card. If it cannot work, say why."))
    rec2 = {"chat_id": chat_id, "project_id": rec.get("project_id"), "depth": 0, "note": "fix the failed custom job"}
    from . import assistant_continue, assistant_monitor
    assistant_monitor.when_free(chat_id, lambda: _spawn(assistant_continue._turn(rec2, prompt), chat_id,
                                                        "reading a failed custom job"))


# ── the chat's tools ─────────────────────────────────────────────────────────
ORIGINS = {"builtin": "built-in operation", "tool": "saved tool", "project": "project script"}


def tools(loop: asyncio.AbstractEventLoop, cancel, project_id: str | None, chat_id: str | None,
          model: str | None = None, started: list | None = None) -> list:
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
                               model, cancel=cancel, started=started))

    def propose_command(ctx, name, title, purpose, command, inputs=None, outputs=None, params=None, needs=None,
                        task_id=None, project=None):
        decl = {"name": name, "title": title, "description": purpose, "kind": "command",
                "inputs": [{k: v for k, v in i.items() if k != "path"} for i in inputs or []],
                "params": [{k: v for k, v in p.items() if k != "value"} for p in params or []],
                "outputs": outputs or [], "needs": needs}
        values = {i.get("name"): i.get("path") for i in inputs or [] if isinstance(i, dict)}
        chosen = {p.get("name"): p.get("value") for p in params or [] if isinstance(p, dict) and "value" in p}
        return on_loop(propose(chat_id, where(project), decl, command, values, chosen, task_id, model,
                               cancel=cancel, started=started))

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

    def script_tasks(ctx):
        return on_loop(chat_tasks(chat_id))

    def read_custom_job(ctx, job):
        j = manager.get(job)
        if j is None and project_id:
            j = next((x for x in manager.list_for_project(project_id) if x.get("name") == job), None)
        if j is None or not custom_programs.is_custom(j.get("program")):
            raise ValueError("not a job of a custom program (list_jobs shows the jobs)")
        pkg = custom_programs._pkg()
        return {"job": j["id"], "status": j["status"], "gpu": f"GPU {j['gpu']}" if j.get("gpu") else "none (CPU)",
                "outputs": (pkg.read_results(j["workdir"]) or {}).get("outputs"), "log_tail": log_tail(j),
                **({"note": NOT_YET} if j["status"] in ACTIVE else
                   {"note": "It did NOT work: never say it works."} if j["status"] != "succeeded" else {})}

    kinds = ", ".join(INPUT_TYPES)
    decl_schema = {"type": "object", "description": (
        "name (lower_case slug), title, description (what it does and its METHOD, in plain words), kind 'script', "
        f"inputs [{{name, type, required, help}}] with type one of {kinds}, params [{{name, type (integer, number, "
        "string, boolean, enum), default, choices, help}], outputs [{name, type (" + ", ".join(OUTPUT_TYPES)
        + ", folder for a set of files, or null), path (relative to the output folder; half_maps: a list of two; "
        "folder: a folder name), help}], needs {network, gpu, timeout_s, memory_mb, max_output_mb, max_files}")}
    task_arg = {"type": "string", "description": (
        "ONLY to revise the same program (same declaration name) after its run failed, or before the user approved "
        "it. A new request, even a follow-up of a script that worked, is a new script: omit task_id (a task_id of a "
        "task that already worked, or of a different program, starts a new task anyway)")}
    proj = {"type": "string", "description": "the GUI project (name or id); omit for the chat's project"}
    listing = [
        Tool(spec("list_custom_programs", "The built-in metadata operations (split, filter, sample, merge particle "
                                          "sets), the saved tools and the project's approved custom programs: name, "
                                          "inputs, params, outputs. Prefer a built-in, then a saved tool, then a new "
                                          "script. Read-only.", {"project": proj}, []), list_custom_programs),
        Tool(spec("read_custom_job", "A custom program's job: status, the output checks and the end of its log "
                                     "(bounded). Read-only.",
                  {"job": {"type": "string", "description": "job id or name"}}, ["job"]), read_custom_job),
        Tool(spec("script_tasks", "This chat's script tasks as the server records them: id, title, status, revision, "
                                  "runs, and where each card is. Use it to answer whether a card waits for the user; "
                                  "a card that waits for approval and is no longer at the end of the chat is shown "
                                  "again there. Approves and runs nothing.", {}, []), script_tasks),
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


async def chat_tasks(chat_id: str | None) -> dict[str, Any]:
    """The chat's script tasks from the server's records; an awaiting card that is not at the end is posted again
    at the end (its old place keeps a stub). Nothing is approved or run."""
    tasks = sorted((t for t in _load().values() if chat_id and t.get("chat_id") == chat_id),
                   key=lambda t: t.get("created") or "")[-20:]
    out = []
    for t in tasks:
        msgs = (chat_store.manager.get(chat_id) or {}).get("messages") or []
        card = "at the end of the chat" if t.get("mid") and _at_end(msgs, t["mid"]) else "above in the chat"
        if t["status"] == "awaiting" and card != "at the end of the chat":
            _post(t, move=True)
            card = "posted again at the end of the chat"
        last = t["proposals"][-1] if t["proposals"] else {}
        out.append({"task_id": t["id"], "title": (last.get("decl") or {}).get("title"),
                    "program": (last.get("decl") or {}).get("name"), "status": t["status"],
                    "revision": len(t["proposals"]), "card": card,
                    "runs": [{"attempt": p.get("attempt"), "job_id": p["job_id"],
                              "status": (manager.get(p["job_id"]) or {}).get("status") or p.get("run")}
                             for p in t["proposals"] if p.get("job_id")],
                    **({"waits_for": "the user's click on its card"} if t["status"] == "awaiting" else {}),
                    **({"replaced_by": t["replaced_by"]} if t.get("replaced_by") else {})})
    return {"tasks": out, "note": "Only the user's click on a card approves or runs a script."}


# ── after a turn, and when a run the chat follows ends ───────────────────────
def wait_launched(job_id: str, cancel, on_loop) -> dict[str, Any]:
    """In a tool's thread: wait up to OUTCOME_WAIT_S for a custom job the tool launched (and follow()ed with
    ``in_turn``), and return its outcome, or still_running (then its result comes later, as a message)."""
    deadline = time.monotonic() + OUTCOME_WAIT_S
    while time.monotonic() < deadline and not (cancel is not None and cancel.is_set()):
        job = manager.get(job_id)
        if job is None or job["status"] not in ACTIVE:
            break
        time.sleep(min(OUTCOME_POLL_S, max(0.0, deadline - time.monotonic())))
    return on_loop(_settle_launched(job_id))


async def _settle_launched(job_id: str) -> dict[str, Any]:
    job = manager.get(job_id)
    rec = _followed().get(job_id)
    if job is None or job["status"] in ACTIVE:
        if rec is not None:
            _set_followed(job_id, {**rec, "in_turn": None})          # _follow_job follows it up
        return {"status": "still_running", "job_id": job_id, "note": NOT_YET}
    if rec is not None:
        _set_followed(job_id, {**rec, "in_turn": "seen"})
    if job["status"] == "succeeded":
        return {"status": "succeeded", "job_id": job_id, "outputs": _checks(job),
                "note": "It worked: say what it produced, then go on with the user's request."}
    return {"status": job["status"], "job_id": job_id, "log_tail": log_tail(job)[-4000:],
            "note": "It did NOT work: never say it works. Read the log; a fixed script is a new proposal "
                    "(propose_script without task_id), which the user approves on its card."}


def _success_turn(chat_id: str | None, project_id: str | None, job: dict[str, Any], depth: int) -> None:
    """The model hears that a run it was following worked and goes on with the user's request (bounded)."""
    from . import assistant_continue
    if not chat_id or chat_store.manager.get(chat_id) is None:
        return
    try:
        from . import assistant as bridge
        free = bridge.tier() == "free"
    except Exception:  # noqa: BLE001 - no model: the job line says it worked
        free = False
    if not free:
        return
    if depth >= assistant_continue.MAX_CHAIN:
        _say(chat_id, f"Job “{job.get('name') or job['program']}” worked. The assistant went on by itself "
                      f"{assistant_continue.MAX_CHAIN} times in a row, so the next step waits for you.")
        return
    prompt = (f"[automatic: a run you were following has succeeded] The job {job['id']} of {job['program']} "
              f"(“{job.get('name')}”) succeeded. Its output checks: {json.dumps(_checks(job))}.\nSay briefly what it "
              "produced and go on with the user's request above if something is left to do; do not run it again.")
    rec = {"chat_id": chat_id, "project_id": project_id, "depth": depth, "note": "go on after the run",
           "followed": [job["id"]]}
    from . import assistant_monitor
    assistant_monitor.when_free(chat_id, lambda: _spawn(assistant_continue._turn(rec, prompt), chat_id,
                                                        "going on after a run"))


def _lines_all() -> dict[str, Any]:
    data = jsonfile.read(settings.data_dir / LINES_FILE, {})
    return data if isinstance(data, dict) else {}


def _line_text(job: dict[str, Any]) -> str:
    name, st = job.get("name") or job["program"], job.get("status")
    if st in ACTIVE:
        state = "still running — its result will be posted here"
    elif st == "succeeded":
        made = _outputs_text(_checks(job))
        state = f"succeeded: {made}" if made else "succeeded"
    elif st == "failed":
        state = "failed — see " + ("the card" if any(p.get("job_id") == job["id"] for t in _load().values()
                                                     for p in t.get("proposals", [])) else "its log on the job page")
    elif st == "cancelled":
        state = "stopped"
    else:
        state = str(st)
    return f"Job “{name}”: {state}."


def post_line(chat_id: str, job_id: str) -> None:
    """A server-written line stating the job's actual state (the model's text cannot change it); kept up to date
    by refresh_lines when the job ends."""
    job = manager.get(job_id)
    if job is None or chat_store.manager.get(chat_id) is None:
        return
    msgs = chat_store.manager.get(chat_id).get("messages") or []
    own = [m for m in msgs if isinstance(m, dict) and not m.get("posted")]
    # a user turn's reply is saved by the browser after this: the line goes after it
    after = len(own) + (1 if own and own[-1].get("role") == "user" else 0)
    mid = uuid.uuid4().hex[:12]
    if chat_store.manager.post(chat_id, {"role": "assistant", "content": _line_text(job), "posted": "job_status",
                                         "id": mid, "job_id": job_id, "after": after}) is None:
        return
    events.publish({"kind": "chat", "chat_id": chat_id})
    if job["status"] in ACTIVE:
        with _lock:
            data = _lines_all()
            data.setdefault(job_id, []).append([chat_id, mid])
            jsonfile.write(settings.data_dir / LINES_FILE, data)


def refresh_lines(job_id: str) -> None:
    """Rewrite the chat lines of ``job_id`` from its state now (called when it ends)."""
    job = manager.get(job_id)
    with _lock:
        data = _lines_all()
        entries = data.pop(job_id, []) if job is None or job["status"] not in ACTIVE else data.get(job_id, [])
        jsonfile.write(settings.data_dir / LINES_FILE, data)
    for chat_id, mid in entries:
        if job is not None and chat_store.manager.patch_posted(chat_id, mid, content=_line_text(job)) is not None:
            events.publish({"kind": "chat", "chat_id": chat_id})


def after_turn(chat_id: str | None, started: list | None, followed: list | None = None) -> None:
    """When a chat turn ends: a server line for each run it started (else for the run it followed), and the
    failures the model read in the turn but did not resubmit are closed with a line (no new turn)."""
    if not chat_id:
        return
    latest: dict[str, str] = {}                      # one line per task (its latest run), one per other job
    for job_id in started or followed or []:
        task = next((t for t in _load().values() if any(p.get("job_id") == job_id for p in t.get("proposals", []))),
                    None)
        latest[task["id"] if task else job_id] = job_id
    for job_id in latest.values():
        post_line(chat_id, job_id)
    for task in _load().values():
        if task.get("chat_id") != chat_id or task.get("status") != "failed" or not task.get("proposals"):
            continue
        prop = task["proposals"][-1]
        if prop.get("in_turn") == "seen" and prop.get("job_id") and not prop.get("closed"):
            prop["closed"] = True
            _save(task)
            job = manager.get(prop["job_id"])
            if job is not None:
                _after_failure(task, job, prop.get("attempt") or 1, seen=True)
