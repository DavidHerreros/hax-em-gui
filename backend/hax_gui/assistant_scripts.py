"""Scripts the chat model proposes, and the user's approval of them.

A task starts when the model proposes a script or a command (the propose_script / propose_command tools): it is
checked, nothing is stored or run, and a card is posted in the chat. Only the user decides, on that card, through
the routes (never a tool): approve and run, save without running, reject, stop, resume. Approving stores an
immutable version in the project (hax_assistant.custom) and starts the task's ONE job, whose launcher runs attempt
after attempt (assistant_script_loop): every later version inside the approved envelope runs there without a
click, until one passes, the budget of the approval is used, the model gives up, or the user stops it; a version
outside the envelope (and, under "per execution" approval, every version) waits for a click and then continues the
same job. Tasks from before (one job per run, MAX_REVISIONS covered revisions) still load, display and finish. A
card the user must act on or would want to see moves to the end of the chat when the chat has gone on (its old
place keeps a one-line stub), so there is one live card per task, where the user looks. Tasks are kept in
``<data_dir>/assistant_scripts.json``; their jobs are followed again at startup.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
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
STUB = "This task continues in the card below — revision {rev}."
MOVED = "This task's working steps continue below its card."     # a block's old place (not shown)
OUT_OF_DATE = "This card is out of date: the current proposal is revision {rev}, in the card at the end of the chat."
NOT_YET = ("It has not finished. Its result will arrive as a later message in this chat: do not describe it as a "
           "success or say it works; only a result with status succeeded is a success.")
log = logging.getLogger(__name__)
_lock = threading.Lock()                # the task, job-line and followed-job files: every read-modify-write
_card_lock = threading.RLock()          # a task's card in its chat: one writer at a time, so one live card
_tasks: set[asyncio.Task] = set()


class ScriptError(ValueError):
    """The proposal or the decision cannot be used; the message is for the user or the model."""


class OutOfDate(ScriptError):
    """A click on a card that does not show the task's current proposal."""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _path() -> Path:
    return settings.data_dir / FILE


def _load() -> dict[str, Any]:
    data = jsonfile.read(_path(), {})
    return data if isinstance(data, dict) else {}


def get(task_id: str) -> dict[str, Any] | None:
    """A copy of the task as stored now (changing it changes nothing: use update)."""
    return _load().get(task_id)


def update(task_id: str, change) -> dict[str, Any] | None:
    """Change one task atomically: ``change(task)`` runs on the stored task under the store's lock (it must neither
    block nor await; an exception leaves the task as it was) and the result is written at once. Returns the task as
    written, or None when there is no such task. Every change of a task goes through here."""
    settings.ensure_dirs()
    with _lock:
        data = _load()
        task = data.get(task_id)
        if task is None:
            return None
        change(task)
        jsonfile.write(_path(), data)
        return json.loads(json.dumps(task))


def _save(task: dict[str, Any]) -> None:
    """Store a NEW task (an existing id is refused: changes go through update)."""
    settings.ensure_dirs()
    with _lock:
        data = _load()
        if task["id"] in data:
            raise ValueError(f"script task {task['id']} exists: change it with update")
        data[task["id"]] = task
        jsonfile.write(_path(), data)


def _pkg():
    from hax_assistant import custom, sandbox
    return custom, sandbox


# ── checking a proposal ──────────────────────────────────────────────────────
def check(project_id: str, decl: dict, code: str, values: dict, params: dict) -> dict[str, Any]:
    """A proposal as the card shows it, checked; ScriptError with every problem otherwise. Nothing is stored."""
    custom, sandbox = _pkg()
    from hax_assistant.custom import expect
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
    from hax_assistant.custom import run as launcher
    try:                                             # the launcher must be able to take every declared option
        launcher._parser(decl)
    except (argparse.ArgumentError, ValueError) as e:
        raise ScriptError(f"the program's launcher cannot take its options ({e}): rename that input or param") from None
    values = {k: v for k, v in (values or {}).items() if v not in (None, "", [])}
    invented([v for vs in values.values() for v in (vs if isinstance(vs, list) else [vs])])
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
    notes = _unset_voxels(decl, values)
    if decl["needs"]["network"] and not network:
        notes.append("it asks for the network, which is off in Settings: it would run without it")
    return {"decl": decl, "code": code, "values": values, "params": chosen, "reads": reads,
            "writes": "the output folder of its own new job folder", "network": network, "limits": limits,
            "missing": sandbox.missing(policy), "notes": notes, "gpu_needed": decl["needs"]["gpu"],
            "gpu_reason": decl["needs"]["gpu_reason"], "network_reason": decl["needs"]["network_reason"],
            "permissions": custom.permissions(decl, values, network),
            "expected": [{"name": o["name"], "lines": expect.describe(o["type"], o.get("expect"))}
                         for o in decl["outputs"]]}


def _unset_voxels(decl: dict[str, Any], values: dict[str, Any]) -> list[str]:
    """A note for each input map (or a folder input's first map) whose header says exactly 1.0 Å per voxel."""
    from hax_assistant.custom import expect, workbench
    out = []
    for i in decl["inputs"]:
        v = values.get(i["name"])
        path = (v[0] if isinstance(v, list) and v else v) if i["type"] in expect.MAP_KINDS + ("folder",) else None
        try:
            if isinstance(path, str) and os.path.isdir(path):
                path = next((os.path.join(path, n) for n in sorted(os.listdir(path))[:2000]
                             if n.lower().endswith(".mrc")), None)
            if isinstance(path, str) and path.lower().endswith((".mrc", ".map")) and \
                    expect.read_map(path, time.monotonic() + 5, follow=True, values=False)["voxel"] == 1.0:
                out.append(f"input {i['name']}: {workbench.UNSET_VOXEL}")
        except (OSError, expect.Unmet):
            continue
    return out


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


def _at_end(msgs: list, mid: str, then: str | None = None) -> bool:
    """The posted message ``mid`` is the last message of the chat as saved (the browser's order), or the last but
    ``then`` (the task's working block, under its card), and stays so when the reply in progress is saved (the
    browser puts that reply before them)."""
    k = len(msgs) - (1 if then and msgs and isinstance(msgs[-1], dict) and msgs[-1].get("id") == then else 0)
    last = msgs[k - 1] if k > 0 else {}
    return (isinstance(last, dict) and last.get("posted") and last.get("id") == mid
            and int(last.get("after") or 0) >= _end_after(msgs))


def _post(task_id: str) -> None:
    """Show the task's current state on its one live card, at the end of the chat: in place when the card is the
    last message, else as a new card at the end, its old place (and any other card message of the task) turned
    into a one-line stub. The task's ``mid`` names the live card."""
    with _card_lock:
        task = get(task_id)
        if task is None or not task.get("chat_id") or not task["proposals"]:
            return
        cid, rev = task["chat_id"], len(task["proposals"])
        msg = {"content": _summary(task), "script": {"task_id": task_id, "status": task["status"], "rev": rev}}
        msgs = (chat_store.manager.get(cid) or {}).get("messages") or []
        live, block = task.get("mid"), (task.get("work") or {}).get("mid")
        there = bool(live) and any(isinstance(m, dict) and m.get("posted") and m.get("id") == live for m in msgs)
        if there and _at_end(msgs, live, block):
            chat_store.manager.patch_posted(cid, live, **msg)
        else:
            live = uuid.uuid4().hex[:12]
            if chat_store.manager.post(cid, {"role": "assistant", "posted": "script", "id": live,
                                             "after": _end_after(msgs), **msg}) is None:
                return                              # the chat is gone
            update(task_id, lambda t: t.__setitem__("mid", live))
            old = next((m for m in msgs if isinstance(m, dict) and m.get("posted") == "work" and m.get("id") == block
                        and m.get("work")), None)
            if old is not None:                     # its working block comes down with it, right under it
                moved = uuid.uuid4().hex[:12]
                chat_store.manager.post(cid, {**old, "id": moved, "after": _end_after(msgs)})
                chat_store.manager.patch_posted(cid, block, work=None, content=MOVED, moved={"task_id": task_id})
                update(task_id, lambda t: t["work"].__setitem__("mid", moved))
        stub = {"content": STUB.format(rev=rev), "script": None, "stub": {"task_id": task_id, "rev": rev}}
        for m in msgs:                              # one live card per task: every other card of it is a stub
            if isinstance(m, dict) and m.get("posted") == "script" and m.get("id") != live and (
                    (m.get("script") or {}).get("task_id") == task_id or (m.get("stub") or {}).get("task_id") == task_id):
                chat_store.manager.patch_posted(cid, m["id"], **stub)
    events.publish({"kind": "chat", "chat_id": cid})


def public(task: dict[str, Any]) -> dict[str, Any]:
    """The task as the card shows it; the user's settings now, for the buttons. A task with one job (``loop``)
    shows its attempts in that job; an older task its separate runs."""
    from . import assistant_script_loop as loop
    s = settings_store.scripts()
    if loop.is_loop(task):
        return {**task, **loop.card(task), "attempts": [], "mode": s["scripts_approval"],
                "can_restart": bool(task.get("setup_failed")) and task["status"] == "failed" and not loop.alive(task),
                "enabled": s["scripts_enabled"], "max_revisions": 0, "tidy_failed": False,
                "gpus": [{**g, "label": custom_programs.gpu_label(g)} for g in custom_programs.gpu_options()]
                if not task.get("job_id") and any(p.get("gpu_needed") for p in task["proposals"]) else []}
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
                  started: list | None = None, note: str | None = None, plan: str | None = None) -> dict[str, Any]:
    """The model's proposal: a new task (a card for the user), or a revision of ``task_id``. A revision for a task
    whose job is running is that job's next attempt (assistant_script_loop.revise); any other waits for a click.
    ``note``: what the revision changed and why, in a sentence (shown on the card). ``plan`` instead of ``code``:
    the user approves the envelope before any code exists (stored as a version that never runs)."""
    from . import assistant_script_loop as loop
    from hax_assistant.custom import declaration as dl
    plan = str(plan or "").strip()[:4000]
    if not plan and not (code or "").strip():
        raise ScriptError("give the script's code, or, for a new task, its plan")
    prop = check(project_id, decl, code if not plan or (code or "").strip() else dl.plan_code(plan), values, params)
    prop["note"] = loop.shorten(note, 1000)
    if plan and not (code or "").strip():
        prop["plan"] = plan
    task = get(task_id) if task_id else None
    if prop.get("plan") and task is not None and loop.alive(task):
        raise ScriptError("its job is approved and running: submit the code (a plan is for a task not approved yet)")
    if task_id and (task is None or task.get("chat_id") != chat_id):
        raise ScriptError(f"there is no script task {task_id} in this chat")
    why_new = _not_a_revision(task, prop["decl"]) if task is not None else None
    if task is not None and not why_new and loop.alive(task):
        return await loop.revise(task_id, prop, cancel, started)
    if task is None or why_new:                      # a new request is a new task, with its own card
        origin, task_id = task, uuid.uuid4().hex[:12]
        _save({"id": task_id, "chat_id": chat_id, "project_id": project_id, "status": "awaiting", "created": _now(),
               "loop": True, "model": model, "proposals": [], "request": _request(chat_id),
               **({"from_task": origin["id"]} if why_new else {})})
        if why_new:
            update(origin["id"], lambda t: t.__setitem__("replaced_by", task_id))
    saved_before = [p for p in (task or {}).get("proposals", []) if p.get("state") == "approved" and not why_new]
    got: dict[str, Any] = {}

    def add(t: dict[str, Any]) -> None:              # on the task as stored now, never on an older copy
        if t["status"] in ("rejected", "stopped"):
            raise ScriptError(f"the user {t['status']} this task; propose a new one (without task_id) if they ask")
        if t["status"] == "running":
            raise ScriptError("its job is still going; wait for its result")
        for old in t["proposals"]:
            if old["state"] == "awaiting":
                old["state"] = "superseded"
        prop.update(n=len(t["proposals"]) + 1, state="awaiting", created=_now(), program=None, job_id=None)
        t["proposals"].append(prop)
        t.pop("revise", None)                        # the revision the chat was asked for has come
        t.update(status="awaiting", message=None, loop=True, pending=None)
        got["n"] = prop["n"]
    update(task_id, add)
    _post(task_id)
    kept = (f"; revision {saved_before[-1]['n']} stays saved as the program {saved_before[-1].get('program')} "
            f"version {saved_before[-1].get('version')}" if saved_before else "")
    return {"status": "awaiting_approval", "task_id": task_id, "revision": got["n"],
            "said_to_user": f"a card at the end of the chat asks the user to approve revision {got['n']}; once "
                            f"approved it runs as the task's one job, which you then fix within what was approved "
                            f"until it works; nothing has run yet{kept}",
            "notes": prop["notes"], **({"new_task": True, "note": why_new} if why_new else {})}


def _request(chat_id: str | None) -> str:
    """The user's latest message in the chat (what a new task is for; its review reads it), bounded."""
    msgs = (chat_store.manager.get(chat_id) or {}).get("messages") or [] if chat_id else []
    last = next((m for m in reversed(msgs) if isinstance(m, dict) and m.get("role") == "user" and not m.get("posted")),
                None)
    return str((last or {}).get("shown") or (last or {}).get("content") or "")[:2000]


def invented(paths: list) -> None:
    """ScriptError (with how to find a real path) when a path holds the remote model's invented-path marker."""
    from hax_assistant.llm.anonymize import INVENTED
    bad = next((p for p in paths if isinstance(p, str) and INVENTED in p), None)
    if bad:
        raise ScriptError(f"{bad!r} is not a path you were given: the part {INVENTED} stands for a folder or file name "
                          "you made up. Use a path from a tool result: inspect_data on a folder you know lists its "
                          "files, list_jobs gives each job's run folder, read_job gives a job's log")


async def _restart(task_id: str) -> None:
    """The user's Start again: a task whose job ended before any attempt ran (its setup failed) gets a fresh job,
    only when its approved proposal passes the check now; otherwise the chat says what must change."""
    from . import assistant_script_loop as loop
    task = get(task_id)
    if not loop.is_loop(task) or task["status"] != "failed" or loop.alive(task) or not task.get("setup_failed"):
        raise ScriptError("only a task whose job ended before any attempt ran can start again")
    prop = next((p for p in reversed(task["proposals"]) if p.get("state") == "approved"), None)
    try:
        if prop is None:
            raise ScriptError("it has no approved proposal")
        check(task["project_id"], prop["decl"], prop["code"], prop["values"], prop["params"])
    except ScriptError as e:
        _say(task["chat_id"], f"**The script task cannot start again as it is:** {e}. Ask the assistant for a "
                              "corrected proposal (it comes as a new card).")
        raise ScriptError(f"it cannot start again as it is: {e}") from None
    update(task_id, lambda t: (t.pop("work", None), t.pop("setup_failed", None), t.pop("setup_log", None),
                               t.pop("revise", None), t.update(status="running", message="Starting again…")))
    await loop.start_job(task_id, prop["n"])


def _not_a_revision(task: dict[str, Any], decl: dict[str, Any]) -> str | None:
    """Why a proposal naming ``task`` is a new task, or None for a revision: a task_id revises the same program (its
    declaration name) after a failed run, before the user approved one, or after the user saved it without running
    (the saved version stays stored; the revision becomes a new version when approved), never a task that already
    worked."""
    if any(p.get("run") == "succeeded" for p in task["proposals"]) or task["status"] == "succeeded":
        why = f"task {task['id']} already has a run that succeeded"
    elif task["proposals"] and task["proposals"][-1]["decl"]["name"] != decl["name"]:
        why = f"task {task['id']} is the program {task['proposals'][-1]['decl']['name']}, not {decl['name']}"
    else:
        return None
    return (f"This is a NEW task with its own card at the end of the chat: {why}. Use task_id only to revise the "
            "same program after a failed run, before the user approved it, or after they saved it without running; "
            "a new request (even a follow-up of a script that worked) is a new script, proposed without task_id.")


async def outcome(task_id: str, job_id: str, cancel=None) -> dict[str, Any]:
    """The run ``job_id`` of a task as the model should report it: its result when it ends within OUTCOME_WAIT_S
    (then this turn owns what follows), else still_running (then its result comes later, as a message)."""
    deadline = time.monotonic() + OUTCOME_WAIT_S
    while time.monotonic() < deadline and not (cancel is not None and cancel.is_set()):
        task = get(task_id)
        if task is None or task["status"] != "running":
            break                                    # _wait has recorded how it ended
        await asyncio.sleep(min(OUTCOME_POLL_S, max(0.0, deadline - time.monotonic())))
    def mark(t: dict[str, Any]) -> None:             # not ended in time: _wait follows it up; else this turn read it
        _proposal_of(t, job_id)["in_turn"] = None if t["status"] == "running" else "seen"
    task = update(task_id, mark)
    prop = _proposal_of(task, job_id)
    head = {"task_id": task_id, "job_id": job_id, "revision": prop["n"], "attempt": prop.get("attempt")}
    if task["status"] == "running":
        return {**head, "status": "still_running", "note": NOT_YET}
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


def _rev(t: dict[str, Any], n: int) -> dict[str, Any]:
    return next(p for p in t["proposals"] if p["n"] == n)


async def _start(task_id: str, n: int, how: str, run: bool = True) -> None:
    """Store revision ``n`` (the user's click, or a revision its approval covers) and, with ``run``, start it. The
    task is "running" from the click on (set by the caller), so nothing else decides on it meanwhile."""
    custom, _ = _pkg()
    task = get(task_id)
    prop = _rev(task, n)
    folder = projects.dir_for(task["project_id"])
    try:
        prog = custom.save_version(folder, prop["decl"], prop["code"],
                                   {"chat_id": task["chat_id"], "model": task.get("model"), "task_id": task_id})
        prog = custom.approve(prog, how, network_allowed=prop["network"], gpu_allowed=prop.get("gpu_needed", False))
    except (custom.DeclarationError, custom.StoreError, OSError) as e:
        why = f"It could not be stored: {e}"
        update(task_id, lambda t: (_rev(t, n).__setitem__("state", "unstored"), t.update(status="failed", message=why)))
        _post(task_id)
        return

    def stored(t: dict[str, Any]) -> None:
        _rev(t, n).update(state="approved", program=prog.name, version=prog.version, approved_how=how)
        if not run:
            t.update(status="saved", message=f"Saved as the program “{prop['decl']['title']}” (version "
                                             f"{prog.version}); run it from the job form or the workflow builder.")
        else:
            _rev(t, n)["attempt"] = 1 + sum(1 for p in t["proposals"] if p.get("job_id"))
    task = update(task_id, stored)
    if not run:
        _post(task_id)
        return
    attempt = _rev(task, n)["attempt"]
    try:
        job = await manager.create(prog.name, {**prop["values"], **prop["params"]}, task.get("gpu"),
                                   task["project_id"], name=f"{prop['decl']['title']} (v{prog.version}, attempt "
                                                            f"{attempt})")
    except ValidationError as e:
        why = f"It was saved but could not start: {e}"
        update(task_id, lambda t: t.update(status="failed", message=why))
        _post(task_id)
        return
    custom_programs.remember_inputs(prog, prop["values"])           # these runs were approved on the card
    where = f"on GPU {job['gpu']}" if job.get("gpu") else "on the CPU"
    update(task_id, lambda t: (_rev(t, n).__setitem__("job_id", job["id"]),
                               t.update(status="running", message=f"Running {where} as the job “{job.get('name')}” in "
                                                                  f"{job.get('workdir')}.")))
    _post(task_id)
    _spawn(_wait(task_id, job["id"]), task["chat_id"])


async def decide(task_id: str, choice: str, gpu: str | None = None, rev: int | None = None) -> dict[str, Any]:
    """The user's click on the card: approve_run, save, reject, stop or resume. ``rev``: the revision the card
    showed; a click on any other than the current one is refused (OutOfDate) and the current card is shown again at
    the end of the chat. approve_run starts the task's one job, or, while that job waits on a changed envelope,
    continues it with the new version; reject then ends it. For a proposal that asks for a GPU, approve_run needs
    ``gpu``: the index the user picked, or "cpu"; the job keeps it for every attempt."""
    from . import assistant_script_loop as loop
    task = get(task_id)
    if task is None:
        raise ScriptError("no such script task")
    if choice == "stop":
        running: list = []

        def stop(t: dict[str, Any]) -> None:
            if t["status"] not in ("rejected", "stopped"):
                running.extend(p["job_id"] for p in t["proposals"] if p.get("job_id"))
                t.update(status="stopped", message="Stopped by you: no further attempts.")
                t.pop("revise", None)
        update(task_id, stop)
        await loop.stop(task_id)
        for jid in running:
            job = manager.get(jid)
            if job and job["status"] in ACTIVE:
                await manager.cancel(jid)
        _post(task_id)
        return public(get(task_id))
    if choice == "restart":
        await _restart(task_id)
        return public(get(task_id))
    if choice == "stop_attempt":
        loop.stop_attempt(task_id, "from the card", by="user")
        return public(get(task_id))
    if choice == "stop_snippet":
        loop.stop_snippet(task_id)
        return public(get(task_id))
    if choice in ("resume", "accept"):
        if rev is not None and rev != len(task["proposals"]):
            _post(task_id)
            raise OutOfDate(OUT_OF_DATE.format(rev=len(task["proposals"])))
        if choice == "accept":
            await loop.accept(task_id, "user")
        else:
            loop.resume(task_id)
        return public(get(task_id))
    if choice not in ("approve_run", "save", "reject"):
        raise ScriptError(f"unknown choice {choice!r}")
    s = settings_store.scripts()
    enabled, running_job = s["scripts_enabled"], loop.alive(task)
    gpus = {g["index"] for g in custom_programs.gpu_options()} if choice == "approve_run" and not running_job else set()
    chose: dict[str, Any] = {}

    def decision(t: dict[str, Any]) -> None:         # checked and recorded on the task as stored now
        prop = next((p for p in reversed(t["proposals"]) if p["state"] == "awaiting"), None)
        if prop is None or t["status"] != "awaiting":
            if rev is not None:
                raise OutOfDate(f"This card is out of date: the task is {t['status']} now (revision "
                                f"{len(t['proposals'])}, in the card at the end of the chat).")
            raise ScriptError("nothing in this task waits for a decision")
        if rev is not None and rev != prop["n"]:     # the click was on code the user did not see
            raise OutOfDate(OUT_OF_DATE.format(rev=prop["n"]))
        if choice != "reject" and t.get("replaced_by"):
            raise ScriptError("this proposal was replaced by a newer one: use its card, further down in the chat")
        if choice != "reject" and not enabled:
            raise ScriptError("scripts are switched off in Settings → Assistant")
        if choice == "save" and prop.get("plan"):
            raise ScriptError("a plan has no code to save: approve it to have the code written, or reject it")
        if choice == "save" and running_job:
            raise ScriptError("its job is waiting for this change: approve it to continue, or reject it to end "
                              "the task")
        if choice == "reject":
            prop["state"] = "rejected"
            if running_job:                          # the job ends, failed, with the reason
                t.update(status="failed", message="You rejected the change it needed ("
                         + "; ".join((t.get("pending") or {}).get("changes") or []) + "): the task's job ended.")
            else:
                t.update(status="rejected", message="Rejected by you: nothing was stored or run.")
            t["pending"] = None
            return
        if choice == "approve_run" and not running_job:
            if prop.get("gpu_needed") and gpu not in gpus | {"cpu"}:
                raise ScriptError("it asks for a GPU: choose which GPU it may use, or no GPU (it runs on the CPU)")
            t["gpu"] = None if not prop.get("gpu_needed") or gpu == "cpu" else gpu
        prop["state"] = "approving"                  # this revision, and nothing else, is being stored
        if choice == "approve_run":
            t.update(status="running", message="Starting…", loop=True)
            if (t.get("pending") or {}).get("kind") == "resume":      # as the paused task's Resume
                t.update(budget=loop._fresh_budget(), idle_turns=0, stuck_from=len(t.get("attempts") or []),
                         review_rejects=0)
        chose["n"] = prop["n"]
    try:
        update(task_id, decision)
    except OutOfDate:
        _post(task_id)                               # the current card, at the end of the chat
        raise
    if choice == "reject":
        if running_job:
            loop._send(task_id, stop="the user rejected the change it needed")
        _post(task_id)
    elif choice == "save":
        await _start(task_id, chose["n"], how="saved by you", run=False)
    elif running_job:                                # the same job goes on, with the envelope the user approved
        done = await loop.run_version(task_id, chose["n"], click=True)
        if isinstance(done, str):
            update(task_id, lambda t: t.update(status="failed", message=f"The approved version {done}."))
            loop._send(task_id, stop=f"the approved version {done}")
            _post(task_id)
    else:
        await loop.start_job(task_id, chose["n"])
    return public(get(task_id))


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
    from . import assistant_script_loop as loop
    loop.restore()                                   # a task's one job: its launcher outlived the server
    for task in _load().values():
        if loop.is_loop(task):
            continue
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
    ok = job is not None and job["status"] == "succeeded"
    now = get(task_id)
    attempt = (_proposal_of(now, job_id).get("attempt") or 1) if now and now["proposals"] else 1
    made = _outputs_text(_checks(job)) if ok else ""
    ended: dict[str, Any] = {}

    def record(t: dict[str, Any]) -> None:           # only a task still running this job ends here
        prop = _proposal_of(t, job_id)
        if t["status"] != "running" or prop.get("job_id") != job_id:
            return
        prop["run"] = job["status"] if job else "missing"
        ended["in_turn"] = prop.get("in_turn") == "waiting"   # a turn is reading this outcome: it decides what follows
        if ok:
            t.update(status="succeeded", message=f"It finished: {made}." if made else "It finished.")
        else:
            t.update(status="failed", message=f"The run failed (attempt {attempt}): it ended as "
                                              f"{job['status'] if job else 'missing'}.")
    task = update(task_id, record)
    if task is None or not ended:
        return
    if not ok and job is not None and job.get("name") and not job["name"].endswith(", failed)"):
        manager.rename(job_id, job["name"][:-1] + ", failed)" if job["name"].endswith(")") else job["name"] + " (failed)")
    in_turn = ended["in_turn"]
    if ok:
        _post(task_id)
        refresh_lines(job_id)
        if settings_store.scripts()["scripts_tidy_failed"]:      # the earlier failed attempts are not needed now
            await tidy_attempts(task_id, "auto")
        if not in_turn:
            _success_turn(task["chat_id"], task["project_id"], job, depth=0)
        return
    _post(task_id)
    refresh_lines(job_id)
    if job is not None and not in_turn:
        _after_failure(task, job, attempt)


async def tidy_attempts(task_id: str, by: str) -> dict[str, Any]:
    """Remove the task's failed attempts that pass every check (assistant_script_tidy), then say so."""
    from . import assistant_script_tidy
    result = await asyncio.to_thread(assistant_script_tidy.tidy, task_id, by)
    task = get(task_id)
    if task is not None and not result["refused"]:
        _post(task_id)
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
        task = update(task["id"], lambda t: t.__setitem__("revise", {"job_id": job["id"], "attempt": attempt,
                                                                    "queued": _now()}))
        _queue_revision(task)


def _queue_revision(task: dict[str, Any]) -> None:
    from . import assistant_monitor
    chat_id = task["chat_id"]
    assistant_monitor.when_free(chat_id, lambda: _spawn(_revision_turn(task["id"]), chat_id, "revising the script"))


async def _revision_turn(task_id: str) -> None:
    """The model's turn to revise a failed run of ``task_id`` (posted in its chat), and what to say after it."""
    from . import assistant_continue
    from . import assistant_script_loop as loop
    task = get(task_id)
    if loop.is_loop(task):
        await _loop_revision_turn(task_id)
        return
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
        task = update(task_id, lambda t: t.pop("revise", None))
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


async def _loop_revision_turn(task_id: str) -> None:
    """The model's turn to fix the last failed attempt of a task's job. Within the budget a turn that brings no
    new version (and does not give up) is followed by another one: never a "continue?" question. What the turn does
    and says goes into the task's working block; its reply is a chat message only when it is the outcome (the
    attempt it ran passed), when it asks for the user's click (a changed envelope), or when it starts another task."""
    from . import assistant_continue
    from . import assistant_script_loop as loop
    task = get(task_id)
    if task is None or not task.get("revise") or task["status"] != "running" or not loop.alive(task):
        return
    before, replaced, asked = len(task["proposals"]), task.get("replaced_by"), task["revise"].get("queued")
    if task["revise"].get("checkin"):
        await _checkin_turn(task_id)
        return
    review, first = task["revise"].get("review"), not task.get("attempts")
    rec = {"chat_id": task["chat_id"], "project_id": task["project_id"], "depth": 0, "max_steps": loop.TASK_ROUNDS,
           "note": "check the result" if review else "write the script" if first else "fix the script",
           "followed": [task["job_id"]]}
    loop.work(task_id, f"Checking the result of attempt {review}" if review else "Writing the first version"
              if first else f"Reading the error of attempt {task['attempts'][-1]['n']}", "read")
    ran, reply, stop = False, {}, threading.Event()
    loop._turn_cancels[task_id] = stop               # ended at once when the job ends without a result
    try:
        prompt = _review_prompt(task, review) if review else _first_prompt(task) if first else _loop_prompt(task)
        ran = await assistant_continue._turn(rec, prompt, reply=reply,
                                             on_tool=lambda name, args: loop.tool_step(task_id, name, args),
                                             on_note=lambda text: loop.work(task_id, f"The assistant: {text}", "model"),
                                             cancel=stop, on_step=lambda text: loop.work(task_id, text),
                                             images=loop.review_images(task, review) if review else None)
    finally:                                         # this turn's request only: the turn may have queued the next
        loop._turn_cancels.pop(task_id, None)
        task = update(task_id, lambda t: t.pop("revise", None) if (t.get("revise") or {}).get("queued") == asked
                      else None)
    said = "\n\n".join(x for x in [reply.get("text") or ""] + reply.get("notes", []) if x.strip())
    if task is None:
        return
    job = loop.job_of(task)
    over = not loop.alive(task) and not (job and job["status"] == "succeeded") and task["status"] != "succeeded"
    if said and not over:
        loop.work(task_id, f"The assistant: {said}", "model")
    last = (task.get("attempts") or [{}])[-1]
    if over:                                         # its job is over: what it said reaches the user as a message
        if said:
            _say(task["chat_id"], said)
    elif not ran and task["status"] == "running":    # the model could not be run: a pause, not a spin
        loop._pause(task, "the assistant's model could not be run for its revision"
                    + (f" ({reply['error'][:200]})" if reply.get("error") else ""))
    elif task.get("replaced_by") != replaced:        # the model moved to another program: this job ends
        if said:
            _say(task["chat_id"], said)
        await loop.give_up(task_id, "it proposed a different program instead: a new task, waiting for your approval "
                                    "on its card below")
    elif (task.get("accepted") or {}).get("by") == "assistant":   # accepted in this turn: its reply is the outcome
        if review and len(task["proposals"]) == before:
            update(task_id, lambda t: t.__setitem__("budget", {**loop.budget(t),
                                                                "used_turns": loop.budget(t)["used_turns"] + 1}))
        update(task_id, lambda t: t["accepted"].__setitem__("checked_said", True))
        checked = loop.checked_text(task)            # what was checked, before the model's own words
        _say(task["chat_id"], loop.success_head(task, loop.PASSED["assistant"]) + (f"\n\n{checked}" if checked else "")
             + (f"\n\n{said}" if said else ""))
    elif last.get("outcome") == "passed" and last.get("in_turn") == "seen" and not task.get("candidate"):
        _say(task["chat_id"], said or "It worked.")  # the outcome, read in this turn
    elif len(task["proposals"]) == before and task["status"] == "running":
        loop.turn_spent(task_id)
    elif task["status"] == "awaiting":              # the card says what changes: it goes under the model's answer
        if said:
            _say(task["chat_id"], said)
        _post(task_id)


async def _checkin_turn(task_id: str) -> None:
    """A check-in on the running attempt that looks stuck: the model reads its state, log and stack and decides with
    keep_waiting or stop_attempt (neither: it keeps running). It counts as a revision of the budget."""
    from . import assistant_continue
    from . import assistant_script_loop as loop
    task = get(task_id)
    n, asked = task["revise"]["checkin"], task["revise"].get("queued")
    a = task["attempts"][n - 1] if 0 < n <= len(task.get("attempts") or []) else {}
    kept = a.get("kept_waiting")
    sig = loop._watch.get(task_id)
    if a.get("outcome") != "running" or not sig or sig.get("attempt") != n:
        update(task_id, lambda t: t.pop("revise", None) if (t.get("revise") or {}).get("queued") == asked else None)
        return                                       # it ended meanwhile: nothing to check
    loop.work(task_id, f"Checking in on attempt {n}: {loop.plain(sig)}", "read")
    stack = await loop.capture_stack(task_id, n)
    loop.work(task_id, f"Stack of attempt {n}", "stack", detail={"code": stack, "output": ""})
    rec = {"chat_id": task["chat_id"], "project_id": task["project_id"], "depth": 0, "max_steps": loop.TASK_ROUNDS,
           "note": "check on the running attempt", "followed": [task["job_id"]]}
    reply, stop = {}, threading.Event()
    loop._turn_cancels[task_id] = stop
    try:
        await assistant_continue._turn(rec, _checkin_prompt(task, n, sig, stack), reply=reply,
                                       on_tool=lambda name, args: loop.tool_step(task_id, name, args),
                                       on_note=lambda text: loop.work(task_id, f"The assistant: {text}", "model"),
                                       cancel=stop, on_step=lambda text: loop.work(task_id, text))
    finally:
        loop._turn_cancels.pop(task_id, None)
        task = update(task_id, lambda t: (t.pop("revise", None) if (t.get("revise") or {}).get("queued") == asked
                                          else None, t.__setitem__("budget", {**loop.budget(t), "used_turns":
                                                                              loop.budget(t)["used_turns"] + 1})))
    if task is not None and not (task["attempts"][n - 1].get("stop_requested")
                                 or task["attempts"][n - 1].get("kept_waiting") != kept):
        loop.work(task_id, f"Check-in on attempt {n}: no decision, so it keeps running", "step")


def _checkin_prompt(task: dict[str, Any], n: int, sig: dict, stack: str) -> str:
    from . import assistant_script_loop as loop
    tail = "\n".join(loop.error_tail(loop.job_of(task), n).splitlines()[-40:])
    return (f"[automatic: attempt {n} of your script task {task['id']} is still running: check on it] It has run "
            f"{loop._ago(sig['elapsed'])} of its time limit of {loop._ago(sig['limit'])}"
            + (f" (your estimate: {loop._ago(sig['expected'])})" if sig.get("expected") else " (no estimate given)")
            + f".\nIts state: {loop.plain(sig)}. Last output {loop._ago(sig['since'])} ago; CPU {sig['cpu_text']}; "
            f"its output folder holds {sig['files']} files ({sig['bytes']} bytes), {sig['new_files']} new since it "
            f"started.\nThe end of its log:\n```\n{tail or '(nothing)'}\n```\nIts stack now (all threads, most "
            f"recent call first):\n```\n{stack}\n```\nDecide with exactly one tool: keep_waiting(task_id "
            f"\"{task['id']}\", reason) when it makes progress or needs the time, or stop_attempt(task_id, reason) "
            "when it hangs or will not finish usefully; the job then waits for your next version. "
            f"({loop.budget_text(task)}.)")


def _first_prompt(task: dict[str, Any]) -> str:
    """The model's turn after the user approved a plan: write the first version, trying the uncertain parts. Its
    plan and declaration are in the model's context (its own proposal, or the server's state message)."""
    from . import assistant_script_loop as loop
    prop = task["proposals"][-1]
    decl = {k: v for k, v in prop["decl"].items() if k != "provenance"}
    expected = "\n".join(f"- {e['name']}: {'; '.join(e['lines'])}" for e in prop.get("expected") or [])
    return (f"[automatic: the user approved the plan of your script task {task['id']}] Write its script now, in its "
            f"job, following the plan and declaration you proposed.\n"
            f"Its inputs, as given:\n{_inputs_text(decl, prop['values'], prop['params'])}\n"
            f"Its expected results:\n{expected}\n"
            "Try the uncertain parts first with run_snippet (it reads what the script may read and writes a scratch "
            f"folder), then submit the whole script with propose_script and task_id \"{task['id']}\" and the same "
            f"declaration: it runs at once as attempt 1 ({loop.budget_text(task)}).")


def _review_prompt(task: dict[str, Any], n: int) -> str:
    """The review's material, around claims and evidence: the user's request verbatim, how the result will be
    judged, what it produced and met (and met only after failing it), its figures, then the protocol."""
    from . import assistant_script_loop as loop
    m = loop.review_material(task, n)
    expected = "\n".join(f"- {k}: {'; '.join(v)}" for k, v in m["expected_results"].items())
    produced = "\n".join(f"- {x}" for x in m["produced"]) or "- (no summary)"
    points = ("How the result will be judged (record a verdict for each):\n"
              + "\n".join(f"{k + 1}. {p}" for k, p in enumerate(m["acceptance"]))) if m["acceptance"] else (
        "No acceptance points were declared: first derive them from the request (one per deliverable, as the user "
        "would check it) and record each with check_result.")
    hax = "".join(f"\nIt recomputes {r['what']}, which hax reports in {r['reference']}: compare them; a mismatch must "
                  "be resolved by reading the hax source (read_hax_source) or the run's files before you explain it."
                  for r in m["reproduces"] or [])
    flags = ("\nMet only after an earlier attempt failed it:\n" + "\n".join(f"- {x}" for x in m["met_after_failing"])
             if m["met_after_failing"] else "")
    figures = "" if not m["figures"] else (
        f"\nIts figures ({', '.join(m['figures'])}) come with this message: look at each against the data."
        if m["vision"] else f"\nIts figures ({', '.join(m['figures'])}) cannot be shown to this model: check each "
        "through the data behind it with a snippet; the card says they were not looked at by a vision model.")
    return (f"[automatic: attempt {n} of your script task {task['id']} met every expectation] Before it is final, "
            f"judge it against what the user asked for, with evidence.\nWhat the user asked for (verbatim): "
            f"{m['request']}\n{points}{hax}\nWhat attempt {n} produced:\n{produced}\nIts expected results "
            f"(approved by the user; all met):\n{expected}{flags}{figures}\nIts output folder: {m['output_folder']}\n"
            + loop.REVIEW_NOTE.format(task_id=task["id"]) + f" ({loop.budget_text(task)}.)")


WRONG_EXPECTATION = ("If an expectation itself is wrong (what the data really holds contradicts it), do not bend the "
                     "output to it: tell the user with the numbers, and submit the corrected expectation as the next "
                     "version, which waits for one click on its card.")


def _loop_prompt(task: dict[str, Any]) -> str:
    """What is new for the model after a failed attempt: why it failed and its log (the code, declaration and
    inputs are in its context: its own proposal, or the server's state message)."""
    from . import assistant_script_loop as loop
    a = task["attempts"][-1]
    same = loop.same_errors(task)
    return (f"[automatic: attempt {a['n']} of your script task {task['id']} failed] It ran version {a['version']} "
            f"(revision {a['proposal']}) in the task's job {task['job_id']}"
            + (f": {'; '.join(a.get('reasons') or [])}" if a.get("reasons") else "")
            + f".\nThe end of its log:\n```\n{a.get('error') or '(no log)'}\n```\n"
            + (loop.STUCK_HINT.format(n=same) + "\n" if same >= loop.SAME_HINT else "")
            + (WRONG_EXPECTATION + "\n" if any(" expected " in r for r in a.get("reasons") or []) else "")
            + f"Fix it and submit it with propose_script and task_id \"{task['id']}\" (change_note: what you changed "
            f"and why, one sentence): it runs at once as the next attempt of the same job while its inputs, outputs "
            f"(kind and number), network, GPU and limits stay as the user approved ({loop.budget_text(task)}); "
            "rewriting the method is fine. A change to those waits for the user's click. If it cannot work, call "
            "give_up_script with the reason instead.")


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
    _change_followed(job_id, lambda old: rec)


def _change_followed(job_id: str, change) -> dict[str, Any] | None:
    """Replace ``job_id``'s record by ``change(current record or None)`` (None removes it) under the lock, in one
    read-modify-write; returns the record as it was."""
    settings.ensure_dirs()
    with _lock:
        data = _followed()
        old = data.get(job_id)
        new = change(dict(old) if old is not None else None)
        if new is None:
            data.pop(job_id, None)
        else:
            data[job_id] = new
        jsonfile.write(settings.data_dir / JOBS_FILE, data)
        return old


def follow(job: dict[str, Any], chat_id: str | None, loop: asyncio.AbstractEventLoop | None = None,
           depth: int = 0, in_turn: bool = False, then: str | None = None) -> None:
    """Tell ``chat_id`` how the custom job ``job`` (launched by the chat, not from a task card) ends: a failure
    lets the model propose a fix, a success lets it go on (``depth``: the launching turn's, bounded). With
    ``in_turn`` the launching tool reads the outcome itself first (wait_launched). Callable from the event loop
    or, with ``loop``, from a tool's thread."""
    if not chat_id or not custom_programs.is_custom(job.get("program")):
        return
    _set_followed(job["id"], {"chat_id": chat_id, "project_id": job.get("project_id"), "armed": _now(),
                              "depth": depth, "in_turn": "waiting" if in_turn else None,
                              **({"then": then.strip()} if (then or "").strip() else {})})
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
    rec = _change_followed(job_id, lambda old: None)  # taken: nobody else follows it up
    refresh_lines(job_id)
    if rec is None or job is None or rec.get("in_turn") == "waiting" or rec.get("in_turn") == "seen":
        return                                       # gone, or the launching turn read the outcome itself
    if job["status"] == "succeeded" and not job["program"].startswith(custom_programs.BUILTIN_PREFIX):
        _success_turn(rec["chat_id"], rec.get("project_id"), job, depth=int(rec.get("depth") or 0),
                      note=rec.get("then"))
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
          model: str | None = None, started: list | None = None, looks_only: bool = False) -> list:
    """propose_script, propose_command, accept_result, give_up_script and the other script tools; when scripts are
    off only list_custom_programs, script_tasks and the read-only looks (read_job, inspect_data, read_hax_source),
    which ``looks_only`` (a server's review turn) gives alone. None of them runs code without the user's click:
    after it, a next version inside the approved envelope runs in the task's one job."""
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

    def propose_script(ctx, declaration, code=None, inputs=None, params=None, task_id=None, project=None,
                       change_note=None, plan=None):
        return on_loop(propose(chat_id, where(project), declaration, code, inputs or {}, params or {}, task_id,
                               model, cancel=cancel, started=started, note=change_note, plan=plan))

    def accept_result(ctx, task_id, summary):
        from . import assistant_script_loop as script_loop
        task = get(task_id)
        if task is None or task.get("chat_id") != chat_id or not script_loop.is_loop(task):
            raise ValueError(f"there is no script task {task_id} in this chat")
        on_loop(script_loop.accept(task_id, "assistant", str(summary or "")))
        return {"status": "accepted", "task_id": task_id, "attempt": get(task_id)["accepted"]["attempt"],
                "note": "Its job finishes with this result. Tell the user what it produced, then go on with their "
                        "request."}

    def give_up_script(ctx, task_id, reason):
        from . import assistant_script_loop as script_loop
        task = get(task_id)
        if task is None or task.get("chat_id") != chat_id or not script_loop.alive(task):
            raise ValueError(f"there is no running script task {task_id} in this chat")
        on_loop(script_loop.give_up(task_id, str(reason or "no reason given")))
        return {"status": "given_up", "task_id": task_id, "note": "The task's job ends without a working version. "
                "Tell the user plainly why it cannot work and what would make it possible."}

    def propose_command(ctx, name, title, purpose, command, inputs=None, outputs=None, params=None, needs=None,
                        task_id=None, project=None, change_note=None):
        decl = {"name": name, "title": title, "description": purpose, "kind": "command",
                "inputs": [{k: v for k, v in i.items() if k != "path"} for i in inputs or []],
                "params": [{k: v for k, v in p.items() if k != "value"} for p in params or []],
                "outputs": outputs or [], "needs": needs}
        values = {i.get("name"): i.get("path") for i in inputs or [] if isinstance(i, dict)}
        chosen = {p.get("name"): p.get("value") for p in params or [] if isinstance(p, dict) and "value" in p}
        return on_loop(propose(chat_id, where(project), decl, command, values, chosen, task_id, model,
                               cancel=cancel, started=started, note=change_note))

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

    def inspect_data(ctx, path, purpose=None, project=None):
        from hax_assistant.custom import workbench
        from hax_assistant.custom.access import _hidden_in_home
        folder = projects.dir_for(where(project))
        invented([path])
        if not isinstance(path, str) or not os.path.isabs(path) or _hidden_in_home(path) or not os.path.exists(path):
            raise ValueError("give the absolute path of an existing file or folder of the user's data")
        if custom_programs.unregistered(folder, [path]):
            raise ValueError(custom_programs.NOT_REGISTERED.format(path=path))
        return workbench.inspect_data(path)

    def read_hax_source(ctx, pattern=None, path=None, start=None, end=None, glob=None, purpose=None):
        from hax_assistant.custom import workbench
        if pattern:
            return workbench.search_source(pattern, glob or "**/*.py")
        return workbench.read_source(path or "", start or 1, end)

    def mine(task_id):
        from . import assistant_script_loop as script_loop
        task = get(str(task_id))
        if task is None or task.get("chat_id") != chat_id or not script_loop.is_loop(task):
            raise ValueError(f"there is no script task {task_id} in this chat")
        return script_loop

    async def on_the_loop(f, *a, **k):                # chat and store writes happen on the event loop
        return f(*a, **k)

    def keep_waiting(ctx, task_id, reason):
        return on_loop(on_the_loop(mine(task_id).keep_waiting, str(task_id), str(reason or "")))

    def check_result(ctx, task_id, point, verdict, evidence=""):
        return on_loop(on_the_loop(mine(task_id).check_result, str(task_id), point, str(verdict or ""),
                                   str(evidence or "")))

    def stop_attempt(ctx, task_id, reason):
        on_loop(on_the_loop(mine(task_id).stop_attempt, str(task_id), str(reason or ""), by="assistant"))
        return {"status": "stopping", "note": "That attempt alone stops (it fails as stopped by you, the assistant); "
                                              "the job waits for your next version."}

    def attempt_status(ctx, task_id):
        return on_loop(mine(task_id).attempt_status(str(task_id)))

    def run_snippet(ctx, task_id, code, purpose):
        from hax_assistant.custom import snippet
        from . import assistant_script_loop as script_loop
        out = on_loop(script_loop.run_snippet(str(task_id), chat_id, code, str(purpose or "")))
        shown = snippet.pngs(out["scratch_folder"], [f["path"] for f in out.get("files_changed") or []])
        if shown and ctx is not None and getattr(ctx, "vision", False):       # as view_map shows its views
            ctx.scratch.setdefault("images", []).append((f"PNG files written by snippet {out['snippet']}: "
                                                         + ", ".join(n for n, _ in shown),
                                                         [("image/png", data) for _, data in shown]))
            out["images"] = f"{len(shown)} PNG file(s) follow in the next message"
        return out

    def read_job(ctx, job, log_lines=None):
        j = manager.get(job)
        if j is None and project_id:
            j = next((x for x in manager.list_for_project(project_id) if x.get("name") == job), None)
        if j is None:
            raise ValueError("not a job of the GUI (list_jobs shows the jobs)")
        k = max(1, min(int(log_lines or LOG_LINES), 1000))
        if not custom_programs.is_custom(j.get("program")):
            return {"job": j["id"], "program": j["program"], "status": j["status"], "run_folder": j.get("workdir"),
                    "log_tail": "\n".join(manager.tail(j["id"], k))[-LOG_BYTES:],
                    **({"note": NOT_YET} if j["status"] in ACTIVE else
                       {"note": "It did NOT work: never say it works."} if j["status"] != "succeeded" else {})}
        pkg = custom_programs._pkg()
        rec = pkg.read_results(j["workdir"]) or {}
        if rec.get("state") == "review":             # a task's candidate: its attempt's outputs and summary
            a = next((x for x in rec.get("attempts") or [] if x.get("n") == rec.get("candidate")), {})
            rec = {**rec, "outputs": a.get("outputs"), "summary": a.get("summary"),
                   "output_folder": f"{j['workdir']}/{a.get('output_dir')}"}
        attempts = [{x: a.get(x) for x in ("n", "version", "passed", "reasons", "summary", "review", "output_dir")}
                    for a in (rec.get("attempts") or [])[-10:]]
        return {"job": j["id"], "status": j["status"], "gpu": f"GPU {j['gpu']}" if j.get("gpu") else "none (CPU)",
                "run_folder": j.get("workdir"), "outputs": rec.get("outputs"),
                "log_tail": "\n".join(manager.tail(j["id"], k))[-LOG_BYTES:],
                "record": {x: rec.get(x) for x in ("state", "passed", "candidate", "refused", "crashed", "reasons")
                           if rec.get(x) is not None} | ({"attempts": attempts} if attempts else {}),
                **({"result_under_review": {"attempt": rec.get("candidate"), "summary": rec.get("summary"),
                                            "output_folder": rec.get("output_folder")}}
                   if rec.get("state") == "review" else {}),
                **({"note": NOT_YET} if j["status"] in ACTIVE else
                   {"note": "It did NOT work: never say it works."} if j["status"] != "succeeded" else {})}

    kinds = ", ".join(INPUT_TYPES)
    decl_schema = {"type": "object", "description": (
        "name (lower_case slug), title, description (what it does and its METHOD, in plain words), kind 'script', "
        f"inputs [{{name, type, required, help}}] with type one of {kinds}, params [{{name, type (integer, number, "
        "string, boolean, enum), default, choices, help}], outputs [{name, type (" + ", ".join(OUTPUT_TYPES)
        + ", folder for a set of files, or null), path (relative to the output folder; half_maps: a list of two; "
        "folder: a folder name), help, expect (the conditions its result must meet)}], needs {network, gpu, "
        "timeout_s, memory_mb, max_output_mb, max_files}")}
    task_arg = {"type": "string", "description": (
        "ONLY for the next version of the same program (same declaration name) while its task is open (its job "
        "runs or waits, its card waits, it is paused or saved unrun). A new request, even a follow-up of a script "
        "that worked, is a new task: omit it")}
    note_arg = {"type": "string", "description": "for a next version: what you changed and why, in one sentence"}
    purpose_arg = {"type": "string", "description": "what you want to find out, in a few words (shown to the user)"}
    proj = {"type": "string", "description": "the GUI project (name or id); omit for the chat's project"}
    looks = [
        Tool(spec("read_job", "A job of the GUI, by its id or name (never guess its paths): status, run folder, the "
                              "end of its log (log_lines, at most 1000) and, for a custom program, its output checks "
                              "and results record (attempts, why each failed, a refusal or crash). Read-only.",
                  {"job": {"type": "string", "description": "job id or name"},
                   "log_lines": {"type": "integer", "description": "how many last lines of its log (default 200)"}},
                  ["job"]), read_job),
        Tool(spec("inspect_data", "Facts about a data file or folder of the project: particle metadata (columns, "
                                  "rows, image box, pixel size), a map or mask (box, voxel, statistics, hard-masked), "
                                  "a .npy, a folder, text. Read-only.",
                  {"path": {"type": "string", "description": "absolute path"}, "purpose": purpose_arg,
                   "project": proj}, ["path"]), inspect_data),
        Tool(spec("read_hax_source", "How hax computes something, from its installed source: pattern searches it (a "
                                     "regex; glob narrows the files), path reads a file (e.g. utils/fsc.py) from line "
                                     "start to end; no argument lists the package. Read-only.",
                  {"pattern": {"type": "string"}, "glob": {"type": "string"}, "path": {"type": "string"},
                   "start": {"type": "integer"}, "end": {"type": "integer"}, "purpose": purpose_arg}, []),
             read_hax_source),
    ]
    if looks_only:
        return looks
    listing = looks + [
        Tool(spec("list_custom_programs", "The built-in metadata operations (split, filter, sample, merge particle "
                                          "sets), the saved tools and the project's approved custom programs: name, "
                                          "inputs, params, outputs. Prefer a built-in, then a saved tool, then a new "
                                          "script. Read-only.", {"project": proj}, []), list_custom_programs),
        Tool(spec("script_tasks", "This chat's script tasks as the server records them: id, title, status, revision, "
                                  "the attempts in its job, the budget left, and where each card is. Use it to answer "
                                  "whether a card waits for the user; a card that waits for approval and is no longer "
                                  "at the end of the chat is shown again there. Approves and runs nothing.", {}, []),
             script_tasks),
    ]
    if not enabled:
        return listing
    return [
        Tool(spec("propose_script", "Propose a Python script as a custom program of the project, for something hax "
                                    "cannot do. Without code, give a plan: the user approves the goal, inputs, "
                                    "outputs with their expected results, and limits, and you then write and test the "
                                    "code in the task's job. " + CONTRACT,
                  {"declaration": decl_schema, "code": {"type": "string", "description": "the whole script.py"},
                   "plan": {"type": "string", "description": "instead of code, for a new task: the method as a few "
                                                             "short lines"},
                   "inputs": {"type": "object", "description": "input name -> absolute path (two for half_maps)"},
                   "params": {"type": "object", "description": "param name -> value"},
                   "task_id": task_arg, "change_note": note_arg, "project": proj}, ["declaration"]),
             propose_script),
        Tool(spec("propose_command", "Propose one shell command line as a custom program (same approval card as "
                                     "propose_script). Use {input}, {param} and {output_path} placeholders.",
                  {"name": {"type": "string"}, "title": {"type": "string"},
                   "purpose": {"type": "string", "description": "what it does and how, in plain words"},
                   "command": {"type": "string"},
                   "inputs": {"type": "array", "items": {"type": "object"},
                              "description": "[{name, type, path, help}]: what it reads"},
                   "outputs": {"type": "array", "items": {"type": "object"},
                               "description": "[{name, type or null, path, help, expect}]: expect as for "
                                              "propose_script"},
                   "params": {"type": "array", "items": {"type": "object"},
                              "description": "[{name, type, value, help}]"},
                   "needs": {"type": "object"}, "task_id": task_arg, "change_note": note_arg, "project": proj},
                  ["name", "title", "purpose", "command"]), propose_command),
        Tool(spec("accept_result", "Accept the result of a script task's attempt that met every expectation and "
                                   "waits for your review, once every acceptance point has a verdict (check_result) "
                                   "and none is not met: its job finishes with it. summary: what it produced, in one "
                                   "sentence (shown to the user after what was checked). If the result is not right, "
                                   "submit a fixed version with propose_script instead.",
                  {"task_id": {"type": "string"}, "summary": {"type": "string", "description": "one sentence"}},
                  ["task_id", "summary"]), accept_result),
        Tool(spec("give_up_script", "End a script task's job without a working version, with the reason (when it "
                                    "cannot work: wrong data, a missing dependency, an impossible request). The user "
                                    "sees it on the card. Use it instead of answering without a next version.",
                  {"task_id": {"type": "string"}, "reason": {"type": "string", "description": "why, plainly"}},
                  ["task_id", "reason"]), give_up_script),
        Tool(spec("attempt_status", "How the running attempt of a script task is doing: its state (working, busy "
                                    "and silent, idle, long), seconds since its last output, CPU use, files written, "
                                    "the end of its log and its stack now. Read-only.",
                  {"task_id": {"type": "string"}}, ["task_id"]), attempt_status),
        Tool(spec("check_result", "In a review: your verdict on one acceptance point of the result (its number or "
                                  "its words), with the evidence you looked at in this review: met and not_met cite "
                                  "it (\"snippet 4: ...\", inspect_data, read_hax_source, read_job, "
                                  "view_map, a figure shown); cannot_tell says why.",
                  {"task_id": {"type": "string"}, "point": {"type": "string"},
                   "verdict": {"type": "string", "enum": ["met", "not_met", "cannot_tell"]},
                   "evidence": {"type": "string", "description": "what you looked at and what it showed"}},
                  ["task_id", "point", "verdict", "evidence"]), check_result),
        Tool(spec("keep_waiting", "At a check-in: let the running attempt go on (it makes progress or needs the time).",
                  {"task_id": {"type": "string"}, "reason": {"type": "string", "description": "why, in a sentence"}},
                  ["task_id", "reason"]), keep_waiting),
        Tool(spec("stop_attempt", "Stop the running attempt of a script task alone (it hangs, or will not finish "
                                  "usefully): it fails as stopped, and its job waits for your next version.",
                  {"task_id": {"type": "string"}, "reason": {"type": "string", "description": "why, in a sentence"}},
                  ["task_id", "reason"]), stop_attempt),
        Tool(spec("run_snippet", "Run a few lines of Python for an APPROVED script task of this chat, to try "
                                 "something before or while writing its script: it reads what the task's script may "
                                 "read (and the outputs of its attempts), writes only the task's scratch folder (kept "
                                 "between snippets; its working folder), has no network and no GPU, and stops after "
                                 "two minutes. Returns its exit code, the end of its output and the files it wrote. "
                                 "It counts in the task's run time; scratch is never an output. Its result stays in "
                                 "your context, so running the same check again is never needed (the same code is "
                                 "not run twice).",
                  {"task_id": {"type": "string"}, "code": {"type": "string", "description": "Python code"},
                   "purpose": purpose_arg}, ["task_id", "code", "purpose"]), run_snippet),
    ] + listing


def _cards_of(msgs: list, task_id: str) -> list:
    return [m for m in msgs if isinstance(m, dict) and m.get("posted") == "script"
            and (m.get("script") or {}).get("task_id") == task_id]


async def chat_tasks(chat_id: str | None) -> dict[str, Any]:
    """The chat's script tasks from the server's records. A task waiting for the user's click whose card is not the
    last message gets its card again at the end, and a task with more than one card message is repaired (one live
    card, the others stubs). Nothing is approved or run."""
    from . import assistant_script_loop as script_loop
    ids = [t["id"] for t in sorted((t for t in _load().values() if chat_id and t.get("chat_id") == chat_id),
                                   key=lambda t: t.get("created") or "")[-20:]]
    out = []
    for tid in ids:
        t = get(tid)
        msgs = (chat_store.manager.get(chat_id) or {}).get("messages") or []
        cards = _cards_of(msgs, tid)
        at_end = bool(t.get("mid")) and _at_end(msgs, t["mid"], (t.get("work") or {}).get("mid"))
        card = "at the end of the chat" if at_end else "above in the chat"
        if (t["status"] == "awaiting" and not at_end) or [m["id"] for m in cards] != ([t.get("mid")] if t.get("mid")
                                                                                       else []):
            _post(tid)
            card = "posted again at the end of the chat"
        last = t["proposals"][-1] if t["proposals"] else {}
        saved = [{"revision": p["n"], "program": p.get("program"), "version": p.get("version")}
                 for p in t["proposals"] if p.get("state") == "approved" and p.get("program")]
        out.append({"task_id": tid, "title": (last.get("decl") or {}).get("title"),
                    "program": (last.get("decl") or {}).get("name"), "status": t["status"],
                    "revision": len(t["proposals"]), "card": card,
                    **({"job_id": t.get("job_id"), "attempts": [
                        {"attempt": a["n"], "version": a["version"], "outcome": a["outcome"],
                         "why": "; ".join(a.get("reasons") or [])[:300]} for a in t.get("attempts") or []],
                        "budget": script_loop.budget_text(t)} if script_loop.is_loop(t) else
                       {"runs": [{"attempt": p.get("attempt"), "job_id": p["job_id"],
                                  "status": (manager.get(p["job_id"]) or {}).get("status") or p.get("run")}
                                 for p in t["proposals"] if p.get("job_id")]}),
                    **({"stored_versions": saved} if saved else {}),
                    **({"waits_for": f"the user's click on its card (revision {len(t['proposals'])})"}
                       if t["status"] == "awaiting" else {}),
                    **({"result_waiting_for_review": {"attempt": t["candidate"],
                                                      "produced": t["attempts"][t["candidate"] - 1].get("summary")}}
                       if t.get("candidate") and not t.get("accepted") else {}),
                    **({"to_change_it": "propose a revision with this task_id: the saved version stays, the "
                                        "revision is a new version the user approves on the card at the end"}
                       if t["status"] == "saved" and not t.get("replaced_by") else {}),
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
    running = job is None or job["status"] in ACTIVE         # still running: _follow_job follows it up
    _change_followed(job_id, lambda rec: None if rec is None else {**rec, "in_turn": None if running else "seen"})
    if running:
        return {"status": "still_running", "job_id": job_id, "note": NOT_YET}
    if job["status"] == "succeeded":
        return {"status": "succeeded", "job_id": job_id, "outputs": _checks(job),
                "note": "It worked: say what it produced, then go on with the user's request."}
    return {"status": job["status"], "job_id": job_id, "log_tail": log_tail(job)[-4000:],
            "note": "It did NOT work: never say it works. Read the log; a fixed script is a new proposal "
                    "(propose_script without task_id), which the user approves on its card."}


def _success_turn(chat_id: str | None, project_id: str | None, job: dict[str, Any], depth: int,
                  head: str | None = None, note: str | None = None) -> None:
    """The model hears that a run it was following worked and goes on with the user's request (bounded); ``head``:
    the server's line that opens its message (how a script task's result was accepted), said alone without a model."""
    from . import assistant_continue
    if not chat_id or chat_store.manager.get(chat_id) is None:
        return
    try:
        from . import assistant as bridge
        free = bridge.tier() == "free"
    except Exception:  # noqa: BLE001 - no model: the job line says it worked
        free = False
    if not free:
        if head:
            _say(chat_id, head)
        return
    if depth >= assistant_continue.MAX_CHAIN:
        _say(chat_id, f"Job “{job.get('name') or job['program']}” worked. The assistant went on by itself "
                      f"{assistant_continue.MAX_CHAIN} times in a row, so the next step waits for you.")
        return
    prompt = (f"[automatic: a run you were following has succeeded] The job {job['id']} of {job['program']} "
              f"(“{job.get('name')}”) succeeded. Its output checks: {json.dumps(_checks(job))}.\nSay briefly what it "
              "produced and go on with the user's request above if something is left to do; do not run it again."
              + (f"\nYour note for this moment: {note}" if note else ""))
    rec = {"chat_id": chat_id, "project_id": project_id, "depth": depth, "note": "go on after the run",
           "followed": [job["id"]], **({"head": head} if head else {})}
    from . import assistant_monitor
    assistant_monitor.when_free(chat_id, lambda: _spawn(assistant_continue._turn(rec, prompt), chat_id,
                                                        "going on after a run"))


def _lines_all() -> dict[str, Any]:
    data = jsonfile.read(settings.data_dir / LINES_FILE, {})
    return data if isinstance(data, dict) else {}


def _loop_task_of(job_id: str) -> dict[str, Any] | None:
    return next((t for t in _load().values() if t.get("loop") and t.get("job_id") == job_id), None)


def _line_text(job: dict[str, Any], attempt: int | None = None) -> str:
    """The job's state now; for a task's one job, what its attempt ``attempt`` did (each line says one attempt)."""
    name, st = job.get("name") or job["program"], job.get("status")
    task = _loop_task_of(job["id"]) if attempt else None
    a = (task.get("attempts") or [])[attempt - 1] if task and 0 < attempt <= len(task.get("attempts") or []) else None
    if a is not None and not (a["outcome"] == "passed" and st == "succeeded"):
        state = {"running": f"attempt {attempt} is running — its result will be posted here",
                 "passed": f"attempt {attempt} passed"}.get(
            a["outcome"], f"attempt {attempt} failed — " + ("the assistant is fixing it in this job"
                                                            if st in ACTIVE and task["status"] == "running"
                                                            else "see the card"))
    elif st in ACTIVE:
        state = "still running — its result will be posted here"
    elif st == "succeeded":
        made = _outputs_text(_checks(job))
        state = f"succeeded: {made}" if made else "succeeded"
    elif st == "failed":
        state = "failed — see " + ("the card" if any(t.get("job_id") == job["id"] or any(
            p.get("job_id") == job["id"] for p in t.get("proposals", [])) for t in _load().values())
            else "its log on the job page")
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
    task = _loop_task_of(job_id)
    if task and (task.get("work") or {}).get("mid"):
        return                                       # the task's working block says what its job does
    attempt = len(task.get("attempts") or []) if task else None      # a task's job: its latest attempt, for good
    if chat_store.manager.post(chat_id, {"role": "assistant", "content": _line_text(job, attempt),
                                         "posted": "job_status", "id": mid, "job_id": job_id, "after": after}) is None:
        return
    events.publish({"kind": "chat", "chat_id": chat_id})
    if job["status"] in ACTIVE:
        with _lock:
            data = _lines_all()
            data.setdefault(job_id, []).append([chat_id, mid] + ([attempt] if attempt else []))
            jsonfile.write(settings.data_dir / LINES_FILE, data)


def refresh_lines(job_id: str) -> None:
    """Rewrite the chat lines of ``job_id`` from its state now (called when it ends)."""
    job = manager.get(job_id)
    with _lock:
        data = _lines_all()
        entries = data.pop(job_id, []) if job is None or job["status"] not in ACTIVE else data.get(job_id, [])
        jsonfile.write(settings.data_dir / LINES_FILE, data)
    for entry in entries:
        chat_id, mid, attempt = entry[0], entry[1], (entry[2] if len(entry) > 2 else None)
        if job is not None and chat_store.manager.patch_posted(chat_id, mid, content=_line_text(job, attempt)) \
                is not None:
            events.publish({"kind": "chat", "chat_id": chat_id})


NO_CARD = ("No script card was created in this turn, so nothing waits for your approval and nothing ran from one: "
           "the reply above is mistaken about that.")
_CLAIM = re.compile(r"\b(approve|approval|click)\b[^.\n]{0,80}\bcard\b|\bcard\b[^.\n]{0,80}\b(waits?|waiting|is below|"
                    r"below|at the end|is ready|asks)\b|\bwaiting for your (approval|click)\b", re.I)
_DENY = re.compile(r"\b(no|not|nothing|never|without|none)\b|n't\b", re.I)


def claims_a_card(text: str) -> bool:
    """Whether a reply says a card or an approval waits for the user (a sentence that denies it does not count)."""
    return any(_CLAIM.search(s) and not _DENY.search(s) for s in re.split(r"(?<=[.!?\n])\s+", text or ""))


def alive_task(chat_id: str | None) -> str | None:
    """The newest task of the chat whose job is alive (a turn may work on it), or None."""
    from . import assistant_script_loop as loop
    found = sorted((t for t in _load().values() if chat_id and t.get("chat_id") == chat_id and loop.is_loop(t)
                    and t.get("job_id")), key=lambda t: t.get("created") or "")
    return next((t["id"] for t in reversed(found) if loop.alive(t)), None)


def after_turn(chat_id: str | None, started: list | None, followed: list | None = None,
               reply: str | None = None) -> None:
    """When a chat turn ends: a server line for each run it started (else for the run it followed), and the
    failures the model read in the turn but did not resubmit are closed with a line (no new turn). A ``reply``
    that says a card waits when none of the chat's tasks waits for a click gets a line saying so."""
    if not chat_id:
        return
    if reply and claims_a_card(reply) and not any(
            t.get("chat_id") == chat_id and t.get("status") in ("awaiting", "paused") and t.get("mid")
            for t in _load().values()):
        _say(chat_id, NO_CARD)
    from . import assistant_script_loop as loop
    if reply is not None:                            # a result the model accepted in this turn: what it checked
        for t in _load().values():
            acc = t.get("accepted") or {}
            if t.get("chat_id") == chat_id and acc.get("by") == "assistant" and not acc.get("checked_said"):
                update(t["id"], lambda x: x["accepted"].__setitem__("checked_said", True))
                if loop.checked_text(t):
                    _say(chat_id, loop.checked_text(t))
    latest: dict[str, str] = {}                      # one line per task (its latest run), one per other job
    for job_id in started or followed or []:
        task = next((t for t in _load().values() if any(p.get("job_id") == job_id for p in t.get("proposals", []))),
                    None)
        latest[task["id"] if task else job_id] = job_id
    for job_id in latest.values():
        post_line(chat_id, job_id)
    for found in _load().values():                   # a task's job: an attempt read in the turn and not fixed there
        if found.get("chat_id") != chat_id or not loop.is_loop(found) or not found.get("attempts"):
            continue
        closed: dict[str, Any] = {}

        def close_attempt(t: dict[str, Any]) -> None:
            a = t["attempts"][-1]
            undecided = a["outcome"] == "passed" and t.get("candidate") == a["n"] and not t.get("accepted")
            if (a["outcome"] == "failed" or undecided) and a.get("in_turn") == "seen" and not a.get("closed"):
                a["closed"] = True
                closed["yes"] = True
        update(found["id"], close_attempt)
        if closed:
            loop.next_step(found["id"])
    for found in _load().values():
        if (found.get("chat_id") != chat_id or found.get("status") != "failed" or not found.get("proposals")
                or loop.is_loop(found)):
            continue
        closed: dict[str, Any] = {}

        def close(t: dict[str, Any]) -> None:         # at most once, whoever else writes the task meanwhile
            prop = t["proposals"][-1]
            if (t["status"] == "failed" and prop.get("in_turn") == "seen" and prop.get("job_id")
                    and not prop.get("closed")):
                prop["closed"] = True
                closed.update(job=prop["job_id"], attempt=prop.get("attempt") or 1)
        task = update(found["id"], close)
        job = manager.get(closed["job"]) if closed else None
        if job is not None:
            _after_failure(task, job, closed["attempt"], seen=True)
