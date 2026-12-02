"""A script task's one job: after the user's approval the task has ONE GUI job, whose launcher
(``hax_assistant.custom.run --task_loop``) runs attempt after attempt until one passes.

The user's click approves the ENVELOPE (``declaration.envelope``: the program and its goal, the inputs with their
paths, the outputs in kind and number, network, GPU and limits) and the budget of that approval (run time of all
attempts and revisions, from the settings). Any later version inside the envelope is stored, approved as such
(``click: False``) and announced to the job through ``<job>/control/next.json``; the launcher checks it again
before running it. A version outside the envelope pauses the loop with the card at the end of the chat; the user's
click continues the same job. The loop ends when an attempt passes (the job succeeds), the budget is used (paused:
the user may resume it), the model gives up (explicitly, or by submitting the same code again), the user stops or
rejects it, or nobody answers in time (the job fails). A loop that makes no progress pauses as stuck (the same error
again and again, code it already ran, revision turns that bring no version). Nothing here deletes or moves a file.

The task's working block, one posted message in its chat where the loop started, says what is happening: steps the
server writes from what really happened (attempts, errors, the model's tool calls and words in its revision turns,
versions, pauses), changed in place and frozen when the job ends.

An attempt passes when its outputs meet the expectations fixed at approval (hax_assistant.custom.expect). In the
free tier the job is launched with --task-review: a passing attempt is a candidate, and the model checks it against
the user's request in a review turn (or in the turn that waited for it) and ends with accept_result or a next
version; after REVIEW_REJECTS rejected results, a used budget or no model, the task pauses with the candidate kept
and the user may accept it on the card."""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import json
import os
import re
import stat
import threading
import time
import uuid
from typing import Any

from . import custom_programs, events, projects, settings_store
from . import chats as chat_store
from .jobs import ACTIVE, manager

CONTROL, NEXT = "control", "next.json"
JOB_WAIT_S = 1800                   # the job's launcher waits this long for a next version or a "keep waiting"
HEARTBEAT_S = 300                   # a "keep waiting" to the job while a revision or the user's click is due
WAIT_FOR_MODEL_S = 3600             # a failed attempt with no new version and nobody revising: the job ends
WAIT_FOR_USER_S = 6 * 3600          # a pause for the user's click (envelope, budget): the job ends after it
DIFF_LINES, DIFF_CHARS, ERROR_CHARS = 200, 8000, 4000
SAME_HINT, SAME_STUCK, IDLE_STUCK = 3, 5, 3     # the same error n times: a hint, a pause; turns without a version
REVIEW, REVIEW_REJECTS = True, 3                # a passing attempt is reviewed (free tier); results it may reject
SNIPPETS = 60                                   # snippets per approval (their scratch: the task's output limit)
SNIPPET_FAIL_HINT = 3                           # failing snippets in a row: the tool result says to change approach
SNIPPET_FAIL_TEXT = ("{n} snippets in a row failed: read the error above, simplify the snippet, or look at the data "
                     "with inspect_data instead of guessing.")
SNIPPET_AGAIN_TEXT = ("You already have this answer: snippet {k} ran exactly this code, and its result is above in "
                      "your context (and here). It is not run again: move on (write the version, or try something "
                      "different).")
TASK_ROUNDS = 60                                # tool rounds of a turn that works on an approved task (else 16)
# a running attempt, watched: measured every WATCH_S; "silent" after SILENT_S with nothing new; idle under IDLE_CPU;
# "long" past LONG_FACTOR x the model's estimate (WORKING_LONG x while it still writes); check-ins at CHECKS seconds,
# then every CHECK_EVERY; a stack has STACK_WAIT_S to reach the log
WATCH_S, SILENT_S, IDLE_CPU, LONG_FACTOR, WORKING_LONG = 5.0, 60.0, 0.05, 2.0, 3.0
CHECKS, CHECK_EVERY, STACK_WAIT_S, SAVE_S, SNIPPET_TICK_S = (120.0, 300.0, 900.0), 900.0, 4.0, 15.0, 3.0
_watch: dict[str, dict] = {}                    # task id -> what was last measured of its running attempt
_dumped: dict[str, int] = {}                    # task id -> log bytes written by stack dumps (not the script's output)
_snippet_live: dict[str, tuple] = {}            # task id -> (snippet number, start, its stop Event)
WORK_STEPS, STEP_CHARS = 200, 1000              # the working block keeps this many steps, each this long
STUCK_HINT = ("The same error {n} times in a row: the fixes are not addressing its cause. Re-read the inputs and the "
              "declaration, try a different approach, or give up with the reason (give_up_script).")
_EXC = re.compile(r"\b[A-Za-z_][\w.]*(Error|Exception|Exit|Interrupt|Fault)\b")
_followers: set[str] = set()
_control_lock = threading.Lock()


def _scripts():
    from . import assistant_scripts
    return assistant_scripts


def is_loop(task: dict[str, Any] | None) -> bool:
    return bool(task and task.get("loop"))


def job_of(task: dict[str, Any]) -> dict[str, Any] | None:
    return manager.get(task["job_id"]) if task.get("job_id") else None


def alive(task: dict[str, Any]) -> bool:
    job = job_of(task) if is_loop(task) else None
    return bool(job and job["status"] in ACTIVE)


def record(job: dict[str, Any] | None) -> dict[str, Any]:
    pkg = custom_programs._pkg()
    return (pkg.read_results(job["workdir"]) or {}) if pkg and job and job.get("workdir") else {}


def envelope_of(task: dict[str, Any], prop: dict[str, Any]) -> dict[str, Any]:
    from hax_assistant.custom import declaration as dl
    return dl.envelope(prop["decl"], prop["values"], prop["network"], task.get("gpu"))


def _diff(old: str, new: str, n_old: int, n_new: int) -> str:
    lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(), f"revision {n_old}", f"revision {n_new}",
                                      lineterm=""))
    text = "\n".join(lines[:DIFF_LINES]) + ("\n… (diff cut)" if len(lines) > DIFF_LINES else "")
    return text[:DIFF_CHARS]


def error_tail(job: dict[str, Any] | None, n: int) -> str:
    """The end of attempt ``n``'s section of the job log."""
    if job is None:
        return ""
    lines = manager.tail(job["id"], _scripts().LOG_LINES * 3)
    start = max((i for i, ln in enumerate(lines) if f"── attempt {n}:" in ln), default=0)
    return "\n".join(lines[start:])[-ERROR_CHARS:]


def budget(task: dict[str, Any]) -> dict[str, Any]:
    b = task.get("budget") or {}
    return {"run_s": b.get("run_s", 1800), "turns": b.get("turns", 40), "used_s": b.get("used_s", 0.0),
            "used_turns": b.get("used_turns", 0)}


def budget_text(task: dict[str, Any]) -> str:
    """Used and left, said so (a bare "29.6 of 30" was read as nearly used up)."""
    b = budget(task)
    return (f"{b['used_s'] / 60:.1f} of {b['run_s'] / 60:g} min of run time used, "
            f"{max(0.0, b['run_s'] - b['used_s']) / 60:.1f} min left; {b['used_turns']} of {b['turns']} revisions "
            f"used, {max(0, b['turns'] - b['used_turns'])} left")


def shorten(text: Any, limit: int = 2000) -> str:
    """Model text the server keeps shorter: whole, or cut at the end of a sentence (else of a word) with "…"."""
    text = " ".join(str(text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit - 2]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "), cut.rfind("; "))
    return (cut[:end + 1] if end > limit // 2 else cut[:cut.rfind(" ")] if " " in cut else cut) + " …"


def budget_used(task: dict[str, Any]) -> str | None:
    b = budget(task)
    if b["used_s"] >= b["run_s"]:
        return f"the {b['run_s'] / 60:g} minutes of run time of this approval are used"
    if b["used_turns"] >= b["turns"]:
        return f"the {b['turns']} revisions of this approval are used"
    return None


def _fresh_budget() -> dict[str, Any]:
    s = settings_store.scripts()
    return {"run_s": 60 * s["scripts_budget_minutes"], "turns": s["scripts_budget_turns"], "used_s": 0.0,
            "used_turns": 0}


# ── stuck: the same error, again and again ──────────────────────────────────
def error_line(error: str) -> str:
    """The last exception line of an attempt's log section (else its last line that is not the launcher's)."""
    lines = [ln.strip() for ln in (error or "").splitlines() if ln.strip() and "[custom]" not in ln]
    return next((ln for ln in reversed(lines) if _EXC.search(ln)), lines[-1] if lines else "")


def signature(reasons: list, error: str, workdir: str | None) -> str:
    """A failed attempt's error, comparable across attempts: its reasons and last exception line, with the paths
    under the job folder, hex addresses and numbers (line numbers too) normalised."""
    text = " | ".join(reasons) + " || " + error_line(error)
    if workdir:
        text = re.sub(re.escape(workdir.rstrip("/")) + r"[^\s'\"),:]*", "<job path>", text)
    return re.sub(r"\d+", "#", re.sub(r"0x[0-9a-fA-F]+", "0x#", text))


def same_errors(task: dict[str, Any]) -> int:
    """How many attempts in a row, up to the last one and since the last resume, failed with the same error."""
    tail = (task.get("attempts") or [])[int(task.get("stuck_from") or 0):]
    k = 0
    for a in reversed(tail):
        if a["outcome"] != "failed" or a.get("sig") is None or a.get("sig") != tail[-1].get("sig"):
            break
        k += 1
    return k


def _first_why(a: dict[str, Any]) -> str:
    """Why an attempt failed, in one line: its first reason and its last meaningful error line."""
    why = (a.get("reasons") or [None])[0] or (f"exit code {a['returncode']}" if a.get("returncode") else "")
    line = error_line(a.get("error") or "")
    return " — ".join(x for x in (why, line) if x) or "no error message"


# ── the working block in the chat ────────────────────────────────────────────
def _title(task: dict[str, Any]) -> str:
    return task["proposals"][-1]["decl"]["title"] if task.get("proposals") else "the script"


def work_line(task: dict[str, Any]) -> str:
    """The block's one line: live while the job works, then how it ended."""
    w, att = task.get("work") or {}, task.get("attempts") or []
    n = len(att)
    if w.get("ended"):
        secs = max(0.0, (w.get("ended_at") or 0) - (w.get("started") or 0))
        took = f"{secs:.0f} s" if secs < 60 else f"{secs / 60:.0f} min"
        return f"Worked {took} · {n} attempt{'s' if n != 1 else ''} · {w['ended']}"
    title, st, last = _title(task), task.get("status"), att[-1] if att else None
    if st == "paused":
        why = next((s["text"] for s in reversed(w.get("steps") or []) if s.get("kind") == "pause"), "Paused")
        head = f"{why} ({title})"
    elif st == "awaiting":
        head = f"{title}: waiting for your click on its card"
    elif task.get("id") in _snippet_live:
        k, t0, _ = _snippet_live[task["id"]]
        head = f"Working on {title}: snippet {k} running, {_ago(time.monotonic() - t0)}"
    elif last is None:
        head = f"Working on {title}: writing the code…"
    elif last["outcome"] == "running" and last.get("watch"):
        wch = last["watch"]
        head = (f"Working on {title}: attempt {last['n']} running {_ago(wch['elapsed'])} · last output "
                f"{_ago(wch['since'])} ago · CPU {wch.get('cpu_text', 'unknown')} · {wch['new_files']} new files"
                + (f" · {wch['state']}" if wch["state"] != "working" else ""))
    elif last["outcome"] == "running":
        head = f"Working on {title}: attempt {last['n']} running…"
    elif last["outcome"] == "passed":
        head = f"Working on {title}: attempt {last['n']} passed, finishing…"
    else:
        head = f"Working on {title}: fixing attempt {last['n']}…"
    failed, same, b = sum(1 for a in att if a["outcome"] == "failed"), same_errors(task), budget(task)
    return " · ".join([head] + ([f"{failed} failed"] if failed else [])
                      + ([f"same error {same} times"] if same >= SAME_HINT else [])
                      + [f"{b['used_s'] / 60:.1f} of {b['run_s'] / 60:g} min used"])


def tool_text(name: str, args: dict[str, Any]) -> str:
    """A tool call as a step: its name and a short summary of its arguments."""
    parts = []
    for k, v in (args or {}).items():
        if k == "code":
            parts.append(f"code: {len(str(v).splitlines())} lines")
        elif k == "declaration" and isinstance(v, dict):
            parts.append(f"declaration: {v.get('name')}")
        elif isinstance(v, (dict, list)):
            parts.append(f"{k}: {len(v)} item{'s' if len(v) != 1 else ''}")
        else:
            s = " ".join(str(v).split())
            parts.append(f"{k}: {s[:60] + '…' if len(s) > 60 else s}")
    return f"Used {name}" + (f" ({', '.join(parts)})" if parts else "")


def tool_step(task_id: str, name: str, args: dict[str, Any]) -> None:
    """A tool call of a turn working on the task, as a step (a snippet writes its own, with its code and output);
    while a result is under review, what it looks at is what a verdict's evidence may cite."""
    if name != "run_snippet":
        work(task_id, tool_text(name, args), "tool")
    if name in LOOK_TOOLS:
        looked(task_id, {"kind": name, "what": shorten(" ".join(str(v) for v in (args or {}).values()), 200)})


def add_step(w: dict[str, Any], text: str, kind: str = "step", detail: dict | None = None) -> None:
    """One step into a working block's record ``w``; beyond WORK_STEPS the oldest are counted, not kept."""
    w["steps"].append({"at": time.strftime("%H:%M:%S"), "kind": kind, "text": shorten(text, STEP_CHARS),
                       **({"detail": detail} if detail else {})})
    extra = len(w["steps"]) - WORK_STEPS
    if extra > 0:
        del w["steps"][:extra]
        w["earlier"] = int(w.get("earlier") or 0) + extra


def show_block(cid: str, mid: str | None, msg: dict[str, Any]) -> str | None:
    """A working block (``msg``: content and work) changed in place, or first posted at the end of the chat; its
    message id, None when the chat is gone."""
    if mid:
        return mid if chat_store.manager.patch_posted(cid, mid, **msg) is not None else None
    mid = uuid.uuid4().hex[:12]
    msgs = (chat_store.manager.get(cid) or {}).get("messages") or []
    if chat_store.manager.post(cid, {"role": "assistant", "posted": "work", "id": mid,
                                     "after": _scripts()._end_after(msgs), **msg}) is None:
        return None
    return mid


def work(task_id: str, text: str | None = None, kind: str = "step", detail: dict | None = None,
         after_end: bool = False) -> None:
    """Add a step to the task's working block (``text``: what really happened, written here) and show the block:
    posted once, right under the task's card, then changed in place; it moves only with the card, which re-posts
    it under itself when the card comes to the end of the chat."""
    S = _scripts()
    with S._card_lock:
        def add(t: dict[str, Any]) -> None:
            w = t.setdefault("work", {"started": time.time(), "steps": [], "earlier": 0})
            # an ended block takes no new step, but the words closing a success
            if text and (not w.get("ended") or after_end or t.get("status") == "succeeded"):
                add_step(w, text, kind, detail)
        task = S.update(task_id, add)
        if task is None or not task.get("chat_id"):
            return
        cid, w, line = task["chat_id"], task["work"], work_line(task)
        ended = bool(w.get("ended"))
        msg = {"content": f"{_title(task)}: {line}" if ended else line, "work": {     # content: what the model reads
            "task_id": task_id, "line": line, "state": "ended" if ended else task["status"],
            "steps": w["steps"], "earlier": int(w.get("earlier") or 0),
            "stoppable": not ended and task["status"] in ("running", "paused", "awaiting"),
            "attempt_running": not ended and bool(task.get("attempts"))
            and task["attempts"][-1]["outcome"] == "running",
            "snippet_running": task_id in _snippet_live}}
        mid = show_block(cid, w.get("mid"), msg)
        if mid is None:
            return                                      # the chat is gone
        if not w.get("mid"):
            S.update(task_id, lambda t: t["work"].__setitem__("mid", mid))
            msgs = (chat_store.manager.get(cid) or {}).get("messages") or []
            if task.get("mid") and not S._at_end(msgs, task["mid"], mid):
                S._post(task_id)                        # its card comes down: the card, then this block, last
    events.publish({"kind": "chat", "chat_id": cid})


# ── the control file (the GUI's side) ────────────────────────────────────────
def _send(task_id: str, version: int | None = None, stop: str | None = None, wait: bool = False,
          accept: int | None = None, by: str | None = None, stack: bool = False, abort: int | None = None,
          reason: str = "") -> None:
    """Update the job's control state and write it atomically to ``<job>/control/next.json`` (never through a link).
    The state is cumulative — the latest version announced, a stop, a sequence raised by every call (a "keep
    waiting") — and written under one lock, so a heartbeat can never hide a version or a stop."""
    S = _scripts()
    with _control_lock:
        def change(t: dict[str, Any]) -> None:
            c = dict(t.get("control") or {})
            c["seq"] = int(c.get("seq") or 0) + 1
            if version is not None:
                c["version"] = version
            if stop is not None and not c.get("stop"):
                c["stop"] = stop
            if accept is not None:                    # honoured by the launcher only for its candidate
                c.update(accept=accept, accept_by=by, accept_seq=c["seq"])
            if stack:                                 # the running attempt prints its stack into the log
                c["stack_seq"] = int(c.get("stack_seq") or 0) + 1
            if abort is not None:                     # honoured only for the attempt running now
                c.update(abort=abort, abort_seq=c["seq"], abort_reason=reason[:500], abort_by=by)
            t["control"] = c
        task = S.update(task_id, change)
        job = job_of(task)
        if job is None or not job.get("workdir"):
            return
        control = os.path.join(job["workdir"], CONTROL)
        try:
            os.mkdir(control, 0o700)
        except FileExistsError:
            pass
        st = os.lstat(control)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
            raise S.ScriptError(f"{control} is not a folder of this job")
        tmp = os.path.join(control, f".next.{uuid.uuid4().hex[:8]}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(task["control"], f)
        os.replace(tmp, os.path.join(control, NEXT))


# ── the approval: the job starts ─────────────────────────────────────────────
def _store(task: dict[str, Any], prop: dict[str, Any], env: dict[str, Any], click: bool, how: str):
    custom, _ = _scripts()._pkg()
    folder = projects.dir_for(task["project_id"])
    prog = custom.save_version(folder, prop["decl"], prop["code"],
                               {"chat_id": task["chat_id"], "model": task.get("model"), "task_id": task["id"]})
    return custom.approve(prog, how, network_allowed=prop["network"], gpu_allowed=prop.get("gpu_needed", False),
                          envelope=env, run={"values": prop["values"], "params": prop["params"]}, click=click,
                          plan=bool(prop.get("plan")))


async def start_job(task_id: str, n: int) -> None:
    """The user approved revision ``n``: store it with its envelope and start the task's one job (attempt 1). A
    plan (no code yet) is stored as a version that never runs: its job waits for the first version."""
    S = _scripts()
    task = S.get(task_id)
    prop = S._rev(task, n)
    env = envelope_of(task, prop)
    custom, _ = S._pkg()
    try:
        prog = _store(task, prop, env, True, "approved by you in the chat")
    except (custom.DeclarationError, custom.StoreError, OSError) as e:
        why = f"It could not be stored: {e}"
        S.update(task_id, lambda t: (S._rev(t, n).__setitem__("state", "unstored"), t.update(status="failed",
                                                                                              message=why)))
        S._post(task_id)
        return

    plan = bool(prop.get("plan"))

    def approved(t: dict[str, Any]) -> None:
        S._rev(t, n).update(state="approved", program=prog.name, version=prog.version, approved_how="by your click")
        t.update(loop=True, envelope=env, budget=_fresh_budget(), control={"seq": 0}, pending=None, snippets=0,
                 attempts=[] if plan else [{"n": 1, "proposal": n, "version": prog.version, "program": prog.name,
                                            "outcome": "running", "note": prop.get("note") or ""}])
    task = S.update(task_id, approved)
    custom_programs.loop_launch(prog.name, True, REVIEW and _free())
    try:
        job = await manager.create(prog.name, {**prop["values"], **prop["params"]}, task.get("gpu"),
                                   task["project_id"], name=f"{prop['decl']['title']} (script task)")
    except Exception as e:  # noqa: BLE001 - ValidationError and the like: said on the card
        why = f"It was saved but its job could not start: {e}"
        S.update(task_id, lambda t: t.update(status="failed", message=why))
        S._post(task_id)
        return
    finally:
        custom_programs.loop_launch(prog.name, False)
    custom_programs.remember_inputs(prog, prop["values"])           # these runs were approved on the card
    where = f"on GPU {job['gpu']}" if job.get("gpu") else "on the CPU"
    S.update(task_id, lambda t: (S._rev(t, n).__setitem__("job_id", job["id"]), t.update(
        job_id=job["id"], status="running",
        message=(f"The plan is approved: the assistant writes and tests the code in the job “{job.get('name')}” "
                 f"({where}), within what you approved ({budget_text(t)}); each version is shown here." if plan else
                 f"Running {where} as the job “{job.get('name')}”: the assistant fixes the script in this job until "
                 f"it works, within what you approved ({budget_text(t)})."))))
    work(task_id, "The plan is approved by your click: the code is written next, in this job" if plan
         else f"Attempt 1 started: version {prog.version}, approved by your click", "start")
    S._post(task_id)                                 # the card goes after the block, to the end
    ensure_follower(task_id)
    if plan:
        next_step(task_id)                           # the model's turn to write the first version


async def run_version(task_id: str, n: int, click: bool) -> dict[str, Any] | str:
    """Store revision ``n`` and run it as the job's next attempt (``click``: the user approved its new envelope).
    Returns the task, or why it could not run."""
    S = _scripts()
    task = S.get(task_id)
    prop = S._rev(task, n)
    env = envelope_of(task, prop)
    custom, _ = S._pkg()
    try:
        prog = _store(task, prop, env, click, "approved by you in the chat" if click
                      else "within the envelope you approved for this task")
    except (custom.DeclarationError, custom.StoreError, OSError) as e:
        return f"it could not be stored: {e}"
    prev = next((a for a in reversed(task.get("attempts") or [])), None)
    old = S._rev(task, prev["proposal"]) if prev else None

    def queued(t: dict[str, Any]) -> None:
        S._rev(t, n).update(state="approved", program=prog.name, version=prog.version,
                            approved_how="by your click" if click else "within the approved envelope",
                            job_id=t["job_id"])
        if click:
            t.update(envelope=env, snippets=0)
        t["attempts"].append({"n": len(t["attempts"]) + 1, "proposal": n, "version": prog.version,
                              "program": prog.name, "outcome": "running", "note": prop.get("note") or "",
                              "diff": _diff(old["code"], prop["code"], old["n"], n) if old else ""})
        t.update(status="running", pending=None, message=None)
        t.pop("revise", None)
    task = S.update(task_id, queued)
    _send(task_id, version=prog.version)
    work(task_id, f"Attempt {len(task['attempts'])} started: version {prog.version}"
         + (", approved by your click" if click else ""), "start")
    S._post(task_id)
    return task


# ── a revision from the model, while the job waits ──────────────────────────
async def revise(task_id: str, prop: dict[str, Any], cancel=None, started: list | None = None) -> dict[str, Any]:
    """The model's next version for the task's running job: it runs at once inside the approved envelope (and
    under per-task approval); a changed envelope pauses the loop for the user's click on the card."""
    S = _scripts()
    from hax_assistant.custom import declaration as dl
    task = S.get(task_id)
    job = job_of(task)
    attempts = task.get("attempts") or []
    state = record(job).get("state")
    if attempts and (state not in ("waiting", "review") or attempts[-1]["outcome"] == "running"):   # none: a plan
        raise S.ScriptError(f"attempt {len(attempts)} of this task is still running; its result comes first")
    candidate = task.get("candidate") if state == "review" and not task.get("accepted") else None
    paused = task["status"] == "paused"              # a version instead of Resume: it waits for a click on a new card
    if not paused and budget_used(task):             # also inside one chat turn
        _pause(task, budget_used(task))
        raise S.ScriptError(f"{budget_used(task)}: the task is paused until the user resumes it on its card")
    last = S._rev(task, attempts[-1]["proposal"]) if attempts else None
    digest = dl.digest(prop["decl"], prop["code"])
    if candidate and last and digest == dl.digest(last["decl"], last["code"]):
        raise S.ScriptError(f"that is the code of attempt {candidate}, whose result waits for your review: accept it "
                            "with accept_result, or change the code")
    if last and digest == dl.digest(last["decl"], last["code"]):
        await give_up(task_id, "the same code was submitted again, so the assistant has no new fix")
        return {"status": "failed", "task_id": task_id, "note": "That was the same code as the attempt that failed: "
                "the task's job ended. Tell the user what blocks it."}
    cycle = next((a for a in attempts[:-1] if dl.digest(S._rev(task, a["proposal"])["decl"],
                                                        S._rev(task, a["proposal"])["code"]) == digest), None)
    if cycle:
        why = f"stuck: this version is the code of attempt {cycle['n']}, which failed (the fixes go round in a circle)"
        _pause(task, why)
        raise S.ScriptError(f"{why}; the task is paused until the user resumes it on its card")
    env = envelope_of(task, prop)
    if env["gpu"] != task["envelope"]["gpu"]:
        raise S.ScriptError("a different GPU need cannot run in this task's job: propose it as a new task (without "
                            "task_id), which the user approves with its GPU")
    inside = not paused and settings_store.scripts()["scripts_approval"] == "task" and dl.within(env, task["envelope"])
    got: dict[str, Any] = {}

    def add(t: dict[str, Any]) -> None:
        for old in t["proposals"]:
            if old["state"] == "awaiting":
                old["state"] = "superseded"
        prop.update(n=len(t["proposals"]) + 1, state="approving" if inside else "awaiting", created=S._now(),
                    program=None, job_id=None)
        t["proposals"].append(prop)
        t["budget"] = {**budget(t), "used_turns": budget(t)["used_turns"] + 1}
        t["idle_turns"] = 0                          # a version came
        if candidate and t.get("candidate") == candidate:      # the review rejects the result of the candidate
            t["review_rejects"] = int(t.get("review_rejects") or 0) + 1
            t["attempts"][candidate - 1]["review"] = "rejected"
            t.pop("candidate")
        if not inside:
            changes = ((["the paused job continues with a fresh budget"] if paused else [])
                       + dl.envelope_changes(env, t["envelope"], (t.get("attempts") or [{}])[-1].get("measured"))
                       or ["approval is asked for every version"])
            t.update(status="awaiting", pending={"kind": "resume" if paused else "envelope", "changes": changes},
                     message=("This version continues the paused task: " if paused else
                              "This version changes what you approved: ") + "; ".join(changes)
                     + ". Approve it to continue the same job, or reject it to end the task.")
        got["n"] = prop["n"]
    task = S.update(task_id, add)
    if candidate:
        work(task_id, f"The assistant rejected the result of attempt {candidate}: {prop.get('note') or '(no reason)'}",
             "warn")
    if not inside:
        work(task_id, f"Version submitted as revision {got['n']}: it waits for your click on the card ("
             + "; ".join(task["pending"]["changes"]) + ")", "wait")
        S._post(task_id)
        return {"status": "awaiting_approval", "task_id": task_id, "revision": got["n"],
                "said_to_user": "a card at the end of the chat asks the user to approve what this version changes: "
                                + "; ".join(S.get(task_id)["pending"]["changes"]) + "; the job waits",
                "notes": prop["notes"]}
    work(task_id, f"Version submitted as revision {got['n']}: {prop.get('note') or '(no change note)'}", "submit")
    done = await run_version(task_id, got["n"], click=False)
    if isinstance(done, str):
        S.update(task_id, lambda t: S._rev(t, got["n"]).__setitem__("state", "unstored"))
        raise S.ScriptError(done)
    if cancel is None:
        return {"status": "running", "task_id": task_id, "revision": got["n"], "attempt": len(done["attempts"]),
                "note": S.NOT_YET}
    if started is not None:
        started.append(done["job_id"])
    S.update(task_id, lambda t: t["attempts"][-1].__setitem__("in_turn", "waiting"))
    return await outcome(task_id, len(done["attempts"]), cancel)


async def outcome(task_id: str, n: int, cancel=None) -> dict[str, Any]:
    """Attempt ``n`` as the model should report it: its result when it ends within OUTCOME_WAIT_S (this turn then
    owns what follows), else still_running (its result comes later, as a message)."""
    S = _scripts()
    deadline = time.monotonic() + S.OUTCOME_WAIT_S
    while time.monotonic() < deadline and not (cancel is not None and cancel.is_set()):
        a = S.get(task_id)["attempts"][n - 1]
        if a["outcome"] != "running":
            break
        await asyncio.sleep(min(S.OUTCOME_POLL_S, max(0.0, deadline - time.monotonic())))
    task = S.update(task_id, lambda t: t["attempts"][n - 1].__setitem__(
        "in_turn", None if t["attempts"][n - 1]["outcome"] == "running" else "seen"))
    a = task["attempts"][n - 1]
    head = {"task_id": task_id, "job_id": task["job_id"], "attempt": n, "version": a["version"]}
    if a["outcome"] == "running":
        return {**head, "status": "still_running", "note": S.NOT_YET + " attempt_status(task_id) shows how it is "
                "doing (its signals and its stack)."}
    if a["outcome"] == "refused":
        return {**head, "status": "refused_before_running", "why": "; ".join(a.get("reasons") or []),
                "note": "The launcher refused it before it ran: the script was not run, so its code is not the cause. "
                        "Tell the user plainly what the refusal says; do not guess another cause."}
    if a["outcome"] == "passed" and task.get("candidate") == n and not task.get("accepted"):
        work(task_id, f"Checking the result of attempt {n} in the turn", "read")
        return {**head, "status": "review", **review_material(task, n), "note": REVIEW_NOTE.format(task_id=task_id)}
    if a["outcome"] == "passed":
        job = job_of(task)
        return {**head, "status": "succeeded", "outputs": S._checks(job) if job else {},
                "note": "It worked: say what it produced (the output checks above), then go on with the user's "
                        "request."}
    work(task_id, f"Reading the error of attempt {n} in the turn", "read")
    failed = {**head, "status": "failed", "reasons": a.get("reasons") or [], "log_tail": a.get("error") or "",
              "budget": budget_text(task)}
    if task["status"] == "paused":
        return {**failed, "note": f"It FAILED and the task is paused: {task.get('message')} Tell the user; only "
                                  "they can resume it, on its card."}
    if same_errors(task) >= SAME_HINT:
        failed["stuck"] = STUCK_HINT.format(n=same_errors(task))
    return {**failed,
            "note": (f"It FAILED: never say it works. Fix the script and submit it with propose_script and task_id "
                     f"\"{task_id}\": it runs at once in the same job while its inputs, outputs (kind and number), "
                     "network, GPU and limits stay as approved; say in one short sentence what you changed and why "
                     "(change_note). If it cannot work, call give_up_script with the reason.")}


REVIEW_NOTE = ("It met every expectation the user approved, but it is not final yet: judge it against what the user "
               "asked for, with evidence. For each acceptance point, look at the result in this review (a snippet "
               "that reads the output folder, inspect_data, read_hax_source, read_job, view_map) and record "
               "check_result(task_id \"{task_id}\", point, verdict met|not_met|cannot_tell, evidence citing what you "
               "looked at, e.g. \"snippet 4: 20 files, each a mask within [0, 1]\"). accept_result is refused until "
               "every point has a verdict and none is not_met; after two tries without evidence record cannot_tell "
               "with the reason. When a point is not met, submit a fixed version with propose_script and task_id "
               "\"{task_id}\" (change_note: what was wrong), or correct a wrong expectation the same way. Any cause "
               "you give the user must come from a check, or be called a hypothesis.")
LOOK_TOOLS = ("inspect_data", "read_hax_source", "read_job", "view_map", "find_files", "analyze_run")
VERDICTS, EVIDENCE_TRIES, MAX_POINTS = ("met", "not_met", "cannot_tell"), 2, 12
NO_VISION = "figure not looked at by a vision model"
RELAPSE = ("attempt {n} now meets what attempt {k} failed ({why}): check that the fix changed the data and not only "
           "what the output says about itself")
_SNIPPET_REF = re.compile(r"snippet\s*#?\s*(\d+)", re.I)


def review_material(task: dict[str, Any], n: int) -> dict[str, Any]:
    """What a review reads: the user's request (verbatim), how the result will be judged, the expectations, what
    attempt ``n`` produced, what it meets only after an earlier attempt failed it (all bounded)."""
    S = _scripts()
    prop = S._rev(task, task["attempts"][n - 1]["proposal"])
    job = job_of(task)
    rc = task.get("review_check") if (task.get("review_check") or {}).get("attempt") == n else {}
    return {"request": task.get("request") or _request_of(task) or "(not recorded)", "program": prop["decl"]["title"],
            "method": prop["decl"]["description"][:1000],
            "acceptance": [p["point"] for p in (rc or {}).get("points") or declared_points(prop["decl"])] or None,
            "reproduces": prop["decl"].get("reproduces"),
            "expected_results": {e["name"]: e["lines"] for e in prop.get("expected") or []},
            "produced": task["attempts"][n - 1].get("summary") or [],
            "met_after_failing": [f["text"] for f in relapsed(task, n)],
            "figures": (rc or {}).get("figures") or [], "vision": (rc or {}).get("vision"),
            "output_folder": f"{job['workdir']}/attempts/{n}/output" if job and job.get("workdir") else None}


def _request_of(task: dict[str, Any]) -> str:
    """The user's request when the task did not record it: their last message before it, from the transcript."""
    try:
        from . import assistant_context
        return assistant_context.last_user_text(task.get("chat_id"))
    except Exception:  # noqa: BLE001 - not recorded
        return ""


def relapsed(task: dict[str, Any], n: int) -> list[dict[str, Any]]:
    """What attempt ``n`` meets that an earlier attempt of this job failed (an output's unmet expectation), with the
    values the check compared now: a fix may have changed only what the output says about itself."""
    att = task.get("attempts") or []
    if not 0 < n <= len(att) or att[n - 1]["outcome"] != "passed":
        return []
    vs = att[n - 1].get("vs") or {}
    out, seen = [], set()
    for a in att[:n - 1]:
        for r in a.get("reasons") or []:
            m = re.match(r"output (\w+): (.+)", r)
            if not m or (m[1], m[2].split(",")[0]) in seen or m[1] not in vs and not re.search(
                    r"expected|not matching|not binary|values", m[2]):
                continue
            seen.add((m[1], m[2].split(",")[0]))
            compared = [f"{key.replace('_as', '')} {got} = {which}'s {want}" if got == want else
                        f"{key.replace('_as', '')} {got} vs {which}'s {want}"
                        for key, (got, want, which) in (vs.get(m[1]) or {}).items()]
            out.append({"output": m[1], "text": RELAPSE.format(n=n, k=a["n"], why=shorten(r, 200))
                        + (f" (now: output {m[1]} {'; '.join(compared)})" if compared else "")})
    return out[:6]


def declared_points(decl: dict[str, Any], sources: bool = False) -> list:
    """How a result is judged: the declaration's acceptance points, then one per hax number it reproduces."""
    points = [{"point": p, "source": "acceptance"} for p in decl.get("acceptance") or []]
    points += [{"point": f"it matches {r['what']} as hax reports it ({r['reference']})", "source": "reproduces"}
               for r in decl.get("reproduces") or []]
    return points if sources else [p["point"] for p in points]


def open_review(task_id: str, n: int) -> None:
    """A candidate's review starts: its acceptance points (declared, plus the hax numbers it reproduces), the
    figures it wrote, and nothing looked at yet."""
    S = _scripts()
    t = S.get(task_id)
    decl = S._rev(t, t["attempts"][n - 1]["proposal"])["decl"]
    points = declared_points(decl, sources=True)
    figures = _figures(job_of(t), n)
    try:
        from . import assistant as bridge
        vision = bool(figures) and bridge._get()._vision()
    except Exception:  # noqa: BLE001 - no model: no vision
        vision = False
    S.update(task_id, lambda x: x.__setitem__("review_check", {
        "attempt": n, "points": [{**p, "verdict": None, "evidence": "", "tries": 0} for p in points],
        "derived": not decl.get("acceptance"), "figures": [f.name for f in figures], "vision": vision,
        "looked": [{"kind": "image", "what": f.name} for f in figures] if vision else []}))


def _figures(job: dict[str, Any] | None, n: int, most: int = 4) -> list:
    """The PNG files attempt ``n`` wrote (at the top of its output folder and one folder down)."""
    from pathlib import Path
    if not job or not job.get("workdir"):
        return []
    root = Path(job["workdir"]) / "attempts" / str(n) / "output"
    found = []
    for pattern in ("*.png", "*/*.png"):
        found += sorted(p for p in root.glob(pattern) if p.is_file() and not p.is_symlink()
                        and not p.parent.is_symlink())
    return found[:most]


def review_images(task: dict[str, Any], n: int) -> list:
    """The figures of attempt ``n`` as the review shows them to a model that sees images: (mime, bytes, name)."""
    rc = task.get("review_check") or {}
    if rc.get("attempt") != n or not rc.get("vision"):
        return []
    from hax_assistant import attachments
    out = []
    for f in _figures(job_of(task), n):
        try:
            out.append((*attachments.image_part(f), f.name))
        except Exception:  # noqa: BLE001 - an unreadable figure is not shown
            continue
    return out


def looked(task_id: str, entry: dict[str, Any]) -> None:
    """What the review of the task's candidate looked at (a verdict's evidence must cite one)."""
    S = _scripts()

    def add(t: dict[str, Any]) -> None:
        rc = t.get("review_check")
        if rc and rc.get("attempt") == t.get("candidate") and not t.get("accepted"):
            rc["looked"] = (rc.get("looked") or [])[-60:] + [entry]
    S.update(task_id, add)


def _cited(evidence: str, seen: list) -> list[str]:
    """What of ``seen`` (this review's looks) the evidence names: "snippet N", a tool's name, a figure's name."""
    out = [f"snippet {k}" for k in _SNIPPET_REF.findall(evidence)
           if any(x["kind"] == "snippet" and str(x.get("n")) == k for x in seen)]
    out += sorted({x["kind"] for x in seen if x["kind"] in LOOK_TOOLS and x["kind"] in evidence})
    out += [x["what"] for x in seen if x["kind"] == "image" and (x["what"] in evidence or "image" in evidence.lower()
                                                                 or "figure" in evidence.lower())][:1]
    return out


def judge(rc: dict[str, Any], point: Any, verdict: str, evidence: str, how: str) -> tuple[dict | None, str | None]:
    """One verdict on a point of a review record ``rc`` (a script attempt's or a run's): the point by its number or
    words (a new one when the points may be derived); met and not_met cite a look of this review (``how`` says how
    to look); a mismatch with a number hax reports is read in the hax source or the run's files first; cannot_tell
    says why. Returns the point (None: no such point) and why the verdict is refused (None: recorded in ``rc``)."""
    if verdict not in VERDICTS:
        return None, "verdict is met, not_met or cannot_tell"
    pts, key = rc["points"], " ".join(str(point or "").split())
    i = int(key) - 1 if key.isdigit() and 0 < int(key) <= len(pts) else next(
        (k for k, p in enumerate(pts) if p["point"].casefold() == key.casefold()), None)
    if i is None and rc.get("derived") and key and len(pts) < MAX_POINTS:
        pts.append({"point": key[:300], "source": "derived", "verdict": None, "evidence": "", "tries": 0})
        i = len(pts) - 1
    if i is None:
        return None, ("not a point of this review; they are: "
                      + "; ".join(f"{k + 1}. {p['point']}" for k, p in enumerate(pts)))
    p, ev = pts[i], " ".join(str(evidence or "").split())[:400]
    cited = _cited(ev, rc.get("looked") or [])
    why = None
    if verdict == "cannot_tell" and not ev:
        why = "say why it cannot be told"
    elif verdict != "cannot_tell" and not cited:
        p["tries"] += 1
        seen = ", ".join(sorted({f"snippet {x['n']}" if x["kind"] == "snippet" else x["kind"]
                                 for x in rc.get("looked") or []})) or "nothing yet"
        why = (f"the evidence must cite what you looked at in this review: {how} (looked at so far: {seen})"
               + (". You tried twice: if you cannot get evidence, record cannot_tell with the reason"
                  if p["tries"] >= EVIDENCE_TRIES else ""))
    elif p["source"] == "reproduces" and verdict == "not_met" and not any(
            x["kind"] in ("read_hax_source", "read_job", "inspect_data") for x in rc.get("looked") or []):
        why = ("a mismatch with the number hax reports must be resolved by reading the hax source (read_hax_source) "
               "or the run's files (inspect_data, read_job) before it is explained: read them, then record "
               "the verdict citing them")
    if why is None:
        p.update(verdict=verdict, evidence=ev, cited=cited)
    return p, why


def check_result(task_id: str, point: Any, verdict: str, evidence: str) -> dict[str, Any]:
    """The review's verdict on one acceptance point of the task's candidate (judge)."""
    S = _scripts()
    task = S.get(task_id)
    rc, n = task.get("review_check") or {}, task.get("candidate")
    if not rc or rc.get("attempt") != n or task.get("accepted"):
        raise S.ScriptError("no result of this task is under review now")
    p, why = judge(rc, point, verdict, evidence, "run a snippet on the output and cite \"snippet N\", or call "
                                                  "inspect_data, read_hax_source, read_job or view_map and name it")
    if p is None:
        raise S.ScriptError(why.replace("a point of this review", "an acceptance point of this result"))
    pts, ev, cited = rc["points"], p["evidence"] if why is None else "", p.get("cited")

    def keep(t: dict[str, Any]) -> None:
        t["review_check"]["points"] = pts
    S.update(task_id, keep)
    if why:
        raise S.ScriptError(why)
    work(task_id, f"Checked: {p['point']} — {verdict.replace('_', ' ')}: {ev}",
         {"met": "pass", "not_met": "fail"}.get(verdict, "warn"))
    left = [f"{k + 1}. {x['point']}" for k, x in enumerate(pts) if not x["verdict"]]
    return {"recorded": {"point": p["point"], "verdict": verdict, "evidence": ev, "cited": cited},
            "open_points": left, "note": "Record the open points, then accept_result." if left else
            ("Every point has a verdict: accept_result, or a fixed version for a point that is not met."
             if rc.get("derived") or pts else "")}


def checked_text(task: dict[str, Any]) -> str:
    return review_text(task.get("review_check") or {})


def review_text(rc: dict[str, Any]) -> str:
    """What a review checked, as the user reads it before the model's own words: each point with its verdict and
    evidence, then what was not verified."""
    pts = rc.get("points") or []
    done = [f"- {p['point']} — {p['verdict'].replace('_', ' ')}: {p['evidence']}" for p in pts
            if p.get("verdict") in ("met", "not_met")]
    open_ = [f"- {p['point']}" + (f": {p['evidence']}" if p.get("evidence") else "") for p in pts
             if p.get("verdict") in (None, "cannot_tell")]
    if rc.get("figures") and not rc.get("vision"):
        open_.append(f"- {', '.join(rc['figures'])}: {NO_VISION}")
    return ("**Checked**\n" + "\n".join(done) if done else "") + ("\n\n" if done and open_ else "") + (
        "**Not verified**\n" + "\n".join(open_) if open_ else "")


async def accept(task_id: str, by: str, summary: str = "") -> dict[str, Any]:
    """Accept the candidate (an attempt that met every expectation, reported by the launcher as under review): the
    job ends with it. ``by``: "assistant" (accept_result) or "user" (the card). Anything else is refused."""
    S = _scripts()
    task = S.get(task_id)
    n, rec = task.get("candidate"), record(job_of(task))
    if not n or task.get("accepted") or not alive(task) or rec.get("state") != "review" or rec.get("candidate") != n:
        raise S.ScriptError("no result of this task waits for a review: only an attempt that met every expectation "
                            "can be accepted")
    if by == "assistant" and task["status"] != "running":
        raise S.ScriptError(f"this task is {task['status']}: only the user can accept its result now, on its card")
    rc = task.get("review_check") if (task.get("review_check") or {}).get("attempt") == n else None
    pts = (rc or {}).get("points") or []
    if by == "assistant" and rc is not None:
        if not pts:
            raise S.ScriptError("no acceptance point was declared: derive them from the user's request (each "
                                "deliverable, as the user would check it) and record each with check_result, citing "
                                "what you looked at, before accepting")
        if any(not p["verdict"] for p in pts):
            raise S.ScriptError("record a verdict for every acceptance point with check_result first; open: "
                                + "; ".join(f"{k + 1}. {p['point']}" for k, p in enumerate(pts) if not p["verdict"]))
        if any(p["verdict"] == "not_met" for p in pts):
            raise S.ScriptError("not met: " + "; ".join(p["point"] for p in pts if p["verdict"] == "not_met")
                                + ". Submit a fixed version with propose_script (change_note: what was wrong) or "
                                "give up with give_up_script")
    said = shorten(summary)
    open_points = [p["point"] for p in pts if p.get("verdict") != "met"]

    def acc(t: dict[str, Any]) -> None:
        t["accepted"] = {"attempt": n, "by": by, "summary": said,
                         **({"not_verified": open_points} if by == "assistant" and open_points else {}),
                         **({"open_points": open_points} if by == "user" and open_points else {})}
        t["attempts"][n - 1]["review"] = "accepted"
        S._rev(t, t["attempts"][n - 1]["proposal"])["run"] = "succeeded"
        if by == "user":
            t.update(status="running", message=f"You accepted the result of attempt {n}: the job is finishing.")
    S.update(task_id, acc)
    _send(task_id, accept=n, by=by)
    work(task_id, f"Attempt {n} accepted: " + (f"checked by the assistant — {said}" if by == "assistant"
                                               else "by you"), "pass")
    S._post(task_id)
    return S.get(task_id)


def scratch_root(task_id: str):
    """The task's scratch folder for its snippets: outside the project, so no attempt can read it."""
    from .config import settings
    return settings.data_dir / "script_scratch" / task_id


async def run_snippet(task_id: str, chat_id: str | None, code: str, purpose: str) -> dict[str, Any]:
    """Run a snippet for the approved task ``task_id`` of this chat (hax_assistant.custom.snippet: what its
    attempts may read, write only its scratch folder, no network, no GPU, SNIPPET_S seconds); one at a time, never
    while an attempt runs; it counts in the task's run time, at most SNIPPETS per approval."""
    S = _scripts()
    from hax_assistant.custom import snippet
    task = S.get(task_id)
    if task is None or task.get("chat_id") != chat_id or not is_loop(task):
        raise S.ScriptError(f"there is no script task {task_id} in this chat")
    if task.get("job_id") and not alive(task):
        raise S.ScriptError(over(task))
    if not alive(task) or not task.get("envelope"):
        raise S.ScriptError("snippets run only for a task the user approved whose job is alive: propose the plan "
                            "or the script first, and the user approves it on its card")
    if settings_store.scripts()["scripts_approval"] != "task":
        raise S.ScriptError("approval is asked for every run here (Settings → Assistant → Scripts), so snippets "
                            "cannot run: put what you need to try in a version, which the user approves on its card")
    attempts = task.get("attempts") or []
    if attempts and attempts[-1]["outcome"] == "running" or record(job_of(task)).get("state") == "running":
        raise S.ScriptError(f"attempt {len(attempts)} is running: snippets wait for its result")
    key = hashlib.sha256(" ".join(code.split()).encode()).hexdigest()[:16]     # the same code, whatever its spacing
    if (task.get("snippet_keys") or {}).get(key):
        return _snippet_again(task, task["snippet_keys"][key], purpose, str(scratch_root(task_id) / snippet.SCRATCH))
    if budget_used(task):
        raise S.ScriptError(f"{budget_used(task)}: no snippet runs until the user resumes the task")
    if int(task.get("snippets") or 0) >= SNIPPETS:
        raise S.ScriptError(f"the {SNIPPETS} snippets of this approval are used: write the version")
    prop = next((p for p in reversed(task["proposals"]) if p.get("state") == "approved" and p.get("program")), None)
    prog = custom_programs.program(prop["program"]) if prop else None
    if prog is None:
        raise S.ScriptError("the approved version of this task is not found")
    root = scratch_root(task_id)
    size, files = snippet.usage(root / snippet.SCRATCH)
    cap, most = prog.decl["needs"]["max_output_mb"] << 20, min(prog.decl["needs"]["max_files"], snippet.SCRATCH_FILES)
    if size >= cap or files >= most:
        raise S.ScriptError(f"the scratch folder is full ({size / 2**20:.0f} MB in {files} files and folders; at "
                            f"most {cap >> 20} MB and {most}): overwrite or reuse its files. It is removed when the "
                            "task ends.")
    if task_id in _snippet_live:
        raise S.ScriptError("a snippet of this task is running: one at a time")
    n = S.update(task_id, lambda t: t.__setitem__("snippets", int(t.get("snippets") or 0) + 1))["snippets"]
    _snippet_live[task_id] = (n, time.monotonic(), threading.Event())
    try:
        allow = settings_store.scripts()["scripts_allow_degraded"]
        running = asyncio.ensure_future(asyncio.to_thread(snippet.run, prog, prop["values"], root, code, n, allow,
                                                          _snippet_live[task_id][2]))
        while not running.done():                    # the block's live line: "snippet N running, 12 s"
            await asyncio.wait({running}, timeout=SNIPPET_TICK_S)
            if not running.done():
                work(task_id)
        out = running.result()
    finally:
        _snippet_live.pop(task_id, None)
    looked(task_id, {"kind": "snippet", "n": n})
    if out.get("limit_hit") == "you" and not alive(S.get(task_id)):
        out["limit_hit"] = "the end of its job"
    secs = float(out.get("seconds") or 0)
    failed = bool(out.get("not_run") or out.get("exit_code") != 0 or out.get("limit_hit"))

    def ran(t: dict[str, Any]) -> None:
        t["budget"] = {**budget(t), "used_s": budget(t)["used_s"] + secs}
        if not out.get("not_run"):                  # what it answered is kept: the same code is not run again
            t.setdefault("snippet_keys", {})[key] = n
        t["snippets_failed"] = int(t.get("snippets_failed") or 0) + failed
        t["snippet_streak"] = int(t.get("snippet_streak") or 0) + 1 if failed else 0
    task = S.update(task_id, ran)
    how = (f"not run: {out['not_run']}" if out.get("not_run") else
           f"exit {out['exit_code']} in {secs:g} s" + (f", stopped by {out['limit_hit']}" if out.get("limit_hit") else ""))
    work(task_id, f"Snippet {n}: {shorten(purpose, 300) or 'a test'} — {how}", "snippet",
         detail={"code": code[:4000], "output": (out.get("output_tail") or out.get("not_run") or "")[-4000:]})
    job = job_of(task)
    return {"snippet": n, **out, "scratch_folder": str(root / snippet.SCRATCH),
            "attempt_outputs": f"{job['workdir']}/attempts/<n>/output (read-only)" if job else None,
            "budget": budget_text(task), "snippets_left": SNIPPETS - n, "count": snippet_count(task),
            **({"hint": SNIPPET_FAIL_TEXT.format(n=task["snippet_streak"])}
               if task["snippet_streak"] >= SNIPPET_FAIL_HINT else {}),
            "note": f"Scratch is for trying things: never an output, the final script cannot read it, it holds at "
                    f"most {cap >> 20} MB in {most} files (overwrite or reuse files), and it is removed when the task "
                    "ends."}


def snippet_count(task: dict[str, Any]) -> str:
    return f"snippet {int(task.get('snippets') or 0)} of {SNIPPETS}, {int(task.get('snippets_failed') or 0)} failed"


def _snippet_again(task: dict[str, Any], k: int, purpose: str, scratch: str) -> dict[str, Any]:
    """A snippet whose code is the same as snippet ``k`` of this task: not run, its earlier result returned (from
    the working block, where its code and output are kept)."""
    step = next((s for s in (task.get("work") or {}).get("steps") or []
                 if s.get("kind") == "snippet" and s["text"].startswith(f"Snippet {k}:")), None)
    work(task["id"], f"Snippet {k} again ({shorten(purpose, 200) or 'a test'}): the same code, not run again", "warn")
    return {"snippet": k, "repeated": True, "not_run": f"the same code as snippet {k}",
            "earlier_result": step["text"] if step else f"snippet {k}'s result is earlier in your context",
            "output_tail": ((step or {}).get("detail") or {}).get("output", ""), "scratch_folder": scratch,
            "count": snippet_count(task), "note": SNIPPET_AGAIN_TEXT.format(k=k)}


# ── following the job ────────────────────────────────────────────────────────
def _free() -> bool:
    try:
        from . import assistant as bridge
        return bridge.tier() == "free"
    except Exception:  # noqa: BLE001 - no model reachable
        return False


def ensure_follower(task_id: str) -> None:
    if task_id not in _followers:
        _followers.add(task_id)
        _scripts()._spawn(_follow(task_id), (_scripts().get(task_id) or {}).get("chat_id"), "following a task's job")


async def _follow(task_id: str) -> None:
    S = _scripts()
    beat, waited, watched, seen = 0.0, None, 0.0, {}
    try:
        while True:
            task = S.get(task_id)
            if task is None or not task.get("job_id"):
                return
            job = job_of(task)
            rec = record(job)
            for a in rec.get("attempts") or []:
                mine = (task.get("attempts") or [])
                if 0 < a.get("n", 0) <= len(mine) and mine[a["n"] - 1]["outcome"] == "running":
                    await _attempt_ended(task_id, a, job)
            if job is None or job["status"] not in ACTIVE:
                if job is not None:
                    manager.set_idle(job["id"], False)
                await _job_ended(task_id, job, rec)
                return
            task = S.get(task_id)
            state = rec.get("state")
            if not job.get("gpu"):                   # a CPU job waiting for a version holds no admission slot
                manager.set_idle(job["id"], state in ("waiting", "review"))
            if state in ("waiting", "review"):
                waited = waited or time.monotonic()
                limit = WAIT_FOR_USER_S if task["status"] in ("paused", "awaiting") else WAIT_FOR_MODEL_S
                if time.monotonic() - waited > limit:
                    if state == "waiting":           # a candidate is not stopped: without "keep waiting" it ends done
                        _send(task_id, stop=f"nobody {'answered its card' if limit == WAIT_FOR_USER_S else 'revised it'}"
                                            f" within {limit / 60:g} minutes")
                elif time.monotonic() - beat > HEARTBEAT_S:
                    _send(task_id, wait=True)
                    beat = time.monotonic()
            else:
                waited = None
            if state == "running" and time.monotonic() - watched >= WATCH_S:
                _watch_attempt(task_id, task, job, rec, seen)
                watched = time.monotonic()
            await asyncio.sleep(S.POLL_S)
    finally:
        _followers.discard(task_id)
        _watch.pop(task_id, None)
        _dumped.pop(task_id, None)


def classify(elapsed: float, since: float, cpu: float | None, expected: float | None = None) -> str:
    """A running attempt's state from its signals: "working" (its log or output grew in the last SILENT_S),
    "busy and silent" (CPU but nothing new), "idle" (no CPU, nothing new), "silent" (nothing new, CPU unknown), or
    "long" (past the model's estimate by LONG_FACTOR; by WORKING_LONG while it still writes)."""
    growing = since < SILENT_S
    if expected and elapsed > expected * (WORKING_LONG if growing else LONG_FACTOR):
        return "long"
    if growing:
        return "working"
    if cpu is None:
        return "silent"
    return "idle" if cpu <= IDLE_CPU else "busy and silent"


def _ago(s: float | None) -> str:
    return "never" if s is None else f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min"


def plain(sig: dict) -> str:
    """A watched attempt's state in plain words."""
    st, quiet = sig["state"], _ago(sig["since"])
    return {"working": "working: its log or output folder is growing",
            "busy and silent": f"busy and silent: it uses CPU ({sig['cpu_text']}) but has printed and written nothing "
                               f"for {quiet}",
            "idle": f"idle: almost no CPU and nothing new for {quiet} (blocked, deadlocked or waiting for input)",
            "silent": f"silent: nothing new for {quiet} (its CPU use cannot be read here)",
            "long": f"long: running {_ago(sig['elapsed'])}, past the estimate of {_ago(sig['expected'])}"}[st]


def _watch_attempt(task_id: str, task: dict[str, Any], job: dict[str, Any], rec: dict[str, Any], seen: dict) -> None:
    """Measure the running attempt (no model call): the log's and the output folder's growth, its CPU use from the
    launcher's record, the time; keep what is seen, show it in the block, and start a check-in when one is due."""
    from hax_assistant.custom import snippet
    S = _scripts()
    n, attempts = rec.get("current"), task.get("attempts") or []
    if not n or n > len(attempts) or attempts[n - 1]["outcome"] != "running":
        return
    now, ws = time.time(), seen.get(n)
    if ws is None:                                  # a new attempt: start its watch
        ws = seen[n] = {"t0": float(rec.get("started_at") or now), "log": None, "log_at": now, "out": None,
                        "out_at": now, "files0": None, "cpu": None, "cpu_pct": None, "next": 0, "saved": 0.0,
                        "state": None}
    try:
        size = os.path.getsize(job.get("log_path") or "") - _dumped.get(task_id, 0)
    except OSError:
        size = None
    if _dumped.get(task_id, 0) < 0:                 # a stack is being dumped now: its bytes are not output
        size = ws["log"]
    if size != ws["log"]:
        ws["log"], ws["log_at"] = size, now
    out = snippet.usage(os.path.join(job.get("workdir") or "", "attempts", str(n), "output"))
    if out != ws["out"]:
        ws["out"], ws["out_at"] = out, now
    ws["files0"] = out[1] if ws["files0"] is None else ws["files0"]
    live = rec.get("live") or {}
    if live.get("attempt") == n and isinstance(live.get("cpu_s"), (int, float)):
        if ws["cpu"] and live["at"] > ws["cpu"][1]:
            ws["cpu_pct"] = max(0.0, (live["cpu_s"] - ws["cpu"][0]) / (live["at"] - ws["cpu"][1]))
        if not ws["cpu"] or live["at"] > ws["cpu"][1]:
            ws["cpu"] = (live["cpu_s"], live["at"])
    expected = (S._rev(task, attempts[n - 1]["proposal"])["decl"]["needs"].get("expected_s"))
    elapsed, since = now - ws["t0"], now - max(ws["log_at"], ws["out_at"])
    sig = {"attempt": n, "elapsed": round(elapsed), "since": round(since), "expected": expected,
           "cpu": None if ws["cpu_pct"] is None else round(ws["cpu_pct"], 2), "files": out[1], "bytes": out[0],
           "new_files": out[1] - ws["files0"], "limit": task["envelope"]["limits"]["timeout_s"]}
    sig["cpu_text"] = "unknown" if sig["cpu"] is None else f"{sig['cpu']:.0%}"
    sig["state"] = classify(elapsed, since, sig["cpu"], expected)
    _watch[task_id] = sig
    if sig["state"] != ws["state"] or now - ws["saved"] >= SAVE_S:       # the block's live line
        ws["state"], ws["saved"] = sig["state"], now
        S.update(task_id, lambda t: t["attempts"][n - 1].__setitem__("watch", {k: v for k, v in sig.items()}))
        work(task_id)
    due = CHECKS[ws["next"]] if ws["next"] < len(CHECKS) else CHECKS[-1] + CHECK_EVERY * (ws["next"] - len(CHECKS) + 1)
    if elapsed < due:
        return
    ws["next"] += 1
    if sig["state"] == "working" or not _free() or not settings_store.scripts()["scripts_enabled"]:
        return                                      # no model: the time limit is the only bound, as before
    if task["status"] != "running" or task.get("revise") or attempts[n - 1].get("in_turn") == "waiting":
        return                                      # a turn owns it (or reads it now)
    S.update(task_id, lambda t: t.__setitem__("revise", {"job_id": t["job_id"], "attempt": n, "checkin": n,
                                                          "queued": f"{S._now()}#{uuid.uuid4().hex[:6]}"}))
    S._queue_revision(S.get(task_id))


async def capture_stack(task_id: str, n: int) -> str:
    """Ask the launcher for attempt ``n``'s stack and read it from the job log (at most STACK_WAIT_S)."""
    S = _scripts()
    job = job_of(S.get(task_id))
    if job is None:
        return "no stack available: the job is gone"
    marks = (f"[custom] stack of attempt {n}", f"[custom] no stack available for attempt {n}")

    def found() -> list:
        lines = manager.tail(job["id"], 600)
        return [i for i, ln in enumerate(lines) if ln.startswith(marks)], lines

    def size() -> int:
        try:
            return os.path.getsize(job.get("log_path") or "")
        except OSError:
            return 0
    before, b0, kept = len(found()[0]), size(), max(0, _dumped.get(task_id, 0))
    _dumped[task_id] = -1
    try:
        _send(task_id, stack=True)
        deadline = time.monotonic() + STACK_WAIT_S
        while time.monotonic() < deadline:
            await asyncio.sleep(0.3)
            if len(found()[0]) > before:
                await asyncio.sleep(0.7)            # the dump follows its mark
                break
    finally:
        _dumped[task_id] = kept + max(0, size() - b0)
    at, lines = found()
    if len(at) <= before:
        return f"no stack came within {STACK_WAIT_S:g} s"
    if lines[at[-1]].startswith(marks[1]):
        return lines[at[-1]].removeprefix("[custom] ")
    dump = [ln for ln in lines[at[-1] + 1:at[-1] + 120]
            if ln.startswith(("Thread 0x", "Current thread 0x", "  File ", "  <no Python frame>", "Stack (most"))]
    return "\n".join(dump)[:4000] or "no stack came (the script may have replaced the handler)"


def over(task: dict[str, Any]) -> str:
    """What a tool says for a task whose job has ended."""
    why = (task.get("message") or "").split(" The end of its log:")[0]
    return (f"this task's job is over ({task['status']}: {why or 'it ended'}). Stop working on it and tell the user "
            "plainly what happened; a new request is a new task")


def stop_attempt(task_id: str, reason: str, by: str = "assistant") -> dict[str, Any]:
    """Stop the attempt running now, alone: it fails "stopped by …" and the job waits for the next version."""
    S = _scripts()
    task = S.get(task_id)
    if task.get("job_id") and not alive(task):
        raise S.ScriptError(over(task))
    attempts = task.get("attempts") or []
    if not attempts or attempts[-1]["outcome"] != "running" or not alive(task):
        raise S.ScriptError("no attempt of this task is running now")
    n, why = len(attempts), shorten(reason, 300) or "no reason given"
    S.update(task_id, lambda t: t["attempts"][n - 1].__setitem__("stop_requested", {"by": by, "reason": why}))
    _send(task_id, abort=n, reason=why, by=by)
    work(task_id, f"{'The assistant' if by == 'assistant' else 'You'} stopped attempt {n}: {why}", "warn")
    S._post(task_id)
    return S.get(task_id)


def keep_waiting(task_id: str, reason: str) -> dict[str, Any]:
    """The model's check-in decision: the running attempt goes on."""
    S = _scripts()
    task = S.get(task_id)
    if task.get("job_id") and not alive(task):
        raise S.ScriptError(over(task))
    attempts = task.get("attempts") or []
    if not attempts or attempts[-1]["outcome"] != "running":
        raise S.ScriptError("no attempt of this task is running now")
    n = len(attempts)

    def kept(t: dict[str, Any]) -> None:            # counted: the check-in sees a decision was made
        t["attempts"][n - 1]["kept_waiting"] = int(t["attempts"][n - 1].get("kept_waiting") or 0) + 1
    S.update(task_id, kept)
    work(task_id, f"Check-in on attempt {n}: keep waiting — {shorten(reason, 300) or 'no reason given'}", "step")
    return {"status": "waiting", "attempt": n,
            "note": "It keeps running; its result, or the next check-in, comes later."}


async def attempt_status(task_id: str) -> dict[str, Any]:
    """The running attempt's signals as last measured (no model call) and its stack now."""
    S = _scripts()
    task = S.get(task_id)
    if task.get("job_id") and not alive(task):
        raise S.ScriptError(over(task))
    attempts = task.get("attempts") or []
    if not attempts or attempts[-1]["outcome"] != "running":
        return {"running": False, "note": "no attempt of this task is running now: its last result is on the card"}
    n, sig = len(attempts), dict(_watch.get(task_id) or {})
    stack = await capture_stack(task_id, n)
    return {"running": True, "attempt": n, **({"state": plain(sig), "signals": sig} if sig.get("attempt") == n else
                                               {"state": "not measured yet"}), "stack": stack,
            "log_tail": "\n".join(error_tail(job_of(task), n).splitlines()[-30:])}


def stop_snippet(task_id: str) -> None:
    live = _snippet_live.get(task_id)
    if live is None:
        raise _scripts().ScriptError("no snippet of this task is running")
    live[2].set()


async def _attempt_ended(task_id: str, a: dict[str, Any], job: dict[str, Any]) -> None:
    S = _scripts()
    n, passed = a["n"], bool(a.get("passed"))
    error = "" if passed else error_tail(job, n)
    reasons = [str(r)[:500] for r in (a.get("reasons") or [])][:10]
    sig = None if passed else signature(reasons, error, job.get("workdir"))
    if reasons and reasons[0].startswith(("stopped by the assistant:", "stopped by you:")):
        sig = reasons[0].split(":")[0]               # a stopped attempt's kind, whatever the reason said
    from hax_assistant.custom import expect
    produced = [x[:300] for x in expect.summary_lines(a.get("summary"))][:20]
    raw = a.get("summary") if isinstance(a.get("summary"), dict) else {}
    measured = {o: {k: v[k] for k in ("files", "rows", "box", "voxel", "shape", "vs") if k in v}
                for o, v in list(raw.items())[:20] if isinstance(v, dict)}
    rec = record(job)
    candidate = passed and rec.get("state") == "review" and rec.get("candidate") == n

    def ended(t: dict[str, Any]) -> None:
        mine = t["attempts"][n - 1]
        mine.update(outcome="passed" if passed else "failed", reasons=reasons, error=error,
                    seconds=a.get("seconds"), returncode=a.get("returncode"), sig=sig, summary=produced,
                    measured=measured, vs={o: v["vs"] for o, v in measured.items() if v.get("vs")})
        t["budget"] = {**budget(t), "used_s": budget(t)["used_s"] + float(a.get("seconds") or 0)}
        S._rev(t, mine["proposal"])["run"] = "candidate" if candidate else "succeeded" if passed else "failed"
        if candidate:
            t["candidate"] = n
    task = S.update(task_id, ended)
    took = f" in {a['seconds']:g} s" if a.get("seconds") is not None else ""
    if candidate:
        open_review(task_id, n)
        work(task_id, f"Attempt {n} met every expectation{took}: {'; '.join(produced) or 'outputs valid'}", "pass")
        for f in relapsed(task, n):
            work(task_id, f["text"], "warn")
    elif passed:
        made = S._outputs_text(S._checks(job))
        work(task_id, f"Attempt {n} passed{took}" + (f": {made}" if made else ""), "pass")
    else:
        work(task_id, f"Attempt {n} failed{took}: {_first_why(task['attempts'][n - 1])}", "fail")
    same = 0 if passed else same_errors(task)
    if same >= SAME_HINT:
        work(task_id, f"Same error {same} times in a row", "warn")
    S._post(task_id)
    S.refresh_lines(job["id"])                       # the chat's lines for this job say what the attempt did
    if passed:
        if candidate and task["attempts"][n - 1].get("in_turn") != "waiting":
            next_step(task_id)                       # its review: a turn of its own (or a pause)
        return
    if same >= SAME_STUCK and task["status"] == "running":     # also inside a turn: no further version runs
        _pause(task, f"stuck: the same error {same} times in a row ({_first_why(task['attempts'][n - 1])[:200]})")
    elif task["attempts"][n - 1].get("in_turn") != "waiting":
        next_step(task_id)


def _pause(task: dict[str, Any], why: str) -> None:
    S = _scripts()
    kept = task.get("candidate") if not task.get("accepted") else None
    keep = (f" The result of attempt {kept} met every expectation: Accept this result keeps it." if kept else "")
    task = S.update(task["id"], lambda t: t.update(status="paused", message=f"Paused: {why}. Resume on this card "
                                                                            "gives it a fresh budget in the same job."
                                                                            + keep))
    n = len(task.get("attempts") or [])
    work(task["id"], f"Paused: {why}", "pause")
    S._post(task["id"])
    S._say(task["chat_id"], f"**The script task paused:** {why} (after {n} attempt{'s' if n != 1 else ''}). Its "
                            "job waits; " + (f"Accept this result on its card keeps attempt {kept}, " if kept else "")
                            + "Resume on its card continues it in the same job, Stop ends it.")


def next_step(task_id: str) -> None:
    """After a failed attempt nobody is reading in a turn: another revision turn; after a candidate: its review
    turn; or a pause that says why (the candidate kept, for the user to accept)."""
    S = _scripts()
    task = S.get(task_id)
    if task is None or not alive(task) or task["status"] != "running" or task.get("accepted"):
        return
    rec = record(job_of(task))
    review = rec.get("state") == "review" and task.get("candidate") == rec.get("candidate")
    why = budget_used(task)
    if review and not why and int(task.get("review_rejects") or 0) >= REVIEW_REJECTS:
        why = f"the assistant rejected {REVIEW_REJECTS} results that met every expectation"
    if not settings_store.scripts()["scripts_enabled"]:
        why = "scripts were switched off in Settings → Assistant → Scripts"
    else:
        try:
            from . import assistant as bridge
            if bridge.tier() != "free":
                why = "the assistant's model does not drive tools here, so it cannot revise the script by itself"
        except Exception:  # noqa: BLE001 - no model reachable
            why = "the assistant's model cannot be reached, so it cannot revise the script"
    if why:
        _pause(task, why)
        return
    n = len(task["attempts"])
    S.update(task_id, lambda t: t.__setitem__("revise", {"job_id": t["job_id"], "attempt": n,
                                                          "queued": f"{S._now()}#{uuid.uuid4().hex[:6]}",
                                                          **({"review": task["candidate"]} if review else {})}))
    S._queue_revision(S.get(task_id))


def turn_spent(task_id: str) -> None:
    """A revision turn ended without a new version and without giving up: it counts, and the loop goes on (after
    IDLE_STUCK such turns in a row it pauses as stuck)."""
    S = _scripts()

    def spent(t: dict[str, Any]) -> None:
        t["budget"] = {**budget(t), "used_turns": budget(t)["used_turns"] + 1}
        t["idle_turns"] = int(t.get("idle_turns") or 0) + 1
    task = S.update(task_id, spent)
    k = task["idle_turns"]
    work(task_id, f"No new version in that turn ({k} in a row)", "warn")
    if k >= IDLE_STUCK:
        _pause(task, f"stuck: {k} revision turns in a row brought no new version")
        return
    next_step(task_id)


PASSED = {"assistant": "passed and checked by the assistant", "user": "passed, accepted by you",
          None: "passed, not reviewed"}


def passed_how(rec: dict[str, Any]) -> str:
    """How the job's result was accepted, from the launcher's record (the truth, not the model's words)."""
    return PASSED.get(rec.get("accepted_by") if rec.get("reviewed") else None, PASSED[None])


def success_head(task: dict[str, Any], how: str) -> str:
    n = len(task.get("attempts") or [])
    said = ((task.get("accepted") or {}).get("summary") or "").rstrip(".")
    return (f"**The script task “{_title(task)}” {how.replace('passed and checked', 'passed and was checked')}** "
            f"after {n} attempt{'s' if n != 1 else ''}" + (f": {said}" if said else "") + ".")


def _finish_work(task_id: str, ok: bool, rec: dict[str, Any] | None = None) -> None:
    """The job ended: the block freezes, and a failure ends with one line in the chat (a success goes on with the
    success turn)."""
    S = _scripts()
    first: dict[str, Any] = {}

    def end(t: dict[str, Any]) -> None:
        w = t.get("work")
        if w is None or w.get("ended"):
            return
        w["ended"] = (passed_how(rec or {}) if ok else "stopped" if t["status"] == "stopped"
                      else "gave up" if "gave up" in (t.get("message") or "") else "failed")
        w["ended_at"] = time.time()
        first["yes"] = True
    task = S.update(task_id, end)
    if not first:
        return
    if ok:
        work(task_id)
        return
    work(task_id, f"Ended: {(task.get('message') or 'the job ended').split(' The end of its log:')[0]}", "end",
         detail={"code": task["setup_log"], "output": ""} if task.get("setup_log") else None, after_end=True)
    n = len(task.get("attempts") or [])
    att = f"{n} attempt{'s' if n != 1 else ''}"
    S._say(task["chat_id"], f"**The script task “{_title(task)}” was stopped by you** after {att}."
           if task["status"] == "stopped" else
           f"**The script task “{_title(task)}” ended without a working version** after {att}. "
           + (task.get("message") or ""))
    if task.get("replaced_by") and (S.get(task["replaced_by"]) or {}).get("status") == "awaiting":
        S._post(task["replaced_by"])                 # the new task's card stays the last message


async def _job_ended(task_id: str, job: dict[str, Any] | None, rec: dict[str, Any]) -> None:
    S = _scripts()
    ok = bool(job and job["status"] == "succeeded" and rec.get("state") == "done")
    made = S._outputs_text(S._checks(job)) if ok else ""
    last = "; ".join(rec.get("reasons") or []) or (f"the job ended as {job['status']}" if job else "the job is gone")
    seen: dict[str, Any] = {}
    refused = rec.get("refused")
    why = rec.get("crashed") or refused or last
    if not ok and (_turn_cancels.get(task_id) is not None):
        _turn_cancels[task_id].set()                 # a turn still working on it stops: its job is over
    tail = "\n".join(manager.tail(job["id"], 15))[-1500:] if job is not None and not ok else ""

    def ended(t: dict[str, Any]) -> None:           # a turn that read the passing attempt reports it itself
        seen["in_turn"] = bool(t.get("attempts")) and t["attempts"][-1].get("in_turn") in ("waiting", "seen")
        for a in t.get("attempts") or []:           # an attempt the launcher never ran: refused, not failed
            if a["outcome"] == "running":
                a.update(outcome="refused" if refused else "failed", reasons=[refused or last], error="")
                seen["refused"] = a["n"] if refused else None
        ran = any(a["outcome"] in ("passed", "failed") for a in t.get("attempts") or [])
        if t["status"] in ("stopped", "rejected") or (t["status"] == "failed" and t.get("message")):
            return
        if seen.get("refused"):
            t.update(status="failed", message=REFUSED_TEXT.format(n=seen["refused"], why=refused))
        elif not ok and not ran:                     # it never ran an attempt: the setup, not the script
            t.update(status="failed", setup_failed=True, setup_log=tail,
                     message=SETUP_TEXT.format(why=why) + (f" The end of its log:\n```\n{tail}\n```" if tail else ""))
        elif ok:
            t.update(status="succeeded", message=f"It finished: {made}." if made else "It finished.")
        else:
            t.update(status="failed", message=f"The task's job ended without a working version: {last}.")
        t.pop("revise", None)
    task = S.update(task_id, ended)
    if seen.get("refused"):
        work(task_id, f"Attempt {seen['refused']} was refused before it ran: {refused} (a problem of the job's setup, "
                      "not of the script)", "fail")
    if job is not None and job["status"] == "failed" and job.get("name") and not job["name"].endswith(", failed)"):
        manager.rename(job["id"], job["name"][:-1] + ", failed)" if job["name"].endswith(")") else job["name"] + " (failed)")
    S._post(task_id)
    if job is not None:
        S.refresh_lines(job["id"])
    _finish_work(task_id, ok, rec)
    if task_id in _snippet_live:                    # a snippet still running stops before its scratch goes
        _snippet_live[task_id][2].set()
        for _ in range(150):
            if task_id not in _snippet_live:
                break
            await asyncio.sleep(0.1)
    if settings_store.scripts()["scripts_scratch_cleanup"]:        # its snippets' files go with it
        from . import assistant_script_tidy
        await asyncio.to_thread(assistant_script_tidy.remove_scratch, task_id, "ended")
    by = (task.get("accepted") or {}).get("by") if rec.get("reviewed") else None
    if ok and by != "assistant" and (by == "user" or not seen["in_turn"]):   # the accepting turn reports itself
        S._success_turn(task["chat_id"], task["project_id"], job, depth=0, head=success_head(task, passed_how(rec)))


REFUSED_TEXT = ("The job refused attempt {n} before running it: {why}. This is a problem of the approval or the job's "
                "setup (a harness matter), not a failure of the script.")
SETUP_TEXT = ("The job ended before any attempt ran: {why}. This is a setup problem (the approval or the job), not a "
              "failure of the script.")
_turn_cancels: dict[str, threading.Event] = {}   # task id -> the server turn working on it now


# ── the user's and the model's decisions ─────────────────────────────────────
async def give_up(task_id: str, reason: str, by: str = "the assistant") -> None:
    """End the task's job without a working version, saying why (an explicit, visible outcome)."""
    S = _scripts()
    why = f"{by} gave up: {shorten(reason, 1000)}"
    S.update(task_id, lambda t: (t.update(status="failed", message=why[0].upper() + why[1:] + "."),
                                 t.pop("revise", None)))
    if alive(S.get(task_id)):
        _send(task_id, stop=why)
    S._post(task_id)


async def stop(task_id: str) -> None:
    S = _scripts()
    task = S.get(task_id)
    if alive(task):
        _send(task_id, stop="stopped by you")
        await manager.cancel(task["job_id"])


def resume(task_id: str) -> None:
    """The user's Resume on a paused task: a fresh budget, and the loop goes on in the same job."""
    S = _scripts()
    task = S.get(task_id)
    if task["status"] != "paused" or not alive(task):
        raise S.ScriptError("nothing to resume: its job has ended" if task["status"] == "paused" else
                            "this task is not paused")
    S.update(task_id, lambda t: t.update(status="running", budget=_fresh_budget(), message=None, idle_turns=0,
                                         stuck_from=len(t.get("attempts") or []), review_rejects=0, snippets=0))
    work(task_id, "Resumed by you: a fresh budget and stuck count", "start")
    S._post(task_id)
    next_step(task_id)


def restore() -> None:
    """After a restart: follow every task's job that is still alive (the launcher outlived the server), and end
    the tasks whose job ended meanwhile."""
    S = _scripts()
    for task in S._load().values():
        if is_loop(task) and alive(task):
            ensure_follower(task["id"])
            if task.get("revise") and task["status"] == "running":
                S._queue_revision(task)
        elif is_loop(task) and task.get("job_id") and task["status"] in ("running", "paused", "awaiting"):
            ensure_follower(task["id"])              # it sees the job ended: the task, card and block say how
        elif settings_store.scripts()["scripts_scratch_cleanup"] and scratch_root(task["id"]).exists():
            from . import assistant_script_tidy       # it ended while the server was down
            S._spawn(asyncio.to_thread(assistant_script_tidy.remove_scratch, task["id"], "startup"), None,
                     "removing the scratch of an ended task")


def card(task: dict[str, Any]) -> dict[str, Any]:
    """What the card adds for a task's job: its attempts (with what each produced), the budget, what a pending
    change is, the result waiting for a review (``candidate``) and how the result was accepted."""
    job = job_of(task) if task.get("job_id") else None
    acc = task.get("accepted") or {}
    shown = acc.get("attempt") or task.get("candidate") or next(
        (a["n"] for a in reversed(task.get("attempts") or []) if a["outcome"] == "passed" and a.get("review") != "rejected"),
        None)
    rc = task.get("review_check") if shown and (task.get("review_check") or {}).get("attempt") == shown else {}
    return {"job": {"id": job["id"], "name": job.get("name"), "status": job["status"]} if job else None,
            "loop_attempts": [{k: a.get(k) for k in ("n", "version", "outcome", "reasons", "error", "diff", "note",
                                                       "seconds", "summary", "review")} for a in task.get("attempts") or []],
            "budget": budget(task), "pending": task.get("pending"),
            "candidate": task.get("candidate") if not acc else None, "accepted": acc or None,
            "result": (task["attempts"][shown - 1].get("summary") or []) if shown else [],
            "judged": [{k: p.get(k) for k in ("point", "verdict", "evidence")} for p in (rc or {}).get("points") or []],
            "relapsed": [f["text"] for f in relapsed(task, shown)] if shown else [],
            "unseen_figures": (rc or {}).get("figures") if rc and not rc.get("vision") else []}
