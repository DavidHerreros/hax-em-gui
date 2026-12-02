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
SNIPPETS, SCRATCH_FACTOR = 60, 4                # snippets per approval; their scratch: this many times the outputs
TASK_ROUNDS = 60                                # tool rounds of a turn that works on an approved task (else 16)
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
    elif last is None:
        head = f"Working on {title}: writing the code…"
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
    """A tool call of a turn working on the task, as a step (a snippet writes its own, with its code and output)."""
    if name != "run_snippet":
        work(task_id, tool_text(name, args), "tool")


def work(task_id: str, text: str | None = None, kind: str = "step", detail: dict | None = None) -> None:
    """Add a step to the task's working block (``text``: what really happened, written here) and show the block:
    posted once, at the end of the chat where the loop starts, then changed in place (it never moves)."""
    S = _scripts()
    with S._card_lock:
        def add(t: dict[str, Any]) -> None:
            w = t.setdefault("work", {"started": time.time(), "steps": [], "earlier": 0})
            if text:
                w["steps"].append({"at": time.strftime("%H:%M:%S"), "kind": kind, "text": shorten(text, STEP_CHARS),
                                   **({"detail": detail} if detail else {})})
                extra = len(w["steps"]) - WORK_STEPS
                if extra > 0:
                    del w["steps"][:extra]
                    w["earlier"] = int(w.get("earlier") or 0) + extra
        task = S.update(task_id, add)
        if task is None or not task.get("chat_id"):
            return
        cid, w, line = task["chat_id"], task["work"], work_line(task)
        ended = bool(w.get("ended"))
        msg = {"content": f"{_title(task)}: {line}" if ended else line, "work": {     # content: what the model reads
            "task_id": task_id, "line": line, "state": "ended" if ended else task["status"],
            "steps": w["steps"], "earlier": int(w.get("earlier") or 0),
            "stoppable": not ended and task["status"] in ("running", "paused", "awaiting")}}
        if w.get("mid"):
            if chat_store.manager.patch_posted(cid, w["mid"], **msg) is None:
                return                                  # the chat is gone
        else:
            mid = uuid.uuid4().hex[:12]
            msgs = (chat_store.manager.get(cid) or {}).get("messages") or []
            if chat_store.manager.post(cid, {"role": "assistant", "posted": "work", "id": mid,
                                             "after": S._end_after(msgs), **msg}) is None:
                return
            S.update(task_id, lambda t: t["work"].__setitem__("mid", mid))
    events.publish({"kind": "chat", "chat_id": cid})


# ── the control file (the GUI's side) ────────────────────────────────────────
def _send(task_id: str, version: int | None = None, stop: str | None = None, wait: bool = False,
          accept: int | None = None, by: str | None = None) -> None:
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
                       + dl.envelope_changes(env, t["envelope"]) or ["approval is asked for every version"])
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
        return {**head, "status": "still_running", "note": S.NOT_YET}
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


REVIEW_NOTE = ("It met every expectation the user approved, but it is not final yet: check that the result is what "
               "the user asked for (the request, the expected results and what it produced are above; read_custom_job "
               "and view_map can look closer). Then call accept_result with task_id \"{task_id}\" and a one-sentence "
               "summary of what it produced, or submit a fixed version with propose_script and task_id "
               "\"{task_id}\" whose change_note says what was wrong with the result. Do one of the two.")


def review_material(task: dict[str, Any], n: int) -> dict[str, Any]:
    """What a review reads: the user's request, the expectations, and what attempt ``n`` produced (all bounded)."""
    S = _scripts()
    prop = S._rev(task, task["attempts"][n - 1]["proposal"])
    job = job_of(task)
    return {"request": task.get("request") or "(not recorded)", "program": prop["decl"]["title"],
            "method": prop["decl"]["description"][:1000],
            "expected_results": {e["name"]: e["lines"] for e in prop.get("expected") or []},
            "produced": task["attempts"][n - 1].get("summary") or [],
            "output_folder": f"{job['workdir']}/attempts/{n}/output" if job and job.get("workdir") else None}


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
    said = shorten(summary)

    def acc(t: dict[str, Any]) -> None:
        t["accepted"] = {"attempt": n, "by": by, "summary": said}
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


_snippets_running: set[str] = set()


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
    if not alive(task) or not task.get("envelope"):
        raise S.ScriptError("snippets run only for a task the user approved whose job is alive: propose the plan "
                            "or the script first, and the user approves it on its card")
    if settings_store.scripts()["scripts_approval"] != "task":
        raise S.ScriptError("approval is asked for every run here (Settings → Assistant → Scripts), so snippets "
                            "cannot run: put what you need to try in a version, which the user approves on its card")
    attempts = task.get("attempts") or []
    if attempts and attempts[-1]["outcome"] == "running" or record(job_of(task)).get("state") == "running":
        raise S.ScriptError(f"attempt {len(attempts)} is running: snippets wait for its result")
    if budget_used(task):
        raise S.ScriptError(f"{budget_used(task)}: no snippet runs until the user resumes the task")
    if int(task.get("snippets") or 0) >= SNIPPETS:
        raise S.ScriptError(f"the {SNIPPETS} snippets of this approval are used: write the version")
    prop = next((p for p in reversed(task["proposals"]) if p.get("state") == "approved" and p.get("program")), None)
    prog = custom_programs.program(prop["program"]) if prop else None
    if prog is None:
        raise S.ScriptError("the approved version of this task is not found")
    root = scratch_root(task_id)
    cap = SCRATCH_FACTOR * prog.decl["needs"]["max_output_mb"] << 20
    if snippet.scratch_bytes(root) > cap:
        raise S.ScriptError(f"the scratch folder holds more than {cap >> 20} MB: no snippet runs (it is not removed)")
    if task_id in _snippets_running:
        raise S.ScriptError("a snippet of this task is running: one at a time")
    _snippets_running.add(task_id)
    try:
        n = S.update(task_id, lambda t: t.__setitem__("snippets", int(t.get("snippets") or 0) + 1))["snippets"]
        allow = settings_store.scripts()["scripts_allow_degraded"]
        out = await asyncio.to_thread(snippet.run, prog, prop["values"], root, code, n, allow)
    finally:
        _snippets_running.discard(task_id)
    secs = float(out.get("seconds") or 0)
    task = S.update(task_id, lambda t: t.__setitem__("budget", {**budget(t), "used_s": budget(t)["used_s"] + secs}))
    how = (f"not run: {out['not_run']}" if out.get("not_run") else
           f"exit {out['exit_code']} in {secs:g} s" + (f", stopped by {out['limit_hit']}" if out.get("limit_hit") else ""))
    work(task_id, f"Snippet {n}: {shorten(purpose, 300) or 'a test'} — {how}", "snippet",
         detail={"code": code[:4000], "output": (out.get("output_tail") or out.get("not_run") or "")[-4000:]})
    job = job_of(task)
    return {"snippet": n, **out, "scratch_folder": str(root / snippet.SCRATCH),
            "attempt_outputs": f"{job['workdir']}/attempts/<n>/output (read-only)" if job else None,
            "budget": budget_text(task), "snippets_left": SNIPPETS - n,
            "note": "Scratch is for trying things: never an output, and the final script cannot read it."}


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
    beat, waited = 0.0, None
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
            await asyncio.sleep(S.POLL_S)
    finally:
        _followers.discard(task_id)


async def _attempt_ended(task_id: str, a: dict[str, Any], job: dict[str, Any]) -> None:
    S = _scripts()
    n, passed = a["n"], bool(a.get("passed"))
    error = "" if passed else error_tail(job, n)
    reasons = [str(r)[:500] for r in (a.get("reasons") or [])][:10]
    sig = None if passed else signature(reasons, error, job.get("workdir"))
    from hax_assistant.custom import expect
    produced = [x[:300] for x in expect.summary_lines(a.get("summary"))][:20]
    rec = record(job)
    candidate = passed and rec.get("state") == "review" and rec.get("candidate") == n

    def ended(t: dict[str, Any]) -> None:
        mine = t["attempts"][n - 1]
        mine.update(outcome="passed" if passed else "failed", reasons=reasons, error=error,
                    seconds=a.get("seconds"), returncode=a.get("returncode"), sig=sig, summary=produced)
        t["budget"] = {**budget(t), "used_s": budget(t)["used_s"] + float(a.get("seconds") or 0)}
        S._rev(t, mine["proposal"])["run"] = "candidate" if candidate else "succeeded" if passed else "failed"
        if candidate:
            t["candidate"] = n
    task = S.update(task_id, ended)
    took = f" in {a['seconds']:g} s" if a.get("seconds") is not None else ""
    if candidate:
        work(task_id, f"Attempt {n} met every expectation{took}: {'; '.join(produced) or 'outputs valid'}", "pass")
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
    work(task_id, f"Ended: {task.get('message') or 'the job ended'}", "end")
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

    def ended(t: dict[str, Any]) -> None:           # a turn that read the passing attempt reports it itself
        seen["in_turn"] = bool(t.get("attempts")) and t["attempts"][-1].get("in_turn") in ("waiting", "seen")
        for a in t.get("attempts") or []:           # an attempt the launcher never ran: refused, not failed
            if a["outcome"] == "running":
                a.update(outcome="refused" if refused else "failed", reasons=[refused or last], error="")
                seen["refused"] = a["n"] if refused else None
        if t["status"] in ("stopped", "rejected") or (t["status"] == "failed" and t.get("message")):
            return
        if seen.get("refused"):
            t.update(status="failed", message=REFUSED_TEXT.format(n=seen["refused"], why=refused))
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
    by = (task.get("accepted") or {}).get("by") if rec.get("reviewed") else None
    if ok and by != "assistant" and (by == "user" or not seen["in_turn"]):   # the accepting turn reports itself
        S._success_turn(task["chat_id"], task["project_id"], job, depth=0, head=success_head(task, passed_how(rec)))


REFUSED_TEXT = ("The job refused attempt {n} before running it: {why}. This is a problem of the approval or the job's "
                "setup (a harness matter), not a failure of the script.")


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


def card(task: dict[str, Any]) -> dict[str, Any]:
    """What the card adds for a task's job: its attempts (with what each produced), the budget, what a pending
    change is, the result waiting for a review (``candidate``) and how the result was accepted."""
    job = job_of(task) if task.get("job_id") else None
    acc = task.get("accepted") or {}
    shown = acc.get("attempt") or task.get("candidate") or next(
        (a["n"] for a in reversed(task.get("attempts") or []) if a["outcome"] == "passed" and a.get("review") != "rejected"),
        None)
    return {"job": {"id": job["id"], "name": job.get("name"), "status": job["status"]} if job else None,
            "loop_attempts": [{k: a.get(k) for k in ("n", "version", "outcome", "reasons", "error", "diff", "note",
                                                       "seconds", "summary", "review")} for a in task.get("attempts") or []],
            "budget": budget(task), "pending": task.get("pending"),
            "candidate": task.get("candidate") if not acc else None, "accepted": acc or None,
            "result": (task["attempts"][shown - 1].get("summary") or []) if shown else []}
