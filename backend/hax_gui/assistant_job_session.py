"""A hax job or workflow the chat's assistant launched (free tier), followed as a working session, as a script task is.

Its working block, posted under the turn that launched it and changed in place, says what is being done: the
model's words and tool calls in that turn (from its start, so what it looked at before launching), what the
pre-launch check of the inputs found, the run's state now, the check-ins and the review's verdicts. While the run
works nothing is asked; when it goes silent, stalls, diverges or runs long, a check-in turn gives the model the
signals and it keeps waiting or proposes stopping it. When it ends, one review turn judges it with evidence (the
user's request and fixed points per program, each verdict citing a look of that turn), and the server writes the
outcome, what was checked and what was not verified before the model's words.

Nothing here launches, stops, relaunches or deletes: in a check-in or a review, stop_run and relaunch_run go through
the run monitor's review gates (an OK becomes an Apply in the chat, a calibrated finding is never claimed) and the
user's autonomy level, as today. A job the user asked to follow (watch_run) gets the block and check-ins, no review.
Kept in ``<data_dir>/assistant_job_sessions.json``; followed again after a restart.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import threading
import time
import uuid
from datetime import datetime
from typing import Any

from . import assistant as assistant_bridge
from . import assistant_continue, assistant_monitor, events, jsonfile
from . import assistant_script_loop as script_loop
from . import chats as chat_store
from .config import settings
from .jobs import ACTIVE, job_progress, manager

FILE = "assistant_job_sessions.json"
POLL_S = 3.0
LOSS_S = 60.0                     # the loss curve is read as often as the run monitor reads it
STALL_S = 900.0                   # the run monitor's stall threshold (health.Thresholds.stall_seconds)
MAX_CHECKINS = 6                  # check-in turns per run
MONITOR_STATES = {"diverging": ("diverged",), "stalled": ("stalled", "crashed")}   # the monitor's rules for them
LOOK = ("read_job, inspect_data on its inputs and outputs, find_files in its run folder, analyze_run or "
        "read_hax_source, and name it in the evidence")
_lock = threading.Lock()
_tasks: set[asyncio.Task] = set()
_followers: set[str] = set()
_watch: dict[str, dict] = {}      # session id -> what was last measured


# ── the store ────────────────────────────────────────────────────────────────
def _path():
    return settings.data_dir / FILE


def _load() -> dict[str, Any]:
    data = jsonfile.read(_path(), {})
    return data if isinstance(data, dict) else {}


def get(sid: str) -> dict[str, Any] | None:
    return _load().get(sid)


def update(sid: str, change) -> dict[str, Any] | None:
    settings.ensure_dirs()
    with _lock:
        data = _load()
        s = data.get(sid)
        if s is None:
            return None
        change(s)
        jsonfile.write(_path(), data)
        return s


def of(kind: str, target: str) -> dict[str, Any] | None:
    """The latest session of a job or workflow."""
    found = [s for s in _load().values() if s.get("kind") == kind and s.get("target") == target]
    return max(found, key=lambda s: s.get("created") or 0) if found else None


def _spawn(coro) -> None:
    task = asyncio.get_running_loop().create_task(coro)
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


def _on_loop(loop: asyncio.AbstractEventLoop, f, *a):
    """``f(*a)`` on the event loop, from a turn's worker thread (store and chat writes happen there)."""
    async def run():
        return f(*a)
    return asyncio.run_coroutine_threadsafe(run(), loop).result()


# ── the turn that launches it ────────────────────────────────────────────────
class TurnSteps:
    """A chat turn's tool calls and words, kept from its start: a run it launches takes them into its block, and
    what the turn does after the launch goes there too. Called from the turn's worker thread."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop, self.sessions, self._kept, self._lock = loop, [], [], threading.Lock()

    def add(self, text: str, kind: str = "step") -> None:
        with self._lock:
            if not self.sessions:
                self._kept.append((text, kind))
                return
            sids = list(self.sessions)
        for sid in sids:
            self.loop.call_soon_threadsafe(step, sid, text, kind)

    def tool(self, name: str, args: dict[str, Any]) -> None:
        self.add(script_loop.tool_text(name, args or {}), "tool")

    def note(self, text: str) -> None:
        if (text or "").strip():
            self.add(f"The assistant: {text}", "model")

    def take(self, sid: str) -> list:
        with self._lock:
            kept, self._kept = self._kept, []
            self.sessions.append(sid)
        return kept


# ── the block ────────────────────────────────────────────────────────────────
def _ago(s: float | None) -> str:
    if s is None:
        return "unknown"
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h"


def _what(s: dict[str, Any]) -> str:
    return f"{'Workflow' if s['kind'] == 'workflow' else 'Job'} “{s['name']}”"


def line(s: dict[str, Any]) -> str:
    """The block's one line: the run's state now, then how it ended and what its review found."""
    w, sig = s.get("work") or {}, s.get("watch") or {}
    if s.get("outcome"):
        took = _ago(max(0.0, (w.get("ended_at") or 0) - (s.get("run_started") or w.get("started") or 0)))
        rc = s.get("review_check") or {}
        verdicts = [p.get("verdict") for p in rc.get("points") or []]
        found = (" · reviewing…" if s.get("review") == "running" else
                 " · checked: " + ", ".join(f"{verdicts.count(v)} {v.replace('_', ' ')}"
                                            for v in ("met", "not_met", "cannot_tell") if verdicts.count(v))
                 + (f", {verdicts.count(None)} without a verdict" if verdicts.count(None) else "")
                 if s.get("review") == "done" and verdicts else "")
        return f"{_what(s)}: {s['outcome']} after {took}{found}"
    if not sig:
        return f"{_what(s)}: started, waiting for its first output…"
    parts = [f"{_what(s)}: running {_ago(sig.get('elapsed'))}"]
    if sig.get("step"):
        parts.append(f"step {sig['step']}")
    if sig.get("epochs"):
        parts.append(f"epoch {sig['epoch']}/{sig['epochs']}")
    elif sig.get("frac") is not None:
        parts.append(f"{sig['frac']:.0%}")
    if sig.get("loss") is not None:
        parts.append(f"loss {sig['loss']:.4g}" if math.isfinite(sig["loss"]) else f"loss {sig['loss']}")
    parts.append(f"last output {_ago(sig.get('since'))} ago")
    if sig.get("state") and sig["state"] != "working":
        parts.append(sig["state"])
    return " · ".join(parts)


def _show(sid: str) -> None:
    s = get(sid)
    if s is None or not s.get("chat_id"):
        return
    w, text = s["work"], line(s)
    msg = {"content": text, "work": {"session_id": sid, "line": text, "state": "ended" if s.get("outcome") else
                                     "running", "steps": w["steps"], "earlier": int(w.get("earlier") or 0)}}
    mid = script_loop.show_block(s["chat_id"], w.get("mid"), msg)
    if mid and not w.get("mid"):
        update(sid, lambda x: x["work"].__setitem__("mid", mid))
    if mid:
        events.publish({"kind": "chat", "chat_id": s["chat_id"]})


def step(sid: str, text: str, kind: str = "step") -> None:
    """A step into the session's block (on the event loop)."""
    if update(sid, lambda s: script_loop.add_step(s["work"], text, kind)) is not None:
        _show(sid)


# ── starting ─────────────────────────────────────────────────────────────────
async def start(kind: str, target: str, chat_id: str | None, project_id: str | None, name: str, *,
                request: str = "", precheck: list | None = None, steps: TurnSteps | None = None,
                launched: bool = True, note: str = "") -> str | None:
    """Follow a job or workflow from ``chat_id``: its block, under what the turn says, and its follower."""
    if not chat_id or chat_store.manager.get(chat_id) is None:
        return None
    old = of(kind, target)
    if old is not None and not old.get("outcome"):
        return old["id"]                               # followed already
    sid = uuid.uuid4().hex[:12]
    kept = steps.take(sid) if steps is not None else []
    settings.ensure_dirs()
    with _lock:
        data = _load()
        data[sid] = {"id": sid, "kind": kind, "target": target, "chat_id": chat_id, "project_id": project_id,
                     "name": name, "request": request[:4000], "launched": launched, "created": time.time(),
                     "precheck": list(precheck or []), "checkins": 0, "outcome": None, "review": None,
                     "work": {"started": time.time(), "steps": [], "earlier": 0}}
        jsonfile.write(_path(), data)
    for text, k in kept:
        update(sid, lambda s, text=text, k=k: script_loop.add_step(s["work"], text, k))
    if precheck:
        step(sid, "Pre-launch check of the inputs: " + "; ".join(precheck))
    step(sid, note or (f"Launched {_what(get(sid))}" if launched else f"Following {_what(get(sid))}"),
         "warn" if note else "step")
    ensure_follower(sid)
    return sid


async def unfollow(kind: str, target: str, why: str) -> None:
    s = of(kind, target)
    if s is not None and not s.get("outcome"):
        update(s["id"], lambda x: x.update(outcome="no longer followed", review="skipped"))
        update(s["id"], lambda x: x["work"].update(ended=True, ended_at=time.time()))
        step(s["id"], why, "end")


def ensure_follower(sid: str) -> None:
    if sid not in _followers:
        _followers.add(sid)
        _spawn(_follow(sid))


async def restore() -> None:
    """After a restart: follow the running sessions again; a review that did not happen is not started now."""
    for sid, s in _load().items():
        if not s.get("outcome"):
            update(sid, lambda x: x.__setitem__("checkin_busy", False))
            ensure_follower(sid)
        elif s.get("review") in ("pending", "running"):
            update(sid, lambda x: x.__setitem__("review", "skipped"))


# ── following the run ────────────────────────────────────────────────────────
def _ts(iso: str | None) -> float | None:
    try:
        return datetime.fromisoformat(iso).timestamp() if iso else None
    except ValueError:
        return None


def classify(elapsed: float, since: float | None, expected: float | None, finite: bool) -> str:
    """A running job's state: "diverging" (its loss is NaN or infinite), "stalled" (nothing new for STALL_S),
    "long" (past LONG_FACTOR x what its own pace said), "silent" (nothing new for SILENT_S), else "working"."""
    if not finite:
        return "diverging"
    if since is not None and since >= STALL_S:
        return "stalled"
    if expected and elapsed > expected * script_loop.LONG_FACTOR:
        return "long"
    if since is not None and since >= script_loop.SILENT_S:
        return "silent"
    return "working"


def _loss(workdir: str) -> list[float]:
    from . import watch
    try:
        return watch._loss_series(workdir)
    except Exception:  # noqa: BLE001 - no curve
        return []


async def _measure(job: dict[str, Any], ws: dict[str, Any], step_name: str | None) -> dict[str, Any]:
    """The job's signals now, from what exists: its log's growth, the progress hax prints, its loss curve, time."""
    now = time.time()
    if ws.get("job") != job["id"]:                     # a workflow's next step: a new watch
        ws.pop("frac", None)
        ws.update(job=job["id"], t0=_ts(job.get("started_at")) or now, loss_at=0.0, losses=[])
    elapsed = now - ws["t0"]
    try:
        since = now - max(os.path.getmtime(job.get("log_path") or ""), ws["t0"])
    except OSError:
        since = None
    prog = job_progress(job) or {}
    if prog.get("frac") is not None and prog["frac"] != ws.get("frac"):
        ws["frac"], ws["frac_at"] = prog["frac"], elapsed
    expected = ws["frac_at"] / ws["frac"] if ws.get("frac") and ws["frac"] >= 0.02 else None
    if job.get("workdir") and now - ws["loss_at"] >= LOSS_S:
        ws["losses"], ws["loss_at"] = await asyncio.to_thread(_loss, job["workdir"]), now
    losses = ws["losses"]
    finite = not losses or math.isfinite(losses[-1])
    sig = {"job_id": job["id"], "elapsed": round(elapsed), "since": None if since is None else round(since),
           "expected": None if expected is None else round(expected), "epoch": prog.get("epoch"),
           "epochs": prog.get("epochs"), "frac": prog.get("frac"), "step": step_name,
           "loss": losses[-1] if losses else None, "losses": len(losses),
           "loss_first": next((v for v in losses if math.isfinite(v)), None)}
    sig["state"] = classify(elapsed, since, expected, finite)
    return sig


def plain(sig: dict[str, Any]) -> str:
    quiet = _ago(sig.get("since"))
    return {"working": "working: its log is growing",
            "silent": f"silent: its log has not grown for {quiet}",
            "stalled": f"stalled: nothing new in its log for {quiet}",
            "diverging": f"diverging: its training loss is {sig.get('loss')}",
            "long": f"long: running {_ago(sig['elapsed'])}, past twice the {_ago(sig.get('expected'))} its own pace "
                    "suggested"}[sig["state"]]


def _monitor_said(job_id: str, state: str) -> bool:
    """The run monitor reports this state of this job itself (a rule of it watches the job, or already fired)."""
    kinds = MONITOR_STATES.get(state, ())
    if not kinds:
        return False
    from . import watch
    return job_id in watch.watching() or any(assistant_monitor._finding(job_id, k) for k in kinds)


def _workflow_now(s: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None, str | None, list]:
    """A workflow's status, its running step's job and title, and each step as (title, status, job)."""
    from .workflows import manager as wf_manager
    wf = wf_manager.get(s["target"])
    if wf is None:
        return None, None, None, []
    state, rows, running = wf.get("run_state") or {}, [], (None, None)
    for node in (wf.get("graph") or {}).get("nodes", []):
        st = state.get(node["id"]) or {}
        job = manager.get(st.get("job_id") or "")
        title = node.get("name") or node["program"]
        rows.append((title, job["status"] if job else st.get("status", "pending"), job))
        if job and job["status"] in ACTIVE and running[0] is None:
            running = (job, title)
    return wf["status"], running[0], running[1], rows


async def _follow(sid: str) -> None:
    try:
        while not await _tick(sid, _watch.setdefault(sid, {"seen": {}, "checks": 0, "saved": 0.0})):
            await asyncio.sleep(POLL_S)
    finally:
        _followers.discard(sid)


async def _tick(sid: str, ws: dict[str, Any]) -> bool:
    """One look at the run; True when there is nothing more to follow."""
    try:
        return await _look(sid, ws)
    except Exception:  # noqa: BLE001 - a failed look is tried again at the next tick
        logging.getLogger(__name__).exception("following a launched run")
        return False


async def _look(sid: str, ws: dict[str, Any]) -> bool:
    s = get(sid)
    if s is None or s.get("outcome"):
        return True
    if s["kind"] == "job":
        job = manager.get(s["target"])
        status, running, title = (job or {}).get("status"), job, None
        ended = job is None or status not in ACTIVE
    else:
        status, running, title, rows = _workflow_now(s)
        ended = status is None or status not in assistant_continue.WF_RUNNING
        for t, st, j in rows:                          # a workflow's steps, as they start and end
            if j is not None and ws["seen"].get(j["id"]) != st:
                ws["seen"][j["id"]] = st
                step(sid, f"Step “{t}”: {st} (job {j['id']})", "fail" if st == "failed" else "step")
    if ended:
        await _ended(sid, status or "gone")
        return True
    if running is None or running.get("status") != "running":
        return False
    sig = await _measure(running, ws, title)
    if sig["state"] != (s.get("watch") or {}).get("state") or time.time() - ws["saved"] >= script_loop.SAVE_S:
        ws["saved"] = time.time()
        update(sid, lambda x: x.update(watch=dict(sig), run_started=x.get("run_started") or ws["t0"]))
        _show(sid)
    n = ws["checks"]
    due = (script_loop.CHECKS[n] if n < len(script_loop.CHECKS) else
           script_loop.CHECKS[-1] + script_loop.CHECK_EVERY * (n - len(script_loop.CHECKS) + 1))
    if time.time() - s["created"] >= due:
        ws["checks"] += 1
        _maybe_checkin(sid, s, sig)
    return False


# ── check-ins ────────────────────────────────────────────────────────────────
def _free() -> bool:
    try:
        return assistant_bridge.tier() == "free"
    except Exception:  # noqa: BLE001 - no model reachable
        return False


def _maybe_checkin(sid: str, s: dict[str, Any], sig: dict[str, Any]) -> None:
    """A check-in turn when the run does not simply work, unless the monitor reports that itself, the model cannot
    be asked, the check-ins are used up or one is already under way."""
    if sig["state"] == "working" or _monitor_said(sig["job_id"], sig["state"]) or not _free():
        return
    if s.get("checkins", 0) >= MAX_CHECKINS or s.get("checkin_busy") or chat_store.manager.get(s["chat_id"]) is None:
        return
    update(sid, lambda x: x.update(checkins=x.get("checkins", 0) + 1, checkin_busy=True))
    assistant_monitor.when_free(s["chat_id"], lambda: _spawn(_checkin(sid, sig)))


def _checkin_prompt(s: dict[str, Any], sig: dict[str, Any]) -> str:
    job = manager.get(sig["job_id"]) or {}
    said = [k for k in ("diverged", "stalled", "crashed", "rising", "plateau", "not_learning")
            if assistant_monitor._finding(sig["job_id"], k)]
    loss = ("no loss curve read" if sig.get("loss") is None else
            f"training loss: {sig['losses']} points, first {sig['loss_first']}, last {sig['loss']}")
    pace = (f"epoch {sig['epoch']} of {sig['epochs']}" if sig.get("epochs") else
            f"{sig['frac']:.0%} done" if sig.get("frac") is not None else "no progress line printed yet")
    return (f"[automatic check-in on a run you {'launched' if s.get('launched') else 'follow'}] {_what(s)}"
            + (f", step “{sig['step']}”" if sig.get("step") else "")
            + f" (job id {sig['job_id']}, run folder {job.get('workdir')}) has run {_ago(sig['elapsed'])}: "
            f"{plain(sig)}. Signals: last log output {_ago(sig.get('since'))} ago; {pace}"
            + (f"; its own pace suggests about {_ago(sig['expected'])} in all" if sig.get("expected") else "")
            + f"; {loss}."
            + (f" The run monitor has already posted: {', '.join(said)} — do not repeat it." if said else "")
            + " Look if you need to (read_job for its log), then decide: keep_waiting(reason) when it makes progress "
            "or needs the time, or propose stopping it with stop_run (it is not stopped by itself: the user "
            "decides). One or two sentences for the user.")


async def _checkin(sid: str, sig: dict[str, Any]) -> None:
    s = get(sid)
    decided: dict[str, Any] = {}

    def keep_waiting(ctx, reason):
        decided["keep"] = " ".join(str(reason or "").split())[:300] or "no reason given"
        return {"status": "waiting", "note": "It keeps running; the next check-in or its review comes later."}
    from hax_assistant.agent import Tool
    from hax_assistant.llm.base import ToolSpec
    extra = [Tool(ToolSpec("keep_waiting", "At a check-in: let the run go on (it makes progress or needs the time).",
                           {"type": "object", "properties": {"reason": {"type": "string", "description":
                                                                        "why, in a sentence"}},
                            "required": ["reason"]}), keep_waiting)]
    try:
        if s is None or s.get("outcome") or (manager.get(sig["job_id"]) or {}).get("status") not in ACTIVE:
            return
        step(sid, f"Check-in: {plain(sig)}", "warn")
        text, review = await _server_turn(sid, sig["job_id"], _checkin_prompt(s, sig), extra, "checkin")
        if review.get("proposed"):
            kind = f"checkin{get(sid)['checkins']}"
            assistant_monitor._post(s["chat_id"], sig["job_id"], kind, "\n\n".join(
                [f"**Check-in** — {_what(s)}: {plain(sig)}", text or "(no words)",
                 "Waiting for your OK: nothing is stopped until you click Apply."]), "review",
                rule=None, proposed=review["proposed"], resolved=None)
            assistant_monitor._update_finding(sig["job_id"], kind, proposed=review["proposed"])
            step(sid, "Check-in: the assistant proposes stopping it — waiting for your OK (Apply, below)", "warn")
        elif "keep" in decided:
            step(sid, f"Check-in: keep waiting — {decided['keep']}")
        else:
            step(sid, "Check-in: " + (script_loop.shorten(text, 300) if text else "no decision; it keeps running"))
    finally:
        update(sid, lambda x: x.__setitem__("checkin_busy", False))


async def _server_turn(sid: str, job_id: str, prompt: str, extra: list, kind: str,
                       max_steps: int | None = None) -> tuple[str, dict[str, Any]]:
    """One server turn about the run, with the monitor review's gates: it launches nothing, and a stop or relaunch
    it wants becomes a proposal (an Apply in the chat), never an act. Its tool calls and words go to the block."""
    s = get(sid)
    review = {"job_id": job_id, "kind": kind, "calibrated": False, "proposed": None, "acted": None}
    reply: dict[str, Any] = {}
    rec = {"chat_id": s["chat_id"], "project_id": s.get("project_id"), "depth": 0, "max_steps": max_steps}

    def on_tool(name, args):
        step(sid, script_loop.tool_text(name, args or {}), "tool")
        if name in script_loop.LOOK_TOOLS:
            looked({"kind": name, "what": script_loop.shorten(" ".join(str(v) for v in (args or {}).values()), 200)},
                   sid)

    def on_note(text):
        if (text or "").strip():
            step(sid, f"The assistant: {text}", "model")
    await assistant_continue._turn(rec, prompt, reply=reply, on_tool=on_tool, on_note=on_note, review=review,
                                   extra=extra)
    if reply.get("error"):
        step(sid, f"The assistant could not be asked ({script_loop.shorten(reply['error'], 200)})", "warn")
    return (reply.get("text") or "").strip(), review


# ── the end: one review with evidence ────────────────────────────────────────
def _program_points(job: dict[str, Any] | None, facts: list) -> list[str]:
    """What a finished job of this program must have produced, as the server knows it."""
    from . import adapters
    if job is None:
        return []
    prog, args, wd = job["program"], job.get("args") or {}, job.get("workdir")
    kinds, mode, out = adapters.job_produces(prog, args), args.get("mode"), []
    rows = next((f.split(": ")[1].split(" rows")[0] for f in facts if f.startswith("particles ") and " rows" in f), None)
    if mode == "predict":
        out.append(f"its predicted latents have one row per particle of --md ({rows or 'its'} particles)")
    if any(k.endswith("_model") for k in kinds):
        ckpt = adapters._CHECKPOINT_DIR.get(prog)
        out.append("its trained network was saved" + (f" ({wd}/{ckpt})" if ckpt and wd else ""))
        out.append("its training loss decreased and stayed finite")
    if prog == "decode_states_from_latents":
        out.append("one decoded map per state of its --latents_file, each finite and not constant")
    for kind in ("volume", "mask", "half_maps"):
        if kind in kinds:
            out.append(f"its {kind.replace('_', ' ')} output exists and is finite and not constant")
    if "particles" in kinds and prog == "preprocess_particles":
        out.append(f"its preprocessed particles keep every particle of --md ({rows or 'all its'} rows)")
    return out or [f"its outputs exist in its run folder {wd}"]


def points(s: dict[str, Any], rows: list) -> list[str]:
    """The fixed points of a finished run: it ended without error, and what its program must have produced; for a
    workflow, every step and that each step's outputs fed the next."""
    if s["kind"] == "job":
        job = manager.get(s["target"])
        return [f"{_what(s)} finished without error (its status and the end of its log)"] + \
            _program_points(job, s.get("precheck") or [])
    from .workflows import manager as wf_manager
    wf = wf_manager.get(s["target"]) or {}
    nodes = {n["id"]: n.get("name") or n["program"] for n in (wf.get("graph") or {}).get("nodes", [])}
    out = [f"every step of {_what(s)} finished without error ({len(rows)} steps)"]
    for title, _, job in rows:
        out += [f"step “{title}”: {p}" for p in _program_points(job, s.get("precheck") or [])[:2]]
    edges = [f"“{nodes.get(e['from'])}” → “{nodes.get(e['to'])}” --{e['field']}"
             for e in (wf.get("graph") or {}).get("edges", [])]
    if edges:
        out.append("each step's outputs fed the next: " + "; ".join(edges[:6]))
    return out[:script_loop.MAX_POINTS - 2]


def looked(entry: dict[str, Any], sid: str) -> None:
    def add(s: dict[str, Any]) -> None:
        rc = s.get("review_check")
        if rc is not None and s.get("review") == "running":
            rc["looked"] = (rc.get("looked") or [])[-60:] + [entry]
    update(sid, add)


def check_result(sid: str, point: Any, verdict: str, evidence: str) -> dict[str, Any]:
    """The review's verdict on one point of the run, with the same rules as a script result's (script_loop.judge)."""
    s = get(sid)
    if s is None or s.get("review") != "running":
        raise ValueError("no run is under review now")
    rc = s["review_check"]
    p, why = script_loop.judge(rc, point, verdict, evidence, LOOK)
    if p is None:
        raise ValueError(why)
    update(sid, lambda x: x["review_check"].__setitem__("points", rc["points"]))
    if why:
        raise ValueError(why)
    step(sid, f"Checked: {p['point']} — {verdict.replace('_', ' ')}: {p['evidence']}",
         {"met": "pass", "not_met": "fail"}.get(verdict, "warn"))
    left = [f"{k + 1}. {x['point']}" for k, x in enumerate(rc["points"]) if not x["verdict"]]
    return {"recorded": {"point": p["point"], "verdict": verdict, "evidence": p["evidence"]}, "open_points": left}


def _review_prompt(s: dict[str, Any], status: str, rows: list) -> str:
    rc = s["review_check"]
    job = manager.get(s["target"]) if s["kind"] == "job" else None
    where = (f" (job id {job['id']}, program {job['program']}, run folder {job.get('workdir')})" if job else
             " (its steps: " + "; ".join(f"“{t}” {st}" + (f" job {j['id']}" if j else "") for t, st, j in rows) + ")")
    return (f"[automatic review of a run you launched] {_what(s)}{where} has ended as {status}. The user's request: "
            f"«{s.get('request') or '(not recorded)'}». Before you say whether it worked, judge it with evidence: for "
            "each point, look in this turn (read_job for its log, inspect_data on its inputs and outputs, find_files "
            "in its run folder, analyze_run, read_hax_source) and record check_result(point, met|not_met|cannot_tell, "
            "evidence citing that look). Points:\n" + "\n".join(f"{k + 1}. {p['point']}" for k, p in
                                                              enumerate(rc["points"]))
            + "\nAdd a point for anything else the request asks for (check_result with its words). The run cannot be "
            "undone: for a point not met, say what is wrong with the evidence and propose the next step (e.g. a "
            "relaunch with changes, for the user to approve); launch, stop or relaunch nothing now. Then say in a "
            "few sentences what the run produced.")


async def _ended(sid: str, status: str) -> None:
    """The run ended: the block says how; a run the assistant launched gets one review turn (free tier)."""
    now, s = time.time(), get(sid)
    if s is None or s.get("outcome"):
        return                                         # one end, one review
    s = update(sid, lambda x: x.update(outcome=status))
    update(sid, lambda x: x["work"].update(ended=True, ended_at=now))
    step(sid, f"Ended: {status}", "end" if status != "succeeded" else "pass")
    if (not s.get("launched") or status not in ("succeeded", "failed") or not _free()
            or chat_store.manager.get(s["chat_id"]) is None):
        update(sid, lambda x: x.__setitem__("review", "skipped"))
        return
    rows = _workflow_now(s)[3] if s["kind"] == "workflow" else []
    rc = {"points": [{"point": p, "source": "fixed", "verdict": None, "evidence": "", "tries": 0}
                     for p in points(s, rows)], "derived": True, "looked": [], "figures": [], "vision": False}
    update(sid, lambda x: x.update(review="pending", review_check=rc))
    assistant_monitor.when_free(s["chat_id"], lambda: _spawn(_review(sid, status, rows)))


async def _review(sid: str, status: str, rows: list) -> None:
    s = update(sid, lambda x: x.__setitem__("review", "running"))
    _show(sid)
    aloop, job_id = asyncio.get_running_loop(), _focus(s, rows)
    try:
        def check(ctx, point, verdict, evidence=""):
            return _on_loop(aloop, check_result, sid, point, str(verdict or ""), str(evidence or ""))
        from hax_assistant.agent import Tool
        from hax_assistant.llm.base import ToolSpec
        extra = [Tool(ToolSpec("check_result", "In this review: your verdict on one point of the run (its number or "
                                               "its words), with the evidence you looked at in this review: met and "
                                               "not_met cite it (read_job, inspect_data, find_files, analyze_run, "
                                               "read_hax_source); cannot_tell says why.",
                               {"type": "object", "properties": {
                                   "point": {"type": "string"},
                                   "verdict": {"type": "string", "enum": list(script_loop.VERDICTS)},
                                   "evidence": {"type": "string", "description": "what you looked at and what it "
                                                                                 "showed"}},
                                "required": ["point", "verdict", "evidence"]}), check)]
        text, _ = await _server_turn(sid, job_id, _review_prompt(s, status, rows), extra, "run_review",
                                     max_steps=script_loop.TASK_ROUNDS)
    except Exception as exc:  # noqa: BLE001 - the block and the line say the run's outcome anyway
        text = f"(the review could not run: {exc})"
    s = update(sid, lambda x: x.__setitem__("review", "done"))
    rc = s.get("review_check") or {}
    missed = [p["point"] for p in rc.get("points") or [] if p.get("verdict") == "not_met"]
    took = _ago(max(0.0, (s["work"].get("ended_at") or 0) - (s.get("run_started") or s["work"].get("started") or 0)))
    head = f"**{_what(s)} — {status}** (after {took})"
    body = "\n\n".join(x for x in (head, script_loop.review_text(rc), text) if x)
    card: dict[str, Any] = {}
    if missed:
        body += ("\n\nNot met: " + "; ".join(missed) + ". Nothing was relaunched or stopped: Continue asks the "
                 "assistant to go on with the next step it proposed, with your usual confirmations.")
        card["next"] = {"prompt": f"Go on with the next step you proposed after reviewing {_what(s)} (not met: "
                                  + "; ".join(missed) + ").", "shown": "Continue: the proposed next step",
                        "used": False}
    assistant_continue._post(s["chat_id"], body, **card)        # an ended run: nothing for stop or relaunch to act on
    step(sid, "Review ended: " + (f"not met: {'; '.join(missed)}" if missed else "see the message below"),
         "fail" if missed else "pass")


def _focus(s: dict[str, Any], rows: list) -> str:
    """The job a review is about: the run's own, or a workflow's failed step, else its last step that ran."""
    if s["kind"] == "job":
        return s["target"]
    return next((j["id"] for _, st, j in rows if j and st == "failed"),
                next((j["id"] for _, _, j in reversed(rows) if j), s["target"]))


def review_state(kind: str, target: str) -> str | None:
    """For a chat that goes on after this run: None (no review), "pending" (not done yet), "problems" (a point not
    met) or "ok"."""
    s = of(kind, target)
    if s is None or not s.get("launched") or s.get("review") == "skipped":
        return None
    if s.get("review") in (None, "pending", "running"):     # None: its end is not recorded yet
        return "pending"
    return "problems" if any(p.get("verdict") == "not_met" for p in (s.get("review_check") or {}).get("points") or []) \
        else "ok"
