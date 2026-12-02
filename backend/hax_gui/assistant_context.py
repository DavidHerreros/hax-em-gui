"""One continuous model context per chat (free tier): its transcript, its meter and its compaction.

Every turn of a chat — the user's, or one the server starts (a script task's first version, revision, review or
check-in, a run monitor's review, the next step after a run) — goes on from the chat's transcript, so the model sees
what it said, called and read before (hax_assistant.transcript). A turn works on the transcript as it found it plus
its own messages; when it ends, is cancelled or fails, its messages are added as one block with every call answered,
in the order the turns end, after a one-line note when another turn's block was added meanwhile. No lock is held
over a model call.

Stored in <data_dir>/assistant_context/<chat id>.json (chats live in the GUI's database under the data folder, not
in a project, so no script attempt can read it), written atomically; <chat id>.before.json keeps the transcript as it
was before the last compaction. The meter is the last request's tokens (the server's count, else an estimate)
against the model's context size (the user's Settings, else what the model server tells).
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from typing import Any, Optional

from hax_assistant import transcript
from hax_assistant.llm.base import Message

from . import chats as chat_store
from . import events, jsonfile, settings_store
from .config import settings

DIR = "assistant_context"
SEED_MESSAGES = 20                      # a chat from before starts from its last visible messages, as turns did
NOTE_ITEMS, NOTE_CHARS = 10, 600        # what the server posted since the model's last turn: at most, each
POSTED_KINDS = ("script", "job_status", "continue", "watch", "review", "context")
CODE_CHARS, NOTES_CHARS = 12000, 4000   # the state message: a task's code, the project's notes (newest part)
WARN_FULL, WARN_OVER, WARN_SHORT = 0.98, 1.1, 0.8   # cut: the prompt fills the size, or far less came than was sent
OTHER_TURN = "[server] Another turn of this chat ended while this one ran; its messages are just above this one."
STATE_HEAD = "[server] The current state, from the server's own records (not from any summary):\n\n"
TRUNCATED = ("**The model server is cutting this conversation.** It holds {size} tokens and this chat's request was "
             "about {sent}: the model does not see all of it. Raise the model's context length (Settings → "
             "Assistant → Context) or compact the conversation (click the context meter above).")
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_locks: dict[str, threading.Lock] = {}
_guard = threading.Lock()
_anon: dict[str, Any] = {}
_meters: dict[str, dict] = {}
_compacting: set[str] = set()
queued: set[str] = set()                # the user's compactions waiting for the chat's running turn to end
SUGGEST = ("This model can hold {max} tokens, but Ollama runs it with {in_force} (its num_ctx) while every request "
           "already carries about {fixed} of instructions and tools. Raising the context size in Settings → "
           "Assistant → Context gives long tasks room before the conversation has to be compacted.")


def _lock(cid: str) -> threading.Lock:
    with _guard:
        return _locks.setdefault(cid, threading.Lock())


def _path(cid: str, before: bool = False):
    if not isinstance(cid, str) or not _ID.fullmatch(cid):
        raise ValueError("not a chat id")
    return settings.data_dir / DIR / f"{cid}{'.before' if before else ''}.json"


def _read(cid: str, before: bool = False) -> dict[str, Any]:
    data = jsonfile.read(_path(cid, before), None)
    return data if isinstance(data, dict) else {}


def _write(cid: str, data: dict[str, Any], before: bool = False) -> None:
    settings.ensure_dirs()
    jsonfile.write(_path(cid, before), data)


def _messages(data: dict[str, Any]) -> list[Message]:
    return [transcript.from_dict(d) for d in data.get("messages") or [] if isinstance(d, dict)]


def _k(n: Optional[int]) -> str:
    return "?" if n is None else f"{n / 1000:.1f}k" if n < 10_000 else f"{round(n / 1000)}k"


def _publish(event: dict[str, Any], aloop=None) -> None:
    if aloop is not None:
        try:
            aloop.call_soon_threadsafe(events.publish, event)
            return
        except RuntimeError:            # the loop is gone
            return
    events.publish(event)


def _post(cid: str, msg: dict[str, Any], aloop=None) -> Optional[str]:
    from . import assistant_scripts
    msgs = (chat_store.manager.get(cid) or {}).get("messages") or []
    mid = uuid.uuid4().hex[:12]
    if chat_store.manager.post(cid, {"role": "assistant", "id": mid, "after": assistant_scripts._end_after(msgs),
                                     **msg}) is None:
        return None
    _publish({"kind": "chat", "chat_id": cid}, aloop)
    return mid


# ── the model's context size and the per-chat pieces of a request ────────────
def model_key(session) -> str:
    return f"{session.settings.base_url}|{session.settings.model}"


def size_info(session) -> dict[str, Any]:
    """The context size in force: the user's (Settings), else what the model server tells, else unknown."""
    try:
        detected = dict(getattr(session.backend, "context_size", lambda: {})() or {})
    except Exception:  # noqa: BLE001 - unknown
        detected = {}
    found = detected.get("in_force") or detected.get("max")
    mine = settings_store.context()["context_sizes"].get(model_key(session))
    return {"size": mine or found, "source": "set in Settings" if mine else detected.get("source") if found else None,
            "detected": detected, "model": session.settings.model, "key": model_key(session)}


def anonymizer(cid: str):
    """The chat's own placeholder mapping (stable over its turns and restarts; kept with its transcript)."""
    from hax_assistant.llm.anonymize import Anonymizer
    with _guard:
        if cid not in _anon:
            _anon[cid] = Anonymizer(_read(cid).get("anon"))
        return _anon[cid]


def chat_kwargs(cid: str, session) -> dict[str, Any]:
    from hax_assistant.llm.anonymize import AnonymizingBackend
    kw: dict[str, Any] = {}
    if isinstance(session.backend, AnonymizingBackend):
        kw["anonymizer"] = anonymizer(cid)
    mine = settings_store.context()["context_sizes"].get(model_key(session))
    if mine and getattr(session.settings, "is_ollama", False):
        kw["num_ctx"] = mine                        # Ollama takes the size per request
    return kw


# ── what the server knows, said by the server ────────────────────────────────
def _task_state(t: dict[str, Any]) -> str:
    from . import assistant_scripts as S
    from . import assistant_script_loop as loop
    approved = [p for p in t.get("proposals") or [] if p.get("state") == "approved"]
    prop = approved[-1] if approved else t["proposals"][-1]
    decl = {k: v for k, v in prop["decl"].items() if k != "provenance"}
    waits = {"awaiting": "it waits for the user's click on its card", "paused": "it is paused until the user resumes "
             "it on its card", "running": "its job runs"}.get(t["status"], t["status"])
    if t["status"] == "running" and t.get("job_id"):
        state = loop.record(loop.job_of(t)).get("state")
        waits = {"waiting": "its job waits for your next version", "review": "a passing attempt waits for your "
                 "review", "running": "an attempt is running"}.get(state, waits)
    expected = "\n".join(f"- {e['name']}: {'; '.join(e['lines'])}" for e in prop.get("expected") or [])
    attempts = "\n".join(f"- attempt {a['n']} (version {a.get('version')}): {a['outcome']}"
                         + (f" — {'; '.join(a.get('reasons') or [])[:400]}" if a.get("reasons") else "")
                         for a in t.get("attempts") or []) or "- none yet"
    code = prop.get("plan") if prop.get("plan") and not t.get("attempts") else S._source(prop.get("program"),
                                                                                         prop.get("code") or "")
    return (f"Script task {t['id']} “{decl.get('title') or decl.get('name')}” (status {t['status']}): {waits}. "
            f"Job {t.get('job_id') or '(not started)'}; {loop.budget_text(t)}; {loop.snippet_count(t)}.\n"
            f"Its declaration:\n```json\n{json.dumps(decl, indent=1)}\n```\n"
            f"Its inputs, as approved:\n{S._inputs_text(decl, prop.get('values') or {}, prop.get('params') or {})}\n"
            + (f"Its expected results (approved by the user):\n{expected}\n" if expected else "")
            + f"Its current {'plan' if code is prop.get('plan') else 'code'} (revision {prop['n']}):\n```\n"
            f"{code[:CODE_CHARS]}\n```\nIts attempts:\n{attempts}")


def state_message(cid: str) -> Optional[Message]:
    """The chat's state from the server's records: its project and runs, the project's notes, and each script task
    of the chat that is not over (declaration, approved inputs and expected results, code, attempts, budget, who
    it waits for). Added at a compaction and when an older chat's transcript starts."""
    from . import assistant as bridge
    from . import projects
    from .jobs import manager
    chat = chat_store.manager.get(cid) or {}
    parts = []
    pid = chat.get("project_id")
    if pid:
        p = projects.get(pid) or {}
        parts.append(f"The chat's project: {p.get('name') or pid} (folder {projects.dir_for(pid)}).")
        notes = bridge.project_notes(pid)
        if notes:
            parts.append("The project's notes (newest part):\n" + notes[-NOTES_CHARS:])
    runs = [manager.get(j) for j in _read(cid).get("runs") or []]
    if any(runs):
        parts.append("Runs attached to this chat: " + "; ".join(
            f"{j['id']} “{j.get('name') or j['program']}” ({j['program']}, {j['status']}, run folder "
            f"{j.get('workdir')})" for j in runs if j))
    parts += [_task_state(t) for t in _alive_tasks(cid)]
    return Message(role="user", server=True, content=STATE_HEAD + "\n\n".join(parts)) if parts else None


def _alive_tasks(cid: str) -> list[dict[str, Any]]:
    """The chat's script tasks that are not over (their job runs or waits, or their card waits for a click)."""
    from . import assistant_scripts
    from . import assistant_script_loop as loop
    return [t for t in sorted(assistant_scripts._load().values(), key=lambda t: t.get("created") or "")
            if t.get("chat_id") == cid and loop.is_loop(t) and t["status"] in ("running", "paused", "awaiting")
            and t.get("proposals")]


def _seed(visible: list) -> list[Message]:
    """An older chat's start: its last visible messages, as its turns used to read them."""
    picked = [m for m in visible if isinstance(m, dict) and m.get("role") in ("user", "assistant")
              and (m.get("content") or "").strip() and not m.get("moved") and not m.get("stub")
              and m.get("posted") not in ("work", "compact")][-SEED_MESSAGES:]
    return [Message(role=m["role"], content=m["content"]) for m in picked]


def _since(data: dict[str, Any], chat_msgs: list, base: list[Message]) -> tuple[Optional[Message], set]:
    """What the server posted in the chat since the model's last turn (its own words left out), as one server note,
    and the ids of every posted message now shown."""
    covered = set(data.get("covered") or [])
    said = [m.content.strip() for m in base if m.role == "assistant" and len((m.content or "").strip()) >= 20]
    items = []
    for m in chat_msgs:
        if not isinstance(m, dict) or not m.get("posted") or m.get("id") in covered or m.get("stub") \
                or m.get("moved") or m.get("posted") not in POSTED_KINDS:
            continue
        text = m.get("content") or ""
        for s in said:
            text = text.replace(s, "")
        text = " ".join(text.split())
        if len(text) >= 15:
            items.append(text if len(text) <= NOTE_CHARS else text[:NOTE_CHARS] + "…")
    seen = {m["id"] for m in chat_msgs if isinstance(m, dict) and m.get("posted") and m.get("id")}
    items = items[-NOTE_ITEMS:]
    note = Message(role="user", server=True, content="[server] Shown in the chat since your last turn:\n"
                   + "\n".join(f"- {x}" for x in items)) if items else None
    return note, seen


# ── turns ────────────────────────────────────────────────────────────────────
class ChatTurn(transcript.Turn):
    """A turn of a chat on its transcript: the meter after each request, a compaction before one when the last
    request filled the context past the user's threshold."""

    def __init__(self, cid: str, base: list[Message], snap: tuple, session, aloop=None, on_step=None) -> None:
        super().__init__(base, chat_kwargs(cid, session))
        self.cid, self.snap, self.session, self.aloop, self.on_step = cid, snap, session, aloop, on_step
        self.covered: set = set()
        self.compaction: Optional[dict] = None
        self.size = size_info(session)
        self.last_prompt = (meter(cid) or {}).get("prompt")

    def before_request(self, system, tools) -> None:
        ctx, size = settings_store.context(), self.size["size"]
        if not ctx["context_auto"] or not size or self.last_prompt is None \
                or self.last_prompt <= ctx["context_auto_at"] * size:
            return
        self.last_prompt = None                     # one try until the next request says how full it is
        try:
            new, info = compact(self.cid, self.base + self.log[self.folded:], self.session, self.size,
                                self.chat_kwargs, before=(meter(self.cid) or {}).get("prompt"),
                                fixed=transcript.estimate(list(system), tools))
        except transcript.CompactionError as e:
            _failed(self.cid, str(e), self.aloop)
            return
        self.base, self.folded, self.compaction = new, len(self.log), info
        if self.on_step is not None:
            self.on_step(f"Compacted the conversation the model sees: {_k(info['before'])} → "
                         f"{_k(info['after'])} tokens")
        _compacted(self.cid, info, transcript.estimate(list(system) + self.view(), tools), self.size, self.aloop)

    def on_usage(self, usage: dict, sent: list[Message], tools, said: str = "") -> None:
        self.last_prompt = record(self.cid, usage, sent, tools, said, self.size, self.aloop)


def begin(cid: str, session, visible: Optional[list] = None, runs: Optional[list] = None, aloop=None,
          on_step=None) -> ChatTurn:
    """A turn of ``cid`` starts: its transcript (begun from ``visible``, else the chat's messages, for a chat that
    has none yet) and a server note of what was posted since the model's last turn."""
    chat_msgs = [m for m in (chat_store.manager.get(cid) or {}).get("messages") or [] if isinstance(m, dict)]
    with _lock(cid):
        data = _read(cid)
        if "messages" not in data:
            base = _seed(visible or chat_msgs)
            data = {"messages": [transcript.to_dict(m) for m in base], "version": 0, "epoch": 0,
                    "covered": sorted({m["id"] for m in chat_msgs if m.get("posted") and m.get("id")}),
                    "runs": list(runs or [])}
            state = state_message(cid) if _alive_tasks(cid) else None   # their code, which prompts leave out
            if state is not None:
                data["messages"].append(transcript.to_dict(state))
            _write(cid, data)
        elif runs and runs != data.get("runs"):
            data["runs"] = list(runs)
            _write(cid, data)
        base = _messages(data)
        note, seen = _since(data, chat_msgs, base)
    turn = ChatTurn(cid, base, (len(base), data.get("version", 0), data.get("epoch", 0)), session, aloop, on_step)
    turn.covered = seen
    if note is not None:
        turn.log.append(note)
    return turn


def finish(turn: ChatTurn) -> None:
    """The turn's messages join the transcript as one block (every call answered); a compaction in the turn replaces
    the older part, unless another compaction came first."""
    cid = turn.cid
    with _lock(cid):
        data = _read(cid)
        stored = _messages(data)
        n0, v0, e0 = turn.snap
        if turn.compaction is not None and data.get("epoch", 0) == e0:
            others = stored[n0:]
            new = turn.base + others + ([transcript.from_dict({"role": "user", "server": True, "content": OTHER_TURN})]
                                        if others else []) + transcript.close(turn.log[turn.folded:])
            _write(cid, {k: v for k, v in data.items() if k in ("messages", "version", "epoch")}, before=True)
            data["epoch"] = e0 + 1
            data["compacted"] = {k: v for k, v in turn.compaction.items() if k != "usage"}
        else:
            new = stored + ([transcript.from_dict({"role": "user", "server": True, "content": OTHER_TURN})]
                            if data.get("version", 0) != v0 else []) + transcript.close(turn.log)
        data["messages"] = [transcript.to_dict(m) for m in transcript.stored(transcript.close(new))]
        data["version"] = data.get("version", 0) + 1
        data["covered"] = sorted(set(data.get("covered") or []) | turn.covered)
        if cid in _anon:
            data["anon"] = _anon[cid].state()
        if cid in _meters:
            data["meter"] = _meters[cid]
        _write(cid, data)
    _publish({"kind": "chat_context", "chat_id": cid}, turn.aloop)


# ── the meter ────────────────────────────────────────────────────────────────
def record(cid: str, usage: dict, sent: list[Message], tools, said: str, size: dict, aloop=None) -> int:
    """A request of the chat ended: its tokens (the server's, else estimated) on the meter; a request the server
    cut (it fills the size, or far less came than was sent) warns once per chat. Returns the prompt's tokens."""
    est = transcript.estimate(sent, tools)
    prompt, done = usage.get("prompt_tokens"), usage.get("completion_tokens")
    estimated = not isinstance(prompt, int)
    if estimated:
        prompt, done = est, int(len(said or "") / transcript.CHARS_PER_TOKEN)
    total = size.get("size")
    cut = bool(not estimated and total and (prompt >= WARN_FULL * total or (est > WARN_OVER * total
                                                                            and prompt < WARN_SHORT * est)))
    prev = meter(cid) or {}
    fixed = transcript.estimate([x for x in sent if x.role == "system"], tools)     # instructions and tools
    m = {**prev, "prompt": prompt, "completion": done or 0, "used": prompt + (done or 0), "estimated": estimated,
         "sent_estimate": est, "fixed": fixed, "size": total, "size_source": size.get("source"),
         "detected": size.get("detected"), "model": size.get("model"), "at": time.time(), "cut": cut,
         "failed": None}
    if cut and not prev.get("warned"):
        m["warned"] = True
        _post(cid, {"posted": "context", "content": TRUNCATED.format(size=total, sent=_k(est))}, aloop)
    det = size.get("detected") or {}
    if (str(det.get("source") or "").startswith("Ollama") and size.get("source") != "set in Settings"
            and det.get("max") and det.get("in_force") and det["max"] > det["in_force"] and not prev.get("suggested")):
        m["suggested"] = True                       # once per chat; the default is not changed
        _post(cid, {"posted": "context", "content": SUGGEST.format(max=_k(det["max"]), in_force=_k(det["in_force"]),
                                                                    fixed=_k(fixed))}, aloop)
    if m.get("marker") and not estimated:           # the compaction's "after", now as the server counts it
        _settled(cid, m.pop("marker"), prompt, aloop)
    _meters[cid] = m
    _publish({"kind": "chat_context", "chat_id": cid}, aloop)
    return prompt


def meter(cid: str) -> Optional[dict]:
    if cid not in _meters:
        stored = _read(cid).get("meter")
        if isinstance(stored, dict):
            _meters[cid] = stored
    return _meters.get(cid)


def status(cid: str, session=None) -> dict[str, Any]:
    """The meter as the chat shows it: the last request's tokens, the size, the threshold, the last compaction."""
    m = dict(meter(cid) or {})
    ctx = settings_store.context()
    if session is not None and not m.get("size"):
        info = size_info(session)
        m.update(size=info["size"], size_source=info["source"], detected=info["detected"], model=info["model"])
    data = _read(cid)
    return {**m, "auto": ctx["context_auto"], "auto_at": ctx["context_auto_at"],
            "compacted": data.get("compacted"), "compacting": cid in _compacting, "queued": cid in queued,
            "messages": len(data.get("messages") or [])}


def _failed(cid: str, why: str, aloop=None, line: bool = False) -> None:
    """A compaction that did not happen: the meter says why (``line``: and the chat, for the user's)."""
    if line:
        line = bool(_post(cid, {"posted": "context", "content": f"The conversation the model sees was not "
                                                                f"compacted: {why}."}, aloop))
    _meters[cid] = {**(meter(cid) or {}), "failed": why, "failed_at": time.time(), "failed_line": line,
                    "at": time.time()}
    _publish({"kind": "chat_context", "chat_id": cid}, aloop)


def _settled(cid: str, marker: dict, after: int, aloop=None) -> None:
    """The marker of a compaction gets the server's own count of the first request after it."""
    msg = next((x for x in (chat_store.manager.get(cid) or {}).get("messages") or []
                if isinstance(x, dict) and x.get("id") == marker.get("id")), None)
    if msg is None or not isinstance(msg.get("compact"), dict):
        return
    chat_store.manager.patch_posted(cid, marker["id"], content=f"Context compacted here · {_k(marker['before'])} → "
                                    f"{_k(after)} tokens", compact={**msg["compact"], "after": after,
                                                                    "after_estimated": False})
    _publish({"kind": "chat", "chat_id": cid}, aloop)


def last_user_text(cid: Optional[str]) -> str:
    """The user's latest own message in the chat's transcript ("" when there is none)."""
    if not cid:
        return ""
    msgs = _messages(_read(cid))
    return next((m.content for m in reversed(msgs) if m.role == "user" and not m.server), "")[:2000]


# ── compaction ───────────────────────────────────────────────────────────────
def compact(cid: str, msgs: list[Message], session, size: dict, kwargs: dict, before: Optional[int] = None,
            fixed: Optional[int] = None) -> tuple[list[Message], dict]:
    """The older part of ``msgs`` as one summary (one model call), then the server's state message, then the last
    exchanges verbatim. CompactionError (nothing changed) when there is nothing to compact or the summary fails.
    "before" is the server's count of the last request (``before``), "after" an estimate of the next one: the
    instructions and tools (``fixed``) plus the compacted conversation as it is sent."""
    at = transcript.split(msgs)
    if at <= 0:
        raise transcript.CompactionError("there is nothing older to compact yet")
    usage: dict = {}
    total = size.get("size")
    text = transcript.summarize(session.backend, msgs[:at], usage=usage,
                                max_chars=int(total * transcript.CHARS_PER_TOKEN * 0.6) if total else
                                transcript.RENDER_MAX, **kwargs)
    state = state_message(cid)
    new = [transcript.summary_message(text)] + ([state] if state is not None else []) + list(msgs[at:])
    return new, {"at": time.time(),
                 "before": before or (fixed or 0) + transcript.estimate(transcript.send_view(msgs)),
                 "after": (fixed or 0) + transcript.estimate(transcript.send_view(new)), "after_estimated": True,
                 "summary": text, "usage": usage, "summarised": at}


def _compacted(cid: str, info: dict, sent: int, size: dict, aloop=None) -> None:
    """The chat shows where it was compacted (the summary inside); the meter shows the smaller context."""
    mid = _post(cid, {"posted": "compact", "content": f"Context compacted here · {_k(info['before'])} → "
                      f"~{_k(info['after'])} tokens", "compact": {"summary": info["summary"], "before": info["before"],
                                                                  "after": info["after"], "after_estimated": True,
                                                                  "at": info["at"]}}, aloop)
    _meters[cid] = {**(meter(cid) or {}), "prompt": sent, "completion": 0, "used": sent, "estimated": True,
                    "size": size.get("size"), "size_source": size.get("source"), "at": time.time(), "cut": False,
                    "failed": None, **({"marker": {"id": mid, "before": info["before"]}} if mid else {})}
    _publish({"kind": "chat_context", "chat_id": cid}, aloop)


def compact_chat(cid: str, session, aloop=None) -> dict[str, Any]:
    """The user's compaction (the meter's popover, /compact), run when no turn of the chat runs: the transcript's
    older part becomes a summary; on failure nothing changes and the meter says why."""
    if cid in _compacting:
        return {"ok": False, "reason": "a compaction is already running"}
    _compacting.add(cid)
    queued.discard(cid)
    _publish({"kind": "chat_context", "chat_id": cid}, aloop)
    try:
        with _lock(cid):
            data = _read(cid)
            msgs, snap = _messages(data), (len(data.get("messages") or []), data.get("epoch", 0))
        size = size_info(session)
        try:
            new, info = compact(cid, msgs, session, size, chat_kwargs(cid, session),
                                before=(meter(cid) or {}).get("prompt"), fixed=(meter(cid) or {}).get("fixed"))
        except transcript.CompactionError as e:
            _failed(cid, str(e), aloop, line=True)
            return {"ok": False, "reason": str(e)}
        with _lock(cid):
            data = _read(cid)
            if data.get("epoch", 0) != snap[1]:
                _failed(cid, "another compaction came first", aloop, line=True)
                return {"ok": False, "reason": "another compaction came first"}
            _write(cid, {k: v for k, v in data.items() if k in ("messages", "version", "epoch")}, before=True)
            later = _messages(data)[snap[0]:]          # a turn that ended meanwhile: its block stays after
            data["messages"] = [transcript.to_dict(m) for m in transcript.close(new + later)]
            data["epoch"], data["version"] = snap[1] + 1, data.get("version", 0) + 1
            data["compacted"] = {k: v for k, v in info.items() if k != "usage"}
            _write(cid, data)
        _compacted(cid, info, info["after"] + transcript.estimate(later), size, aloop)
        return {"ok": True, "before": info["before"], "after": info["after"]}
    finally:
        _compacting.discard(cid)


def debug_view(cid: str, before: bool = False) -> dict[str, Any]:
    """The transcript the model sees (or the one before the last compaction), for the user to read."""
    data = _read(cid, before)
    return {"messages": [{k: v for k, v in d.items() if k != "images"} for d in data.get("messages") or []],
            "compacted": data.get("compacted"), "version": data.get("version"), "epoch": data.get("epoch")}


def forget(cid: str) -> None:
    """A deleted chat: its transcript files are overwritten empty (nothing is deleted)."""
    with _lock(cid):
        for before in (False, True):
            if _path(cid, before).exists():
                _write(cid, {}, before=before)
    _meters.pop(cid, None)
    with _guard:
        _anon.pop(cid, None)
