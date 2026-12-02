"""One continuous model context per chat: a script task from plan to review is one growing transcript; a cancelled,
failed or parallel turn leaves it valid (also over random interleavings with compactions); the anonymiser keeps its
mapping over turns and a restart; the meter takes the server's usage (else an estimate) and the context size (the
server's, else Settings), and warns once when the server cuts; a compaction (the user's, or automatic between two
requests of one turn) keeps the last exchanges and adds the server's state, a failed one changes nothing; the chat
on screen only gains a marker; an older chat starts from its visible messages. Scripted model, pytest tmp folders."""

from __future__ import annotations

import asyncio
import random
import re
import threading

import pytest

from test_assistant_gui_tools import Backend, _session  # noqa: F401
from test_assistant_workflows import isolated, schema  # noqa: F401
from test_custom_programs import SPLIT, decl, inside, needs_sandbox, particles, proj, scripts_on  # noqa: F401
from test_script_revise import _settle, _task, model, quick  # noqa: F401

from hax_assistant import transcript as tr
from hax_assistant.llm.anonymize import Anonymizer, AnonymizingBackend
from hax_assistant.llm.base import Message, Reply, ToolCall

from hax_gui import assistant as assistant_bridge
from hax_gui import assistant_context as ctx
from hax_gui import assistant_monitor, assistant_scripts, assistant_tools, settings_store
from hax_gui import assistant_script_loop as loop
from hax_gui import chats as chat_store

LONG = "The user asked to split the particles by parity; snippet 1 counted 6 rows; version 1 failed. " * 6


def _chat_turn(run, s, text, cid, pid, steps=None):
    """A user's turn as the chat socket runs it (through the bridge, so it goes on from the chat's transcript); the
    browser then saves the message and the reply."""
    from hax_assistant.interaction import ScriptedInteraction
    inter, cancel = ScriptedInteraction({}), threading.Event()

    async def go():
        aloop, started = asyncio.get_running_loop(), []
        tools = assistant_tools.chat_tools(aloop, inter, cancel, pid, chat_id=cid, started=started)
        assistant_monitor.turn_started(cid)
        try:
            return await asyncio.to_thread(lambda: list(assistant_bridge.stream_events(
                [{"role": "user", "content": text}], grounded=False, interaction=inter, tools=tools, chat_id=cid,
                aloop=aloop, on_step=(steps.append if steps is not None else None))))
        finally:
            assistant_scripts.after_turn(cid, started)
            assistant_monitor.turn_ended(cid)
    events = run(go())
    said = "".join(e.get("delta") or "" for e in events if e["type"] == "content")
    msgs = chat_store.manager.get(cid)["messages"]
    chat_store.manager.update(cid, messages=msgs + [{"role": "user", "content": text},
                                                    {"role": "assistant", "content": said}])
    return events


def _stored(cid):
    return ctx._messages(ctx._read(cid))


def _text(msgs):
    return "\n".join(m.content + "".join(f" {tc.name}{tc.arguments}" for tc in m.tool_calls) for m in msgs)


def _use(monkeypatch, be, schema):
    s = _session(be, schema)
    monkeypatch.setattr(assistant_bridge, "_get", lambda: s)
    monkeypatch.setattr(assistant_bridge, "tier", lambda: "free")
    return s


# ── a task is one conversation ───────────────────────────────────────────────
@needs_sandbox
def test_a_task_from_plan_to_review_is_one_growing_transcript(client, run, proj, scripts_on, inside, model,
                                                               monkeypatch):
    monkeypatch.setattr(loop, "REVIEW", True)
    cid = chat_store.manager.create(proj["id"], "one context")["id"]
    d = decl("ctx_split")
    broken = "import sys\nprint('reading the rows')\nraise KeyError('voxel_size')\n"
    be, s = model(("propose_script", {"declaration": d, "plan": "read the rows\nwrite even and odd",
                                      "inputs": {"md": str(inside)}}), "Approve the plan on its card.",
                  ("run_snippet", {"task_id": "TASK", "code": "print('rows', 6)", "purpose": "count the rows"}),
                  ("propose_script", {"declaration": d, "code": broken, "inputs": {"md": str(inside)},
                                      "task_id": "TASK", "change_note": "the first version"}),
                  "Submitted the first version.",
                  ("propose_script", {"declaration": d, "code": SPLIT, "inputs": {"md": str(inside)},
                                      "task_id": "TASK", "change_note": "no voxel_size column needed"}),
                  "Fixed: it no longer reads voxel_size.",
                  ("run_snippet", {"task_id": "TASK", "code": "print('3 + 3 rows')", "purpose": "count them"}),
                  ("check_result", {"task_id": "TASK", "point": "even and odd rows", "verdict": "met",
                                    "evidence": "snippet 2: 3 + 3 rows"}),
                  ("accept_result", {"task_id": "TASK", "summary": "Even and odd rows in two files."}),
                  "Done: even.xmd and odd.xmd are written.")
    _chat_turn(run, s, "Split my particles into even and odd rows.", cid, proj["id"])
    tid = _task(cid)["id"]
    for r in be.replies:
        for c in r.tool_calls:
            if c.arguments.get("task_id") == "TASK":
                c.arguments["task_id"] = tid
    run(assistant_scripts.decide(tid, "approve_run", rev=1))
    _settle(run, timeout=120)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and [a["outcome"] for a in t["attempts"]] == ["failed", "passed"]
    msgs = _stored(cid)
    assert tr.problems(msgs) == [] and ctx._read(cid)["version"] == 4             # four turns, one transcript
    text = _text(msgs)
    marks = ["Split my particles", "propose_script", "[automatic: the user approved the plan", "run_snippet",
             "rows 6", "Submitted the first version.", "[automatic: attempt 1 of your script task", "voxel_size",
             "Fixed: it no longer", "[automatic: attempt 2 of your script task", "accept_result", "Done: even.xmd"]
    at = [0]
    for mark in marks:                                                         # each one after the one before
        at.append(text.find(mark, at[-1]))
    assert -1 not in at, dict(zip(marks, at[1:]))
    revision = next(c for c in be.calls if c[-1].content.startswith("[automatic: attempt 1 of your script task"))
    seen = _text(revision)
    assert "rows 6" in seen and "Submitted the first version." in seen and "read the rows" in seen   # its own work
    assert "```python" not in revision[-1].content and "Its declaration" not in revision[-1].content  # only new
    review = next(c for c in be.calls if c[-1].content.startswith("[automatic: attempt 2 of your script task"))
    assert "Fixed: it no longer reads voxel_size." in _text(review) and len(review) > len(revision)


# ── validity: cancelled, failed, parallel, random ────────────────────────────
class Failing(Backend):
    def chat(self, messages, tools=None, stream=False, **kw):
        if self.replies:
            return super().chat(messages, tools, stream, **kw)
        raise RuntimeError("the model server went away")


def test_a_cancelled_or_failed_turn_leaves_a_valid_transcript(client, run, proj, schema, monkeypatch):
    cid = chat_store.manager.create(proj["id"], "cancel")["id"]
    _use(monkeypatch, Backend(("list_programs", {}), "unused"), schema)
    gen = assistant_bridge.stream_events([{"role": "user", "content": "which programs?"}], grounded=False, tools=[],
                                         chat_id=cid)
    for ev in gen:
        if ev["type"] == "tool":
            break                                                   # the user stops it before the tool runs
    gen.close()
    msgs = _stored(cid)
    assert tr.problems(msgs) == [] and msgs[-1].role == "tool" and msgs[-1].content == tr.CANCELLED
    _use(monkeypatch, Failing(("list_programs", {})), schema)
    with pytest.raises(Exception):
        list(assistant_bridge.stream_events([{"role": "user", "content": "again"}], grounded=False, tools=[],
                                            chat_id=cid))
    msgs = _stored(cid)
    assert tr.problems(msgs) == [] and msgs[-4].content == "again" and ctx._read(cid)["version"] == 2


def test_parallel_turns_add_their_blocks_in_the_order_they_end(client, proj, schema):
    cid = chat_store.manager.create(proj["id"], "parallel")["id"]
    s = _session(Backend(), schema)
    a, b = ctx.begin(cid, s), ctx.begin(cid, s)
    a.log += [Message(role="user", content="from the user"), Message(role="assistant", content="answer A")]
    b.log += [Message(role="user", server=True, content="[automatic: check-in]"),
              Message(role="assistant", content="", tool_calls=[ToolCall("c1", "keep_waiting", {})])]
    ctx.finish(b)                                               # b ends first, a call left open
    ctx.finish(a)
    msgs = _stored(cid)
    assert [m.content for m in msgs] == ["[automatic: check-in]", "", tr.CANCELLED, ctx.OTHER_TURN, "from the user",
                                         "answer A"] and tr.problems(msgs) == []


class Summary:
    """A model that writes summaries (and fills usage)."""
    model, supports_tools, supports_vision = "fake", True, False

    def __init__(self, text=LONG):
        self.text = text

    def chat(self, messages, tools=None, stream=False, **kw):
        if "usage" in kw:
            kw["usage"].update(prompt_tokens=1000, completion_tokens=100)
        return Reply(self.text)


def _fragment(rng, k):
    calls = [ToolCall(f"r{k}_{j}", "read", {"j": j}) for j in range(rng.randint(1, 2))]
    pick = rng.random()
    if pick < 0.3:
        return [Message(role="user", content=f"u{k}", server=rng.random() < 0.3)]
    if pick < 0.5:
        return [Message(role="assistant", content=f"a{k}")]
    answered = calls[:rng.randint(0, len(calls))]                     # sometimes a call is left open
    return [Message(role="assistant", content="", tool_calls=calls)] + [
        Message(role="tool", content=f"result {c.id}", tool_call_id=c.id, name="read") for c in answered]


def test_random_interleavings_of_turns_cancels_and_compactions_stay_valid(client, proj, schema):
    rng = random.Random(1202)
    s = _session(Summary(), schema)
    for trial in range(25):
        cid = chat_store.manager.create(proj["id"], f"random {trial}")["id"]
        open_turns: list = []
        for k in range(rng.randint(8, 30)):
            op = rng.random()
            if op < 0.25 or not open_turns:
                t = ctx.begin(cid, s)
                t.log.append(Message(role="user", content=f"start {k}"))
                open_turns.append(t)
            elif op < 0.65:
                t = rng.choice(open_turns)
                if tr.problems(t.base + t.log[t.folded:]):            # a request only follows answered calls
                    t.log[:] = tr.close(t.log)
                t.log += _fragment(rng, k)
            elif op < 0.85:
                ctx.finish(open_turns.pop(rng.randrange(len(open_turns))))
            elif op < 0.93:
                t = rng.choice(open_turns)                            # a compaction inside a turn
                view = t.base + tr.close(t.log[t.folded:])
                if tr.split(view) > 0:
                    t.log[t.folded:] = tr.close(t.log[t.folded:])
                    t.base, info = ctx.compact(cid, view, s, {"size": None}, {})
                    t.folded, t.compaction = len(t.log), info
            else:
                ctx.compact_chat(cid, s)                              # the user's, other turns still open
            assert tr.problems(_stored(cid)) == [], (trial, k)
        while open_turns:
            ctx.finish(open_turns.pop())
        assert tr.problems(_stored(cid)) == [], trial


# ── the anonymiser keeps the chat's mapping ──────────────────────────────────
class Echo(Backend):
    """Answers with the placeholders it was sent in the user's last two messages."""

    def chat(self, messages, tools=None, stream=False, **kw):
        self.calls.append(list(messages))
        found = [re.search(r"/anon/path\d+\.\w+", m.content).group(0) for m in messages
                 if m.role == "user" and "/anon/" in m.content][-2:]
        return Reply("Seen " + " and ".join(found) + ".")


def test_placeholders_stay_the_same_over_turns_and_a_restart(client, run, proj, schema, monkeypatch):
    cid = chat_store.manager.create(proj["id"], "anon")["id"]
    inner = Echo()
    s = _session(AnonymizingBackend(inner, Anonymizer()), schema)
    monkeypatch.setattr(assistant_bridge, "_get", lambda: s)
    _chat_turn(run, s, "My particles are /home/someone/lab/run7/particles.xmd", cid, proj["id"])
    first = inner.calls[0][-1].content
    assert re.fullmatch(r"My particles are /anon/path\d+\.xmd", first)
    ctx._anon.clear()                                                         # a restart: from the stored mapping
    events = _chat_turn(run, s, "and /home/someone/lab/run7/ctf.star?", cid, proj["id"])
    users = [m.content for m in inner.calls[1] if m.role == "user"]
    assert users[-2] == first and re.fullmatch(r"and /anon/path\d+\.star\?", users[-1]) and users[-1][4:15] != \
        first[17:28]                                                          # the old one kept, a new one added
    said = "".join(e.get("delta") or "" for e in events if e["type"] == "content")
    assert said == "Seen /home/someone/lab/run7/particles.xmd and /home/someone/lab/run7/ctf.star."
    assert "/home/someone/lab/run7/particles.xmd" in _text(_stored(cid))      # originals stored, mapped on send
    assert ctx._read(cid)["anon"]["forward"]["/home/someone/lab/run7/particles"] == first[17:-4]


# ── the meter ────────────────────────────────────────────────────────────────
class Usage(Backend):
    def __init__(self, *replies, prompt=None, size=None):
        super().__init__(*replies)
        self.prompt, self.size = prompt, size

    def chat(self, messages, tools=None, stream=False, **kw):
        if self.prompt is not None and "usage" in kw:
            kw["usage"].update(prompt_tokens=self.prompt, completion_tokens=40)
        return super().chat(messages, tools, stream, **kw)

    def context_size(self):
        return self.size or {}


def _meter(run, client, cid):
    r = run(client.get(f"/api/assistant/chats/{cid}/context"))
    assert r.status_code == 200, r.text
    return r.json()


def test_the_meter_takes_the_servers_usage_and_size_and_warns_once_when_it_cuts(client, run, proj, schema,
                                                                               monkeypatch):
    cid = chat_store.manager.create(proj["id"], "meter")["id"]
    be = Usage("one", "two", "three", prompt=8150, size={"max": 131072, "in_force": 8192, "source": "Ollama /api/show"})
    s = _use(monkeypatch, be, schema)
    settings_store.update({"context_auto": False})                           # the meter alone here
    _chat_turn(run, s, "hello", cid, proj["id"])
    m = _meter(run, client, cid)
    assert (m["prompt"], m["completion"], m["used"], m["estimated"]) == (8150, 40, 8190, False)
    assert (m["size"], m["size_source"], m["cut"]) == (8192, "Ollama /api/show", True)      # it fills the size
    _chat_turn(run, s, "again", cid, proj["id"])
    warnings = [x["content"] for x in chat_store.manager.get(cid)["messages"] if x.get("posted") == "context"]
    assert sum("cutting this conversation" in x for x in warnings) == 1                     # once per chat
    assert sum(x.startswith("This model can hold 131k tokens, but Ollama runs it with 8.2k") for x in warnings) == 1
    key = ctx.model_key(s)
    r = run(client.put("/api/assistant/context-settings", json={"size": 65536}))
    assert r.json()["size"] == 65536 and settings_store.context()["context_sizes"][key] == 65536
    be.prompt = None                                                          # a server that reports nothing
    _chat_turn(run, s, "and now?", cid, proj["id"])
    m = _meter(run, client, cid)
    assert m["estimated"] and m["size"] == 65536 and m["size_source"] == "set in Settings" and not m["cut"]
    assert m["prompt"] == m["sent_estimate"] > 0
    run(client.put("/api/assistant/context-settings", json={"size": 0}))
    be.size = None
    assert ctx.size_info(s)["size"] is None                                   # unknown: no auto-compaction
    r = run(client.put("/api/assistant/context-settings", json={"auto": False, "auto_at": 0.6}))
    assert (r.json()["context_auto"], r.json()["context_auto_at"]) == (False, 0.6)
    assert run(client.put("/api/assistant/context-settings", json={"size": 100})).status_code == 422
    settings_store.update(dict(settings_store.CONTEXT_DEFAULTS))


# ── compaction ───────────────────────────────────────────────────────────────
def _history(run, s, cid, pid, n):
    for k in range(n):
        _chat_turn(run, s, f"question {k}", cid, pid)


async def _until(test, timeout=30.0):
    for _ in range(int(timeout / 0.05)):
        if test():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("not reached")


def test_the_users_compaction_keeps_the_last_exchanges_and_the_chat_on_screen(client, run, proj, schema,
                                                                             monkeypatch):
    cid = chat_store.manager.create(proj["id"], "compact")["id"]
    be = Backend(*[f"answer {k}" for k in range(4)], LONG, "ok")
    s = _use(monkeypatch, be, schema)
    _history(run, s, cid, proj["id"], 4)
    shown = [dict(m) for m in chat_store.manager.get(cid)["messages"]]
    before = _stored(cid)
    assert run(client.post(f"/api/assistant/chats/{cid}/compact")).json() == {"queued": False}
    run(_until(lambda: (ctx._read(cid).get("epoch") or 0) == 1))
    msgs = _stored(cid)
    assert msgs[0].content == tr.SUMMARY_HEAD + LONG.strip() and msgs[1].content.startswith(ctx.STATE_HEAD)
    assert "The chat's project: custom" in msgs[1].content and [m.content for m in msgs[2:]] == \
        [m.content for m in before[-4:]]                                       # the last two exchanges verbatim
    assert [m.content for m in ctx._messages(ctx._read(cid, before=True))] == [m.content for m in before]
    now = chat_store.manager.get(cid)["messages"]
    assert now[:len(shown)] == shown and len(now) == len(shown) + 1           # the chat only gains the marker
    assert now[-1]["posted"] == "compact" and now[-1]["content"].startswith("Context compacted here · ")
    assert now[-1]["compact"]["summary"] == LONG.strip()
    m = _meter(run, client, cid)
    assert m["compacted"]["summary"] == LONG.strip() and m["estimated"] and m["prompt"] == m["used"]
    run(client.post(f"/api/assistant/chats/{cid}/compact"))                   # "ok": junk, nothing changes
    run(_until(lambda: (ctx.meter(cid) or {}).get("failed")))
    assert [m.content for m in _stored(cid)] == [m.content for m in msgs] and ctx._read(cid)["epoch"] == 1
    m = _meter(run, client, cid)
    assert "too short" in m["failed"] and m["failed_line"] and m["failed_at"]
    after = chat_store.manager.get(cid)["messages"]
    assert after[:len(now)] == now and len(after) == len(now) + 1            # the user's failure: one line
    assert after[-1]["content"] == f"The conversation the model sees was not compacted: {m['failed']}."
    assistant_monitor.turn_started(cid)                                       # while a turn runs: queued
    be.replies.append(Reply(LONG))
    try:
        assert run(client.post(f"/api/assistant/chats/{cid}/compact")).json() == {"queued": True}
        assert ctx._read(cid)["epoch"] == 1 and _meter(run, client, cid)["queued"]
    finally:
        assistant_monitor.turn_ended(cid)
    run(_until(lambda: ctx._read(cid)["epoch"] == 2))
    assert not _meter(run, client, cid)["queued"]


def test_it_compacts_by_itself_between_two_requests_of_one_turn(client, run, proj, schema, monkeypatch):
    cid = chat_store.manager.create(proj["id"], "auto")["id"]
    be = Usage(*[f"answer {k}" for k in range(3)], prompt=1000)
    s = _use(monkeypatch, be, schema)
    settings_store.update({"context_sizes": {ctx.model_key(s): 10000}, "context_auto": True, "context_auto_at": 0.5})
    try:
        _history(run, s, cid, proj["id"], 3)
        be.replies += [Reply("", [ToolCall("", "list_programs", {})]), Reply(LONG), Reply("Here they are.")]
        be.prompt, steps, n = 7000, [], len(be.calls)
        _chat_turn(run, s, "list the programs", cid, proj["id"], steps)
        first, summary_call, second = be.calls[n:]
        assert first[-1].content == "list the programs" and summary_call[0].content == tr.COMPACT_INSTRUCTION
        conv = [m for m in second if m.role != "system"]
        assert conv[0].content.startswith(tr.SUMMARY_HEAD) and conv[1].content.startswith(ctx.STATE_HEAD)
        assert conv[-1].role == "tool" and "list the programs" in _text(conv)    # the turn goes on, compacted
        assert steps and steps[0].startswith("Compacted the conversation the model sees: ")
        msgs = _stored(cid)
        assert tr.problems(msgs) == [] and msgs[0].content.startswith(tr.SUMMARY_HEAD)
        assert msgs[-1].content == "Here they are." and ctx._read(cid)["epoch"] == 1
        assert [x["posted"] for x in chat_store.manager.get(cid)["messages"] if x.get("posted")] == ["compact"]
    finally:
        settings_store.update(dict(settings_store.CONTEXT_DEFAULTS))


@needs_sandbox
def test_after_a_compaction_the_server_states_the_alive_tasks_code_and_attempts(client, run, proj, scripts_on,
                                                                               inside, model, monkeypatch):
    monkeypatch.setattr(assistant_scripts, "_queue_revision", lambda task: None)   # the job waits for a version
    cid = chat_store.manager.create(proj["id"], "state")["id"]
    d = decl("state_split")
    broken = "import sys\nraise KeyError('voxel_size')\n"
    be, s = model("Hello.", "Yes, a script can do it.",
                  ("propose_script", {"declaration": d, "code": broken, "inputs": {"md": str(inside)}}),
                  "Approve it on its card.", LONG)
    _chat_turn(run, s, "Hi.", cid, proj["id"])
    _chat_turn(run, s, "Can you split particles?", cid, proj["id"])
    _chat_turn(run, s, "Split my particles.", cid, proj["id"])
    tid = _task(cid)["id"]
    run(assistant_scripts.decide(tid, "approve_run"))
    run(_until(lambda: loop.record(loop.job_of(assistant_scripts.get(tid))).get("state") == "waiting"
               and assistant_scripts.get(tid)["attempts"][-1]["outcome"] == "failed", 90))   # the follower saw it
    assert ctx.compact_chat(cid, s)["ok"]
    state = _stored(cid)[1].content
    assert state.startswith(ctx.STATE_HEAD) and f"Script task {tid}" in state and "its job waits for your next" in state
    assert "raise KeyError('voxel_size')" in state and "- attempt 1 (version 1): failed" in state
    assert '"name": "state_split"' in state and "md (particles)" in state and "revisions used" in state
    run(assistant_scripts.decide(tid, "stop"))
    _settle(run)


def test_an_older_chat_starts_from_its_visible_messages(client, run, proj, schema, monkeypatch):
    cid = chat_store.manager.create(proj["id"], "older")["id"]
    chat_store.manager.update(cid, messages=[{"role": "user", "content": "what is HetSIREN?"},
                                             {"role": "assistant", "content": "A network for heterogeneity."}])
    chat_store.manager.post(cid, {"role": "assistant", "posted": "job_status", "id": "j1",
                                  "content": "Job “train” started."})
    be = Backend("Yes.")
    s = _use(monkeypatch, be, schema)
    assert ctx._read(cid) == {}
    _chat_turn(run, s, "and does it need a GPU?", cid, proj["id"])
    conv = [m.content for m in be.calls[0] if m.role != "system"]
    assert conv == ["what is HetSIREN?", "A network for heterogeneity.", "Job “train” started.",
                    "and does it need a GPU?"]
    chat_store.manager.post(cid, {"role": "assistant", "posted": "job_status", "id": "j2",
                                  "content": "Job “train” succeeded."})
    be.replies.append(Reply("Good."))
    _chat_turn(run, s, "is it done?", cid, proj["id"])
    assert [m.content for m in be.calls[1] if m.role != "system"][-2:] == [
        "[server] Shown in the chat since your last turn:\n- Job “train” succeeded.", "is it done?"]


# ── the compaction's numbers, on a realistic transcript ─────────────────────
def _big(k):
    """One exchange of a long task: a question, a call whose result is long, the model's reading of it."""
    return [Message(role="user", content=f"step {k}: " + "why " * 300),
            Message(role="assistant", content="", tool_calls=[ToolCall(f"b{k}", "read_hax_source", {"k": k})]),
            Message(role="tool", content="source " * 2000, tool_call_id=f"b{k}", name="read_hax_source"),
            Message(role="assistant", content="Read it: " + "because " * 400)]


def _seeded(cid, s, msgs):
    t = ctx.begin(cid, s)
    t.log += msgs
    ctx.finish(t)


def _markers(cid):
    return [x for x in chat_store.manager.get(cid)["messages"] if x.get("posted") == "compact"]


def test_the_marker_compares_like_with_like_on_a_100k_transcript(client, proj, schema, monkeypatch):
    cid = chat_store.manager.create(proj["id"], "100k")["id"]
    s = _use(monkeypatch, Backend(LONG), schema)
    _seeded(cid, s, [m for k in range(50) for m in _big(k)])
    system = [Message(role="system", content="instructions " * 2000)]
    size = {"size": 131072, "source": "Ollama /api/show"}
    sent = system + tr.send_view(_stored(cid))
    before = tr.estimate(sent)                                  # as the server counted what it was sent
    ctx.record(cid, {"prompt_tokens": before, "completion_tokens": 50}, sent, None, "", size)
    assert 90_000 < before < 120_000 and tr.estimate(_stored(cid)) > 2 * before   # the stored text is longer
    assert ctx.compact_chat(cid, s)["ok"]
    marker = _markers(cid)[-1]
    after, fixed = marker["compact"]["after"], tr.estimate(system)
    assert fixed < after < before / 3 and marker["compact"]["after_estimated"]     # not 0: like with like
    assert marker["content"] == f"Context compacted here · {ctx._k(before)} → ~{ctx._k(after)} tokens"
    assert abs(after - (fixed + tr.estimate(tr.send_view(_stored(cid))))) < 5
    sent = system + tr.send_view(_stored(cid))
    ctx.record(cid, {"prompt_tokens": 12345, "completion_tokens": 10}, sent, None, "", size)   # the next request
    marker = _markers(cid)[-1]
    assert marker["compact"]["after"] == 12345 and not marker["compact"]["after_estimated"]
    assert marker["content"] == f"Context compacted here · {ctx._k(before)} → 12k tokens"


def test_a_transcript_ending_in_one_long_task_turn_keeps_its_last_rounds(client, proj, schema, monkeypatch):
    cid = chat_store.manager.create(proj["id"], "long turn")["id"]
    s = _use(monkeypatch, Backend(LONG), schema)
    rounds = [m for k in range(40) for m in _big(k)[1:3]]           # one turn: forty calls and their results
    _seeded(cid, s, _exchange_pair(0) + _exchange_pair(1) + [Message(role="user", content="write the script")]
            + rounds + [Message(role="assistant", content="Submitted.")])
    old = _stored(cid)
    system = [Message(role="system", content="instructions " * 2000)]
    sent = system + tr.send_view(old)
    ctx.record(cid, {"prompt_tokens": tr.estimate(sent), "completion_tokens": 5}, sent, None, "", {"size": None})
    assert ctx.compact_chat(cid, s)["ok"]
    msgs = _stored(cid)
    assert tr.problems(msgs) == [] and msgs[0].content.startswith(tr.SUMMARY_HEAD)
    kept = msgs[1:] if not msgs[1].content.startswith(ctx.STATE_HEAD) else msgs[2:]
    assert kept[0].role == "assistant" and [m.content for m in kept] == [m.content for m in old[-len(kept):]]
    assert 6 <= len([m for m in kept if m.role == "assistant"]) <= 7 and kept[-1].content == "Submitted."
    after = _markers(cid)[-1]["compact"]["after"]
    assert tr.estimate(system) < after < tr.estimate(sent)


def _exchange_pair(k):
    return [Message(role="user", content=f"question {k}"), Message(role="assistant", content=f"answer {k}")]
