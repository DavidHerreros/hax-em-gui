"""Script cards stay in step with their tasks: the user's sequence (a local-resolution script revised, saved
without running, asked for an extra output, "show me the card", a new task) in every ordering of the click against
the model's revision, through a browser that does what assistant.js does. A click applies only to the revision the
card showed, every task change is one atomic read-modify-write (threads and the loop together), and the live card
is the last message after each change. Scripted model, real backend; pytest's tmp folders only."""

from __future__ import annotations

import asyncio
import json
import threading

import numpy as np
import pytest

from test_assistant_gui_tools import _session  # noqa: F401
from test_assistant_workflows import isolated, schema  # noqa: F401
from test_custom_programs import needs_sandbox, proj, scripts_on  # noqa: F401
from test_script_revise import _settle, _user_turn, quick  # noqa: F401

from hax_gui import assistant as assistant_bridge
from hax_gui import assistant_scripts
from hax_gui import chats as chat_store

CODE = "import argparse\np = argparse.ArgumentParser(); p.add_argument('--halves', nargs=2)\n"
OUTS = [{"name": "local_resolution_map", "type": "volume", "path": "local_resolution.mrc"},
        {"name": "local_resolution_mask", "type": "mask", "path": "local_resolution_mask.mrc"},
        {"name": "resolution_stats", "type": None, "path": "resolution_stats.json"},
        {"name": "metrics_log", "type": "folder", "path": "metrics_log"}]
PNG = {"name": "local_resolution_slices", "type": None, "path": "local_resolution_slices.png"}


def _decl(outputs):
    return {"name": "local_resolution", "title": "Local resolution from half maps", "kind": "script",
            "description": "Local resolution from the two half maps (windowed FSC), with a mask and stats.",
            "inputs": [{"name": "halves", "type": "half_maps"}], "params": [], "outputs": outputs}


@pytest.fixture
def halves(proj):
    import mrcfile
    folder = proj["dir"] / "modart"
    folder.mkdir(exist_ok=True)
    out = []
    for k in (1, 2):
        with mrcfile.new(str(folder / f"half{k}.mrc"), overwrite=True) as m:
            m.set_data(np.full((8, 8, 8), k, np.float32))
        out.append(str(folder / f"half{k}.mrc"))
    return out


def _propose(d, code, hv, task=None):
    return ("propose_script", {"declaration": d, "code": code, "inputs": {"halves": hv},
                               **({"task_id": task} if task else {})})


class Model:
    """A scripted model; before its k-th answer it runs hooks[k] in the turn's thread (a click at that moment)."""

    def __init__(self, *replies, hooks=None):
        from hax_assistant.llm.base import Reply, ToolCall
        self.model, self.supports_tools, self.supports_vision = "fake", True, False
        self.replies = [Reply("", [ToolCall("", *r)]) if isinstance(r, tuple) else Reply(r) for r in replies]
        self.calls, self.hooks = [], dict(hooks or {})

    def parameter_count(self):
        return None

    def chat(self, messages, tools=None, stream=False, **kw):
        k = len(self.calls)
        self.calls.append(list(messages))
        if k in self.hooks:
            self.hooks.pop(k)()
        return self.replies.pop(0)

    def tool_result(self, i):
        return json.loads([m for m in self.calls[i + 1] if m.role == "tool"][-1].content)


def place_reply(history, reply):
    """chatOrder.js placeReply: before what the server posted during the turn (anchored after the reply)."""
    own = sum(1 for m in history if not m.get("posted"))
    at = len(history)
    while at > 0 and history[at - 1].get("posted") and (history[at - 1].get("after") or 0) > own:
        at -= 1
    history.insert(at, reply)


class Browser:
    """assistant.js for one chat: its history holds the server's posted copies (mergePosted) and is saved whole."""

    def __init__(self, cid):
        self.cid, self.history = cid, []

    def save(self):
        chat_store.manager.update(self.cid, messages=[dict(m) for m in self.history])

    def refresh(self):
        for m in chat_store.manager.get(self.cid)["messages"]:
            if not m.get("posted"):
                continue
            i = next((k for k, x in enumerate(self.history) if x.get("posted") and x.get("id") == m["id"]), None)
            if i is not None:
                self.history[i] = {**m, "seen": bool(self.history[i].get("seen") or m.get("seen"))}
                continue
            own, at = 0, len(self.history)
            for k, x in enumerate(self.history):
                if own == m.get("after", 0):
                    at = k
                    break
                if not x.get("posted"):
                    own += 1
            while at < len(self.history) and self.history[at].get("posted"):
                at += 1
            self.history.insert(at, dict(m))

    def turn(self, run, session, text, project_id):
        self.history.append({"role": "user", "content": text})
        self.save()
        events = _user_turn(run, session, text, self.cid, project_id)
        self.refresh()                                   # the chat events that came during the turn
        place_reply(self.history, {"role": "assistant",
                                   "content": "".join(e.get("delta") or "" for e in events if e["type"] == "content")})
        self.save()
        self.refresh()

    def cards(self):
        """The cards as drawn: (task id, live: the task's mid, its buttons, its revision) for each card message."""
        out = []
        for m in self.history:
            s = m.get("script") or {}
            if not s:
                continue
            t = assistant_scripts.get(s["task_id"])
            cur = t["proposals"][-1]
            live = not t.get("mid") or t["mid"] == m["id"]
            out.append((s["task_id"], live, live and t["status"] == "awaiting" and cur["state"] == "awaiting"
                        and not t.get("replaced_by"), len(t["proposals"])))
        return out


def _replay(run, proj, halves, schema, monkeypatch, when):
    cid = chat_store.manager.create(proj["id"], f"locres {when}")["id"]
    b, loop, ids = Browser(cid), asyncio.get_event_loop(), {}

    def click(rev, in_turn=True):                        # "Save without running" on a card showing revision rev
        coro = assistant_scripts.decide(ids["t"], "save", rev=rev)
        try:
            asyncio.run_coroutine_threadsafe(coro, loop).result(timeout=60) if in_turn else run(coro)
        except assistant_scripts.OutOfDate as e:
            ids["refused"] = str(e)

    def name_task():
        ids["t"] = next(t for t in assistant_scripts._load().values() if t["chat_id"] == cid)["id"]
        for r in be.replies:
            for c in r.tool_calls:
                if c.arguments.get("task_id") == "T":
                    c.arguments["task_id"] = ids["t"]
    hooks = {1: name_task, **{"during_before": {3: lambda: click(2)}, "during_after": {4: lambda: click(2)}}.get(when, {})}
    be = Model(_propose(_decl(OUTS), CODE, halves), _propose(_decl(OUTS), CODE + "# v2\n", halves, "T"),
               "I proposed it; approve it on its card.",
               _propose(_decl(OUTS + [PNG]), CODE + "# png\n", halves, "T"),
               "I added the PNG output; approve revision 3 on its card.",
               ("script_tasks", {}), "It is the card at the end of the chat.",
               _propose(_decl(OUTS + [PNG]), CODE + "# png\n", halves), "Here is a new task; approve it on its card.",
               hooks=hooks)
    s = _session(be, schema)
    monkeypatch.setattr(assistant_bridge, "_get", lambda: s)
    monkeypatch.setattr(assistant_bridge, "tier", lambda: "free")
    b.turn(run, s, "I want to compute the local resolution from the modart half maps", proj["id"])
    if when == "before":
        click(2, in_turn=False)
        b.refresh()
    b.turn(run, s, "To the proposed code, can you add an additional output: a png with the X,Y,Z slices?", proj["id"])
    if when == "after":
        click(2, in_turn=False)                          # the user saw revision 2: the server has revision 3 now
        b.refresh()
    return cid, b, be, ids


@needs_sandbox
@pytest.mark.parametrize("when", ["before", "during_before", "during_after", "after"])
def test_the_users_sequence_in_every_ordering(client, run, proj, scripts_on, schema, monkeypatch, halves, when):
    cid, b, be, ids = _replay(run, proj, halves, schema, monkeypatch, when)
    t = assistant_scripts.get(ids["t"])
    saved_first = when in ("before", "during_before")
    # the revision with the PNG is never lost: it waits for a click; the save applies only to what the user saw
    assert len(t["proposals"]) == 3 and t["status"] == "awaiting"
    assert [p["state"] for p in t["proposals"]] == (["superseded", "approved", "awaiting"] if saved_first
                                                    else ["superseded", "superseded", "awaiting"])
    if saved_first:
        assert t["proposals"][1]["version"] == 1 and "stays saved as the program" in be.tool_result(3)["said_to_user"]
    else:
        assert ids["refused"] == assistant_scripts.OUT_OF_DATE.format(rev=3)
    assert b.history[-1]["script"]["task_id"] == ids["t"] and b.cards()[-1] == (ids["t"], True, True, 3)
    assert [c for c in b.cards() if c[1]] == [(ids["t"], True, True, 3)]        # one live card, last, with buttons
    assert b.history[-2]["content"] == "I added the PNG output; approve revision 3 on its card."   # under the reply

    b.turn(run, b_session(be), "Show me the card", proj["id"])
    listed = be.tool_result(5)["tasks"]
    assert [(x["task_id"], x["status"], x["revision"]) for x in listed] == [(ids["t"], "awaiting", 3)]
    assert listed[0]["waits_for"] == "the user's click on its card (revision 3)"
    assert b.history[-1].get("script", {}).get("task_id") == ids["t"]           # shown again, under the reply
    b.turn(run, b_session(be), "Yes please", proj["id"])
    new = [x for x in assistant_scripts._load().values() if x["chat_id"] == cid and x["id"] != ids["t"]][0]
    assert b.history[-1]["script"]["task_id"] == new["id"] and new["status"] == "awaiting"
    live = [c for c in b.cards() if c[1]]
    assert sorted(c[0] for c in live) == sorted([ids["t"], new["id"]]) and all(c[2] for c in live)
    msgs = chat_store.manager.get(cid)["messages"]
    for tid in (ids["t"], new["id"]):                                           # the server agrees: one card each
        assert [m["id"] for m in msgs if (m.get("script") or {}).get("task_id") == tid] == [
            assistant_scripts.get(tid)["mid"]]


def b_session(be):
    return assistant_bridge._get()


def test_a_click_applies_only_to_the_revision_its_card_showed(client, run, proj, scripts_on, halves):
    cid = chat_store.manager.create(proj["id"], "out of date")["id"]
    tid = run(assistant_scripts.propose(cid, proj["id"], _decl(OUTS), CODE, {"halves": halves}, {}))["task_id"]
    run(assistant_scripts.propose(cid, proj["id"], _decl(OUTS + [PNG]), CODE + "#2\n", {"halves": halves}, {}, tid))
    chat_store.manager.update(cid, messages=[{"role": "user", "content": "later"}])
    for choice in ("approve_run", "save", "reject"):
        with pytest.raises(assistant_scripts.OutOfDate, match="the current proposal is revision 2"):
            run(assistant_scripts.decide(tid, choice, rev=1))
    t = assistant_scripts.get(tid)
    assert t["status"] == "awaiting" and [p["state"] for p in t["proposals"]] == ["superseded", "awaiting"]
    assert not (proj["dir"] / "custom_programs" / "local_resolution").exists()        # nothing was stored
    msgs = chat_store.manager.get(cid)["messages"]
    assert msgs[-1]["id"] == t["mid"] and msgs[-1]["script"]["rev"] == 2           # the current card, at the end
    r = run(client.post(f"/api/assistant/scripts/tasks/{tid}/decide", json={"choice": "save"}))
    assert r.status_code == 409 and "reload the chat" in r.json()["detail"]
    r = run(client.post(f"/api/assistant/scripts/tasks/{tid}/decide", json={"choice": "save", "rev": 2}))
    assert r.status_code == 200 and r.json()["status"] == "saved" and r.json()["proposals"][1]["version"] == 1
    r = run(client.post(f"/api/assistant/scripts/tasks/{tid}/decide", json={"choice": "save", "rev": 2}))
    assert r.status_code == 409 and "out of date" in r.json()["detail"]             # a second click: nothing waits


def test_task_changes_are_atomic_across_threads_and_the_loop(run, proj):
    cid = chat_store.manager.create(proj["id"], "store")["id"]
    assistant_scripts._save({"id": "race", "chat_id": cid, "project_id": proj["id"], "status": "awaiting",
                             "proposals": [], "marks": [], "loop_marks": []})
    with pytest.raises(ValueError, match="exists"):
        assistant_scripts._save({"id": "race", "proposals": []})

    def worker(k):
        for j in range(15):
            assistant_scripts.update("race", lambda t, k=k, j=j: t["marks"].append(f"{k}.{j}"))

    async def on_loop():
        for j in range(30):
            assistant_scripts.update("race", lambda t, j=j: t["loop_marks"].append(j))
            await asyncio.sleep(0)
    threads = [threading.Thread(target=worker, args=(k,)) for k in range(6)]
    for th in threads:
        th.start()
    run(on_loop())
    for th in threads:
        th.join()
    t = assistant_scripts.get("race")
    assert len(t["marks"]) == 90 and len(set(t["marks"])) == 90 and t["loop_marks"] == list(range(30))
    assert assistant_scripts.update("nope", lambda t: None) is None
    before = assistant_scripts.get("race")
    with pytest.raises(KeyError):
        assistant_scripts.update("race", lambda t: (t.__setitem__("status", "broken"), t["missing"]))
    assert assistant_scripts.get("race") == before                              # a failed change writes nothing


def test_every_change_puts_the_live_card_last_even_from_a_click(client, run, proj, scripts_on, halves):
    cid = chat_store.manager.create(proj["id"], "click moves")["id"]
    chat_store.manager.update(cid, messages=[{"role": "user", "content": "go"}])
    tid = run(assistant_scripts.propose(cid, proj["id"], _decl(OUTS), CODE, {"halves": halves}, {}))["task_id"]
    chat_store.manager.update(cid, messages=[{"role": "user", "content": "go"},
                                             {"role": "assistant", "content": "a card"},
                                             {"role": "user", "content": "something else"},
                                             {"role": "assistant", "content": "sure"}])
    run(assistant_scripts.decide(tid, "save", rev=1))                            # clicked on the card far up
    msgs = chat_store.manager.get(cid)["messages"]
    t = assistant_scripts.get(tid)
    assert msgs[-1]["id"] == t["mid"] and msgs[-1]["script"]["status"] == "saved"
    assert [m for m in msgs if m.get("stub")][0]["content"] == "This task continues in the card below — revision 1."
