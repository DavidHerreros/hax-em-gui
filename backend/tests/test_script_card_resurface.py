"""The user's report, replayed with a scripted model: a mask from all decoded states works; "one mask per state"
fails three times; the model's correction waits for a click. Its card must be where the user looks (moved to the
end, a stub at the old place, one live card per task), a new request is a new task (never written over a task
that worked), the model can ask the server which cards wait and show one again, the server's line under an
optimistic reply says the run failed, and a set of files is declared as a folder output. Real backend and sandbox;
pytest's tmp folders only."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from test_assistant_gui_tools import Backend, _session  # noqa: F401
from test_assistant_workflows import isolated, schema  # noqa: F401
from test_custom_programs import needs_sandbox, proj, scripts_on  # noqa: F401
from test_script_revise import _settle, _task, _user_turn, model, quick  # noqa: F401

from hax_gui import assistant_scripts, custom_programs
from hax_gui import chats as chat_store
from hax_gui.jobs import manager

pytestmark = needs_sandbox

MASK_ALL = """import argparse, glob, os
import mrcfile, numpy as np
p = argparse.ArgumentParser(); p.add_argument("--states"); p.add_argument("--output_path"); a = p.parse_args()
maps = [mrcfile.read(f) for f in sorted(glob.glob(os.path.join(a.states, "*.mrc")))]
mean = np.mean(maps, axis=0)
mrcfile.write(os.path.join(a.output_path, "mask.mrc"), (mean > mean.mean()).astype(np.float32), overwrite=True)
"""
# what a model writes for "one mask per state": the files go into a folder it never creates
PER_STATE = """import argparse, glob, os
import mrcfile, numpy as np
p = argparse.ArgumentParser(); p.add_argument("--states"); p.add_argument("--output_path"); a = p.parse_args()
for k, f in enumerate(sorted(glob.glob(os.path.join(a.states, "*.mrc")))):
    m = mrcfile.read(f)
    mrcfile.write(os.path.join(a.output_path, "masks", f"mask_{k + 1:03d}.mrc"), (m > m.mean()).astype(np.float32),
                  overwrite=True)
"""


def _decl(name, title, outputs):
    return {"name": name, "title": title, "description": "A mask from the decoded states (threshold at the mean).",
            "kind": "script", "inputs": [{"name": "states", "type": "folder"}], "params": [], "outputs": outputs}


ALL = _decl("mask_all", "Mask from all decoded states", [{"name": "mask", "type": "mask", "path": "mask.mrc"}])
PER = _decl("mask_per_state", "One mask per decoded state", [{"name": "masks", "type": None, "path": "masks"}])
PER_FIX = _decl("mask_per_state", "One mask per decoded state", [{"name": "masks", "type": "folder", "path": "masks"}])


@pytest.fixture
def states(proj):
    import mrcfile
    folder = proj["dir"] / "decoded"
    folder.mkdir(exist_ok=True)
    for k in range(3):
        data = np.zeros((8, 8, 8), np.float32)
        data[2:6, 2:6, 2 + k % 2:5 + k % 2] = 1.0
        with mrcfile.new(str(folder / f"state_{k + 1:03d}.mrc"), overwrite=True) as m:
            m.set_data(data)
    return folder


def _propose(d, code, folder, task=None):
    return ("propose_script", {"declaration": d, "code": code, "inputs": {"states": str(folder)},
                               **({"task_id": task} if task else {})})


def _name(be, **ids):
    for r in be.replies:
        for call in r.tool_calls:
            if call.arguments.get("task_id") in ids:
                call.arguments["task_id"] = ids[call.arguments["task_id"]]


class Browser:
    """The browser around a user's turn: it saves the user's message first and the reply when the turn ends."""

    def __init__(self, run, session, cid, project_id):
        self.run, self.s, self.cid, self.pid, self.history = run, session, cid, project_id, []

    def say(self, text):
        self.history.append({"role": "user", "content": text})
        chat_store.manager.update(self.cid, messages=list(self.history))
        events = _user_turn(self.run, self.s, text, self.cid, self.pid)
        self.history.append({"role": "assistant",
                             "content": "".join(e.get("delta") or "" for e in events if e["type"] == "content")})
        chat_store.manager.update(self.cid, messages=list(self.history))
        return events


def _shown(cid):
    """The chat as it is shown: the browser's messages with the server's posted ones at their places."""
    msgs = chat_store.manager.get(cid)["messages"]
    return chat_store._merge([m for m in msgs if not m.get("posted")], msgs)


def _cards(cid, tid):
    return [m for m in _shown(cid) if (m.get("script") or {}).get("task_id") == tid]


def _tasks(cid):
    return sorted((t for t in assistant_scripts._load().values() if t["chat_id"] == cid), key=lambda t: t["created"])


def test_a_new_request_naming_a_task_that_worked_is_a_new_task_with_its_card_at_the_end(
        client, run, proj, scripts_on, model, states):
    cid = chat_store.manager.create(proj["id"], "reuse")["id"]
    be, s = model(_propose(ALL, MASK_ALL, states), "Approve it on its card.", "The mask is ready.",
                  _propose(PER, PER_STATE, states, "TASK1"), "Updated; approve the card.")
    b = Browser(run, s, cid, proj["id"])
    b.say("Can you create a good mask from all the decoded states please?")
    t1 = _task(cid)["id"]
    _name(be, TASK1=t1)
    run(assistant_scripts.decide(t1, "approve_run"))
    _settle(run)
    old_card = dict(_cards(cid, t1)[0])
    b.say("Instead of one overall mask, I was hoping to get one mask per decoded state.")
    result = be.tool_result(3)
    t2 = result["task_id"]
    assert t2 != t1 and result["new_task"] and "already has a run that succeeded" in result["note"]
    assert "a card at the end of the chat" in result["said_to_user"] and result["status"] == "awaiting_approval"
    shown = _shown(cid)
    assert shown[-1]["script"] == {"task_id": t2, "status": "awaiting", "rev": 1}            # after the reply
    assert shown[-2]["content"] == "Updated; approve the card."
    assert _cards(cid, t1) == [old_card] and old_card["script"]["status"] == "succeeded"   # untouched
    one, two = _tasks(cid)
    assert one["status"] == "succeeded" and len(one["proposals"]) == 1 and one["replaced_by"] == t2
    assert two["from_task"] == t1 and two["proposals"][0]["decl"]["name"] == "mask_per_state"


def test_a_replaced_proposal_can_no_longer_be_approved(client, run, proj, scripts_on, model, states):
    cid = chat_store.manager.create(proj["id"], "replaced")["id"]
    be, s = model(_propose(PER, PER_STATE, states), "Approve it on its card.",
                  _propose(ALL, MASK_ALL, states, "TASK1"), "A different script; approve its card.")
    b = Browser(run, s, cid, proj["id"])
    b.say("One mask per decoded state please.")
    t1 = _task(cid)["id"]
    _name(be, TASK1=t1)
    b.say("Actually, one overall mask.")
    one, two = _tasks(cid)
    assert one["status"] == "awaiting" and one["replaced_by"] == two["id"] and len(manager.list_for_project(proj["id"])) == 0
    for choice in ("approve_run", "save"):
        with pytest.raises(assistant_scripts.ScriptError, match="replaced by a newer one"):
            run(assistant_scripts.decide(t1, choice))
    assert len(manager.list_for_project(proj["id"])) == 0 and assistant_scripts.get(t1)["status"] == "awaiting"
    assert run(assistant_scripts.decide(t1, "reject"))["status"] == "rejected"            # still the user's to dismiss


def test_the_users_scenario_the_card_moves_to_the_end_and_the_failures_are_stated(
        client, run, proj, scripts_on, model, states):
    cid = chat_store.manager.create(proj["id"], "masks")["id"]
    be, s = model(_propose(ALL, MASK_ALL, states), "Approve it on its card.", "The mask is ready: mask.mrc.",
                  _propose(PER, PER_STATE, states), "Approve the per-state script on its card.",
                  _propose(PER, PER_STATE + "# v2\n", states, "TASK2"),
                  _propose(PER, PER_STATE + "# v3\n", states, "TASK2"),
                  "Done: one mask per decoded state is written.",
                  _propose(PER_FIX, PER_STATE, states, "TASK2"),
                  "They failed: the masks need a folder output. I proposed a correction in a card.",
                  ("script_tasks", {}), "Here it is, at the end of the chat.", "The three masks are written.")
    b = Browser(run, s, cid, proj["id"])
    b.say("From the states decoded in the attached job, can you create a good mask from all the decoded states?")
    t1 = _task(cid)["id"]
    run(assistant_scripts.decide(t1, "approve_run"))
    _settle(run)
    b.say("Instead of one overall mask, I was hoping to get one mask per decoded state.")
    t2 = _tasks(cid)[1]["id"]
    _name(be, TASK2=t2)
    run(assistant_scripts.decide(t2, "approve_run"))

    async def awaiting():                         # the click is due, and the revision turn has ended
        from hax_gui import assistant_monitor
        for _ in range(1200):
            if assistant_scripts.get(t2)["status"] == "awaiting" and not assistant_monitor._busy.get(cid) and \
                    _shown(cid)[-2].get("id") == assistant_scripts.get(t2)["mid"]:      # then its block
                return
            await asyncio.sleep(0.1)
        t = assistant_scripts.get(t2)
        raise AssertionError((t["status"], t.get("message"), [(a["n"], a["outcome"], a.get("reasons")) for a in t.get("attempts") or []], [m.get("content", "")[:120] for m in _shown(cid)]))
    run(awaiting())

    # three failed attempts in ONE job; the optimistic reply has the server's line for attempt 3 directly under it
    job = manager.get(assistant_scripts.get(t2)["job_id"])
    assert job["name"] == "One mask per decoded state (script task)" and job["status"] == "running"
    assert [a["outcome"] for a in assistant_scripts.get(t2)["attempts"]] == ["failed"] * 3
    shown = _shown(cid)
    steps = [s["text"] for m in shown if m.get("posted") == "work" and m["work"] and m["work"]["task_id"] == t2
             for s in m["work"]["steps"]]
    claim = steps.index("The assistant: Done: one mask per decoded state is written.")   # in the task's block
    assert next(x for x in reversed(steps[:claim]) if x.startswith("Attempt ")).startswith("Attempt 3 failed")
    assert not [m for m in shown if m.get("content") == "Done: one mask per decoded state is written."]

    # the correction changes the outputs: the job waits for a click, the card and its block are the last messages
    assert shown[-3]["content"] == "They failed: the masks need a folder output. I proposed a correction in a card."
    assert shown[-2]["script"] == {"task_id": t2, "status": "awaiting", "rev": 4} and shown[-1]["work"]["task_id"] == t2
    assert len(_cards(cid, t2)) == 1                                              # one live card per task
    assert all(m["script"] is None for m in shown if (m.get("stub") or {}).get("task_id") == t2)
    said = be.tool_result(8)["said_to_user"]
    assert said.startswith("a card at the end of the chat asks the user to approve what this version changes") \
        and "outputs: file → folder" in said

    # "show me the card": the model asks the server, which shows the waiting card again at the end; nothing runs
    b.say("Show me the card.")
    listed = {t["task_id"]: t for t in be.tool_result(10)["tasks"]}
    assert listed[t1]["status"] == "succeeded" and listed[t1]["attempts"][0]["outcome"] == "passed"
    assert listed[t2]["status"] == "awaiting" and listed[t2]["revision"] == 4
    assert listed[t2]["card"] == "posted again at the end of the chat"
    assert [a["outcome"] for a in listed[t2]["attempts"]] == ["failed"] * 3
    shown = _shown(cid)
    assert shown[-2]["script"]["task_id"] == t2 and shown[-1]["work"]["task_id"] == t2 and len(_cards(cid, t2)) == 1
    assert assistant_scripts.get(t2)["status"] == "awaiting"
    assert _cards(cid, t1)[0]["script"]["status"] == "succeeded"                   # the first task never moved

    # the user approves the correction: the same job goes on, the folder output is made for it, and it works
    run(assistant_scripts.decide(t2, "approve_run", rev=4))
    _settle(run)
    t = assistant_scripts.get(t2)
    assert t["status"] == "succeeded" and t["message"] == "It finished: masks: a folder of 3 file(s)."
    assert manager.get(job["id"])["status"] == "succeeded" and t["job_id"] == job["id"]
    assert len(_cards(cid, t2)) == 1 and _cards(cid, t2)[0]["script"]["status"] == "succeeded"


def test_a_set_of_files_is_a_folder_output_and_a_typed_folder_is_refused_with_the_way_to_declare_it(
        client, run, proj, scripts_on, model, states):
    cid = chat_store.manager.create(proj["id"], "folder")["id"]
    typed = _decl("per_state", "Per state", [{"name": "masks", "type": "mask", "path": "masks"}])
    pattern = _decl("per_state", "Per state", [{"name": "masks", "type": "mask", "path": "mask_{state}.mrc"}])
    be, s = model(_propose(typed, PER_STATE, states), _propose(pattern, PER_STATE, states),
                  _propose(PER_FIX, PER_STATE, states), "Approve it.")
    Browser(run, s, cid, proj["id"]).say("one mask per decoded state")
    for k in (0, 1):
        err = be.tool_result(k)["error"]
        assert 'declare ONE output of type folder, e.g. {"name": "masks", "type": "folder", "path": "masks"}' in err
    tid = _task(cid)["id"]
    run(assistant_scripts.decide(tid, "approve_run"))
    _settle(run)
    job = manager.get(assistant_scripts.get(tid)["proposals"][-1]["job_id"])
    assert job["status"] == "succeeded"
    checks = assistant_scripts._checks(job)
    assert checks == {"masks": "a folder of 3 file(s), listed (not wirable; a folder input can take it)"}
    assert assistant_scripts._line_text(job) == f"Job “{job['name']}”: succeeded: masks: a folder of 3 file(s)."
    rec = custom_programs._pkg().read_results(job["workdir"])["outputs"]["masks"]
    assert rec["listed"] and not rec["ok"] and rec["files"] == 3 and "mask_001.mrc" in rec["warnings"][0]
    assert custom_programs.produces(job["program"]) == [] and custom_programs.outputs_of_kind("mask", job) == []


def test_old_task_records_and_cards_keep_working(client, run, proj, scripts_on):
    cid = chat_store.manager.create(proj["id"], "old")["id"]
    msgs = [{"role": "user", "content": "split"}, {"role": "assistant", "content": "a card asks you"},
            {"role": "user", "content": "later"}, {"role": "assistant", "content": "ok"}]
    chat_store.manager.update(cid, messages=msgs)
    chat_store.manager.post(cid, {"role": "assistant", "posted": "script", "id": "oldcard", "after": 1,
                                  "content": "old card", "script": {"task_id": "oldtask", "status": "awaiting", "rev": 1}})
    old = {"id": "oldtask", "chat_id": cid, "project_id": proj["id"], "status": "awaiting", "created": "2026-11-01",
           "approved_permissions": None, "approved_mode": None, "auto_revisions": 0, "mid": "oldcard",
           "proposals": [{"n": 1, "state": "awaiting", "decl": ALL, "code": MASK_ALL, "values": {}, "params": {},
                          "permissions": {}}]}
    assistant_scripts._save(old)
    assert assistant_scripts.public(assistant_scripts.get("oldtask"))["attempts"] == []
    out = run(assistant_scripts.chat_tasks(cid))
    assert out["tasks"][0]["card"] == "posted again at the end of the chat" and out["tasks"][0]["revision"] == 1
    assert _shown(cid)[-1]["script"]["task_id"] == "oldtask" and len(_cards(cid, "oldtask")) == 1
    gone = dict(old, id="gone", mid="nowhere", status="failed")                   # its card was lost: a new one
    assistant_scripts._save(gone)
    assistant_scripts._post("gone")
    assert _cards(cid, "gone") and assistant_scripts.get("gone")["mid"] != "nowhere"
