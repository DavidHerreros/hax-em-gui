"""A script task's ONE job: after the user's approval the assistant fixes the script attempt after attempt in that
job, without asking, while the envelope (inputs and paths, outputs in kind and number, network, GPU, limits) stays
as approved; a changed envelope pauses it for a click; a budget bounds it; giving up is explicit. Scripted model,
real backend and sandbox; pytest's tmp folders only."""

from __future__ import annotations

import asyncio
import textwrap
import time

import pytest

from conftest import wait_for_status
from test_assistant_gui_tools import Backend, _session  # noqa: F401
from test_assistant_workflows import isolated, schema  # noqa: F401
from test_custom_programs import SPLIT, decl, needs_sandbox, particles, proj, scripts_on  # noqa: F401
from test_script_revise import BROKEN, _lines, _revision, _settle, _start, _task, _user_turn, model, quick  # noqa: F401

from hax_gui import assistant as assistant_bridge
from hax_gui import assistant_script_loop as loop
from hax_gui import assistant_monitor, assistant_scripts, custom_programs, settings_store
from hax_gui import chats as chat_store
from hax_gui.jobs import ACTIVE, manager

pytestmark = needs_sandbox


def _jobs(pid):
    return [j for j in manager.list_for_project(pid) if j["program"].startswith("custom.")]


def _until(run, test, timeout=120):
    async def wait():
        for _ in range(int(timeout / 0.1)):
            if test():
                return
            await asyncio.sleep(0.1)
        raise AssertionError("not reached")
    run(wait())


def _status_lines(cid):
    return [m["content"] for m in chat_store.manager.get(cid)["messages"] if m.get("posted") == "job_status"]


@pytest.fixture(autouse=True)
def budget_defaults():
    settings_store.update({"scripts_budget_minutes": 30, "scripts_budget_turns": 40})
    yield
    settings_store.update({"scripts_budget_minutes": 30, "scripts_budget_turns": 40})


def test_one_job_from_approval_to_green_and_its_outputs_wire_from_the_passing_attempt(
        client, run, proj, scripts_on, particles, model):
    cid = chat_store.manager.create(proj["id"], "one job")["id"]
    d = decl("loop_split")
    be, s = model(_revision(d, BROKEN, particles), "Approve it.",
                  _revision(d, "import sys\nx = 1 / 0\n", particles, "TASK"),         # the revision turn: still bad
                  ("propose_script", {"declaration": d, "code": SPLIT, "inputs": {"md": str(particles)},
                                      "task_id": "TASK", "change_note": "split by row parity instead"}),
                  "It works now: even.xmd and odd.xmd.")
    tid = _start(run, s, be, cid, proj, d, particles)
    _settle(run)
    t = assistant_scripts.get(tid)
    jobs = _jobs(proj["id"])
    assert len(jobs) == 1 and jobs[0]["status"] == "succeeded" and t["status"] == "succeeded"   # one job throughout
    assert jobs[0]["name"] == "Split even/odd (script task)" and t["job_id"] == jobs[0]["id"]
    assert [(a["n"], a["version"], a["outcome"]) for a in t["attempts"]] == [(1, 1, "failed"), (2, 2, "failed"),
                                                                             (3, 3, "passed")]
    assert [p.name for p in sorted((proj["dir"] / "custom_programs" / "loop_split").glob("v*"))] == ["v1", "v2", "v3"]
    card = assistant_scripts.public(t)
    assert "ZeroDivisionError" in card["loop_attempts"][1]["error"] and "+x = 1 / 0" in card["loop_attempts"][1]["diff"]
    assert card["loop_attempts"][2]["note"] == "split by row parity instead" and "-x = 1 / 0" in card["loop_attempts"][2]["diff"]
    assert card["budget"]["used_turns"] == 2 and card["job"]["status"] == "succeeded"
    blocks = [m for m in chat_store.manager.get(cid)["messages"] if m.get("posted") == "work" and m["work"]]
    assert not _status_lines(cid) and len(blocks) == 1 and blocks[0]["work"]["line"].endswith("· 3 attempts · passed, not reviewed")
    texts = [m["content"] for m in _lines(cid)]
    assert not [x for x in texts if "Continue" in x or "revisions left" in x]       # never asked to continue
    workdir = jobs[0]["workdir"]
    assert custom_programs.output_paths("particles", jobs[0], "even") == [f"{workdir}/attempts/3/output/even.xmd"]
    r = run(client.post(f"/api/projects/{proj['id']}/jobs", json={
        "program": "builtin.metadata_sample", "args": {"n": 2}, "launch": True,
        "bindings": {"md": {"job_id": jobs[0]["id"], "kind": "particles", "output": "even"}}}))
    nxt = wait_for_status(client, run, r.json()["id"], {"succeeded", "failed"}, timeout=90)
    assert nxt["status"] == "succeeded" and nxt["args"]["md"] == f"{workdir}/attempts/3/output/even.xmd"


@pytest.mark.parametrize("answer", ["approve", "reject"])
def test_a_changed_envelope_pauses_the_job_for_a_click(client, run, proj, scripts_on, particles, model, answer):
    cid = chat_store.manager.create(proj["id"], "envelope")["id"]
    d = decl("loop_env")
    more = decl("loop_env", outputs=d["outputs"] + [{"name": "copy", "type": "particles", "path": "copy.xmd"}])
    split_more = SPLIT + textwrap.dedent('''\
        import shutil
        shutil.copy(os.path.join(a.output_path, "even.xmd"), os.path.join(a.output_path, "copy.xmd"))
    ''')
    be, s = model(_revision(d, BROKEN, particles), "Approve it.", _revision(more, split_more, particles, "TASK"),
                  "It needs one more output: approve the change on the card.")
    tid = _start(run, s, be, cid, proj, d, particles)
    _until(run, lambda: assistant_scripts.get(tid)["status"] == "awaiting")
    t = assistant_scripts.get(tid)
    assert t["pending"]["changes"] == ["outputs: particles, particles → particles, particles, particles"]
    assert [m["id"] for m in chat_store.manager.get(cid)["messages"][-2:]] == \
        [t["mid"], t["work"]["mid"]]   # the card and its block, at the end
    job = manager.get(t["job_id"])
    assert job["status"] == "running"                                            # the same job waits
    with pytest.raises(assistant_scripts.OutOfDate):
        run(assistant_scripts.decide(tid, "approve_run", rev=1))
    if answer == "approve":
        run(assistant_scripts.decide(tid, "approve_run", rev=2))
        _settle(run)
        t = assistant_scripts.get(tid)
        assert t["status"] == "succeeded" and len(_jobs(proj["id"])) == 1 and manager.get(job["id"])["status"] == \
            "succeeded" and t["envelope"]["outputs"] == ["particles"] * 3
    else:
        run(assistant_scripts.decide(tid, "reject", rev=2))
        _settle(run)
        t = assistant_scripts.get(tid)
        assert t["status"] == "failed" and t["message"].startswith("You rejected the change it needed (outputs:")
        assert manager.get(job["id"])["status"] == "failed" and len(_jobs(proj["id"])) == 1


def test_the_budget_stops_the_loop_and_resume_continues_the_same_job(client, run, proj, scripts_on, particles,
                                                                      model):
    settings_store.update({"scripts_budget_turns": 1})
    cid = chat_store.manager.create(proj["id"], "budget")["id"]
    d = decl("loop_budget")
    be, s = model(_revision(d, BROKEN, particles), "Approve it.",
                  _revision(d, BROKEN + "# v2\n", particles, "TASK"), "Still failing.",
                  _revision(d, SPLIT, particles, "TASK"), "It works now.")
    tid = _start(run, s, be, cid, proj, d, particles)
    _until(run, lambda: assistant_scripts.get(tid)["status"] == "paused")
    t = assistant_scripts.get(tid)
    assert t["message"].startswith("Paused: the 1 revisions of this approval are used")
    assert "The script task paused:** the 1 revisions of this approval are used" in _lines(cid)[-1]["content"]
    assert "next" not in _lines(cid)[-1] and manager.get(t["job_id"])["status"] == "running"
    run(assistant_scripts.decide(tid, "resume", rev=2))
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and len(_jobs(proj["id"])) == 1 and len(t["attempts"]) == 3


def test_a_change_asked_for_while_paused_comes_as_a_new_card_whose_click_continues_the_job(
        client, run, proj, scripts_on, particles, model):
    settings_store.update({"scripts_budget_turns": 1})
    cid = chat_store.manager.create(proj["id"], "paused change")["id"]
    d = decl("loop_paused")
    be, s = model(_revision(d, BROKEN, particles), "Approve it.",
                  _revision(d, BROKEN + "# v2\n", particles, "TASK"), "Still failing.",
                  _revision(d, SPLIT, particles, "TASK"), "Approve the new card to go on.")
    tid = _start(run, s, be, cid, proj, d, particles)
    _until(run, lambda: assistant_scripts.get(tid)["status"] == "paused" and not assistant_monitor._busy.get(cid))
    _user_turn(run, s, "split them by row parity instead", cid, proj["id"])     # instead of Resume
    t = assistant_scripts.get(tid)
    assert t["status"] == "awaiting" and t["pending"]["kind"] == "resume" and t["message"].startswith("This version continues the paused task")
    assert [m["id"] for m in chat_store.manager.get(cid)["messages"][-2:]] == \
        [t["mid"], t["work"]["mid"]]   # the new card, then the block
    assert manager.get(t["job_id"])["status"] == "running"                       # the same job waits
    run(assistant_scripts.decide(tid, "approve_run", rev=3))
    assert assistant_scripts.get(tid)["budget"]["used_turns"] == 0               # a fresh budget, as Resume
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and len(_jobs(proj["id"])) == 1 and len(t["attempts"]) == 3


def test_a_change_asked_for_while_a_card_waits_replaces_it(client, run, proj, scripts_on, particles, model):
    cid = chat_store.manager.create(proj["id"], "waiting change")["id"]
    d = decl("loop_waiting")
    more = decl("loop_waiting", outputs=d["outputs"] + [{"name": "copy", "type": "particles", "path": "copy.xmd"}])
    split_more = SPLIT + textwrap.dedent('''\
        import shutil
        shutil.copy(os.path.join(a.output_path, "even.xmd"), os.path.join(a.output_path, "copy.xmd"))
    ''')
    be, s = model(_revision(d, BROKEN, particles), "Approve it.", _revision(more, split_more, particles, "TASK"),
                  "It needs one more output: approve the change on the card.",
                  _revision(more, split_more + "# the user's change\n", particles, "TASK"), "Changed; see the card.",
                  _revision(d, SPLIT, particles, "TASK"), "Back to two outputs: it runs.")
    tid = _start(run, s, be, cid, proj, d, particles)
    _until(run, lambda: assistant_scripts.get(tid)["status"] == "awaiting" and not assistant_monitor._busy.get(cid))
    _user_turn(run, s, "copy the odd half too", cid, proj["id"])                # instead of a click
    t = assistant_scripts.get(tid)
    assert [p["state"] for p in t["proposals"]] == ["approved", "superseded", "awaiting"] and t["status"] == "awaiting"
    assert [m["id"] for m in chat_store.manager.get(cid)["messages"][-2:]] == \
        [t["mid"], t["work"]["mid"]]
    with pytest.raises(assistant_scripts.OutOfDate):                              # the old card's click
        run(assistant_scripts.decide(tid, "approve_run", rev=2))
    _user_turn(run, s, "no, keep the two outputs", cid, proj["id"])              # inside what was approved: it runs
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and len(_jobs(proj["id"])) == 1 and t["envelope"]["outputs"] == ["particles"] * 2


def test_the_time_budget_pauses_right_after_the_attempt(client, run, proj, scripts_on, particles, model, monkeypatch):
    monkeypatch.setattr(loop, "_fresh_budget", lambda: {"run_s": 1, "turns": 40, "used_s": 0.0, "used_turns": 0})
    cid = chat_store.manager.create(proj["id"], "time")["id"]
    d = decl("loop_time")
    be, s = model(_revision(d, "import time, sys\ntime.sleep(1.5)\nsys.exit(4)\n", particles), "Approve it.")
    tid = _start(run, s, be, cid, proj, d, particles)
    _until(run, lambda: assistant_scripts.get(tid)["status"] == "paused")
    assert "minutes of run time of this approval are used" in assistant_scripts.get(tid)["message"]
    run(assistant_scripts.decide(tid, "stop"))
    _settle(run)
    assert manager.get(assistant_scripts.get(tid)["job_id"])["status"] == "cancelled"


def test_a_used_budget_refuses_a_next_version_inside_a_turn(client, run, proj, scripts_on, particles, model,
                                                           monkeypatch):
    monkeypatch.setattr(loop, "_fresh_budget", lambda: {"run_s": 1, "turns": 40, "used_s": 0.0, "used_turns": 0})
    monkeypatch.setattr(loop, "next_step", lambda task_id: None)       # as when a chat turn reads the outcome
    cid = chat_store.manager.create(proj["id"], "in turn")["id"]
    d = decl("loop_turn")
    be, s = model(_revision(d, "import time, sys\ntime.sleep(1.5)\nsys.exit(4)\n", particles), "Approve it.")
    tid = _start(run, s, be, cid, proj, d, particles)
    _until(run, lambda: assistant_scripts.get(tid)["attempts"][-1]["outcome"] == "failed"
           and loop.record(loop.job_of(assistant_scripts.get(tid))).get("state") == "waiting")
    with pytest.raises(assistant_scripts.ScriptError, match="run time of this approval are used"):
        run(assistant_scripts.propose(cid, proj["id"], d, SPLIT, {"md": str(particles)}, {}, tid))
    t = assistant_scripts.get(tid)
    assert t["status"] == "paused" and len(t["attempts"]) == 1
    run(assistant_scripts.decide(tid, "stop"))
    _settle(run)


@pytest.mark.parametrize("how", ["same code", "give up"])
def test_giving_up_is_explicit_and_ends_the_job_failed(client, run, proj, scripts_on, particles, model, how):
    cid = chat_store.manager.create(proj["id"], how)["id"]
    d = decl("loop_giveup")
    nxt = (_revision(d, BROKEN, particles, "TASK") if how == "same code" else
           ("give_up_script", {"task_id": "TASK", "reason": "the particles have no image column"}))
    be, s = model(_revision(d, BROKEN, particles), "Approve it.", nxt, "It cannot work.")
    tid = _start(run, s, be, cid, proj, d, particles)
    _settle(run)
    t = assistant_scripts.get(tid)
    job = manager.get(t["job_id"])
    assert t["status"] == "failed" and job["status"] == "failed" and job["name"].endswith("(script task, failed)")
    assert t["message"] == ("The assistant gave up: the same code was submitted again, so the assistant has no new fix."
                            if how == "same code" else "The assistant gave up: the particles have no image column.")
    assert len(t["attempts"]) == 1 and "gave up" in manager.tail(job["id"], 5)[-1]


@pytest.mark.parametrize("when", ["waiting", "running"])
def test_the_user_stops_the_job_while_it_waits_or_runs(client, run, proj, scripts_on, particles, model, monkeypatch,
                                                       when):
    cid = chat_store.manager.create(proj["id"], f"stop {when}")["id"]
    d = decl("loop_stop")
    code = BROKEN if when == "waiting" else "import time\ntime.sleep(60)\n"
    be, s = model(_revision(d, code, particles), "Approve it.")
    monkeypatch.setattr(assistant_bridge, "tier", lambda: "guided")             # nobody revises: it waits, paused
    tid = _start(run, s, be, cid, proj, d, particles)
    if when == "waiting":
        _until(run, lambda: assistant_scripts.get(tid)["status"] == "paused")
        assert "does not drive tools here" in assistant_scripts.get(tid)["message"]
    else:
        _until(run, lambda: manager.get(assistant_scripts.get(tid)["job_id"] or "x") is not None
               and "── attempt 1" in "\n".join(manager.tail(assistant_scripts.get(tid)["job_id"], 50)))
        time.sleep(1.0)
    run(assistant_scripts.decide(tid, "stop"))
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["status"] == "stopped" and manager.get(t["job_id"])["status"] == "cancelled"


def test_a_server_restart_while_the_job_waits(client, run, proj, scripts_on, particles, model, monkeypatch):
    cid = chat_store.manager.create(proj["id"], "restart")["id"]
    d = decl("loop_restart")
    be, s = model(_revision(d, BROKEN, particles), "Approve it.", _revision(d, SPLIT, particles, "TASK"), "Fixed.")
    monkeypatch.setattr(assistant_bridge, "tier", lambda: "guided")
    tid = _start(run, s, be, cid, proj, d, particles)
    _until(run, lambda: assistant_scripts.get(tid)["status"] == "paused")
    for task in list(assistant_scripts._tasks):                                  # the server goes away: its followers
        task.cancel()
    _until(run, lambda: not loop._followers)
    job_id = assistant_scripts.get(tid)["job_id"]
    assert manager.get(job_id)["status"] == "running"                            # the launcher outlived it
    monkeypatch.setattr(assistant_bridge, "tier", lambda: "free")
    run(assistant_scripts.restore())                                              # the next server
    assert tid in loop._followers
    run(assistant_scripts.decide(tid, "resume", rev=1))
    _settle(run)
    assert assistant_scripts.get(tid)["status"] == "succeeded" and manager.get(job_id)["status"] == "succeeded"
    assert len(_jobs(proj["id"])) == 1


def test_an_old_task_with_one_job_per_run_still_loads_and_shows(client, run, proj, scripts_on):
    cid = chat_store.manager.create(proj["id"], "old")["id"]
    assistant_scripts._save({"id": "oldloop", "chat_id": cid, "project_id": proj["id"], "status": "failed",
                             "created": "2026-11-01", "approved_permissions": {}, "approved_mode": "task",
                             "auto_revisions": 2, "proposals": [
                                 {"n": 1, "state": "approved", "decl": decl("old"), "code": BROKEN, "values": {},
                                  "params": {}, "job_id": "gone1", "attempt": 1, "run": "failed"},
                                 {"n": 2, "state": "approved", "decl": decl("old"), "code": BROKEN, "values": {},
                                  "params": {}, "job_id": "gone2", "attempt": 2, "run": "failed"}]})
    card = assistant_scripts.public(assistant_scripts.get("oldloop"))
    assert [a["attempt"] for a in card["attempts"]] == [1, 2] and not loop.is_loop(card)
    listed = run(assistant_scripts.chat_tasks(cid))["tasks"][0]
    assert listed["status"] == "failed" and [r["attempt"] for r in listed["runs"]] == [1, 2]


MASKS_BAD = '''import argparse, glob, os
import mrcfile, numpy as np
p = argparse.ArgumentParser(); p.add_argument("--states"); p.add_argument("--output_path"); a = p.parse_args()
for k, f in enumerate(sorted(glob.glob(os.path.join(a.states, "*.mrc")))):
    m = mrcfile.read(f)
    mrcfile.write(os.path.join(a.output_path, "masks", f"mask_{k + 1:03d}.mrc"), (m > m.mean).astype(np.float32))
'''
MASKS_GOOD = MASKS_BAD.replace("m.mean)", "m.mean())").replace("np.float32))", "np.float32), overwrite=True)")
LOCRES = '''import argparse, json, os
import mrcfile, numpy as np
p = argparse.ArgumentParser(); p.add_argument("--halves", nargs=2); p.add_argument("--output_path"); a = p.parse_args()
h1, h2 = (mrcfile.read(f) for f in a.halves)
res = (np.abs(h1 - h2) + 3.0).astype(np.float32)
out = lambda name: os.path.join(a.output_path, name)
mrcfile.write(out("local_resolution.mrc"), res, overwrite=True)
mrcfile.write(out("local_resolution_mask.mrc"), (res > 3.5).astype(np.float32), overwrite=True)
json.dump({"median": float(np.median(res))}, open(out("resolution_stats.json"), "w"))
open(out("metrics_log/scalars.txt"), "w").write("median %f" % float(np.median(res)))
'''
PNG = '''
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3)
for k, ax in enumerate(axes):
    ax.imshow(res.take(res.shape[k] // 2, axis=k), cmap="viridis")
fig.savefig(out("local_resolution_slices.png"))
'''


def _maps(folder, names, n=8):
    import mrcfile
    import numpy as np
    folder.mkdir(parents=True, exist_ok=True)
    for k, name in enumerate(names):
        data = np.zeros((n, n, n), np.float32)
        data[2:6, 2:6, 2:6] = k + 1
        with mrcfile.new(str(folder / name), overwrite=True) as m:
            m.set_data(data)
    return [str(folder / x) for x in names]


@pytest.mark.parametrize("case", ["one mask per decoded state", "local resolution from half maps + PNG"])
def test_the_users_two_requests_end_with_one_green_job_each(client, run, proj, scripts_on, model, case):
    cid = chat_store.manager.create(proj["id"], case)["id"]
    base = {"kind": "script", "params": [], "description": case + "."}
    if case.startswith("one mask"):
        _maps(proj["dir"] / "decoded", [f"state_{k:03d}.mrc" for k in (1, 2, 3)])
        d = {**base, "name": "mask_per_state", "title": "One mask per decoded state",
             "inputs": [{"name": "states", "type": "folder"}],
             "outputs": [{"name": "masks", "type": "folder", "path": "masks"}]}
        inputs, first, fixed = {"states": str(proj["dir"] / "decoded")}, MASKS_BAD, MASKS_GOOD
    else:
        d = {**base, "name": "local_resolution", "title": "Local resolution from half maps",
             "inputs": [{"name": "halves", "type": "half_maps"}],
             "outputs": [{"name": "local_resolution_map", "type": "volume", "path": "local_resolution.mrc"},
                         {"name": "local_resolution_mask", "type": "mask", "path": "local_resolution_mask.mrc"},
                         {"name": "resolution_stats", "type": None, "path": "resolution_stats.json"},
                         {"name": "metrics_log", "type": "folder", "path": "metrics_log"},
                         {"name": "local_resolution_slices", "type": None, "path": "local_resolution_slices.png"}]}
        inputs = {"halves": _maps(proj["dir"] / "modart", ["half1.mrc", "half2.mrc"])}
        first, fixed = LOCRES, LOCRES + PNG                                  # the first forgets the PNG
    call = lambda code, tid=None: ("propose_script", {"declaration": d, "code": code, "inputs": inputs,  # noqa: E731
                                                      **({"task_id": tid} if tid else {})})
    be, s = model(call(first), "Approve it.", call(fixed, "TASK"), "Done.")
    _user_turn(run, s, case, cid, proj["id"])
    tid = _task(cid)["id"]
    for r in be.replies:
        for c in r.tool_calls:
            if c.arguments.get("task_id") == "TASK":
                c.arguments["task_id"] = tid
    run(assistant_scripts.decide(tid, "approve_run"))
    _settle(run)
    t = assistant_scripts.get(tid)
    jobs = _jobs(proj["id"])
    assert t["status"] == "succeeded" and len(jobs) == 1 and jobs[0]["status"] == "succeeded"
    assert [a["outcome"] for a in t["attempts"]] == ["failed", "passed"]
    if case.startswith("one mask"):
        assert "AttributeError" in t["attempts"][0]["error"] or "TypeError" in t["attempts"][0]["error"]
        assert t["message"] == "It finished: masks: a folder of 3 file(s)."
    else:
        assert t["attempts"][0]["reasons"] == ["local_resolution_slices: local_resolution_slices.png: missing"]
        assert t["message"] == "It finished: 4 of 4 outputs wirable; metrics_log: a folder of 1 file(s)."
