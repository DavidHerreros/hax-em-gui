"""A running attempt is watched with no model call (its log, its output folder, its CPU use); when it looks stuck at a
check point the model checks in, with its stack, and keeps waiting or stops that attempt alone while the job goes on.
A snippet shows that it runs and can be stopped, its scratch is capped, and the scratch of a task is removed when it
ends, by one guarded function. Scripted model, real backend and sandbox; small files in pytest's tmp folders."""

from __future__ import annotations

import asyncio
import os
import re

import pytest

from test_assistant_gui_tools import Backend, _session  # noqa: F401
from test_assistant_workflows import isolated, schema  # noqa: F401
from test_custom_programs import SPLIT, decl, inside, needs_sandbox, particles, proj, scripts_on  # noqa: F401
from test_script_revise import _lines, _settle, _start, _task, _until, _user_turn, model, quick  # noqa: F401

from hax_gui import assistant_script_tidy as tidy
from hax_gui import assistant_scripts, settings_store
from hax_gui import assistant_script_loop as loop
from hax_gui import chats as chat_store
from hax_gui.config import settings
from hax_gui.jobs import manager

pytestmark = needs_sandbox
SPIN = "def spin():\n    while True:\n        pass\nspin()\n"


@pytest.fixture(autouse=True)
def short(monkeypatch):
    monkeypatch.setattr(loop, "WATCH_S", 0.3)
    monkeypatch.setattr(loop, "SILENT_S", 2.0)
    monkeypatch.setattr(loop, "CHECKS", (8.0,))
    monkeypatch.setattr(loop, "CHECK_EVERY", 1000.0)
    monkeypatch.setattr(loop, "SAVE_S", 1.0)
    settings_store.update({"scripts_budget_minutes": 30, "scripts_budget_turns": 40, "scripts_scratch_cleanup": True,
                           "scripts_approval": "task"})


def _steps(cid):
    return [s for m in chat_store.manager.get(cid)["messages"] if m.get("posted") == "work" and m["work"]
            for s in m["work"]["steps"]]


def _jobs(pid):
    return [j for j in manager.list_for_project(pid) if j["program"].startswith("custom.")]


def _call(d, code, md, tid=None, note=None):
    return ("propose_script", {"declaration": d, "code": code, "inputs": {"md": str(md)},
                               **({"task_id": tid} if tid else {}), **({"change_note": note} if note else {})})


def _checkins(be):
    return [c[-1].content for c in be.calls if "is still running: check on it]" in c[-1].content]


# ── the signals ──────────────────────────────────────────────────────────────
@pytest.mark.parametrize("elapsed, since, cpu, expected, state", [
    (30, 1, 0.9, None, "working"),                  # its log or output grew lately
    (30, 1, 0.9, 5, "long"),                        # still writing, but past 3 x the estimate
    (30, 1, 0.9, 20, "working"),
    (30, 25, 0.99, None, "busy and silent"),
    (30, 25, 0.01, None, "idle"),
    (30, 25, None, None, "silent"),                 # no CPU reading here
    (30, 25, 0.99, 10, "long"),                     # silent and past 2 x the estimate
])
def test_each_state_from_its_signals(monkeypatch, elapsed, since, cpu, expected, state):
    monkeypatch.setattr(loop, "SILENT_S", 20.0)
    assert loop.classify(elapsed, since, cpu, expected) == state


# ── check-ins ────────────────────────────────────────────────────────────────
def test_a_busy_loop_gets_a_check_in_with_its_stack_and_is_stopped_alone(client, run, proj, scripts_on, inside,
                                                                          model):
    cid = chat_store.manager.create(proj["id"], "spin")["id"]
    d = decl("spin_split", needs={"timeout_s": 120})                # a failed test leaves nothing spinning long
    be, s = model(_call(d, SPIN, inside), "Approve it.",
                  ("stop_attempt", {"task_id": "TASK", "reason": "it loops in spin() forever"}), "I stopped it.",
                  _call(d, SPLIT, inside, "TASK", "no loop: split by parity"), "It works now.")
    tid = _start(run, s, be, cid, proj, d, inside)
    _settle(run, timeout=90)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and len(_jobs(proj["id"])) == 1                     # the same job went on
    assert [(a["outcome"], a["reasons"]) for a in t["attempts"]] == [
        ("failed", ["stopped by the assistant: it loops in spin() forever"]), ("passed", [])]
    prompt = _checkins(be)[0]
    assert "busy and silent: it uses CPU" in prompt and re.search(r"line [23] in spin", prompt)
    texts = [x["text"] for x in _steps(cid)]
    assert any(x.startswith("Checking in on attempt 1: busy and silent") for x in texts)
    stack = next(x for x in _steps(cid) if x["kind"] == "stack")
    assert re.search(r"line [23] in spin", stack["detail"]["code"])                        # the line it hangs on
    assert "The assistant stopped attempt 1: it loops in spin() forever" in texts
    assert t["attempts"][0]["sig"] == "stopped by the assistant" and t["budget"]["used_turns"] == 2   # check-in counted
    assert "stopped by the assistant: it loops" in [c for c in be.calls if "[automatic: attempt 1 of your script task"
                                                     in c[-1].content and "failed]" in c[-1].content][0][-1].content


def test_a_sleeping_attempt_is_idle_kept_waiting_then_stopped_from_the_card(client, run, proj, scripts_on, inside,
                                                                            model):
    cid = chat_store.manager.create(proj["id"], "sleep")["id"]
    d = decl("sleep_split", needs={"timeout_s": 120})
    be, s = model(_call(d, "import time\ntime.sleep(60)\n", inside), "Approve it.",
                  ("keep_waiting", {"task_id": "TASK", "reason": "it may be loading data"}), "Waiting.",
                  _call(d, SPLIT, inside, "TASK", "no sleep"), "It works now.")
    tid = _start(run, s, be, cid, proj, d, inside)
    _until(run, lambda: any(x["text"].startswith("Check-in on attempt 1: keep waiting") for x in _steps(cid)), 60)
    assert "idle: almost no CPU" in _checkins(be)[0]
    assert loop._watch[tid]["state"] == "idle" and assistant_scripts.get(tid)["attempts"][0]["outcome"] == "running"
    _until(run, lambda: not assistant_scripts.get(tid).get("revise"))                 # the check-in turn ended
    assert not any("no decision" in x["text"] for x in _steps(cid))
    run(assistant_scripts.decide(tid, "stop_attempt"))                                  # the card's control
    _settle(run, timeout=90)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and [a["reasons"] for a in t["attempts"]] == [["stopped by you: from the card"],
                                                                                   []]
    assert "You stopped attempt 1: from the card" in [x["text"] for x in _steps(cid)]


def test_keep_waiting_lets_a_slow_attempt_finish(client, run, proj, scripts_on, inside, model):
    cid = chat_store.manager.create(proj["id"], "slow")["id"]
    d = decl("slow_split")
    be, s = model(_call(d, "import time\ntime.sleep(11)\n" + SPLIT, inside), "Approve it.",
                  ("keep_waiting", {"task_id": "TASK", "reason": "it sleeps on purpose"}), "Waiting.")
    tid = _start(run, s, be, cid, proj, d, inside)
    _settle(run, timeout=90)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and [a["outcome"] for a in t["attempts"]] == ["passed"]
    assert len(_checkins(be)) == 1


def test_an_attempt_printing_progress_gets_no_check_in(client, run, proj, scripts_on, inside, model):
    cid = chat_store.manager.create(proj["id"], "progress")["id"]
    d = decl("progress_split")
    code = "import time\nfor k in range(12):\n    print('step', k, flush=True)\n    time.sleep(1)\n" + SPLIT
    be, s = model(_call(d, code, inside), "Approve it.")
    tid = _start(run, s, be, cid, proj, d, inside)
    _settle(run, timeout=90)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and not _checkins(be) and t["attempts"][0]["watch"]["state"] == "working"
    assert "CPU" in " ".join(x["text"] for x in _steps(cid)) or t["attempts"][0]["watch"]["elapsed"] > 0


# ── snippets: live, stoppable, capped ────────────────────────────────────────
def _approved_plan(run, s, be, cid, proj, d, md, monkeypatch):
    monkeypatch.setattr(assistant_scripts, "_queue_revision", lambda task: None)   # nobody writes the code here
    _user_turn(run, s, "split", cid, proj["id"])
    tid = _task(cid)["id"]
    run(assistant_scripts.decide(tid, "approve_run", rev=1))
    _until(run, lambda: loop.record(loop.job_of(assistant_scripts.get(tid))).get("state") == "waiting")
    return tid


def test_a_snippet_shows_it_runs_can_be_stopped_and_its_scratch_is_capped(client, run, proj, scripts_on, inside,
                                                                          model, monkeypatch):
    from hax_assistant.custom import snippet
    cid = chat_store.manager.create(proj["id"], "snip")["id"]
    d = decl("snip_cap")
    be, s = model(("propose_script", {"declaration": d, "plan": "split", "inputs": {"md": str(inside)}}), "Approve.")
    tid = _approved_plan(run, s, be, cid, proj, d, inside, monkeypatch)
    monkeypatch.setattr(loop, "SNIPPET_TICK_S", 0.3)

    async def stop_it():
        running = asyncio.ensure_future(loop.run_snippet(tid, cid, "import time\nprint('up', flush=True)\n"
                                                                    "time.sleep(60)", "a long wait"))
        for _ in range(100):
            await asyncio.sleep(0.1)
            block = [m for m in chat_store.manager.get(cid)["messages"] if m.get("posted") == "work" and m["work"]][0]
            if block["work"].get("snippet_running") and "snippet 1 running" in block["work"]["line"]:
                break
        else:
            raise AssertionError("no live line")
        await assistant_scripts.decide(tid, "stop_snippet")
        return await running
    out = run(stop_it())
    assert out["limit_hit"] == "you" and "up" in out["output_tail"]
    assert any(x["text"].startswith("Snippet 1: a long wait — exit") and x["text"].endswith("stopped by you")
               for x in _steps(cid))
    monkeypatch.setattr(snippet, "SCRATCH_FILES", 4)                       # a tight cap for the test
    out = run(loop.run_snippet(tid, cid, "for k in range(10):\n    open(f'f{k}.txt', 'w').write('x')", "too many"))
    assert out["limit_hit"] == "its number of files limit"                         # the sandbox's own limit stops it
    with pytest.raises(assistant_scripts.ScriptError, match="the scratch folder is full .* overwrite or reuse"):
        run(loop.run_snippet(tid, cid, "print(1)", "one more"))
    run(assistant_scripts.decide(tid, "stop"))
    _settle(run)
    assert not loop.scratch_root(tid).exists()                              # removed when the task ended


def test_a_snippet_running_when_the_job_ends_stops_before_its_scratch_goes(client, run, proj, scripts_on, inside,
                                                                           model, monkeypatch):
    cid = chat_store.manager.create(proj["id"], "snip end")["id"]
    d = decl("snip_end")
    be, s = model(("propose_script", {"declaration": d, "plan": "split", "inputs": {"md": str(inside)}}), "Approve.")
    tid = _approved_plan(run, s, be, cid, proj, d, inside, monkeypatch)

    async def end_it():
        running = asyncio.ensure_future(loop.run_snippet(tid, cid, "import time\nopen('a.txt', 'w').write('x')\n"
                                                                    "time.sleep(60)", "a long wait"))
        for _ in range(100):
            await asyncio.sleep(0.1)
            if (loop.scratch_root(tid) / "scratch" / "a.txt").exists():
                break
        await assistant_scripts.decide(tid, "stop")                     # the user stops the task's job
        return await running
    assert run(end_it())["limit_hit"] == "the end of its job"
    _settle(run)
    assert not loop.scratch_root(tid).exists()


def test_the_same_snippet_is_not_run_twice_and_failures_in_a_row_get_a_hint(client, run, proj, scripts_on, inside,
                                                                            model, monkeypatch):
    cid = chat_store.manager.create(proj["id"], "again")["id"]
    d = decl("snip_again")
    be, s = model(("propose_script", {"declaration": d, "plan": "split", "inputs": {"md": str(inside)}}), "Approve.")
    tid = _approved_plan(run, s, be, cid, proj, d, inside, monkeypatch)
    first = run(loop.run_snippet(tid, cid, "import sys\nprint('no such column')\nsys.exit(1)", "check the column"))
    assert first["count"] == "snippet 1 of 60, 1 failed" and "hint" not in first
    again = run(loop.run_snippet(tid, cid, "import sys\n\nprint('no such column')   \nsys.exit(1)\n", "check it"))
    assert again["repeated"] and again["snippet"] == 1 and "no such column" in again["output_tail"]
    assert again["note"].startswith("You already have this answer: snippet 1 ran exactly this code")
    assert assistant_scripts.get(tid)["snippets"] == 1 and again["count"] == "snippet 1 of 60, 1 failed"   # not run
    second = run(loop.run_snippet(tid, cid, "raise ValueError('x')", "b"))
    third = run(loop.run_snippet(tid, cid, "raise KeyError('y')", "c"))
    assert "hint" not in second and third["count"] == "snippet 3 of 60, 3 failed"
    assert third["hint"].startswith("3 snippets in a row failed: read the error above, simplify the snippet")
    fine = run(loop.run_snippet(tid, cid, "print(1)", "d"))
    assert "hint" not in fine and fine["count"] == "snippet 4 of 60, 3 failed"
    assert "Snippet 1 again (check it): the same code, not run again" in [x["text"] for x in _steps(cid)]
    run(assistant_scripts.decide(tid, "stop"))
    _settle(run)


# ── the block under its card ─────────────────────────────────────────────────
def test_the_block_sits_under_its_card_and_moves_with_it(client, run, proj, scripts_on, inside, model, monkeypatch):
    cid = chat_store.manager.create(proj["id"], "pair")["id"]
    d = decl("pair_split")
    be, s = model(("propose_script", {"declaration": d, "plan": "split", "inputs": {"md": str(inside)}}), "Approve.")
    tid = _approved_plan(run, s, be, cid, proj, d, inside, monkeypatch)
    run(loop.run_snippet(tid, cid, "print(1)", "one"))

    def tail(k=2):
        msgs = chat_store.manager.get(cid)["messages"]
        return [(m.get("posted"), m.get("id")) for m in msgs[-k:]], msgs
    t = assistant_scripts.get(tid)
    first = [("script", t["mid"]), ("work", t["work"]["mid"])]
    assert tail()[0] == first                                                 # the card, then its block, last
    n = len(tail()[1])
    assistant_scripts._post(tid)
    assert len(tail()[1]) == n and tail()[0] == first                          # still last: changed in place
    old = [{"posted": "work", "id": "w", "after": 0}, {"posted": "script", "id": "c", "after": 0}]
    assert assistant_scripts._at_end(old, "c", "w")                     # an older chat, its block above: as before
    msgs = tail()[1]
    chat_store.manager.update(cid, messages=msgs + [{"role": "user", "content": "and now?"},
                                                    {"role": "assistant", "content": "It is on its way."}])
    assistant_scripts._post(tid)                                              # the card comes to the end
    t = assistant_scripts.get(tid)
    pairs, msgs = tail(6)
    assert pairs[-2:] == [("script", t["mid"]), ("work", t["work"]["mid"])] and t["mid"] != first[0][1]
    old_card, old_block = (next(m for m in msgs if m.get("id") == i) for _, i in first)
    assert old_card.get("stub") and old_block["moved"] == {"task_id": tid} and old_block["work"] is None
    assert old_block["content"] == assistant_scripts.MOVED and msgs[-1]["work"]["steps"][-1]["text"].startswith(
        "Snippet 1: one")
    assert [m.get("content") for m in msgs[-4:-2]] == ["and now?", "It is on its way."]
    run(loop.run_snippet(tid, cid, "print(2)", "two"))                         # the moved block goes on in place
    pairs, msgs = tail(6)
    assert msgs[-1]["work"]["steps"][-1]["text"].startswith("Snippet 2: two")
    assert next(m for m in msgs if m.get("id") == first[1][1])["work"] is None     # its old place stays empty
    assert pairs[-2:] == [("script", t["mid"]), ("work", t["work"]["mid"])]
    run(assistant_scripts.decide(tid, "stop"))
    _settle(run)


# ── the scratch's removal ────────────────────────────────────────────────────
def _task_record(tid="a1b2c3d4e5f6", status="failed"):
    assistant_scripts._save({"id": tid, "chat_id": None, "project_id": None, "status": status, "created": "2026-12-02",
                             "loop": True, "proposals": []})
    root = loop.scratch_root(tid)
    (root / "scratch" / "sub").mkdir(parents=True)
    (root / "logs").mkdir()
    (root / "scratch" / "a.txt").write_text("abc")
    (root / "scratch" / "sub" / "b.txt").write_text("defg")
    (root / "logs" / "snippet_1.log").write_text("log")
    return tid, root


def test_every_check_of_the_scratch_removal(client, tmp_path, monkeypatch):
    tid, root = _task_record()
    outside = tmp_path / "outside.txt"
    outside.write_text("keep me")
    os.symlink(outside, root / "scratch" / "link.txt")                     # a link inside: only the link goes
    got = tidy.remove_scratch(tid, "ended")
    assert got == {"removed": 7, "bytes": 10, "refused": None} and not root.exists()
    assert outside.read_text() == "keep me"
    with pytest.raises(ValueError):
        tidy.remove_scratch(tid, "model")                                   # only these callers
    assert tidy.remove_scratch("../etc", "user")["refused"] == "not a task of this GUI"      # the id pattern
    assert tidy.remove_scratch("ffffffffffff", "user")["refused"] == "not a task of this GUI"  # not in the store
    tid2, root2 = _task_record("0a0b0c0d0e0f")
    os.mkfifo(root2 / "scratch" / "pipe")                                  # anything else: nothing more removed
    got = tidy.remove_scratch(tid2, "user")
    assert got["refused"] == "pipe is a device, pipe or socket" and (root2 / "scratch" / "a.txt").exists()
    (root2 / "scratch" / "pipe").unlink()
    monkeypatch.setattr(tidy, "SCRATCH_MAX", 3)
    assert tidy.remove_scratch(tid2, "user")["refused"] == "it holds more than 3 entries" and root2.exists()
    monkeypatch.setattr(tidy, "SCRATCH_MAX", 50_000)
    tid3, root3 = _task_record("1a1b1c1d1e1f")
    elsewhere = tmp_path / "elsewhere"
    root3.rename(elsewhere)
    os.symlink(elsewhere, root3)                                           # a link as the root: refused
    assert tidy.remove_scratch(tid3, "user")["refused"] == "a link is on its path" and (elsewhere / "logs").exists()
    tid4, root4 = _task_record("2a2b2c2d2e2f", status="running")
    monkeypatch.setattr(loop, "alive", lambda task: task["id"] == tid4)
    assert tidy.remove_scratch(tid4, "user")["refused"] == "its job is still running" and root4.exists()


async def _restore():
    loop.restore()                                                         # what the next server does at startup
    for _ in range(50):
        await asyncio.sleep(0.1)


def test_scratch_goes_at_each_ending_and_at_restore_and_settings_say_it(client, run, proj, scripts_on, inside,
                                                                        model, monkeypatch):
    for ending in ("stopped", "gave up"):
        cid = chat_store.manager.create(proj["id"], ending)["id"]
        d = decl(f"end_{ending[:4]}")
        be, s = model(("propose_script", {"declaration": d, "plan": "x", "inputs": {"md": str(inside)}}), "Ok.")
        tid = _approved_plan(run, s, be, cid, proj, d, inside, monkeypatch)
        run(loop.run_snippet(tid, cid, "open('a.txt', 'w').write('x')", "a file"))
        assert (loop.scratch_root(tid) / "scratch" / "a.txt").exists()
        if ending == "stopped":
            run(assistant_scripts.decide(tid, "stop"))
        else:
            run(loop.give_up(tid, "cannot work"))
        _settle(run)
        assert not loop.scratch_root(tid).exists(), ending
    tid, root = _task_record("3a3b3c3d3e3f", status="succeeded")           # ended while the server was down
    orphan = loop.scratch_root("not-a-task")
    orphan.mkdir(parents=True)
    (orphan / "x.bin").write_bytes(b"0" * 5000)
    status = run(client.get("/api/assistant/scripts")).json()["scratch"]
    assert status["tasks"] >= 1 and status["orphans"] == 1 and status["orphan_bytes"] >= 5000
    run(_restore())
    assert not root.exists() and orphan.exists()                             # orphans are never removed
    tid5, root5 = _task_record("4a4b4c4d4e4f", status="stopped")
    r = run(client.put("/api/assistant/scripts", json={"scratch_cleanup": False}))
    assert r.json()["scripts_scratch_cleanup"] is False
    run(_restore())
    assert root5.exists()                                                    # off: kept
    got = run(client.post("/api/assistant/scripts/scratch/clear")).json()
    assert got["tasks"] == 1 and not root5.exists() and orphan.exists() and got["scratch"]["orphans"] == 1
    assert settings.data_dir in loop.scratch_root(tid5).parents


def test_scratch_goes_when_the_task_succeeds(client, run, proj, scripts_on, inside, model):
    cid = chat_store.manager.create(proj["id"], "succeeds")["id"]
    d = decl("end_succ")
    be, s = model(("propose_script", {"declaration": d, "plan": "split", "inputs": {"md": str(inside)}}), "Approve.",
                  ("run_snippet", {"task_id": "TASK", "purpose": "a file", "code": "open('a.txt', 'w').write('x')"}),
                  ("propose_script", {"declaration": d, "code": SPLIT, "inputs": {"md": str(inside)},
                                      "task_id": "TASK", "change_note": "the first version"}), "It works.")
    tid = _start(run, s, be, cid, proj, d, inside)
    _settle(run, timeout=90)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and t["snippets"] == 1 and not loop.scratch_root(tid).exists()
