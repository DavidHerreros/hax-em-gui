"""A script task's working block: one posted message where the loop started, changed in place with steps the server
writes from what happened, frozen when the job ends; the revision turns write into it instead of posting replies. A
loop that makes no progress pauses as stuck. Scripted model, real backend and sandbox; pytest's tmp folders only."""

from __future__ import annotations

import json
import re
import time

from test_assistant_gui_tools import Backend, _session  # noqa: F401
from test_assistant_workflows import isolated, schema  # noqa: F401
from test_custom_programs import SPLIT, decl, needs_sandbox, particles, proj, scripts_on  # noqa: F401
from test_script_revise import BROKEN, _lines, _revision, _settle, _start, _until, _user_turn, model, quick  # noqa: F401

from hax_gui import assistant as assistant_bridge
from hax_gui import assistant_monitor, assistant_scripts
from hax_gui import assistant_script_loop as loop
from hax_gui import chats as chat_store
from hax_gui.jobs import manager

pytestmark = needs_sandbox
DIVIDE = "import sys\nx = 1 / 0\n"


def _msgs(cid):
    return chat_store.manager.get(cid)["messages"]


def _blocks(cid):                                   # a block that moved under its card left an empty place
    return [m for m in _msgs(cid) if m.get("posted") == "work" and m["work"]]


def _texts(cid):
    return [s["text"] for s in _blocks(cid)[0]["work"]["steps"]]


def _in_order(texts, prefixes):
    """Each prefix starts a step, in this order (other steps may come between)."""
    k = 0
    for t in texts:
        if k < len(prefixes) and t.startswith(prefixes[k]):
            k += 1
    return k == len(prefixes) or (False, prefixes[k], texts)


def _jobs(pid):
    return [j for j in manager.list_for_project(pid) if j["program"].startswith("custom.")]


def _stop(run, tid):
    run(assistant_scripts.decide(tid, "stop"))
    _settle(run)


def test_three_attempts_make_one_block_and_one_message(client, run, proj, scripts_on, particles, model):
    cid = chat_store.manager.create(proj["id"], "block")["id"]
    d = decl("block_split")
    be, s = model(_revision(d, BROKEN, particles), "Approve it.",
                  ("propose_script", {"declaration": d, "code": DIVIDE, "inputs": {"md": str(particles)},
                                      "task_id": "TASK", "change_note": "index by name"}),
                  "Still failing: the division.",
                  ("propose_script", {"declaration": d, "code": SPLIT, "inputs": {"md": str(particles)},
                                      "task_id": "TASK", "change_note": "split by row parity instead"}),
                  "It works now: even.xmd and odd.xmd.")
    tid = _start(run, s, be, cid, proj, d, particles)
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and [a["outcome"] for a in t["attempts"]] == ["failed", "failed", "passed"]
    blocks = _blocks(cid)
    assert len(blocks) == 1 and blocks[0]["id"] == t["work"]["mid"]                       # one block, in place
    assert [m["content"] for m in _lines(cid)] == ["It works now: even.xmd and odd.xmd."]  # the outcome, once
    assert {m.get("posted") for m in _msgs(cid) if m.get("posted")} == {"script", "work", "continue"}  # no job lines
    w = blocks[0]["work"]
    assert w["state"] == "ended" and not w["stoppable"] and blocks[0]["content"] == f"Split even/odd: {w['line']}"
    assert re.fullmatch(r"Worked \d+ (s|min) · 3 attempts · passed, not reviewed", w["line"]), w["line"]
    texts = _texts(cid)
    assert _in_order(texts, [
        "Attempt 1 started: version 1, approved by your click", "Attempt 1 failed", "Reading the error of attempt 1",
        f"Used propose_script (declaration: block_split, code: 2 lines, inputs: 1 item, task_id: {tid}, "
        "change_note: index by name)",
        "Version submitted as revision 2: index by name", "Attempt 2 started: version 2", "Attempt 2 failed",
        "Reading the error of attempt 2 in the turn", "The assistant: Still failing: the division.",
        "Reading the error of attempt 2", "Used propose_script",
        "Version submitted as revision 3: split by row parity instead", "Attempt 3 started: version 3",
        "Attempt 3 passed", "The assistant: It works now: even.xmd and odd.xmd."]) is True
    assert "IndexError" in texts[1] and "ZeroDivisionError: division by zero" in next(
        x for x in texts if x.startswith("Attempt 2 failed"))                             # the real error line
    assert all(len(x) <= loop.STEP_CHARS for x in texts)
    # the block sits right under its live card, and the two stay together (whether the final line came first)
    kinds = ["stub" if m.get("stub") else m.get("posted") for m in _msgs(cid) if not m.get("moved")]
    assert kinds.count("script") == 1 and kinds[kinds.index("script") + 1:][:1] == ["work"], kinds


def test_the_block_survives_a_restart_and_goes_on_in_place(client, run, proj, scripts_on, particles, model,
                                                          monkeypatch):
    cid = chat_store.manager.create(proj["id"], "restart block")["id"]
    d = decl("block_restart")
    be, s = model(_revision(d, BROKEN, particles), "Approve it.", _revision(d, SPLIT, particles, "TASK"), "Fixed.")
    monkeypatch.setattr(assistant_bridge, "tier", lambda: "guided")             # nobody revises: it pauses
    tid = _start(run, s, be, cid, proj, d, particles)
    _until(run, lambda: assistant_scripts.get(tid)["status"] == "paused")
    before = _blocks(cid)
    assert len(before) == 1 and before[0]["work"]["state"] == "paused" and before[0]["work"]["stoppable"]
    assert before[0]["content"].startswith("Paused: the assistant's model does not drive tools here")
    for task in list(assistant_scripts._tasks):                                  # the server goes away
        task.cancel()
    _until(run, lambda: not loop._followers)
    monkeypatch.setattr(assistant_bridge, "tier", lambda: "free")
    run(assistant_scripts.restore())                                              # the next server
    run(assistant_scripts.decide(tid, "resume", rev=1))
    _settle(run)
    after = _blocks(cid)
    assert assistant_scripts.get(tid)["status"] == "succeeded" and len(_jobs(proj["id"])) == 1
    assert len(after) == 1                                                        # the same block (with its card)
    n = len(before[0]["work"]["steps"])
    assert after[0]["work"]["steps"][:n] == before[0]["work"]["steps"]             # its steps kept
    assert _in_order(_texts(cid), ["Paused: the assistant's model", "Resumed by you", "Reading the error of attempt 1",
                                   "Version submitted as revision 2", "Attempt 2 passed",
                                   "The assistant: Fixed."]) is True
    assert re.fullmatch(r"Worked \d+ (s|min) · 2 attempts · passed, not reviewed", after[0]["work"]["line"])


def test_the_block_keeps_its_last_steps_short_and_counts_the_others(client, proj):
    cid = chat_store.manager.create(proj["id"], "long")["id"]
    assistant_scripts._save({"id": "longblock", "chat_id": cid, "project_id": proj["id"], "status": "running",
                             "created": "2026-12-01", "loop": True, "attempts": [],
                             "proposals": [{"n": 1, "state": "approved", "decl": decl("long"), "code": "", "values": {},
                                            "params": {}}]})
    for k in range(loop.WORK_STEPS + 5):
        loop.work("longblock", f"step {k} " + "word " * 400)
    b = _blocks(cid)
    assert len(b) == 1 and b[0]["work"]["earlier"] == 5 and len(b[0]["work"]["steps"]) == loop.WORK_STEPS
    assert b[0]["work"]["steps"][0]["text"].startswith("step 5 ") and b[0]["work"]["steps"][-1]["text"].endswith(
        "word …")                                                                # cut between words, never inside one
    assert all(loop.STEP_CHARS - 10 < len(s["text"]) <= loop.STEP_CHARS for s in b[0]["work"]["steps"])


def test_a_job_that_ended_while_the_server_was_away_ends_its_task_at_restart(client, run, proj, scripts_on, particles,
                                                                            model, monkeypatch):
    cid = chat_store.manager.create(proj["id"], "ended away")["id"]
    d = decl("block_away")
    be, s = model(_revision(d, BROKEN, particles), "Approve it.")
    monkeypatch.setattr(assistant_bridge, "tier", lambda: "guided")
    tid = _start(run, s, be, cid, proj, d, particles)
    _until(run, lambda: assistant_scripts.get(tid)["status"] == "paused")
    for task in list(assistant_scripts._tasks):                                  # the server goes away
        task.cancel()
    _until(run, lambda: not loop._followers)
    job_id = assistant_scripts.get(tid)["job_id"]
    run(manager.cancel(job_id))                                                   # its job ends meanwhile
    _until(run, lambda: manager.get(job_id)["status"] not in ("pending", "queued", "running", "cancelling"))
    run(assistant_scripts.restore())                                              # the next server
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["status"] == "failed" and t["message"].startswith("The task's job ended without a working version")
    assert _blocks(cid)[0]["work"]["state"] == "ended" and _blocks(cid)[0]["work"]["line"].endswith("· failed")
    assert _lines(cid)[-1]["content"].startswith("**The script task “Split even/odd” ended without a working version"
                                                 "** after 1 attempt.")


def test_the_same_error_again_and_again_hints_then_pauses_as_stuck(client, run, proj, scripts_on, particles, model):
    cid = chat_store.manager.create(proj["id"], "same error")["id"]
    d = decl("same_error")
    replies = [_revision(d, BROKEN, particles), "Approve it."]
    for k in range(1, 5):                            # new code each time, the same error each time
        replies += [_revision(d, BROKEN + f"# try {k}\n", particles, "TASK"), f"Try {k} failed."]
    be, s = model(*replies, _revision(d, SPLIT, particles, "TASK"), "It works now.")
    tid = _start(run, s, be, cid, proj, d, particles)
    _until(run, lambda: assistant_scripts.get(tid)["status"] == "paused" and not assistant_monitor._busy.get(cid))
    t = assistant_scripts.get(tid)
    assert len(t["attempts"]) == 5 and loop.same_errors(t) == 5 and len(_jobs(proj["id"])) == 1
    assert t["message"].startswith("Paused: stuck: the same error 5 times in a row (exit code 1 — IndexError")
    def prompts():
        return {int(m.group(1)): c[-1].content for c in be.calls
                for m in [re.match(r"\[automatic: attempt (\d+) of your script task", c[-1].content)] if m}
    hint = "The same error {} times in a row: the fixes are not addressing its cause"
    assert sorted(prompts()) == [1, 2, 3, 4]
    assert not any("times in a row" in prompts()[k] for k in (1, 2))
    assert hint.format(3) in prompts()[3] and hint.format(4) in prompts()[4]      # from the third time on
    assert "stuck" not in be.tool_result(2) and be.tool_result(4)["stuck"].startswith(hint.format(3))  # in the turn
    assert _in_order(_texts(cid), ["Same error 3 times in a row", "Same error 4 times in a row",
                                   "Same error 5 times in a row", "Paused: stuck: the same error 5 times"]) is True
    assert "same error 5 times" in _blocks(cid)[0]["content"]
    said = [m["content"] for m in _lines(cid)]                                     # the pause, no question
    assert len(said) == 1 and said[0].startswith("**The script task paused:** stuck: the same error 5 times in a "
                                                 "row (exit code 1 — IndexError")
    assert said[0].endswith("(after 5 attempts). Its job waits; Resume on its card continues it in the same job, "
                            "Stop ends it.")
    job = t["job_id"]
    run(assistant_scripts.decide(tid, "resume", rev=len(t["proposals"])))            # fresh count and budget
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and t["job_id"] == job and len(_jobs(proj["id"])) == 1
    assert t["stuck_from"] == 5 and len(t["attempts"]) == 6 and "times in a row" not in prompts()[5]
    assert [m["content"] for m in _lines(cid)][-1] == "It works now."


def test_code_it_already_ran_pauses_as_a_cycle(client, run, proj, scripts_on, particles, model):
    cid = chat_store.manager.create(proj["id"], "cycle")["id"]
    d = decl("cycle")
    be, s = model(_revision(d, BROKEN, particles), "Approve it.", _revision(d, DIVIDE, particles, "TASK"),
                  "That failed too.", _revision(d, BROKEN, particles, "TASK"), "Back to the first one.")
    tid = _start(run, s, be, cid, proj, d, particles)
    _until(run, lambda: assistant_scripts.get(tid)["status"] == "paused" and not assistant_monitor._busy.get(cid))
    t = assistant_scripts.get(tid)
    assert len(t["attempts"]) == 2 and len(t["proposals"]) == 2                    # A, B; the second A never ran
    assert t["message"].startswith("Paused: stuck: this version is the code of attempt 1, which failed")
    assert "stuck" in json.dumps(be.tool_result(4)) and manager.get(t["job_id"])["status"] == "running"
    assert _texts(cid)[-1] == "The assistant: Back to the first one." and not be.replies
    _stop(run, tid)
    t = assistant_scripts.get(tid)
    assert t["status"] == "stopped" and _blocks(cid)[0]["work"]["line"].endswith("· 2 attempts · stopped")
    assert [m["content"] for m in _lines(cid)][-1] == "**The script task “Split even/odd” was stopped by you** after " \
                                                      "2 attempts."


def test_turns_that_bring_no_version_pause_as_stuck(client, run, proj, scripts_on, particles, model):
    cid = chat_store.manager.create(proj["id"], "idle")["id"]
    d = decl("idle")
    be, s = model(_revision(d, BROKEN, particles), "Approve it.", "Let me think.", "Still thinking.", "Hmm.")
    tid = _start(run, s, be, cid, proj, d, particles)
    _until(run, lambda: assistant_scripts.get(tid)["status"] == "paused" and not assistant_monitor._busy.get(cid))
    t = assistant_scripts.get(tid)
    assert t["message"].startswith("Paused: stuck: 3 revision turns in a row brought no new version")
    assert t["idle_turns"] == 3 and len(t["attempts"]) == 1 and not be.replies
    assert _in_order(_texts(cid), ["The assistant: Let me think.", "No new version in that turn (1 in a row)",
                                   "The assistant: Still thinking.", "No new version in that turn (2 in a row)",
                                   "The assistant: Hmm.", "No new version in that turn (3 in a row)",
                                   "Paused: stuck: 3 revision turns"]) is True
    assert [m["content"][:40] for m in _lines(cid)] == ["**The script task paused:** stuck: 3 rev"]   # not the replies
    _stop(run, tid)


def test_a_user_message_while_the_loop_works_is_answered_and_the_loop_finishes(client, run, proj, scripts_on,
                                                                               particles, model):
    cid = chat_store.manager.create(proj["id"], "meanwhile")["id"]
    d = decl("meanwhile")
    slow = "import time\ntime.sleep(2)\n" + BROKEN
    be, s = model(_revision(d, slow, particles), "Approve it.", "It is on attempt 1; I fix it if it fails.",
                  _revision(d, SPLIT, particles, "TASK"), "It works now.")
    tid = _start(run, s, be, cid, proj, d, particles)
    real = be.chat

    def chat(messages, **kw):                        # the user's turn lasts until attempt 1 has failed
        if messages[-1].role == "user" and messages[-1].content == "how is it going?":
            deadline = time.monotonic() + 60
            while assistant_scripts.get(tid)["attempts"][0]["outcome"] == "running" and time.monotonic() < deadline:
                time.sleep(0.1)
            time.sleep(0.5)
        return real(messages, **kw)
    be.chat = chat
    events = _user_turn(run, s, "how is it going?", cid, proj["id"])
    assert "".join(e.get("delta") or "" for e in events if e["type"] == "content") == \
        "It is on attempt 1; I fix it if it fails."
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and len(t["attempts"]) == 2 and len(_jobs(proj["id"])) == 1
    assert not assistant_monitor._busy.get(cid) and not assistant_monitor._waiting.get(cid)
    assert len(_blocks(cid)) == 1 and _in_order(_texts(cid), [
        "Attempt 1 failed", "Reading the error of attempt 1", "Attempt 2 passed"]) is True
    assert [m["content"] for m in _lines(cid)] == ["It works now."]
