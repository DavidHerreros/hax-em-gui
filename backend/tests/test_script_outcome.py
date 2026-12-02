"""What the chat says about a script run matches what the run did: a quick outcome is read inside the turn (a
failure fixed and resubmitted there, once), a slow one is "still_running" and its result comes as a message, the
server writes the job's state under the turn whatever the model wrote, and a success wakes the model once.
Scripted model, real backend and sandbox; pytest's tmp folders only."""

from __future__ import annotations

import asyncio
import json

import pytest

from test_assistant_gui_tools import Backend, _session  # noqa: F401
from test_assistant_workflows import isolated, schema  # noqa: F401
from test_custom_programs import SPLIT, decl, needs_sandbox, particles, proj, scripts_on  # noqa: F401
from test_script_revise import BROKEN, _lines, _revision, _settle, _start, _task, model, quick  # noqa: F401

from hax_gui import assistant_scripts
from hax_gui import chats as chat_store
from hax_gui.jobs import manager

pytestmark = needs_sandbox
SLOW = "import time\ntime.sleep(2)\n"


def _status_lines(cid):
    return [m["content"] for m in chat_store.manager.get(cid)["messages"] if m.get("posted") == "job_status"]


def _tool_results(be, k):
    return [json.loads(m.content) for m in be.calls[k] if m.role == "tool"]


def _jobs(pid):
    return [j for j in manager.list_for_project(pid) if j["program"].startswith("custom.")]


def test_a_quick_failure_is_fixed_in_the_same_turn(client, run, proj, scripts_on, particles, model):
    cid = chat_store.manager.create(proj["id"], "same turn")["id"]
    d = decl("quick")
    be, s = model(_revision(d, BROKEN, particles), "Approve it.",
                  _revision(d, BROKEN + "# still wrong\n", particles, "TASK"), _revision(d, SPLIT, particles, "TASK"),
                  "Works now.")
    tid = _start(run, s, be, cid, proj, d, particles)
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and not be.replies and len(be.calls) == 5          # one revision turn
    first, second = _tool_results(be, 4)[-2:]
    assert first["status"] == "failed" and "Traceback" in first["log_tail"] and "revisions used" in first["budget"]
    assert second["status"] == "succeeded" and second["outputs"] == {"even": "wirable", "odd": "wirable"}
    assert [m["content"] for m in _lines(cid)] == ["Works now."]           # no failure line, no second turn
    assert not _status_lines(cid)                                          # its working block says it
    assert len(_jobs(proj["id"])) == 1 and [a["outcome"] for a in t["attempts"]] == ["failed", "failed", "passed"]


def test_a_success_claim_is_corrected_and_the_loop_goes_on(client, run, proj, scripts_on, particles, model,
                                                          monkeypatch):
    monkeypatch.setattr(assistant_scripts, "OUTCOME_WAIT_S", 0.2)   # slower than the wait: still_running
    cid = chat_store.manager.create(proj["id"], "claimed")["id"]
    d = decl("slow")
    be, s = model(_revision(d, SLOW + BROKEN, particles), "Approve it.",
                  _revision(d, SLOW + BROKEN + "# v2\n", particles, "TASK"), "It works now.",
                  _revision(d, SLOW + SPLIT, particles, "TASK"), "Running it.",
                  "Done: it wrote even.xmd and odd.xmd.")
    tid = _start(run, s, be, cid, proj, d, particles)
    _settle(run, timeout=180)
    assert _tool_results(be, 3)[-1]["status"] == "still_running" and "do not describe it as a success" in \
        _tool_results(be, 3)[-1]["note"]
    steps = [s["text"] for m in chat_store.manager.get(cid)["messages"] if m.get("posted") == "work" and m["work"]
             for s in m["work"]["steps"]]
    claim = steps.index("The assistant: It works now.")        # the model's claim, in the block; the server's says failed
    assert next(x for x in steps[claim:] if x.startswith("Attempt 2 ")).startswith("Attempt 2 failed")
    assert [m["content"] for m in _lines(cid)] == ["**The script task “Split even/odd” passed, not reviewed** after 3 "
                                                   "attempts.\n\nDone: it wrote even.xmd and odd.xmd."]   # once
    assert assistant_scripts.get(tid)["status"] == "succeeded" and not be.replies and len(_jobs(proj["id"])) == 1


def test_a_task_the_user_stopped_gets_no_follow_up(client, run, proj, scripts_on, particles, model):
    cid = chat_store.manager.create(proj["id"], "stopped")["id"]
    be, s = model(_revision(decl("long"), "import time\ntime.sleep(30)\n", particles), "Approve it.")
    tid = _start(run, s, be, cid, proj, decl("long"), particles)

    async def stop():
        await asyncio.sleep(1)
        await assistant_scripts.decide(tid, "stop")
    run(stop())
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["status"] == "stopped" and len(be.calls) == 2                       # no model turn: one server line
    assert [m["content"] for m in _lines(cid)] == ["**The script task “Split even/odd” was stopped by you** after 1 "
                                                   "attempt."]
    assert manager.get(t["job_id"])["status"] == "cancelled"


def test_tool_results_and_the_note_say_running_is_not_success():
    from hax_gui import custom_programs
    assert "only a result with status succeeded is a success" in assistant_scripts.NOT_YET
    assert "report a run as working only when a tool result says status succeeded" in custom_programs.BUILTIN_NOTE
    assert assistant_scripts.OUTCOME_WAIT_S == 30.0
