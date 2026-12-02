"""A plan-first task whose job could not even start: the name that broke the launcher is refused at propose, a job
that ended before any attempt says why with its log, a turn still working on it ends and its words reach the chat,
the card offers Start again, and paths and logs are read by job, never guessed. Scripted model, real backend and
sandbox; pytest's tmp folders only."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time

import pytest

from test_assistant_gui_tools import Backend, _session  # noqa: F401
from test_assistant_workflows import isolated, schema  # noqa: F401
from test_custom_programs import SPLIT, decl, inside, needs_sandbox, particles, proj, scripts_on  # noqa: F401
from test_script_revise import _lines, _settle, _start, _task, _until, _user_turn, model, quick  # noqa: F401

from hax_gui import assistant_scripts, custom_programs
from hax_gui import assistant_script_loop as loop
from hax_gui import chats as chat_store
from hax_gui.jobs import ACTIVE, manager

pytestmark = needs_sandbox
PLAN = "read the rows\nwrite the even and the odd ones"


def _tool(run, pid, cid, name, **args):
    async def go():
        tool = next(t for t in assistant_scripts.tools(asyncio.get_running_loop(), threading.Event(), pid, cid)
                    if t.spec.name == name)
        return await asyncio.to_thread(tool.fn, None, **args)
    return run(go())


def _blocks(cid):                                   # a block that moved under its card left an empty place
    return [m for m in chat_store.manager.get(cid)["messages"] if m.get("posted") == "work" and m["work"]]


def test_a_param_named_like_a_launcher_flag_is_refused_then_the_plan_runs(client, run, proj, scripts_on, inside,
                                                                          model):
    cid = chat_store.manager.create(proj["id"], "gpu param")["id"]
    bad = decl("gpu_split", params=[{"name": "gpu", "type": "boolean", "default": False}])
    good = decl("gpu_split", params=[{"name": "use_gpu", "type": "boolean", "default": False}])
    be, s = model(("propose_script", {"declaration": bad, "plan": PLAN, "inputs": {"md": str(inside)}}),
                  ("propose_script", {"declaration": good, "plan": PLAN, "inputs": {"md": str(inside)}}),
                  "Approve the plan on its card.",
                  ("propose_script", {"declaration": good, "code": SPLIT, "inputs": {"md": str(inside)},
                                      "task_id": "TASK", "change_note": "the first version"}),
                  "It works: even.xmd and odd.xmd.")
    tid = _start(run, s, be, cid, proj, good, inside)
    refused = json.loads([m for m in be.calls[1] if m.role == "tool"][-1].content)
    assert "'gpu' is reserved by the program's launcher: rename it" in refused["error"]
    assert "needs.gpu" in refused["error"]
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and [a["outcome"] for a in t["attempts"]] == ["passed"]
    assert _lines(cid)[-1]["content"] == "It works: even.xmd and odd.xmd."


def _crashing(monkeypatch, code="import sys; sys.argv; raise SystemExit(3)"):
    """The task's job dies at once, before any attempt (its launcher replaced by a line that exits)."""
    real = custom_programs.launcher_prefix
    monkeypatch.setattr(custom_programs, "launcher_prefix", lambda name, gpu=None, job_dir=None: (
        [sys.executable, "-c", "print('launcher here'); " + code] if name in custom_programs._LOOP_LAUNCH
        else real(name, gpu, job_dir)))
    return real


def test_a_job_that_ended_before_any_attempt_says_why_and_can_start_again(client, run, proj, scripts_on, inside,
                                                                           model, monkeypatch, tmp_path):
    cid = chat_store.manager.create(proj["id"], "crash")["id"]
    d = decl("crash_split")
    be, s = model(("propose_script", {"declaration": d, "plan": PLAN, "inputs": {"md": str(inside)}}),
                  "Approve the plan.", "I was about to write it, but its job is gone.",
                  ("propose_script", {"declaration": d, "code": SPLIT, "inputs": {"md": str(inside)},
                                      "task_id": "TASK", "change_note": "the first version"}), "It works.")
    real_prefix = _crashing(monkeypatch, "import time, sys; time.sleep(3); raise SystemExit(3)")
    real_chat, held = be.chat, []

    def chat(messages, **kw):                       # the first-version turn is still thinking when the job dies
        if messages[-1].content.startswith("[automatic: the user approved the plan") and not held:
            held.append(1)
            end = time.monotonic() + 60
            while time.monotonic() < end and any(j["status"] in ACTIVE for j in manager.list_for_project(proj["id"])
                                                 if j["program"].startswith("custom.")):
                time.sleep(0.2)
        return real_chat(messages, **kw)
    be.chat = chat
    tid = _start(run, s, be, cid, proj, d, inside)
    _settle(run, timeout=90)
    t = assistant_scripts.get(tid)
    assert t["status"] == "failed" and t["attempts"] == [] and t["setup_failed"]
    assert t["message"].startswith("The job ended before any attempt ran: the job ended as failed. This is a "
                                   "setup problem (the approval or the job), not a failure of the script. The end "
                                   "of its log:")
    assert "launcher here" in t["message"] and "launcher here" in t["setup_log"]         # its log, bounded
    steps = _blocks(cid)[0]["work"]["steps"]
    assert steps[-1]["text"].startswith("Ended: The job ended before any attempt ran") and \
        "launcher here" in steps[-1]["detail"]["code"]
    assert not any(x["text"].startswith("The assistant: I was about") for x in steps)    # a frozen block: no step
    said = [m["content"] for m in _lines(cid)]
    assert said.count("I was about to write it, but its job is gone.") == 1             # its words reach the chat
    assert any("ended without a working version" in x and "launcher here" in x for x in said)
    with pytest.raises(ValueError, match="this task's job is over"):
        run(loop.run_snippet(tid, cid, "print(1)", "too late"))
    assert assistant_scripts.public(t)["can_restart"] is True
    moved = tmp_path / "moved.xmd"
    inside.rename(moved)                            # the proposal no longer passes the check: not started again
    with pytest.raises(assistant_scripts.ScriptError, match="cannot start again as it is"):
        run(assistant_scripts.decide(tid, "restart"))
    assert "cannot start again as it is" in _lines(cid)[-1]["content"]
    moved.rename(inside)
    monkeypatch.setattr(custom_programs, "launcher_prefix", real_prefix)
    run(assistant_scripts.decide(tid, "restart"))
    _settle(run, timeout=90)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and [a["outcome"] for a in t["attempts"]] == ["passed"]
    assert len(_blocks(cid)) == 2                    # a fresh block for the fresh job


def test_an_invented_path_gets_a_way_to_a_real_one_and_logs_are_read_by_job(client, run, proj, scripts_on, inside,
                                                                            model):
    cid = chat_store.manager.create(proj["id"], "paths")["id"]
    with pytest.raises(ValueError, match="list_jobs gives each job's run folder"):
        _tool(run, proj["id"], cid, "inspect_data", path="[path invented by the model]/logs/run.log")
    d = decl("log_split")
    be, s = model(("propose_script", {"declaration": d, "code": "import sys\nprint('reading')\nsys.exit(2)\n",
                                      "inputs": {"md": str(inside)}}), "Approve it.")
    tid = _start(run, s, be, cid, proj, d, inside)
    _until(run, lambda: (assistant_scripts.get(tid)["attempts"] or [{}])[0].get("outcome") == "failed")
    got = _tool(run, proj["id"], cid, "read_custom_job", job=assistant_scripts.get(tid)["job_id"], log_lines=40)
    assert got["record"]["attempts"][0]["n"] == 1 and got["run_folder"].endswith(got["job"])
    assert "reading" in got["log_tail"] and len(got["log_tail"].splitlines()) <= 40
    run(assistant_scripts.decide(tid, "stop"))
    _settle(run)
