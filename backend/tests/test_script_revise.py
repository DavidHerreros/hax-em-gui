"""After a script the user approved fails, the chat goes on by itself: it reads the error, revises the script under
the same approval and runs it again, or says plainly why it stopped. A custom job the chat launched another way is
followed too. Scripted model, real backend and sandbox; everything in pytest's tmp folders."""

from __future__ import annotations

import asyncio
import json
import threading

import pytest

from test_assistant_gui_tools import Backend, _session  # noqa: F401
from test_assistant_workflows import _set_autonomy, isolated, schema  # noqa: F401
from test_custom_programs import SPLIT, decl, inside, needs_sandbox, particles, proj, scripts_on  # noqa: F401

from hax_gui import assistant as assistant_bridge
from hax_gui import assistant_continue, assistant_monitor, assistant_scripts, assistant_tools, settings_store
from hax_gui import chats as chat_store
from hax_gui.jobs import manager

pytestmark = [pytest.mark.skipif(not assistant_bridge.available(), reason="hax_assistant is not installed"),
              needs_sandbox]

BROKEN = "import numpy as np\nprint('reading the maps')\nnp.zeros(3)['voxel_size'] > 0\n"


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(assistant_scripts, "POLL_S", 0.1)
    monkeypatch.setattr(assistant_continue, "POLL_S", 0.1)


@pytest.fixture
def model(schema, monkeypatch):
    def use(*replies):
        be = Backend(*replies)
        s = _session(be, schema)
        monkeypatch.setattr(assistant_bridge, "_get", lambda: s)
        monkeypatch.setattr(assistant_bridge, "tier", lambda: "free")
        return be, s
    return use


def _user_turn(run, session, text, chat_id, project_id, answers=None):
    """A user's turn as the chat socket runs it: the chat counts as busy while it lasts."""
    from hax_assistant.interaction import ScriptedInteraction
    inter, cancel = ScriptedInteraction(answers or {}), threading.Event()

    async def go():
        started = []
        tools = assistant_tools.chat_tools(asyncio.get_running_loop(), inter, cancel, project_id, chat_id=chat_id,
                                           started=started)
        assistant_monitor.turn_started(chat_id)
        try:
            return await asyncio.to_thread(lambda: list(session.stream_events(
                [{"role": "user", "content": text}], grounded=False, interaction=inter, tools=tools)))
        finally:
            assistant_scripts.after_turn(chat_id, started)          # as the chat socket does
            assistant_monitor.turn_ended(chat_id)
    return run(go())


def _settle(run, timeout=120.0):
    async def wait():
        for _ in range(int(timeout / 0.1)):
            await asyncio.sleep(0.1)
            if not assistant_scripts._tasks and not assistant_continue._tasks:
                return
        raise AssertionError("still working")
    run(wait())


def _lines(cid):
    """What the server posted in the chat besides the cards, in order."""
    return [m for m in chat_store.manager.get(cid)["messages"] if m.get("posted") == "continue"]


def _task(cid):
    return next(t for t in assistant_scripts._load().values() if t["chat_id"] == cid)


def _revision(d, code, md, tid=None):
    return ("propose_script", {"declaration": d, "code": code, "inputs": {"md": str(md)},
                               **({"task_id": tid} if tid else {})})


def _start(run, s, be, cid, proj, d, md):
    """The model proposes the broken script; the user approves it on the card."""
    _user_turn(run, s, "split my particles", cid, proj["id"])
    tid = _task(cid)["id"]
    for r in be.replies:                                     # the revisions name the task the card made
        for call in r.tool_calls:
            if call.arguments.get("task_id") == "TASK":
                call.arguments["task_id"] = tid
    run(assistant_scripts.decide(tid, "approve_run"))
    return tid


def test_a_failed_run_is_revised_and_runs_again(client, run, proj, scripts_on, particles, model):
    cid = chat_store.manager.create(proj["id"], "revise")["id"]
    d = decl("split_it")
    be, s = model(_revision(d, BROKEN, particles), "Approve it on the card.",
                  _revision(d, SPLIT, particles, "TASK"), "Fixed the indexing and ran it again.")
    tid = _start(run, s, be, cid, proj, d, particles)
    _settle(run)
    t = assistant_scripts.public(assistant_scripts.get(tid))
    assert t["status"] == "succeeded" and t["auto_revisions"] == 1
    lines = [m["content"] for m in _lines(cid)]
    assert lines[0] == "**The run failed (attempt 1).** Reading the error and revising — 5 automatic revisions left."
    assert sorted(lines[1:]) == ["Fixed the indexing and ran it again.",          # with the tidy-up of attempt 1
                                 "Removed 1 failed attempt of this task (their error logs are kept on the card)."]
    prompt = [m for m in be.calls[2] if m.role == "user"][-1].content       # the revision turn's prompt
    assert "Traceback" in prompt and "voxel_size" in prompt and BROKEN.strip().splitlines()[-1] in prompt
    assert f'"name": "split_it"' in prompt and f"- md (particles): {particles}" in prompt and tid in prompt
    assert manager.get(t["attempts"][1]["job_id"])["name"] == "Split even/odd (v2, attempt 2)"
    assert [(a["attempt"], a["status"], a["removed"]) for a in t["attempts"]] == [(1, "failed", True),
                                                                                (2, "succeeded", False)]
    assert "voxel_size" in t["attempts"][0]["log"]                         # its error log is kept on the card


def test_revisions_stop_when_the_approval_is_used_up_and_say_so(client, run, proj, scripts_on, particles, model):
    cid = chat_store.manager.create(proj["id"], "used up")["id"]
    d = decl("always_fails")
    replies = [_revision(d, BROKEN, particles), "Approve it."]
    for k in range(assistant_scripts.MAX_REVISIONS):     # each failure is read in the turn and resubmitted there
        replies += [_revision(d, BROKEN + f"# try {k}\n", particles, "TASK")]
    be, s = model(*replies, "It keeps failing.")
    tid = _start(run, s, be, cid, proj, d, particles)
    _settle(run, timeout=240)
    t = assistant_scripts.get(tid)
    assert t["status"] == "failed" and t["auto_revisions"] == assistant_scripts.MAX_REVISIONS and not be.replies
    last = _lines(cid)[-1]
    assert "The 5 automatic revisions your approval covers are used" in last["content"] and last["next"]["prompt"]
    attempts = assistant_scripts.public(t)["attempts"]
    assert len([a for a in attempts if a["status"] == "failed"]) == 6
    assert manager.get(attempts[0]["job_id"])["name"] == "Split even/odd (v1, attempt 1, failed)"


def test_a_revision_that_changes_permissions_waits_for_a_click(client, run, proj, scripts_on, particles, model):
    cid = chat_store.manager.create(proj["id"], "changed")["id"]
    other = particles.parent / "other.xmd"
    other.write_text(particles.read_text())
    d = decl("moves_input")
    be, s = model(_revision(d, BROKEN, particles), "Approve it.", _revision(d, SPLIT, other, "TASK"), "Revised.")
    tid = _start(run, s, be, cid, proj, d, particles)
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["status"] == "awaiting" and [p.get("job_id") is not None for p in t["proposals"]] == [True, False]
    assert "waits for your click on its card" in _lines(cid)[-1]["content"]
    run(assistant_scripts.decide(tid, "approve_run"))                       # a new click: the count starts again
    assert assistant_scripts.get(tid)["auto_revisions"] == 0
    _settle(run)


def test_per_run_approval_says_why_and_runs_nothing(client, run, proj, scripts_on, particles, model):
    settings_store.update({"scripts_approval": "execution"})
    cid = chat_store.manager.create(proj["id"], "per run")["id"]
    be, s = model(_revision(decl("per_run"), BROKEN, particles), "Approve it.")
    tid = _start(run, s, be, cid, proj, decl("per_run"), particles)
    _settle(run)
    assert assistant_scripts.get(tid)["status"] == "failed" and len(be.calls) == 2          # no revision turn
    last = _lines(cid)[-1]
    assert "Approval is asked for every run" in last["content"] and "voxel_size" in last["next"]["prompt"]


def test_a_turn_that_used_every_step_does_not_hold_the_revision(client, run, proj, scripts_on, particles, model):
    cid = chat_store.manager.create(proj["id"], "steps")["id"]
    d = decl("after_steps")
    first = [_revision(d, BROKEN, particles)] + [("list_custom_programs", {})] * 40 + ["Out of steps."]
    be, s = model(*first)
    _user_turn(run, s, "split my particles", cid, proj["id"])               # ends by using every tool round
    be.replies = Backend(_revision(d, SPLIT, particles, _task(cid)["id"]), "Fixed.").replies
    assistant_monitor.turn_started(cid)                                     # the user is typing another turn
    run(assistant_scripts.decide(_task(cid)["id"], "approve_run"))

    async def failed():
        for _ in range(600):
            if _task(cid)["status"] == "failed":
                return await asyncio.sleep(1)
            await asyncio.sleep(0.1)
    run(failed())
    assert _task(cid)["status"] == "failed" and len(be.replies) == 2         # held while that turn runs
    async def end():
        assistant_monitor.turn_ended(cid)
    run(end())
    _settle(run)
    assert _task(cid)["status"] == "succeeded" and assistant_monitor._busy.get(cid) == 0


def test_an_error_while_following_a_run_is_said_in_the_chat(client, run, proj, scripts_on, particles, model,
                                                            monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("disk on fire")
    monkeypatch.setattr(assistant_scripts, "_after_failure", broken)
    cid = chat_store.manager.create(proj["id"], "boom")["id"]
    be, s = model(_revision(decl("boom"), BROKEN, particles), "Approve it.")
    _start(run, s, be, cid, proj, decl("boom"), particles)
    _settle(run)
    assert "stopped following a script's run because of an error (disk on fire)" in _lines(cid)[-1]["content"]


def test_a_pending_revision_survives_a_restart(client, run, proj, scripts_on, particles, model, monkeypatch):
    cid = chat_store.manager.create(proj["id"], "restart")["id"]
    d = decl("restarted")
    be, s = model(_revision(d, BROKEN, particles), "Approve it.", _revision(d, SPLIT, particles, "TASK"), "Fixed.")
    queue = assistant_scripts._queue_revision
    monkeypatch.setattr(assistant_scripts, "_queue_revision", lambda task: None)      # the server stops here
    tid = _start(run, s, be, cid, proj, d, particles)
    _settle(run)
    assert assistant_scripts.get(tid)["revise"]
    monkeypatch.setattr(assistant_scripts, "_queue_revision", queue)                 # and starts again
    run(assistant_scripts.restore())
    _settle(run)
    assert assistant_scripts.get(tid)["status"] == "succeeded" and "revise" not in assistant_scripts.get(tid)


def test_a_custom_job_the_chat_launched_is_followed_when_it_fails(client, run, proj, scripts_on, inside, model):
    from hax_assistant.custom import store
    _set_autonomy("auto")
    try:
        prog = store.approve(store.save_version(proj["dir"], decl("launched"), BROKEN, {}), "test", False)
        cid = chat_store.manager.create(proj["id"], "launched")["id"]
        fix = _revision(decl("launched"), SPLIT, inside)
        be, s = model(("launch_job", {"program": prog.name, "args": {"md": str(inside)}}),
                      fix, "It failed; I proposed a fix: approve it on its card.")
        _user_turn(run, s, "run my splitter", cid, proj["id"])
        _settle(run)
        seen = json.loads([m for m in be.calls[1] if m.role == "tool"][-1].content)     # read in the same turn
        assert seen["status"] == "failed" and "Traceback" in seen["log_tail"] and "never say it works" in seen["note"]
        status = [m["content"] for m in chat_store.manager.get(cid)["messages"] if m.get("posted") == "job_status"]
        assert len(status) == 1 and status[0].endswith(": failed — see its log on the job page.")
        assert not _lines(cid)                                   # the turn read it: no second turn about it
        t = _task(cid)
        assert t["status"] == "awaiting" and not t["proposals"][0].get("job_id")      # new code: the user's click
        assert not assistant_scripts._followed()
    finally:
        _set_autonomy("advisory")


def test_a_failed_custom_step_of_a_chat_workflow_is_told(client, run, proj, scripts_on, inside, model):
    from hax_assistant.custom import store
    _set_autonomy("auto")
    try:
        prog = store.approve(store.save_version(proj["dir"], decl("wf_step"), BROKEN, {}), "test", False)
        cid = chat_store.manager.create(proj["id"], "workflow")["id"]
        steps = [{"id": "s1", "program": prog.name, "args": {"md": str(inside)}}]
        be, s = model(("launch_custom_workflow", {"name": "one step", "steps": steps}), "Started it.",
                      _revision(decl("wf_step"), SPLIT, inside), "Proposed a fix.")
        _user_turn(run, s, "run it as a workflow", cid, proj["id"])

        async def told():
            for _ in range(900):
                if any("failed**" in m["content"] for m in _lines(cid)) and not assistant_scripts._tasks:
                    return
                await asyncio.sleep(0.1)
            raise AssertionError(_lines(cid))
        run(told())
        _settle(run)
        assert any(m["content"] == "Proposed a fix." for m in _lines(cid)) and _task(cid)["status"] == "awaiting"
    finally:
        _set_autonomy("advisory")


def test_the_prompt_lists_a_folder_input_and_bounds_the_code(tmp_path):
    folder = tmp_path / "maps"
    (folder / "sub").mkdir(parents=True)
    for k in range(40):
        (folder / f"state_{k:02d}.mrc").write_bytes(b"\0" * k)
    os_link = folder / "link"
    os_link.symlink_to(tmp_path)
    d = {"inputs": [{"name": "maps", "type": "folder"}], "params": []}
    text = assistant_scripts._inputs_text(d, {"maps": str(folder)}, {"level": 0.5})
    shown = [line for line in text.splitlines() if line.startswith("  ") and "…" not in line]
    assert text.splitlines()[0] == f"- maps (folder): {folder}" and len(shown) == assistant_scripts.LIST_ENTRIES
    assert "  … 12 more" in text and "Params: level=0.5" in text
    code = assistant_scripts._source(None, "x" * (assistant_scripts.SOURCE_BYTES + 500))
    assert len(code) < assistant_scripts.SOURCE_BYTES + 100 and code.endswith("# … (truncated)")
