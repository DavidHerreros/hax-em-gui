"""A script task's results are checked against expectations fixed at approval, and a passing attempt is reviewed by
the model before the job turns green (free tier): it accepts the result (accept_result) or sends a next version; after
REVIEW_REJECTS rejected results the task pauses with the result kept for the user to accept. Scripted model, real
backend and sandbox; pytest's tmp folders only."""

from __future__ import annotations

import ast
import asyncio
import json
import threading
from pathlib import Path

import pytest

from test_assistant_gui_tools import Backend, _session  # noqa: F401
from test_assistant_workflows import isolated, schema  # noqa: F401
from test_custom_programs import needs_sandbox, proj, scripts_on  # noqa: F401
from test_script_loop import _maps
from test_script_revise import _lines, _settle, _start, _task, _until, model, quick  # noqa: F401

from hax_gui import assistant as assistant_bridge
from hax_gui import assistant_monitor, assistant_scripts, custom_programs, settings_store
from hax_gui import assistant_script_loop as loop
from hax_gui import chats as chat_store
from hax_gui.jobs import manager

pytestmark = needs_sandbox
REQUEST = "From the decoded states, make one mask per decoded state, please."
PER_STATE = {"name": "mask_per_state", "title": "One mask per decoded state", "kind": "script", "params": [],
             "description": "Thresholds each decoded state at its mean into a binary mask.",
             "inputs": [{"name": "states", "type": "folder"}],
             "outputs": [{"name": "masks", "type": "folder", "path": "masks",
                          "expect": {"files_as": {"input": "states", "match": "*.mrc"}, "match": "mask_*.mrc",
                                     "each": {"type": "mask", "box_as": "states"}}}]}
POINT = "one binary mask per decoded state"


def _masks(limit="None", thr="m.mean()"):
    return (f'import argparse, glob, os\nimport mrcfile, numpy as np\np = argparse.ArgumentParser(); '
            f'p.add_argument("--states"); p.add_argument("--output_path"); a = p.parse_args()\n'
            f'for k, f in enumerate(sorted(glob.glob(os.path.join(a.states, "*.mrc")))[:{limit}]):\n'
            f'    m = mrcfile.read(f)\n'
            f'    mrcfile.write(os.path.join(a.output_path, "masks", f"mask_{{k + 1:03d}}.mrc"), '
            f'(m > {thr}).astype(np.float32), overwrite=True)\n')


@pytest.fixture(autouse=True)
def review_on(monkeypatch):
    monkeypatch.setattr(loop, "REVIEW", True)
    settings_store.update({"scripts_budget_minutes": 30, "scripts_budget_turns": 40})


@pytest.fixture
def states(proj):
    _maps(proj["dir"] / "decoded", [f"state_{k:03d}.mrc" for k in (1, 2, 3)])
    return str(proj["dir"] / "decoded")


def _call(states, code, tid=None, note=None):
    return ("propose_script", {"declaration": PER_STATE, "code": code, "inputs": {"states": states},
                               **({"task_id": tid} if tid else {}), **({"change_note": note} if note else {})})


def _accept(summary, snippet=1):
    """The review: a look at the result (a snippet), the verdict citing it, then the accept."""
    return [("run_snippet", {"task_id": "TASK", "code": "print('3 masks')", "purpose": "look at the masks"}),
            ("check_result", {"task_id": "TASK", "point": POINT, "verdict": "met",
                              "evidence": f"snippet {snippet}: 3 masks, one per state"}),
            ("accept_result", {"task_id": "TASK", "summary": summary})]


def _begin(run, s, be, cid, proj):
    chat_store.manager.update(cid, messages=[{"role": "user", "content": REQUEST}])     # as the browser saves it
    return _start(run, s, be, cid, proj, PER_STATE, None)


def _blocks(cid):                                   # a block that moved under its card left an empty place
    return [m for m in chat_store.manager.get(cid)["messages"] if m.get("posted") == "work" and m["work"]]


def _steps(cid):
    return [x["text"] for x in _blocks(cid)[0]["work"]["steps"]]


def _jobs(pid):
    return [j for j in manager.list_for_project(pid) if j["program"].startswith("custom.")]


def _prompt(be, start):
    return next(c[-1].content for c in be.calls if c[-1].content.startswith(start))


def test_the_count_fails_then_the_fix_is_checked_and_accepted_in_one_job(client, run, proj, scripts_on, states,
                                                                          model):
    cid = chat_store.manager.create(proj["id"], "one mask per state")["id"]
    be, s = model(_call(states, _masks("1")), "Approve it on its card.",
                  _call(states, _masks(), "TASK", "write a mask for every state, not only the first"),
                  *_accept("Three binary masks, one per decoded state, with the states' box."),
                  "Done: three masks in the masks folder.")
    tid = _begin(run, s, be, cid, proj)
    card = assistant_scripts.public(assistant_scripts.get(tid))
    assert card["proposals"][0]["expected"] == [{"name": "masks", "lines": [
        "each file a valid mask (the box of input states)", "as many files as the *.mrc files at the top of input "
        "states", "file names mask_*.mrc", "at least one file (always applied)"]}]        # shown before the click
    assert card["envelope"]["expect"] == {"masks": PER_STATE["outputs"][0]["expect"]}
    assert "--task-review" in manager.get(card["job_id"])["command"]
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and [a["outcome"] for a in t["attempts"]] == ["failed", "passed"]
    why = "output masks: 1 file, expected 3 (the *.mrc files at the top of input states)"
    assert t["attempts"][0]["reasons"] == [why] and why in _prompt(be, "[automatic: attempt 1")
    review = json.loads([m for m in be.calls[3] if m.role == "tool"][-1].content)      # in the same turn
    assert review["status"] == "review" and review["request"] == REQUEST and review["produced"][0].startswith(
        "masks: 3 files: mask_001.mrc (") and review["expected_results"]["masks"][0].startswith("each file")
    rec = custom_programs._pkg().read_results(manager.get(t["job_id"])["workdir"])
    assert rec["reviewed"] is True and rec["accepted_by"] == "assistant" and rec["passed"] == 2
    card = assistant_scripts.public(t)
    assert card["accepted"]["summary"] == "Three binary masks, one per decoded state, with the states' box."
    assert card["result"][0].startswith("masks: 3 files: mask_001.mrc (") and len(_jobs(proj["id"])) == 1
    assert [m["content"] for m in _lines(cid)] == [
        "**The script task “One mask per decoded state” passed and was checked by the assistant** after 2 attempts: "
        "Three binary masks, one per decoded state, with the states' box.\n\n**Checked**\n- one binary mask per "
        "decoded state — met: snippet 1: 3 masks, one per state\n\nDone: three masks in the masks folder."]
    assert card["judged"] == [{"point": POINT, "verdict": "met", "evidence": "snippet 1: 3 masks, one per state"}]
    assert _blocks(cid)[0]["work"]["line"].endswith("· 2 attempts · passed and checked by the assistant")
    assert any(x.startswith("Attempt 2 met every expectation") for x in _steps(cid))


def test_a_review_turn_rejects_a_result_and_accepts_the_fix(client, run, proj, scripts_on, states, model):
    cid = chat_store.manager.create(proj["id"], "review rejects")["id"]
    be, s = model(_call(states, _masks()), "Approve it.",
                  _call(states, _masks(thr="0.5 * m.max()"), "TASK", "threshold at half the maximum, as asked"),
                  *_accept("Three masks at half the maximum."), "Fixed: the masks now use half the maximum.")
    tid = _begin(run, s, be, cid, proj)
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and t["review_rejects"] == 1 and len(_jobs(proj["id"])) == 1
    assert [(a["outcome"], a.get("review")) for a in t["attempts"]] == [("passed", "rejected"), ("passed", "accepted")]
    prompt = _prompt(be, "[automatic: attempt 1 of your script task")
    assert "met every expectation" in prompt and "masks: 3 files" in prompt
    sent = next(c for c in be.calls if c[-1].content == prompt)
    assert REQUEST in "".join(m.content for m in sent[:-1]) and f"(verbatim): {REQUEST}" in prompt   # and said
    assert "accept_result" in prompt and "as many files as the *.mrc files at the top of input states" in prompt
    assert "No acceptance points were declared: first derive them" in prompt and "check_result" in prompt
    steps = _steps(cid)
    assert steps.index("Checking the result of attempt 1") < next(
        i for i, x in enumerate(steps) if x.startswith("The assistant rejected the result of attempt 1: threshold"))
    assert t["budget"]["used_turns"] == 1                                         # the review turn's version


def test_three_rejected_results_pause_and_the_users_accept_turns_it_green(client, run, proj, scripts_on, states,
                                                                          model):
    cid = chat_store.manager.create(proj["id"], "three rejects")["id"]
    thresholds = ["0.5 * m.max()", "0.25 * m.max()", "0.75 * m.max()"]
    replies = [_call(states, _masks()), "Approve it."]
    for k, thr in enumerate(thresholds, 1):         # each review turn rejects with a new version, then says no more
        replies += [_call(states, _masks(thr=thr), "TASK", f"try threshold {k}"), f"Version {k + 1} is running."]
    be, s = model(*replies, "The three masks are ready; you accepted them.")
    tid = _begin(run, s, be, cid, proj)
    _until(run, lambda: assistant_scripts.get(tid)["status"] == "paused" and not assistant_monitor._busy.get(cid))
    t = assistant_scripts.get(tid)
    assert t["message"].startswith("Paused: the assistant rejected 3 results that met every expectation")
    assert t["candidate"] == 4 and t["review_rejects"] == 3 and "Accept this result keeps it" in t["message"]
    assert "Accept this result on its card keeps attempt 4" in _lines(cid)[-1]["content"]
    with pytest.raises(assistant_scripts.ScriptError, match="only the user can accept"):
        run(loop.accept(tid, "assistant", "sneaky"))                             # paused: the model cannot
    card = assistant_scripts.public(t)
    assert card["candidate"] == 4 and card["result"][0].startswith("masks: 3 files")
    run(assistant_scripts.decide(tid, "accept", rev=len(t["proposals"])))
    _settle(run)
    t = assistant_scripts.get(tid)
    rec = custom_programs._pkg().read_results(manager.get(t["job_id"])["workdir"])
    assert t["status"] == "succeeded" and rec["accepted_by"] == "user" and rec["passed"] == 4
    assert _lines(cid)[-1]["content"] == ("**The script task “One mask per decoded state” passed, accepted by you** "
                                          "after 4 attempts.\n\nThe three masks are ready; you accepted them.")
    assert _blocks(cid)[0]["work"]["line"].endswith("· 4 attempts · passed, accepted by you")


def test_only_a_candidate_can_be_accepted_and_only_by_these_paths(client, run, proj, scripts_on, states, model,
                                                                  monkeypatch):
    cid = chat_store.manager.create(proj["id"], "no candidate")["id"]
    be, s = model(_call(states, _masks("1")), "Approve it.")
    monkeypatch.setattr(assistant_scripts, "_queue_revision", lambda task: None)  # nobody revises: it waits
    tid = _begin(run, s, be, cid, proj)
    _until(run, lambda: loop.record(loop.job_of(assistant_scripts.get(tid))).get("state") == "waiting")

    async def by_tool():
        cancel = threading.Event()
        tool = next(x for x in assistant_scripts.tools(asyncio.get_running_loop(), cancel, proj["id"], cid)
                    if x.spec.name == "accept_result")
        return await asyncio.to_thread(tool.fn, None, task_id=tid, summary="looks fine")
    with pytest.raises(ValueError, match="only an attempt that met every expectation can be accepted"):
        run(by_tool())                                                            # attempt 1 failed: nothing to accept
    with pytest.raises(assistant_scripts.ScriptError, match="no result of this task waits"):
        run(assistant_scripts.decide(tid, "accept", rev=1))
    assert loop._scripts().get(tid)["control"].get("accept") is None              # nothing was sent to the job
    run(assistant_scripts.decide(tid, "stop"))
    _settle(run)
    # the user's accept is reached only from the card's route; the model's only through accept_result
    calls = []
    for f in sorted(Path(loop.__file__).parent.rglob("*.py")):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) == "accept" \
                    and node.args and isinstance(node.args[1] if len(node.args) > 1 else None, ast.Constant):
                calls.append((f.name, node.args[1].value))
    assert sorted(calls) == [("assistant_scripts.py", "assistant"), ("assistant_scripts.py", "user")], calls


def test_a_result_nobody_reviews_ends_done_not_reviewed(client, run, proj, scripts_on, states, model, monkeypatch):
    monkeypatch.setattr(loop, "JOB_WAIT_S", 3)
    monkeypatch.setattr(loop, "HEARTBEAT_S", 1)
    monkeypatch.setattr(loop, "WAIT_FOR_MODEL_S", 2)
    monkeypatch.setattr(assistant_scripts, "_queue_revision", lambda task: None)  # the review never comes
    cid = chat_store.manager.create(proj["id"], "nobody reviews")["id"]
    be, s = model(_call(states, _masks()), "Approve it.", "The masks are written.")
    tid = _begin(run, s, be, cid, proj)
    _until(run, lambda: assistant_scripts.get(tid)["status"] == "succeeded", timeout=60)
    _settle(run)
    t = assistant_scripts.get(tid)
    rec = custom_programs._pkg().read_results(manager.get(t["job_id"])["workdir"])
    assert rec["state"] == "done" and rec["reviewed"] is False and rec["passed"] == 1
    assert _blocks(cid)[0]["work"]["line"].endswith("· 1 attempt · passed, not reviewed")
    assert _lines(cid)[-1]["content"] == ("**The script task “One mask per decoded state” passed, not reviewed** after "
                                          "1 attempt.\n\nThe masks are written.")


def test_the_guided_tier_never_reviews(client, run, proj, scripts_on, states, model, monkeypatch):
    cid = chat_store.manager.create(proj["id"], "guided")["id"]
    be, s = model(_call(states, _masks()), "Approve it.")
    monkeypatch.setattr(assistant_bridge, "tier", lambda: "guided")
    tid = _begin(run, s, be, cid, proj)
    _settle(run)
    t = assistant_scripts.get(tid)
    job = manager.get(t["job_id"])
    assert "--task-review" not in job["command"] and "--task_loop" in job["command"]
    assert t["status"] == "succeeded" and not t.get("candidate") and len(be.calls) == 2      # no model turn
    assert _lines(cid)[-1]["content"] == ("**The script task “One mask per decoded state” passed, not reviewed** after "
                                          "1 attempt.")


def test_loosening_an_expectation_waits_for_a_click_tightening_runs(client, run, proj, scripts_on, states, model):
    cid = chat_store.manager.create(proj["id"], "looser")["id"]
    looser = {**PER_STATE, "outputs": [{**PER_STATE["outputs"][0], "expect": {"min_files": 1}}]}
    tighter = {**PER_STATE, "outputs": [{**PER_STATE["outputs"][0], "expect": {
        **PER_STATE["outputs"][0]["expect"], "each": {"type": "mask", "box_as": "states", "binary": True}}}]}
    be, s = model(_call(states, _masks("1")), "Approve it.",
                  ("propose_script", {"declaration": tighter, "code": _masks("2"), "inputs": {"states": states},
                                      "task_id": "TASK", "change_note": "binary masks too"}),
                  ("propose_script", {"declaration": looser, "code": _masks("1") + "#\n", "inputs": {"states": states},
                                      "task_id": "TASK", "change_note": "one mask is enough"}),
                  "One mask should do: approve the change on the card.")
    tid = _begin(run, s, be, cid, proj)
    _until(run, lambda: assistant_scripts.get(tid)["status"] == "awaiting")
    t = assistant_scripts.get(tid)
    assert len(t["attempts"]) == 2 and t["envelope"]["expect"]["masks"]["each"].get("binary") is None   # tightened ran
    assert ("output masks: expected each file a valid mask (the box of input states); as many files as the *.mrc "
            "files at the top of input states (3 at the last attempt); file names mask_*.mrc → at least 1 files; the "
            "last attempt wrote 2 files") in t["pending"]["changes"]
    run(assistant_scripts.decide(tid, "reject", rev=len(t["proposals"])))
    _settle(run)
    assert assistant_scripts.get(tid)["status"] == "failed"
