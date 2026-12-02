"""A script task worked like a developer: look at the data and the hax source, approve a plan before any code,
try things in sandboxed snippets, write the version, check the result; and the fixes a real run asked for (an
empty optional input, a refused job, one answer per job, the budget said plainly, no text cut mid-word, a card
claimed with none behind it). Scripted model, real backend and sandbox; pytest's tmp folders only."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import types

import pytest
from fastapi.testclient import TestClient

from test_assistant_gui_tools import Backend, _session  # noqa: F401
from test_assistant_parallel_chats import WS, _recv
from test_assistant_workflows import _set_autonomy, isolated, schema  # noqa: F401
from test_custom_programs import SPLIT, decl, inside, needs_sandbox, particles, proj, scripts_on  # noqa: F401
from test_script_revise import _lines, _settle, _start, _task, _until, _user_turn, model, quick  # noqa: F401

from hax_gui import assistant as assistant_bridge
from hax_gui import assistant_continue, assistant_scripts, custom_programs, settings_store
from hax_gui import assistant_script_loop as loop
from hax_gui import chats as chat_store
from hax_gui.app import app
from hax_gui.jobs import manager

pytestmark = needs_sandbox
SLOW = "import time\ntime.sleep(3)\n"


@pytest.fixture(autouse=True)
def defaults():
    settings_store.update({"scripts_budget_minutes": 30, "scripts_budget_turns": 40, "scripts_approval": "task"})


def _jobs(pid):
    return [j for j in manager.list_for_project(pid) if j["program"].startswith("custom.")]


def _tool(run, pid, cid, name, **args):
    """A chat tool called as the model calls it (in a worker thread, the loop running)."""
    async def go():
        tool = next(t for t in assistant_scripts.tools(asyncio.get_running_loop(), threading.Event(), pid, cid)
                    if t.spec.name == name)
        return await asyncio.to_thread(tool.fn, None, **args)
    return run(go())


def _steps(cid):
    return [s for m in chat_store.manager.get(cid)["messages"] if m.get("posted") == "work" and m["work"]
            for s in m["work"]["steps"]]


# ── part 1 ───────────────────────────────────────────────────────────────────
def test_an_optional_input_left_empty_runs(client, run, proj, scripts_on, inside, model):
    cid = chat_store.manager.create(proj["id"], "optional")["id"]
    d = decl("optional_in", inputs=[{"name": "md", "type": "particles"},
                                    {"name": "reference", "type": "volume", "required": False}])
    be, s = model(("propose_script", {"declaration": d, "code": SPLIT, "inputs": {"md": str(inside), "reference": ""}}),
                  "Approve it.")
    tid = _start(run, s, be, cid, proj, d, inside)
    _until(run, lambda: assistant_scripts.get(tid)["status"] != "running")
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and [a["outcome"] for a in t["attempts"]] == ["passed"]


def test_a_job_refused_before_running_says_so_as_a_harness_matter(client, run, proj, scripts_on, inside, model,
                                                                  monkeypatch):
    cid = chat_store.manager.create(proj["id"], "refused")["id"]
    d = decl("refused_one")
    real = loop._store
    monkeypatch.setattr(loop, "_store", lambda task, prop, env, click, how: real(        # approved for other inputs
        task, {**prop, "values": {"md": "/elsewhere/particles.xmd"}}, env, click, how))
    be, s = model(("propose_script", {"declaration": d, "code": SPLIT, "inputs": {"md": str(inside)}}), "Approve it.")
    tid = _start(run, s, be, cid, proj, d, inside)
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["attempts"][0]["outcome"] == "refused" and t["status"] == "failed"
    assert t["message"] == ("The job refused attempt 1 before running it: the job's inputs are not the ones the user "
                            "approved. This is a problem of the approval or the job's setup (a harness matter), not a "
                            "failure of the script.")
    assert any(x["text"].startswith("Attempt 1 was refused before it ran") for x in _steps(cid))
    got = run(loop.outcome(tid, 1))                                         # what a turn waiting on it reads
    assert got["status"] == "refused_before_running" and "not the cause" in got["note"]
    assert "harness matter" in _lines(cid)[-1]["content"]


def test_a_launched_custom_job_gets_one_answer_carrying_the_note(client, run, proj, scripts_on, inside, model,
                                                                monkeypatch):
    from hax_assistant.custom import store
    monkeypatch.setattr(assistant_scripts, "OUTCOME_WAIT_S", 0.2)          # it outlasts the turn's wait
    _set_autonomy("auto")
    try:
        prog = store.approve(store.save_version(proj["dir"], decl("launched"), SLOW + SPLIT, {}), "test", False)
        cid = chat_store.manager.create(proj["id"], "launched")["id"]
        be, s = model(("launch_job", {"program": prog.name, "args": {"md": str(inside)},
                                      "then": "tell the user how many rows went to each half"}),
                      "Started it.", "It worked: 3 rows in each half.")
        events = _user_turn(run, s, "run my splitter", cid, proj["id"])
        result = json.loads([m for m in be.calls[1] if m.role == "tool"][-1].content)
        assert result["status"] == "still_running" and result["then"].startswith("kept")
        assert not assistant_continue._load()                               # no second follow-up is armed
        _settle(run, timeout=60)
        assert [m["content"] for m in _lines(cid)] == ["It worked: 3 rows in each half."]   # one answer
        assert "Your note for this moment: tell the user how many rows" in be.calls[2][-1].content
        assert events
    finally:
        _set_autonomy("advisory")


def test_the_budget_and_shortened_texts_are_plain():
    task = {"budget": {"run_s": 1800, "turns": 40, "used_s": 24, "used_turns": 6}}
    assert loop.budget_text(task) == ("0.4 of 30 min of run time used, 29.6 min left; 6 of 40 revisions used, "
                                      "34 left")
    said = "It writes the local resolution map. " * 10 + "The lower bound is the Nyquist limit, not the voxel size."
    cut = loop.shorten(said, 200)
    assert cut.endswith(". …") and len(cut) <= 200 and cut[:-2] in said                  # at a sentence end
    words = loop.shorten("a" * 50 + " " + "lowerbound " * 30, 120)
    assert words.endswith("lowerbound …") and len(words) <= 120                         # else between words
    assert loop.shorten("short enough", 2000) == "short enough"


@pytest.mark.parametrize("reply, claims", [
    ("I proposed a script: approve it on the card below.", True),
    ("The card at the end of the chat waits for your approval.", True),
    ("It is waiting for your approval.", True),
    ("No card is waiting for you: nothing was proposed.", False),
    ("There is no approval card yet; I need the half maps first.", False),
    ("The card shows the expected results.", False),
    ("Once approved, the job runs in the sandbox.", False),
])
def test_a_claimed_card_is_detected_narrowly(reply, claims):
    assert assistant_scripts.claims_a_card(reply) is claims


def test_a_claimed_card_with_none_behind_it_gets_a_line(client, run, proj, scripts_on, inside, model):
    cid = chat_store.manager.create(proj["id"], "claim")["id"]
    run(asyncio.sleep(0))
    assistant_scripts.after_turn(cid, [], None, "Done: approve the script on the card below.")
    assert [m["content"] for m in _lines(cid)] == [assistant_scripts.NO_CARD]
    assistant_scripts.after_turn(cid, [], None, "No card waits: I proposed nothing.")
    assert len(_lines(cid)) == 1
    be, s = model(("propose_script", {"declaration": decl("claimed"), "code": SPLIT, "inputs": {"md": str(inside)}}),
                  "Approve it on the card below.")
    _user_turn(run, s, "split", cid, proj["id"])
    assistant_scripts.after_turn(cid, [], None, "Approve it on the card below.")     # a card does wait: no line
    assert len(_lines(cid)) == 1


# ── part 2: looks ────────────────────────────────────────────────────────────
def test_inspect_data_reads_registered_data_only(client, run, proj, scripts_on, inside, tmp_path):
    cid = chat_store.manager.create(proj["id"], "look")["id"]
    got = _tool(run, proj["id"], cid, "inspect_data", path=str(inside), purpose="its columns")
    assert got["kind"] == "particles" and got["rows"] > 0 and got["image_stacks"]["missing"] == []
    outside = tmp_path / "elsewhere.txt"
    outside.write_text("secret")
    with pytest.raises(ValueError, match="not registered|not.*data"):
        _tool(run, proj["id"], cid, "inspect_data", path=str(outside))
    with pytest.raises(ValueError, match="absolute path"):
        _tool(run, proj["id"], cid, "inspect_data", path="relative/p.xmd")


def test_read_hax_source_stays_in_the_package(client, run, proj, scripts_on, tmp_path, monkeypatch):
    from hax_assistant.custom import workbench
    root = tmp_path / "hax"
    (root / "utils").mkdir(parents=True)
    (root / "utils" / "fsc.py").write_text("def fsc(a, b, mask=None):\n    return 1\n")
    monkeypatch.setattr(workbench, "hax_root", lambda: root)
    cid = chat_store.manager.create(proj["id"], "source")["id"]
    assert _tool(run, proj["id"], cid, "read_hax_source", pattern=r"def fsc")["hits"] == [
        "utils/fsc.py:1: def fsc(a, b, mask=None):"]
    assert _tool(run, proj["id"], cid, "read_hax_source", path="utils/fsc.py", start=2)["text"] == "2:     return 1"
    with pytest.raises(ValueError, match="relative to the hax package"):
        _tool(run, proj["id"], cid, "read_hax_source", path="../secret.py")


# ── part 2: snippets ─────────────────────────────────────────────────────────
def test_snippets_are_refused_until_approved_and_bounded_after(client, run, proj, scripts_on, inside, model,
                                                                monkeypatch):
    cid = chat_store.manager.create(proj["id"], "snippets")["id"]
    other = chat_store.manager.create(proj["id"], "other chat")["id"]
    d = decl("snip_split")
    be, s = model(("propose_script", {"declaration": d, "plan": "read the rows\nsplit them by parity",
                                      "inputs": {"md": str(inside)}}), "Approve the plan.")
    _user_turn(run, s, "split", cid, proj["id"])
    tid = _task(cid)["id"]
    with pytest.raises(assistant_scripts.ScriptError, match="only for a task the user approved"):
        run(loop.run_snippet(tid, cid, "print(1)", "too early"))                   # before the click
    monkeypatch.setattr(assistant_scripts, "_queue_revision", lambda task: None)   # nobody writes the code here
    run(assistant_scripts.decide(tid, "approve_run", rev=1))
    _until(run, lambda: loop.record(loop.job_of(assistant_scripts.get(tid))).get("state") == "waiting")
    with pytest.raises(assistant_scripts.ScriptError, match="no script task"):
        run(loop.run_snippet(tid, other, "print(1)", "another chat"))
    captured = {}
    from hax_assistant import sandbox
    real_start = sandbox.start
    monkeypatch.setattr(sandbox, "start", lambda pol, argv, **kw: (captured.update(policy=pol, argv=argv),
                                                                      real_start(pol, argv, **kw))[1])
    before = loop.budget(assistant_scripts.get(tid))["used_s"]
    out = run(loop.run_snippet(tid, cid, "import time; time.sleep(0.3); open('a.txt', 'w').write('x')", "a file"))
    pol, scratch = captured["policy"], loop.scratch_root(tid) / "scratch"
    assert out["exit_code"] == 0 and out["files_changed"] == [{"path": "a.txt", "bytes": 1}]
    assert pol.write == str(scratch) and pol.network is False and pol.gpu is None and pol.timeout_s == 120
    assert os.path.realpath(proj["dir"]) in pol.read and os.path.realpath(inside) in pol.read   # what attempts read
    assert not str(scratch).startswith(os.path.realpath(proj["dir"]))               # so attempts cannot read it
    assert loop.budget(assistant_scripts.get(tid))["used_s"] > before                # it counts in the run time
    second = run(loop.run_snippet(tid, cid, "print(open('a.txt').read())", "it is kept"))
    assert second["output_tail"].strip() == "x"
    ctx = types.SimpleNamespace(vision=True, scratch={})                        # a model that sees images

    async def plot():
        tool = next(t for t in assistant_scripts.tools(asyncio.get_running_loop(), threading.Event(), proj["id"], cid)
                    if t.spec.name == "run_snippet")
        return await asyncio.to_thread(tool.fn, ctx, task_id=tid, purpose="a plot",
                                       code="open('plot.png', 'wb').write(b'\\x89PNG\\r\\n\\x1a\\n' + bytes(20))")
    got = run(plot())
    assert got["images"] == "1 PNG file(s) follow in the next message"
    assert ctx.scratch["images"][0][0] == "PNG files written by snippet 3: plot.png"
    assert ctx.scratch["images"][0][1][0][0] == "image/png" and len(ctx.scratch["images"][0][1][0][1]) == 28
    monkeypatch.setattr(loop, "SNIPPETS", 3)
    with pytest.raises(assistant_scripts.ScriptError, match="the 3 snippets of this approval are used"):
        run(loop.run_snippet(tid, cid, "print(3)", "one too many"))
    monkeypatch.setattr(loop, "SNIPPETS", 60)
    settings_store.update({"scripts_approval": "execution"})
    with pytest.raises(assistant_scripts.ScriptError, match="approval is asked for every run"):
        run(loop.run_snippet(tid, cid, "print(4)", "per execution"))
    settings_store.update({"scripts_approval": "task"})
    run(assistant_scripts.decide(tid, "stop"))
    _settle(run)


def test_no_snippet_while_an_attempt_runs(client, run, proj, scripts_on, inside, model):
    cid = chat_store.manager.create(proj["id"], "busy")["id"]
    d = decl("busy_split")
    be, s = model(("propose_script", {"declaration": d, "code": SLOW + SPLIT, "inputs": {"md": str(inside)}}),
                  "Approve it.")
    tid = _start(run, s, be, cid, proj, d, inside)
    with pytest.raises(assistant_scripts.ScriptError, match="attempt 1 is running"):
        run(loop.run_snippet(tid, cid, "print(1)", "while it runs"))
    run(assistant_scripts.decide(tid, "stop"))
    _settle(run)


# ── the whole session ────────────────────────────────────────────────────────
def test_inspect_plan_snippets_version_review_with_a_snippet_and_accept(client, run, proj, scripts_on, inside,
                                                                        model, monkeypatch):
    monkeypatch.setattr(loop, "REVIEW", True)
    cid = chat_store.manager.create(proj["id"], "session")["id"]
    chat_store.manager.update(cid, messages=[{"role": "user", "content": "Split my particles by row parity."}])
    d = decl("session_split")
    plan = "read the rows of md\nwrite the even rows to even.xmd and the odd ones to odd.xmd, with absolute stacks"
    project = str(proj["dir"])
    be, s = model(
        ("inspect_data", {"path": str(inside), "purpose": "its rows and columns"}),
        ("propose_script", {"declaration": d, "plan": plan, "inputs": {"md": str(inside)}}),
        "I proposed a plan; approve it on its card.",
        ("run_snippet", {"task_id": "TASK", "code": f"print(open({str(inside)!r}).read().splitlines()[:3])",
                         "purpose": "read the first rows"}),
        ("run_snippet", {"task_id": "TASK", "code": "open('parity.txt', 'w').write('even, odd')",
                         "purpose": "keep a note in scratch"}),
        ("propose_script", {"declaration": d, "code": SPLIT, "inputs": {"md": str(inside)}, "task_id": "TASK",
                            "change_note": "the first version, from the plan"}),
        ("run_snippet", {"task_id": "TASK", "purpose": "check the candidate's files", "code":
                         "import glob, os\nprint(sorted(os.path.basename(p) for p in glob.glob(os.path.join("
                         f"{project!r}, '*', 'attempts', '1', 'output', '*.xmd'))))"}),
        ("check_result", {"task_id": "TASK", "point": "the even and the odd rows in two files", "verdict": "met",
                          "evidence": "snippet 3: even.xmd and odd.xmd are there"}),
        ("accept_result", {"task_id": "TASK", "summary": "Even and odd rows in two particle files."}),
        "Done: even.xmd and odd.xmd are written.")
    tid = _start(run, s, be, cid, proj, d, inside)
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and len(_jobs(proj["id"])) == 1 and t["snippets"] == 3
    assert [(p["state"], p.get("version"), bool(p.get("plan"))) for p in t["proposals"]] == [
        ("approved", 1, True), ("approved", 2, False)]
    assert [(a["n"], a["version"], a["outcome"], a.get("review")) for a in t["attempts"]] == [(1, 2, "passed",
                                                                                              "accepted")]
    stored = custom_programs.program(t["proposals"][0]["program"])
    assert stored.approval["plan"] is True and stored.code.startswith("# A plan")
    assert be.calls[3][-1].content.startswith("[automatic: the user approved the plan of your script task")
    steps = _steps(cid)
    snips = [x for x in steps if x["kind"] == "snippet"]
    assert [x["text"].rsplit(" in ", 1)[0] for x in snips] == ["Snippet 1: read the first rows — exit 0",
                                                           "Snippet 2: keep a note in scratch — exit 0",
                                                           "Snippet 3: check the candidate's files — exit 0"]
    assert snips[0]["detail"]["code"].startswith("print(open(") and "data_" in snips[0]["detail"]["output"]
    assert snips[2]["detail"]["output"].strip() == "['even.xmd', 'odd.xmd']"            # the review read it
    assert not loop.scratch_root(tid).exists()                                       # removed when it ended
    texts = [x["text"] for x in steps]
    assert texts[0] == "The plan is approved by your click: the code is written next, in this job"
    assert "Used inspect_data (path: " not in " ".join(texts)                         # before approval: no block
    assert any(x.startswith("Attempt 1 met every expectation") for x in texts)
    assert _lines(cid)[-1]["content"].startswith(
        "**The script task “Split even/odd” passed and was checked by the assistant** after 1 attempt: Even and odd")


def test_a_turn_on_a_working_task_gets_more_rounds_and_writes_its_block(monkeypatch):
    seen, steps = [], []

    def stream(messages, grounded=True, run=None, allow_actions=False, interaction=None, tools=None, **kw):
        seen.append(kw.get("max_steps"))
        yield {"type": "note", "text": "First I look at the half maps."}
        yield {"type": "tool", "name": "inspect_data", "args": {"path": "/d/h1.mrc", "purpose": "its box"}}
        yield {"type": "content", "delta": "done"}
    monkeypatch.setattr(assistant_bridge, "stream_events", stream)
    monkeypatch.setattr(assistant_scripts, "alive_task", lambda cid: "t1" if cid == "live" else None)
    monkeypatch.setattr(loop, "work", lambda tid, text=None, kind="step", detail=None: steps.append((tid, text, kind)))
    with TestClient(app).websocket_connect(WS) as ws:
        for k, cid in enumerate(("live", "idle"), 1):
            ws.send_json({"messages": [{"role": "user", "content": "go on"}], "turn": k, "chat_id": cid})
            got = [_recv(ws) for _ in range(3)]
            assert got == [{"status": "First I look at the half maps."}, {"token": "done"}, {"done": True, "turn": k}]
    assert seen == [loop.TASK_ROUNDS, None]                                     # 60 only on a working task
    assert steps == [("t1", "The assistant: First I look at the half maps.", "model"),
                     ("t1", "Used inspect_data (path: /d/h1.mrc, purpose: its box)", "tool")]
