"""A result is judged against its acceptance points with evidence: accept is refused without a verdict for every
point and with a point not met; a verdict must cite something looked at in this review (after two tries the model is
told to record cannot_tell); a mismatch with a number hax reports must be read in the hax source first; a cannot_tell
is accepted as "not verified" and said to the user; the final message starts with what was checked; the user's own
accept keeps the open points. An expectation met only after an earlier attempt failed it is named with the values
compared; a 1.0 Å header is flagged on the card; the user's "one mask per decoded state" case passes with the new
counting. Scripted model, real backend and sandbox; pytest's tmp folders only."""

from __future__ import annotations

import pytest

from test_assistant_gui_tools import Backend, _session  # noqa: F401
from test_assistant_workflows import isolated, schema  # noqa: F401
from test_custom_programs import needs_sandbox, proj, scripts_on  # noqa: F401
from test_script_loop import _maps
from test_script_review import PER_STATE, _begin, _call, _masks, _steps, review_on, states  # noqa: F401
from test_script_revise import _lines, _settle, _until, model, quick  # noqa: F401

from hax_gui import assistant_scripts
from hax_gui import assistant_script_loop as loop
from hax_gui import chats as chat_store

pytestmark = needs_sandbox
POINTS = ["one mask per decoded state", "each mask binary, with the states' box"]
JUDGED = {**PER_STATE, "acceptance": POINTS,
          "reproduces": {"what": "the number of decoded states", "reference": "the decode job's run folder"}}


def _in_review(run, model, proj, states, monkeypatch, decl=JUDGED, title="judged"):
    """A task whose first attempt met every expectation and waits for a review that no model turn does."""
    monkeypatch.setattr(assistant_scripts, "_queue_revision", lambda task: None)
    cid = chat_store.manager.create(proj["id"], title)["id"]
    be, s = model(("propose_script", {"declaration": decl, "code": _masks(), "inputs": {"states": states}}),
                  "Approve it on its card.")
    tid = _begin(run, s, be, cid, proj)
    _until(run, lambda: loop.record(loop.job_of(assistant_scripts.get(tid))).get("state") == "review")
    _until(run, lambda: (assistant_scripts.get(tid).get("review_check") or {}).get("attempt") == 1)
    return cid, tid


def test_accept_needs_a_cited_verdict_for_every_point(client, run, proj, scripts_on, states, model, monkeypatch):
    cid, tid = _in_review(run, model, proj, states, monkeypatch)
    card = assistant_scripts.public(assistant_scripts.get(tid))
    assert card["proposals"][0]["decl"]["acceptance"] == POINTS
    material = loop.review_material(assistant_scripts.get(tid), 1)
    assert material["acceptance"] == POINTS + ["it matches the number of decoded states as hax reports it (the "
                                               "decode job's run folder)"]
    with pytest.raises(assistant_scripts.ScriptError, match="record a verdict for every acceptance point"):
        run(loop.accept(tid, "assistant", "looks fine"))
    for k in (1, 2):                                # nothing looked at: refused, then told to say cannot_tell
        with pytest.raises(assistant_scripts.ScriptError, match="must cite what you looked at") as e:
            loop.check_result(tid, "1", "met", "three masks, I am sure")
        assert ("You tried twice" in str(e.value)) == (k == 2) and "looked at so far: nothing yet" in str(e.value)
    with pytest.raises(assistant_scripts.ScriptError, match="not an acceptance point"):
        loop.check_result(tid, "something else", "met", "snippet 1")
    out = run(loop.run_snippet(tid, cid, "print('3 masks, binary, box 8')", "look at the masks"))
    with pytest.raises(assistant_scripts.ScriptError, match="must cite"):
        loop.check_result(tid, POINTS[0], "met", "snippet 7: three masks")         # a snippet that did not run
    got = loop.check_result(tid, POINTS[0], "met", f"snippet {out['snippet']}: 3 masks for 3 states")
    assert got["recorded"]["cited"] == ["snippet 1"] and len(got["open_points"]) == 2
    loop.check_result(tid, "2", "met", "snippet 1: binary, box 8")
    with pytest.raises(assistant_scripts.ScriptError, match="reading the hax source"):
        loop.check_result(tid, "3", "not_met", "snippet 1: 3 masks but the decode job wrote 4 states")
    loop.tool_step(tid, "read_hax_source", {"pattern": "n_states"})
    loop.check_result(tid, "3", "not_met", "read_hax_source: decode writes n_states maps; snippet 1 counted 3")
    with pytest.raises(assistant_scripts.ScriptError, match="not met: it matches the number of decoded states"):
        run(loop.accept(tid, "assistant", "looks fine"))
    loop.check_result(tid, "3", "cannot_tell", "the decode job's folder is not readable from here")
    run(loop.accept(tid, "assistant", "Three binary masks."))
    t = assistant_scripts.get(tid)
    assert t["accepted"]["not_verified"] == [JUDGED["reproduces"]["what"].join(["it matches ", " as hax reports it "
                                                                                "(the decode job's run folder)"])]
    text = loop.checked_text(t)
    assert text.startswith("**Checked**\n- one mask per decoded state — met: snippet 1: 3 masks for 3 states")
    assert "**Not verified**\n- it matches the number of decoded states" in text and "not readable" in text
    card = assistant_scripts.public(t)
    assert [p["verdict"] for p in card["judged"]] == ["met", "met", "cannot_tell"]
    steps = _steps(cid)
    assert "Checked: one mask per decoded state — met: snippet 1: 3 masks for 3 states" in steps
    _settle(run)


def test_a_review_turn_says_what_it_checked_before_its_own_words(client, run, proj, scripts_on, states, model):
    cid = chat_store.manager.create(proj["id"], "review turn")["id"]
    be, s = model(_call(states, _masks()), "Approve it.",
                  ("run_snippet", {"task_id": "TASK", "code": "print('3 masks')", "purpose": "count the masks"}),
                  ("check_result", {"task_id": "TASK", "point": "one mask per decoded state", "verdict": "met",
                                    "evidence": "snippet 1: 3 masks"}),
                  ("check_result", {"task_id": "TASK", "point": "the masks cover the molecule", "verdict":
                                    "cannot_tell", "evidence": "no reference outline to compare with"}),
                  ("accept_result", {"task_id": "TASK", "summary": "Three masks."}), "Three masks are written.")
    tid = _begin(run, s, be, cid, proj)
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and t["accepted"]["not_verified"] == ["the masks cover the molecule"]
    review = next(c for c in be.calls if c[-1].content.startswith("[automatic: attempt 1 of your script task"))
    assert "No acceptance points were declared: first derive them" in review[-1].content
    assert _lines(cid)[-1]["content"].endswith(
        "Three masks.\n\n**Checked**\n- one mask per decoded state — met: snippet 1: 3 masks\n\n**Not verified**\n- "
        "the masks cover the molecule: no reference outline to compare with\n\nThree masks are written.")


def test_the_users_accept_keeps_the_open_points(client, run, proj, scripts_on, states, model, monkeypatch):
    cid, tid = _in_review(run, model, proj, states, monkeypatch, title="user accepts")
    out = run(loop.run_snippet(tid, cid, "print('3 masks')", "count the masks"))
    loop.check_result(tid, POINTS[0], "met", f"snippet {out['snippet']}: 3 masks")
    t = assistant_scripts.get(tid)
    loop._pause(t, "the user wants to look first")
    run(assistant_scripts.decide(tid, "accept", rev=len(t["proposals"])))
    _settle(run)
    t = assistant_scripts.get(tid)
    assert t["status"] == "succeeded" and t["accepted"]["by"] == "user"
    assert t["accepted"]["open_points"] == POINTS[1:] + [
        "it matches the number of decoded states as hax reports it (the decode job's run folder)"]


def test_an_expectation_met_only_after_failing_is_named_with_its_values(client, run, proj, scripts_on, model):
    import mrcfile
    import numpy as np
    halves = proj["dir"] / "halves"
    halves.mkdir()
    with mrcfile.new(str(halves / "first.mrc")) as m:
        m.set_data(np.ones((8, 8, 8), np.float32))
        m.voxel_size = 1.0                                  # a header that was never set
    decl = {"name": "local_res", "title": "Local resolution", "kind": "script", "params": [],
            "description": "Local resolution from the two halves.",
            "inputs": [{"name": "first_half", "type": "volume"}],
            "outputs": [{"name": "res", "type": "volume", "path": "res.mrc",
                         "expect": {"voxel_as": "first_half", "box_as": "first_half"}}]}

    def code(voxel):
        return ("import argparse, os, mrcfile, numpy as np\np = argparse.ArgumentParser(); p.add_argument("
                "'--first_half'); p.add_argument('--output_path'); a = p.parse_args()\n"
                "with mrcfile.new(os.path.join(a.output_path, 'res.mrc')) as m:\n"
                "    m.set_data(np.full((8, 8, 8), 3.0, np.float32) + np.eye(8, dtype=np.float32)[None])\n"
                f"    m.voxel_size = {voxel}\n")
    cid = chat_store.manager.create(proj["id"], "voxel")["id"]
    inputs = {"first_half": str(halves / "first.mrc")}
    be, s = model(("propose_script", {"declaration": decl, "code": code(2.1875), "inputs": inputs}), "Approve it.",
                  ("propose_script", {"declaration": decl, "code": code(1.0), "inputs": inputs, "task_id": "TASK",
                                      "change_note": "write the input's voxel size"}), "It passes now.",
                  "Leaving it for the user.")
    tid = _begin(run, s, be, cid, proj)
    card = assistant_scripts.public(assistant_scripts.get(tid))
    assert any("input first_half: its header says exactly 1.0 Å per voxel: possibly unset" in x
               for x in card["proposals"][0]["notes"])                 # on the card before the click
    _until(run, lambda: (assistant_scripts.get(tid).get("review_check") or {}).get("attempt") == 2)
    t = assistant_scripts.get(tid)
    assert [a["outcome"] for a in t["attempts"]][:2] == ["failed", "passed"]
    revision = next(c for c in be.calls if c[-1].content.startswith("[automatic: attempt 1 of your script task"))
    assert "If an expectation itself is wrong" in revision[-1].content
    flag = loop.relapsed(t, 2)[0]["text"]
    assert flag.startswith("attempt 2 now meets what attempt 1 failed (output res: voxel size 2.1875 Å, expected 1.0")
    assert "check that the fix changed the data and not only what the output says about itself" in flag
    assert "(now: output res " in flag and "voxel 1.0 = input first_half's 1.0" in flag
    assert flag in assistant_scripts.public(t)["relapsed"] and flag in _steps(cid)
    assert flag in loop.review_material(t, 2)["met_after_failing"]
    run(assistant_scripts.decide(tid, "stop"))
    _settle(run)


def test_one_mask_per_decoded_state_counts_the_maps_only(client, run, proj, scripts_on, model):
    """The user's run: the folder holds 20 maps, 4 other files and a subfolder with 5 files; 20 masks pass."""
    decoded = proj["dir"] / "decoded"
    _maps(decoded, [f"state_{k:02d}.mrc" for k in range(20)])
    for name in ("latents.npy", "config.json", "notes.txt", "run.log"):
        (decoded / name).write_text("x")
    (decoded / "logs").mkdir()
    for k in range(5):
        (decoded / "logs" / f"part_{k}.log").write_text("x")
    decl = {**PER_STATE, "outputs": [{**PER_STATE["outputs"][0], "expect": {
        "files_as": "states", "match": "*.mrc", "each": {"type": "mask", "box_as": "states"}}}]}
    cid = chat_store.manager.create(proj["id"], "twenty states")["id"]
    be, s = model(("propose_script", {"declaration": decl, "code": _masks(), "inputs": {"states": str(decoded)}}),
                  "Approve it on its card.", "Leaving it for the user.")
    monkeypatch_review = loop.REVIEW
    tid = _begin(run, s, be, cid, proj)
    _until(run, lambda: (assistant_scripts.get(tid).get("attempts") or [{}])[0].get("outcome") in ("passed", "failed"))
    t = assistant_scripts.get(tid)
    assert t["attempts"][0]["outcome"] == "passed" and monkeypatch_review is True
    assert t["attempts"][0]["vs"]["masks"]["files_as"] == [20, 20, "the *.mrc files at the top of input states"]
    assert assistant_scripts.public(t)["proposals"][0]["expected"][0]["lines"][1] == (
        "as many files as the *.mrc files at the top of input states")
    run(assistant_scripts.decide(tid, "stop"))
    _settle(run)
