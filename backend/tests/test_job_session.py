"""A hax job or workflow the chat's assistant launched, followed as a working session (assistant_job_session): the
pre-launch check of its inputs (a mismatch refused with its numbers until "checked", the rest told), its working
block under the launching turn, check-ins while it runs (keep waiting, or a stop proposal through today's gates, never
a second report of what the run monitor said) and one evidence review when it ends (a verdict cites a look; the
server writes the outcome, Checked and Not verified; a point not met leads to a proposal and no action). Scripted
models, stub jobs held by the GATE file and fake run folders: no real training."""

from __future__ import annotations

import asyncio
import os
import re
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pytest

from conftest import GATE, wait_for_status
from test_assistant_gui_tools import Backend, _session
from test_assistant_wiring import _diverged, _write_run
from test_assistant_workflows import isolated, no_destruction, schema  # noqa: F401  (fixtures)

from hax_gui import assistant as assistant_bridge
from hax_gui import assistant_job_session as js
from hax_gui import assistant_monitor, assistant_tools, settings_store, watch
from hax_gui import chats as chat_store
from hax_gui.jobs import manager

mrcfile = pytest.importorskip("mrcfile")
pytestmark = pytest.mark.skipif(not assistant_bridge.available(), reason="hax_assistant is not installed")
NO_STOP = re.compile(r"stop_job\(|manager\.(rerun|delete|stop)|projects\.delete|wf_manager\.(delete|stop)|"
                     r"watch\.relaunch|apply_review\(|apply_proposal\(|replace_job_id|os\.remove|\.unlink\(|rmtree|"
                     r"shutil\.|subprocess|os\.kill|os\.rename|\.rename\(")


@pytest.fixture
def ready(project, monkeypatch):
    assert assistant_bridge.ensure_workspace() is None
    monkeypatch.setattr(js, "POLL_S", 0.05)
    return project


@pytest.fixture
def model(schema, monkeypatch):
    """One scripted model for the chat's turn and the turns the server starts."""
    def use(*replies, tier="free"):
        be = Backend(*replies)
        s = _session(be, schema)
        monkeypatch.setattr(assistant_bridge, "_get", lambda: s)
        monkeypatch.setattr(assistant_bridge, "tier", lambda: tier)
        return be, s
    return use


@pytest.fixture
def held(client, run):
    """Stub jobs stay running until the test ends; then nothing follows them any more and they finish."""
    GATE.write_text("")
    started: list = []
    yield started
    for task in list(js._tasks):
        task.cancel()
    js._followers.clear()
    run(asyncio.sleep(0.05))
    GATE.unlink(missing_ok=True)
    for jid in started:
        wait_for_status(client, run, jid, {"succeeded", "cancelled", "failed"})


def _level(level):
    from hax_assistant import autonomy
    autonomy.set_autonomy(level)


def _chat():
    c = chat_store.manager.create(None, "session chat")
    chat_store.manager.update(c["id"], messages=[{"role": "user", "content": "train hetsiren on my particles"}])
    return c["id"]


def _map(path, data, voxel):
    with mrcfile.new(str(path), overwrite=True) as m:
        m.set_data(np.asarray(data, np.float32))
        m.voxel_size = voxel
    return str(path)


def _inputs(folder: Path) -> dict:
    """Particles of 16 px at 1.35 Å, a map of 32 px, a map whose header says 1.0 Å, a soft mask, a broken map."""
    folder.mkdir(parents=True, exist_ok=True)
    _map(folder / "stack.mrcs", np.zeros((4, 16, 16)), 1.0)
    md = folder / "particles.xmd"
    md.write_text("data_noname\nloop_\n_image\n_samplingRate\n"
                  + "".join(f"{k + 1:06d}@{folder}/stack.mrcs 1.35\n" for k in range(4)))
    (folder / "broken.mrc").write_text("not a map")
    return {"md": str(md), "big": _map(folder / "big.mrc", np.random.rand(32, 32, 32), 1.35),
            "unset": _map(folder / "unset.mrc", np.random.rand(16, 16, 16), 1.0),
            "soft": _map(folder / "soft.mrc", (np.random.rand(16, 16, 16) > 0.5) * 0.7, 1.35),
            "broken": str(folder / "broken.mrc")}


def _data(project) -> dict:
    return _inputs(Path(project["path"]) / f"data_{uuid.uuid4().hex[:6]}")       # registered: inside the project


def _train(md, **more):
    return {"md": md, "sr": 1.35, "ctf_type": "None", "mode": "train", **more}


def _turn(run, session, text, chat_id, project_id=None, answers=None):
    """A chat turn as the socket runs it: the GUI's tools, and the turn's steps for a run it launches."""
    from hax_assistant.interaction import ScriptedInteraction
    inter, cancel = ScriptedInteraction(answers or {}), threading.Event()

    async def go():
        aloop = asyncio.get_running_loop()
        steps = js.TurnSteps(aloop)
        tools = assistant_tools.chat_tools(aloop, inter, cancel, project_id, chat_id=chat_id, steps=steps)

        def work():
            for ev in session.stream_events([{"role": "user", "content": text}], grounded=False, interaction=inter,
                                            tools=tools):
                if ev.get("type") == "tool":
                    steps.tool(ev.get("name"), ev.get("args") or {})
                elif ev.get("type") == "note":
                    steps.note(ev.get("text") or "")
        await asyncio.to_thread(work)
        await asyncio.sleep(0.05)                    # the steps sent to the loop land
    run(go())
    return inter


def _settle(run, timeout=30.0):
    async def wait():
        for _ in range(int(timeout / 0.05)):
            if not js._tasks:
                return
            await asyncio.sleep(0.05)
        raise AssertionError("the session's turns never ended")
    run(wait())


def _steps(cid, sid):
    block = next(m for m in chat_store.manager.get(cid)["messages"]
                 if m.get("posted") == "work" and (m.get("work") or {}).get("session_id") == sid)
    return [s["text"] for s in block["work"]["steps"]]


def _posted(cid, kind):
    return [m for m in chat_store.manager.get(cid)["messages"] if m.get("posted") == kind]


def _launch(client, run, project, held, args=None):
    body = {"program": "hetsiren", "launch": True, "args": args or _train(str(_data(project)["md"]))}
    job = run(client.post(f"/api/projects/{project['id']}/jobs", json=body)).json()
    if held is not None:
        held.append(job["id"])
        return wait_for_status(client, run, job["id"], {"running"})
    return wait_for_status(client, run, job["id"], {"succeeded"})


def _followed(run, job, cid, monkeypatch, launched=True):
    """A session of ``job`` that the test drives itself (no follower), started an hour ago."""
    monkeypatch.setattr(js, "ensure_follower", lambda sid: None)
    sid = run(js.start("job", job["id"], cid, job["project_id"], job.get("name") or job["program"],
                       request="train hetsiren on my particles", launched=launched))
    js.update(sid, lambda s: s.__setitem__("created", time.time() - 3600))
    return sid


def _look(run, sid, job):
    ws = {"seen": {}, "checks": 0, "saved": 0.0, "job": job["id"], "t0": time.time() - 3600, "loss_at": 0.0,
          "losses": []}
    assert run(js._look(sid, ws)) is False                  # still running


# ── 1. look before launching ─────────────────────────────────────────────────
def test_a_mismatch_is_refused_with_its_numbers_until_checked(run, ready, model, held):
    _level("auto")
    cid, d = _chat(), _data(ready)
    call = {"program": "hetsiren", "args": _train(d["md"], vol=d["big"]), "project": ready["name"]}
    before = len(manager.list_for_project(ready["id"]))
    be, s = model(("inspect_data", {"path": d["md"]}), ("launch_job", call),
                  ("launch_job", {**call, "checked": "the map is padded on purpose"}), "Launched.")
    _turn(run, s, "train it", cid, ready["id"])
    looked, refused, launched = be.tool_result(0), be.tool_result(1), be.tool_result(2)
    assert looked["image_box"] == 16 and looked["pixel_size"] == 1.35
    assert refused["status"] == "refused" and f"map {d['big']}: box 32 px but the particles are 16 px" in \
        refused["reason"] and "launch again with checked" in refused["reason"]
    held.append(launched["job"]["id"])
    assert "launched as checked: the map is padded on purpose" in launched["precheck"]
    assert len(manager.list_for_project(ready["id"])) == before + 1          # the refused launch made no job
    steps = _steps(cid, js.of("job", launched["job"]["id"])["id"])
    assert steps[0].startswith("Used inspect_data (path: ")                   # what it looked at before launching
    assert any(t.startswith("Pre-launch check refused the launch: ") and "32 px" in t for t in steps)
    assert any(t.startswith("Pre-launch check of the inputs: particles ") and "4 rows, box 16 px" in t for t in steps)
    assert any("Launched despite the pre-launch check" in t and "checked: the map is padded" in t for t in steps)


def test_the_check_never_looks_into_a_hidden_folder_of_the_home(run, ready, model, held, monkeypatch):
    _level("auto")
    cid, d = _chat(), _data(ready)
    monkeypatch.setattr("hax_assistant.custom.access._hidden_in_home", lambda p: p == d["big"])
    be, s = model(("launch_job", {"program": "hetsiren", "project": ready["name"],
                                  "args": _train(d["md"], vol=d["big"])}), "ok")
    _turn(run, s, "train it", cid, ready["id"])
    out = be.tool_result()
    held.append(out["job"]["id"])                                            # not read, so not refused
    assert f"not checked: {d['big']}: not a path looked at" in out["precheck"]
    assert not any("box 32" in x for x in out["precheck"])


def test_what_is_only_told_never_refuses(run, ready, model, held, monkeypatch):
    _level("auto")
    cid, d = _chat(), _data(ready)
    be, s = model(("launch_job", {"program": "hetsiren", "project": ready["name"],
                                  "args": _train(d["md"], vol=d["broken"], mask=d["soft"])}),
                  ("launch_job", {"program": "hetsiren", "project": ready["name"], "args": _train(d["md"], vol=d["unset"])}),
                  "ok")
    _turn(run, s, "train it", cid, ready["id"])
    first, second = be.tool_result(0), be.tool_result(1)
    held += [first["job"]["id"], second["job"]["id"]]
    assert any(x.startswith(f"not checked: map {d['broken']}") for x in first["precheck"])
    assert any("is not binary (a value 0.7" in x for x in first["precheck"])
    assert any("possibly unset" in x for x in second["precheck"])

    def broken(args, budget_s=0):
        raise RuntimeError("the check itself broke")
    monkeypatch.setattr("hax_assistant.prelaunch.check_inputs", broken)
    be, s = model(("launch_job", {"program": "hetsiren", "project": ready["name"],
                                  "args": _train(d["md"], vol=d["big"])}), "ok")
    _turn(run, s, "train it", _chat(), ready["id"])
    third = be.tool_result()
    held.append(third["job"]["id"])
    assert third["precheck"] == ["not checked: the inputs (the check itself broke)"]


def test_looks_outside_a_script_task_keep_the_registered_data_rule(run, ready, tmp_path):
    from hax_assistant.interaction import ScriptedInteraction
    settings_store.update({"scripts_enabled": False})
    outside, inside = _inputs(tmp_path / "outside"), _data(ready)

    async def tools(review=None):
        return {t.spec.name: t for t in assistant_tools.chat_tools(asyncio.get_running_loop(), ScriptedInteraction({}),
                                                                   threading.Event(), ready["id"], review=review)}
    for got in (run(tools()), run(tools({"job_id": "x", "kind": "checkin", "calibrated": False}))):
        assert {"inspect_data", "read_hax_source", "read_job"} <= set(got) and "run_snippet" not in got
        with pytest.raises(ValueError, match="is not registered data of this project"):
            got["inspect_data"].fn(None, outside["md"])
        assert got["inspect_data"].fn(None, inside["md"])["image_box"] == 16
    assert "remember" not in run(tools({"job_id": "x", "kind": "checkin", "calibrated": False}))


# ── 3. check-ins ─────────────────────────────────────────────────────────────
def test_a_stalled_job_gets_a_check_in_and_keeps_waiting(client, run, ready, model, held, monkeypatch):
    cid, job = _chat(), _launch(client, run, ready, held)
    sid = _followed(run, job, cid, monkeypatch)
    old = time.time() - 1200
    os.utime(job["log_path"], (old, old))                   # its log has not grown for 20 minutes
    be, _ = model(("keep_waiting", {"reason": "it is still loading the images"}), "Still loading; I keep waiting.")
    _look(run, sid, job)
    _settle(run)
    asked = be.calls[0][-1].content
    assert "[automatic check-in on a run you launched]" in asked and "stalled: nothing new in its log for 20 min" in asked
    steps = _steps(cid, sid)
    assert "Check-in: stalled: nothing new in its log for 20 min" in steps
    assert "Check-in: keep waiting — it is still loading the images" in steps
    assert not _posted(cid, "review") and manager.get(job["id"])["status"] == "running"
    assert js.get(sid)["checkins"] == 1 and js.get(sid)["watch"]["state"] == "stalled"


@pytest.mark.parametrize("level", ["advisory", "ask", "auto"])
def test_a_diverging_job_gets_a_stop_proposal_through_todays_gates(client, run, ready, model, held, monkeypatch,
                                                                   level):
    pytest.importorskip("tensorboardX")
    pytest.importorskip("tbparse")
    _level(level)
    cid, job = _chat(), _launch(client, run, ready, held)
    _write_run(Path(job["workdir"]), _diverged())            # its training loss has just become NaN
    os.utime(job["log_path"])
    sid = _followed(run, job, cid, monkeypatch)
    be, _ = model(("stop_run", {"job": job["id"]}), "The loss is NaN: I propose stopping it.")
    _look(run, sid, job)
    _settle(run)
    assert "diverging: its training loss is nan" in be.calls[0][-1].content
    tried = be.tool_result()
    assert manager.get(job["id"])["status"] == "running"     # never stopped by the check-in itself
    proposals = [m for m in _posted(cid, "review") if (m.get("watch") or {}).get("proposed")]
    if level == "advisory":
        assert tried["status"] == "not_executed" and not proposals
    else:
        assert tried["status"] == "awaiting_confirmation" and len(proposals) == 1
        assert proposals[0]["watch"]["proposed"] == {"tool": "stop_run"} and "Apply" in proposals[0]["content"]
        assert "the assistant proposes stopping it" in " ".join(_steps(cid, sid))


@pytest.mark.parametrize("how", ["watched", "already said"])
def test_a_state_the_run_monitor_reports_is_not_reported_twice(client, run, ready, model, held, monkeypatch, how):
    pytest.importorskip("tensorboardX")
    pytest.importorskip("tbparse")
    cid, job = _chat(), _launch(client, run, ready, held)
    _write_run(Path(job["workdir"]), _diverged())
    os.utime(job["log_path"])
    sid = _followed(run, job, cid, monkeypatch)
    if how == "watched":
        watch.watch(job["id"])                               # its diverged rule fires on its next check
    else:
        assistant_monitor._update_finding(job["id"], "diverged", chat_id=cid, messages=[])
    be, _ = model()                                          # any model call fails the test
    _look(run, sid, job)
    _settle(run)
    assert be.calls == [] and js.get(sid)["checkins"] == 0 and js.get(sid)["watch"]["state"] == "diverging"
    assert not any(t.startswith("Check-in") for t in _steps(cid, sid))


# ── 4. the review of a finished run ──────────────────────────────────────────
def test_a_finished_job_is_reviewed_with_evidence_and_nothing_is_done(client, run, ready, model, monkeypatch,
                                                                     no_destruction):
    _level("auto")
    cid, job = _chat(), _launch(client, run, ready, None)
    sid = _followed(run, job, cid, monkeypatch)
    before = len(manager.list_for_project(ready["id"]))
    be, _ = model(("check_result", {"point": "1", "verdict": "met", "evidence": "it finished"}),
                  ("read_job", {"job": job["id"]}),
                  ("check_result", {"point": "1", "verdict": "met", "evidence": "read_job: succeeded, log ends cleanly"}),
                  ("check_result", {"point": "2", "verdict": "not_met", "evidence": "read_job: no HetSIREN folder"}),
                  ("launch_job", {"program": "hetsiren", "args": job["args"], "project": ready["name"]}),
                  "The network was not saved; I propose relaunching it with a checkpoint every epoch.")
    run(js._ended(sid, "succeeded"))
    _settle(run)
    asked = be.calls[0][-1].content
    assert "[automatic review of a run you launched]" in asked and "«train hetsiren on my particles»" in asked
    assert "1. Job “hetsiren” finished without error" in asked and "2. its trained network was saved" in asked
    assert "must cite what you looked at in this review" in be.tool_result(0)["error"]
    assert be.tool_result(2)["recorded"]["verdict"] == "met"
    assert be.tool_result(4)["status"] == "not_executed"     # a review launches nothing
    final = _posted(cid, "continue")[-1]
    head, rest = final["content"].split("\n\n", 1)
    assert head.startswith("**Job “hetsiren” — succeeded**")
    assert "**Checked**\n- Job “hetsiren” finished without error" in rest and "— met: read_job: succeeded" in rest
    assert "its trained network was saved" in rest and "— not met: read_job: no HetSIREN folder" in rest
    assert "**Not verified**\n- its training loss decreased and stayed finite" in rest
    assert "I propose relaunching it" in rest and final["next"]["used"] is False      # Continue: the user decides
    assert len(manager.list_for_project(ready["id"])) == before
    assert js.review_state("job", job["id"]) == "problems"
    steps = _steps(cid, sid)
    assert any(t.startswith("Checked: Job “hetsiren” finished without error") and "— met: read_job" in t for t in steps)
    assert steps[-1].startswith("Review ended: not met: ")


def test_a_workflow_with_one_failed_step(client, run, ready, model, monkeypatch, no_destruction):
    cid = _chat()
    train, predict = _launch(client, run, ready, None), _launch(client, run, ready, None)
    rows = [("train", "succeeded", manager.get(train["id"])), ("predict", "failed", manager.get(predict["id"]))]
    monkeypatch.setattr(js, "_workflow_now", lambda s: ("failed", None, None, rows))
    monkeypatch.setattr(js, "ensure_follower", lambda sid: None)
    sid = run(js.start("workflow", "wf-chain", cid, ready["id"], "chain", request="train, then predict"))
    be, _ = model(("read_job", {"job": predict["id"]}),
                  ("check_result", {"point": "1", "verdict": "not_met", "evidence": "read_job: the predict step failed"}),
                  "The predict step failed; I propose launching it again once its input is fixed.")
    run(js._ended(sid, "failed"))
    _settle(run)
    asked = be.calls[0][-1].content
    assert "Workflow “chain” (its steps: “train” succeeded" in asked and "“predict” failed" in asked
    assert "1. every step of Workflow “chain” finished without error (2 steps)" in asked
    final = _posted(cid, "continue")[-1]
    assert final["content"].startswith("**Workflow “chain” — failed**") and "— not met: read_job: the predict" in \
        final["content"] and final["next"]
    assert js.review_state("workflow", "wf-chain") == "problems"


def test_one_review_per_run_and_a_followed_job_gets_none(client, run, ready, model, monkeypatch):
    cid, job = _chat(), _launch(client, run, ready, None)
    sid = _followed(run, job, cid, monkeypatch)
    be, _ = model("It ran; nothing was checked.")
    for _ in range(2):                                       # an end is seen once: one review turn
        run(js._ended(sid, "succeeded"))
        _settle(run)
    assert len(be.calls) == 1 and js.review_state("job", job["id"]) == "ok"
    assert "**Not verified**" in _posted(cid, "continue")[-1]["content"]
    cid, job = _chat(), _launch(client, run, ready, None)
    sid = _followed(run, job, cid, monkeypatch, launched=False)       # watch_run: followed, not launched
    be, _ = model()
    run(js._ended(sid, "succeeded"))
    _settle(run)
    assert be.calls == [] and js.get(sid)["review"] == "skipped" and js.review_state("job", job["id"]) is None


def test_a_restart_follows_running_runs_again_and_starts_no_missed_review(run, ready, monkeypatch):
    cid, followed = _chat(), []
    monkeypatch.setattr(js, "ensure_follower", followed.append)
    live = run(js.start("job", "job-live", cid, ready["id"], "live"))
    ended = run(js.start("job", "job-ended", cid, ready["id"], "ended"))
    js.update(ended, lambda s: s.update(outcome="succeeded", review="pending"))
    followed.clear()
    run(js.restore())
    assert live in followed and ended not in followed and js.get(ended)["review"] == "skipped"


def test_a_job_the_user_asks_to_follow_gets_the_block_and_check_ins(client, run, ready, model, held, monkeypatch):
    cid, job = _chat(), _launch(client, run, ready, held)
    monkeypatch.setattr(js, "ensure_follower", lambda sid: None)
    be, s = model(("watch_run", {"job": job["id"]}), "Watching it.")
    _turn(run, s, "keep an eye on it", cid, ready["id"])
    sess = js.of("job", job["id"])
    assert be.tool_result()["status"] == "watching" and sess["launched"] is False
    assert _steps(cid, sess["id"])[-1] == "Following Job “hetsiren”"
    be, s = model(("watch_run", {"job": job["id"], "stop": True}), "Stopped watching.")
    _turn(run, s, "stop watching it", cid, ready["id"])
    assert js.get(sess["id"])["outcome"] == "no longer followed" and manager.get(job["id"])["status"] == "running"


# ── guided tier, prompt, guards ──────────────────────────────────────────────
def test_the_guided_tier_is_unchanged(client, run, ready, model, held, monkeypatch):
    cid, job = _chat(), _launch(client, run, ready, held)
    sid = _followed(run, job, cid, monkeypatch)
    old = time.time() - 1200
    os.utime(job["log_path"], (old, old))
    be, _ = model(tier="guided")
    _look(run, sid, job)                                     # stalled: no check-in without tool calling
    run(js._ended(sid, "succeeded"))                         # and no review
    _settle(run)
    assert be.calls == [] and js.get(sid)["checkins"] == 0 and js.get(sid)["review"] == "skipped"
    seen = {}

    class Session:
        def __init__(self, tier):
            self.tier = tier

        def stream_events(self, messages, **kw):
            seen[self.tier] = kw.get("host_notes") or ""
            return iter(())
    for tier in ("guided", "free"):
        monkeypatch.setattr(assistant_bridge, "_get", lambda tier=tier: Session(tier))
        list(assistant_bridge.stream_events([{"role": "user", "content": "hi"}]))
    assert assistant_bridge.JOBS_NOTE not in seen["guided"] and assistant_bridge.JOBS_NOTE in seen["free"]


def test_the_new_code_adds_no_stop_relaunch_or_delete_call():
    import hax_assistant.prelaunch as prelaunch
    for mod in (js, prelaunch):
        src = Path(mod.__file__).read_text()
        assert not NO_STOP.search(src), (mod.__name__, NO_STOP.search(src))
