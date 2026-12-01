"""The failed attempts of a script task are removed once a later attempt works (or on the user's click), and only
jobs that pass every check: the one deletion on an assistant path. Every folder here, victims included, is made by
the test inside pytest's tmp folders."""

from __future__ import annotations

import asyncio
import json
import os
import threading

import pytest

from test_assistant_gui_tools import Backend, _session  # noqa: F401
from test_assistant_workflows import isolated, schema  # noqa: F401
from test_custom_programs import SPLIT, decl, needs_sandbox, particles, proj, scripts_on  # noqa: F401
from test_script_revise import BROKEN, _lines, _revision, _settle, _start, model, quick  # noqa: F401

from hax_gui import assistant_script_tidy, assistant_scripts, assistant_tools, settings_store
from hax_gui import chats as chat_store
from hax_gui.jobs import manager

pytestmark = pytest.mark.skipif(not assistant_script_tidy.assistant_bridge.available(),
                                reason="hax_assistant is not installed")


def _audit(proj):
    path = proj["dir"] / "assistant_monitor.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    return [x for x in lines if x.get("action") == "tidy_failed_attempt"]


def _three_attempts(run, proj, particles, slug, monkeypatch):
    """A task from before one job per task: three versions, each run as its own job (the old path, kept for them)."""
    monkeypatch.setattr(assistant_scripts, "_after_failure", lambda *a, **k: None)
    cid = chat_store.manager.create(proj["id"], slug)["id"]
    d, tid, props = decl(slug), f"old_{slug}", []
    for n, code in enumerate((BROKEN, BROKEN + "# again\n", SPLIT), 1):
        prop = assistant_scripts.check(proj["id"], d, code, {"md": str(particles)}, {})
        prop.update(n=n, state="approving", created="now", program=None, job_id=None)
        props.append(prop)
    assistant_scripts._save({"id": tid, "chat_id": cid, "project_id": proj["id"], "status": "running", "created": "now",
                             "approved_permissions": props[0]["permissions"], "approved_mode": "task",
                             "auto_revisions": 0, "proposals": props})
    for n in (1, 2, 3):
        assistant_scripts.update(tid, lambda t: t.update(status="running"))
        run(assistant_scripts._start(tid, n, how="test", run=True))
        _settle(run)
    return cid, tid


@needs_sandbox
def test_failed_attempts_go_once_a_later_one_works(client, run, proj, scripts_on, particles, monkeypatch):
    cid, tid = _three_attempts(run, proj, particles, "tidy_auto", monkeypatch)
    t = assistant_scripts.public(assistant_scripts.get(tid))
    assert t["status"] == "succeeded" and [a["attempt"] for a in t["attempts"]] == [1, 2, 3]
    j1, j2, j3 = (a["job_id"] for a in t["attempts"])
    folders = {j: proj["dir"] / f"{t['proposals'][k]['program']}_{j}" for k, j in enumerate((j1, j2, j3))}
    assert manager.get(j1) is None and manager.get(j2) is None and manager.get(j3)["status"] == "succeeded"
    assert not folders[j1].exists() and not folders[j2].exists() and folders[j3].is_dir()
    assert [a["removed"] for a in t["attempts"]] == [True, True, False]
    assert all("Traceback" in t["attempts"][k]["log"] and len(t["attempts"][k]["log"]) <= 4000 for k in (0, 1))
    assert any(m["content"] == "Removed 2 failed attempts of this task (their error logs are kept on the card)."
               for m in _lines(cid))
    assert [(a["decision"], a["job_id"], a["by"]) for a in _audit(proj)] == [("removed", j1, "auto"), ("removed", j2, "auto")]
    versions = sorted(p.name for p in (proj["dir"] / "custom_programs" / "tidy_auto").iterdir() if p.is_dir())
    assert versions == ["v1", "v2", "v3"]                             # the stored versions are never touched


@needs_sandbox
def test_with_the_setting_off_only_the_users_click_removes_them(client, run, proj, scripts_on, particles,
                                                                monkeypatch):
    settings_store.update({"scripts_tidy_failed": False})
    cid, tid = _three_attempts(run, proj, particles, "tidy_click", monkeypatch)
    t = assistant_scripts.public(assistant_scripts.get(tid))
    assert t["status"] == "succeeded" and all(manager.get(a["job_id"]) for a in t["attempts"]) and not _audit(proj)
    r = run(client.post(f"/api/assistant/scripts/tasks/{tid}/tidy"))
    assert r.status_code == 200, r.text
    assert len(r.json()["tidy_result"]["removed"]) == 2 and manager.get(t["attempts"][2]["job_id"])
    assert {a["by"] for a in _audit(proj)} == {"user"}


# ── what is left, and why ────────────────────────────────────────────────────
def _program(proj, slug="tidy_target"):
    from hax_assistant.custom import store
    return store.approve(store.save_version(proj["dir"], decl(slug), SPLIT, {}), "test", False).name


def _saved_job(client, run, proj, program, args):
    r = run(client.post(f"/api/projects/{proj['id']}/jobs", json={"program": program, "args": args, "launch": False}))
    assert r.status_code == 200, r.text
    return r.json()


def _set(job_id, **cols):
    manager._exec(f"UPDATE jobs SET {', '.join(f'{k}=?' for k in cols)} WHERE id=?", (*cols.values(), job_id))


def _task(cid, proj, attempts):
    """A task record as assistant_scripts keeps it, with ``attempts`` [(job id, program)]."""
    tid = f"t{len(assistant_scripts._load()) + 1:011d}"
    assistant_scripts._save({
        "id": tid, "chat_id": cid, "project_id": proj["id"], "status": "failed", "created": "now",
        "approved_permissions": None, "approved_mode": "task", "auto_revisions": 0, "proposals": [
            {"n": k + 1, "attempt": k + 1, "state": "approved", "program": prog, "version": 1, "job_id": jid,
             "decl": decl("tidy_target"), "code": SPLIT, "values": {}, "params": {}, "run": "failed"}
            for k, (jid, prog) in enumerate(attempts)]})
    return tid


def test_every_check_leaves_what_it_must(client, run, proj, scripts_on, particles, tmp_path):
    prog = _program(proj)
    md = {"md": str(particles)}
    job = {k: _saved_job(client, run, proj, prog, md) for k in
           ("good", "moved", "via_link", "renamed", "nested", "cancelled", "bound", "in_workflow", "link", "fifo")}
    for j in job.values():
        _set(j["id"], status="failed")
    folder = {k: proj["dir"] / f"{prog}_{j['id']}" for k, j in job.items()}
    # the run folder recorded in the database points at another folder: that "victim" must survive
    victim = tmp_path / "victim" / f"{prog}_{job['moved']['id']}"
    victim.mkdir(parents=True)
    (victim / "precious.txt").write_text("keep me")
    _set(job["moved"]["id"], workdir=str(victim))
    os.symlink(proj["dir"], proj["dir"] / "via")
    _set(job["via_link"]["id"], workdir=str(proj["dir"] / "via" / folder["via_link"].name))
    (proj["dir"] / f"{prog}_other").mkdir()
    _set(job["renamed"]["id"], workdir=str(proj["dir"] / f"{prog}_other"))
    (proj["dir"] / "sub" / folder["nested"].name).mkdir(parents=True)
    _set(job["nested"]["id"], workdir=str(proj["dir"] / "sub" / folder["nested"].name))
    _set(job["cancelled"]["id"], status="cancelled")
    consumer = _saved_job(client, run, proj, "builtin.metadata_sample", {"md": str(particles), "n": 1})
    _set(consumer["id"], bindings=json.dumps({"md": {"job_id": job["bound"]["id"], "kind": "particles"}}))
    from hax_gui.workflows import manager as wf
    wf.save(proj["id"], "kept steps", {"nodes": [{"id": "n1", "program": prog, "args": {},
                                                  "job_id": job["in_workflow"]["id"]}], "edges": []})
    (tmp_path / "outside").mkdir()
    os.symlink(tmp_path / "outside", folder["link"] / "link")
    os.mkfifo(folder["fifo"] / "fifo")
    users_own = _saved_job(client, run, proj, prog, md)                # the user's run of it: not in the task
    _set(users_own["id"], status="failed")
    builtin = _saved_job(client, run, proj, "builtin.metadata_sample", {"md": str(particles), "n": 1})
    _set(builtin["id"], status="failed")
    other = run(client.post("/api/projects", json={"name": "other place"})).json()
    from hax_gui import projects
    other["dir"] = projects.dir_for(other["id"])
    elsewhere = _saved_job(client, run, other, _program(other), md)
    _set(elsewhere["id"], status="failed")

    cid = chat_store.manager.create(proj["id"], "tidy checks")["id"]
    tid = _task(cid, proj, [(j["id"], prog) for j in job.values()]
                + [(builtin["id"], "builtin.metadata_sample"), (elsewhere["id"], elsewhere["program"])])
    r = run(client.post(f"/api/assistant/scripts/tasks/{tid}/tidy"))
    assert r.status_code == 200, r.text
    result = r.json()["tidy_result"]
    assert result["removed"] == [job["good"]["id"]] and not folder["good"].exists()
    kept = result["kept"]
    expect = {"moved": "not directly in the project folder", "via_link": "reached through a link",
              "renamed": "not named after the job", "nested": "not directly in the project folder",
              "cancelled": "its status is cancelled", "bound": "another job uses its outputs",
              "in_workflow": "a step of the workflow “kept steps”", "link": "a link or special file",
              "fifo": "a link or special file"}
    for k, words in expect.items():
        assert words in kept[job[k]["id"]], (k, kept.get(job[k]["id"]))
        assert manager.get(job[k]["id"]) is not None and folder[k].is_dir()
    assert "not a custom program of this project" in kept[builtin["id"]]
    assert "another project" in kept[elsewhere["id"]]
    assert (victim / "precious.txt").read_text() == "keep me" and (proj["dir"] / f"{prog}_other").is_dir()
    assert manager.get(users_own["id"]) and (proj["dir"] / f"{prog}_{users_own['id']}").is_dir()
    assert manager.get(builtin["id"]) and manager.get(elsewhere["id"]) and (tmp_path / "outside").is_dir()
    runs = {a["job_id"]: a for a in r.json()["attempts"]}
    assert runs[job["good"]["id"]]["removed"] and runs[job["bound"]["id"]]["kept"] == kept[job["bound"]["id"]]
    assert {(a["decision"], a["by"]) for a in _audit(proj)} == {("removed", "user"), ("kept", "user")}
    assert len([a for a in _audit(proj) if a["decision"] == "kept"]) == len(kept)


def test_nothing_goes_while_a_run_of_the_task_is_active(client, run, proj, scripts_on, particles):
    prog = _program(proj, "tidy_active")
    done, live = (_saved_job(client, run, proj, prog, {"md": str(particles)}) for _ in range(2))
    _set(done["id"], status="failed")
    _set(live["id"], status="running")
    cid = chat_store.manager.create(proj["id"], "active")["id"]
    tid = _task(cid, proj, [(done["id"], prog), (live["id"], prog)])
    r = run(client.post(f"/api/assistant/scripts/tasks/{tid}/tidy"))
    assert r.status_code == 409 and "still active" in r.json()["detail"]
    assert manager.get(done["id"]) and (proj["dir"] / f"{prog}_{done['id']}").is_dir()
    _set(live["id"], status="failed")                                 # leave no job "running" behind


def test_the_chat_cannot_tidy_or_change_the_setting(run, proj, scripts_on):
    async def names():
        from hax_assistant.interaction import ScriptedInteraction
        return {t.spec.name for t in assistant_tools.chat_tools(asyncio.get_running_loop(), ScriptedInteraction({}),
                                                                threading.Event(), proj["id"])}
    assert not {n for n in run(names()) if any(w in n for w in ("tidy", "clean", "delete", "remove"))}
