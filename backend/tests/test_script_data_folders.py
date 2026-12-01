"""Which data the chat model may give a sandboxed program (custom, built-in, saved tool): the project, data its jobs
already use, and folders the user added in Settings. Everything here lives in pytest's tmp folders; homes are
fake (HOME is replaced), and no real path is probed."""

from __future__ import annotations

import os

import pytest

from hax_gui import assistant_scripts, custom_programs, settings_store
from hax_gui import chats as chat_store

pytest.importorskip("hax_assistant.custom")
from test_custom_programs import SPLIT, _tool_call, decl, proj  # noqa: E402,F401


def _md(folder, stack_dir, name="particles.xmd"):
    """A small particle metadata file in ``folder`` whose images are in ``stack_dir``."""
    folder.mkdir(parents=True, exist_ok=True)
    stack_dir.mkdir(parents=True, exist_ok=True)
    (stack_dir / "stack.mrcs").write_bytes(b"\0" * 1024)
    rows = "".join(f"{k + 1:06d}@{stack_dir / 'stack.mrcs'} 0.0\n" for k in range(3))
    (folder / name).write_text("data_\nloop_\n_image\n_angleRot\n" + rows)
    return folder / name


@pytest.fixture
def clean_settings():
    settings_store.update(dict(settings_store.SCRIPTS_DEFAULTS))
    yield
    settings_store.update(dict(settings_store.SCRIPTS_DEFAULTS))


@pytest.fixture
def outside(tmp_path):
    """Data outside the project: a used file and its sibling, its image folder, a folder, a settings folder."""
    used = _md(tmp_path / "ext", tmp_path / "stacks")
    sibling = _md(tmp_path / "ext", tmp_path / "stacks", "sibling.xmd")
    folder = tmp_path / "folder_used"
    (folder / "sub").mkdir(parents=True)
    (folder / "sub" / "a.xmd").write_text("data_\n")
    extra = _md(tmp_path / "extra", tmp_path / "extra" / "img")
    secret = _md(tmp_path / "secret", tmp_path / "secret")
    return {"used": used, "sibling": sibling, "stack": tmp_path / "stacks" / "stack.mrcs", "folder": folder,
            "extra": extra, "secret": secret}


def _user_job(client, run, proj, program, args):
    """A job the user saves from the form: their own choice of paths, never checked against registered data."""
    r = run(client.post(f"/api/projects/{proj['id']}/jobs", json={"program": program, "args": args, "launch": False}))
    assert r.status_code == 200, r.text
    return r.json()


def test_registered_sources_and_refusals(client, run, proj, clean_settings, outside, tmp_path):
    inside = _md(proj["dir"] / "data", proj["dir"] / "data")
    reg = lambda *paths: custom_programs.unregistered(proj["dir"], [str(p) for p in paths])   # noqa: E731
    assert reg(inside, outside["used"], outside["folder"] / "sub" / "a.xmd", outside["stack"], outside["extra"]) == \
        [str(outside["used"]), str(outside["folder"] / "sub" / "a.xmd"), str(outside["stack"]), str(outside["extra"])]
    # the user's own form launches register what they use (and are not refused for it)
    _user_job(client, run, proj, "preprocess_particles", {"md": str(outside["used"]), "sr": 2.0})
    settings_store.update({"scripts_enabled": True})
    folder_prog = custom_programs._pkg().store.approve(custom_programs._pkg().save_version(
        proj["dir"], decl("reads_folder", inputs=[{"name": "where", "type": "folder"}]), SPLIT, {}), "test", False)
    _user_job(client, run, proj, folder_prog.name, {"where": str(outside["folder"])})
    assert reg(outside["used"], outside["folder"] / "sub" / "a.xmd", outside["folder"], outside["stack"]) == []
    assert reg(outside["sibling"]) == [str(outside["sibling"])]                  # a used file registers itself only
    assert reg(outside["extra"]) == [str(outside["extra"])]
    r = run(client.post("/api/assistant/scripts/data-folders", json={"path": str(tmp_path / "extra")}))
    assert r.status_code == 200 and r.json()["scripts_data_folders"] == [str((tmp_path / "extra").resolve())]
    assert reg(outside["extra"]) == []
    # a link inside the project cannot bring in a path from outside
    os.symlink(outside["secret"].parent, proj["dir"] / "link")
    assert reg(proj["dir"] / "link" / "particles.xmd") == [str(proj["dir"] / "link" / "particles.xmd")]
    assert reg("relative/particles.xmd") == ["relative/particles.xmd"]
    # no project yet (a workflow into a new project): only the Settings folders
    assert custom_programs.unregistered(None, [str(outside["extra"]), str(inside)]) == [str(inside)]
    assert custom_programs.unregistered(proj["dir"].parent, [str(inside)]) == [str(inside)]     # the projects root


def test_model_entry_points_refuse_before_any_card_or_question(client, run, proj, clean_settings, outside):
    settings_store.update({"scripts_enabled": True})
    secret = str(outside["secret"])
    cid = chat_store.manager.create(proj["id"], "refusals")["id"]
    with pytest.raises(assistant_scripts.ScriptError, match="is not registered data of this project"):
        run(assistant_scripts.propose(cid, proj["id"], decl("reads_secret"), SPLIT, {"md": secret}, {}))
    out, asked = _tool_call(run, proj, "propose_command", {
        "name": "cat_it", "title": "Cat", "purpose": "copies a file", "command": "cp {md} {output_path}/x.xmd",
        "inputs": [{"name": "md", "type": "particles", "path": secret}],
        "outputs": [{"name": "x", "type": "particles", "path": "x.xmd"}]}, {})
    assert "is not registered data" in out["error"] and asked == []
    for level in ("auto", "ask", "advisory"):
        out, asked = _tool_call(run, proj, "launch_job", {"program": "builtin.metadata_sample",
                                                          "args": {"md": secret, "n": 1}}, {}, level=level)
        assert out["status"] == "refused" and "Ask the user to add its folder there" in out["reason"] and asked == []
    steps = [{"id": "s1", "program": "builtin.metadata_filter", "args": {"md": secret, "condition": "angleRot == 0"}}]
    out, asked = _tool_call(run, proj, "launch_custom_workflow", {"name": "w", "steps": steps}, {})
    assert out["status"] == "refused" and out["reason"].startswith("step s1: ") and asked == []
    out, _ = _tool_call(run, proj, "check_custom_workflow", {"steps": steps}, {})
    assert not out["ok"] and "is not registered data" in out["errors"][0]
    assert not (proj["dir"] / "custom_programs" / "reads_secret").exists() and not (proj["dir"] / "custom_programs"
                                                                                     / "cat_it").exists()
    assert not [m for m in chat_store.manager.get(cid)["messages"] if m.get("posted") == "script"]
    assert run(client.get(f"/api/projects/{proj['id']}/jobs")).json() == []
    from hax_gui.workflows import manager as wf
    assert not [w for w in wf.list() if w.get("project_id") == proj["id"]]
    # a relaunch by the chat or the monitor never reaches a sandboxed program's inputs
    from hax_gui import assistant as bridge
    with pytest.raises(bridge.Refused):
        bridge.guard_relaunch("builtin.metadata_sample", str(proj["dir"] / "job"), {"md": secret})


def test_the_users_form_launch_of_an_unregistered_path_works_and_registers_it(client, run, proj, clean_settings,
                                                                             outside):
    path = str(outside["secret"])
    assert custom_programs.unregistered(proj["dir"], [path]) == [path]
    job = _user_job(client, run, proj, "builtin.metadata_sample", {"md": path, "n": 1})
    assert job["args"]["md"] == path and custom_programs.unregistered(proj["dir"], [path]) == []


def test_data_folder_settings(client, run, clean_settings, tmp_path, monkeypatch):
    home = tmp_path / "home" / "me"
    (home / ".ssh").mkdir(parents=True)
    (home / "data").mkdir()
    monkeypatch.setenv("HOME", str(home))                   # a fake home: nothing real is looked at
    add = lambda p: run(client.post("/api/assistant/scripts/data-folders", json={"path": p}))   # noqa: E731
    for bad, words in (("/", "holds a home folder"), (str(home), "holds a home folder"),
                       (str(home.parent), "holds a home folder"), (str(home / ".ssh"), "hidden folder of your home"),
                       (str(tmp_path / "nope"), "not an existing folder"), ("relative/data", "absolute path")):
        r = add(bad)
        assert r.status_code == 422 and words in r.json()["detail"], (bad, r.text)
    os.symlink(home / "data", tmp_path / "via_link")
    assert add(str(tmp_path / "via_link")).json()["scripts_data_folders"] == [str((home / "data").resolve())]
    assert add(str(home / "data")).json()["scripts_data_folders"] == [str((home / "data").resolve())]   # once
    r = run(client.post("/api/assistant/scripts/data-folders/remove", json={"path": str((home / "data").resolve())}))
    assert r.json()["scripts_data_folders"] == [] and (home / "data").is_dir()    # an entry removed, nothing on disk


def test_the_chat_cannot_change_the_data_folders(run, proj, clean_settings):
    import asyncio
    import threading
    from hax_assistant.interaction import ScriptedInteraction
    from hax_gui import assistant_tools
    settings_store.update({"scripts_enabled": True})

    async def names():
        return {t.spec.name for t in assistant_tools.chat_tools(asyncio.get_running_loop(), ScriptedInteraction({}),
                                                                threading.Event(), proj["id"])}
    assert not {n for n in run(names()) if "folder" in n or "setting" in n}
    assert "folders the user added in Settings" in custom_programs.scripts_note()
    # the code paths: test_custom_programs.test_no_tool_or_assistant_path_changes_the_scripts_settings_or_approves
